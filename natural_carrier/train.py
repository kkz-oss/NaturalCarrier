"""Two-stage embedding with differentiable shadow updates (Algorithm 1)."""
import copy
import math

import torch
from torch import nn
from torch.func import functional_call
import torch.nn.functional as F

from .carrier import carrier
from .codec import encode
from .records import normalize, recover
from .verify import read


def kd(z, target, td):
    return td**2 * F.kl_div((z / td).log_softmax(1), target, reduction="batchmean")


def unroll(shadow, x, target, cfg):
    # Temporary updates must leave the persistent BatchNorm buffers untouched.
    shadow.eval()
    params = dict(shadow.named_parameters())
    for _ in range(cfg["unroll"]):
        logits = functional_call(shadow, params, (x,))
        loss = kd(logits, target, cfg["kd_temperature"])
        grads = torch.autograd.grad(loss, tuple(params.values()), create_graph=True)
        params = {k: v - cfg["inner_lr"] * g.clamp(-.1, .1)
                  for (k, v), g in zip(params.items(), grads)}
    return params


def persist(victim, shadow, opt, x, cfg):
    td = cfg["kd_temperature"]
    with torch.no_grad():
        victim.eval()
        target = (victim(x) / td).softmax(1)
    shadow.train()
    for _ in range(cfg["persistent"]):
        opt.zero_grad(set_to_none=True)
        loss = kd(shadow(x), target, td)
        if not loss.isfinite():
            raise FloatingPointError("non-finite persistent loss")
        loss.backward()
        nn.utils.clip_grad_norm_(shadow.parameters(), 5., error_if_nonfinite=True)
        opt.step()
    shadow.eval()


def visibility(z, y, cfg):
    if not cfg["visibility_weight"]:
        return z.new_zeros(())
    p = z.softmax(1)
    dark = p.scatter(1, y[:, None], 0.).sum(1)
    return cfg["visibility_weight"] * (
        F.relu(p.max(1).values - cfg["confidence_cap"]).square().mean()
        + F.relu(cfg["dark_mass_floor"] - dark).square().mean())


def preservation(z, clean, y):
    mask = torch.zeros_like(z, dtype=torch.bool)
    mask.scatter_(1, clean.topk(3, dim=1).indices, True)
    mask.scatter_(1, y[:, None], True)
    low = torch.finfo(z.dtype).min / 2
    target = (clean/4).masked_fill(~mask, low).softmax(1)
    return 16 * F.kl_div((z/4).masked_fill(~mask, low).log_softmax(1),
                         target, reduction="batchmean")


class Trainer:
    def __init__(self, model, head, blocks, factory, x, y, record, device="cpu"):
        self.cfg, self.table = recover(record, x, y, device)
        cfg = self.cfg
        self.ids = record["manifest"]
        self.x, self.y, self.device = x, y, device
        self.signs = torch.tensor([2.*int(v)-1 for v in encode(record["payload"])],
                                  device=device)
        self.weights = torch.ones_like(self.signs)
        self.model = model.to(device)
        self.clean = copy.deepcopy(model).eval().requires_grad_(False)
        self.model.requires_grad_(False)
        top = list(model.get_submodule(head).parameters())
        base = [p for name in blocks for p in model.get_submodule(name).parameters()]
        if not top or not base or len(set(top + base)) != len(top + base):
            raise ValueError("specify distinct trainable backbone blocks and head")
        self.params = base + top
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.AdamW([dict(params=base, lr=cfg["lr"]),
                                     dict(params=top, lr=cfg["head_lr"])],
                                    weight_decay=cfg["weight_decay"])
        self.bank = []
        seen = set(model.parameters())
        for name in cfg["shadows"]:
            shadow = factory(name, cfg["classes"])
            if seen.intersection(shadow.parameters()):
                raise ValueError("shadow parameters must be independent")
            shadow.to(device).train().requires_grad_(True)
            seen.update(shadow.parameters())
            opt = torch.optim.AdamW(shadow.parameters(), lr=cfg["shadow_lr"],
                                    weight_decay=cfg["weight_decay"])
            self.bank.append((shadow, opt))
        self.cursor = 0

    def batch(self, ids):
        return normalize(self.x[ids].to(self.device), self.cfg), self.y[ids].to(self.device)

    def step(self, ids, transfer, inner=None, outer=None, *, task_ids=None):
        cfg = self.cfg
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        self.opt.zero_grad(set_to_none=True)

        def objective(z, labels):
            return carrier(z, labels, self.table, self.signs, cfg, transfer, self.weights)

        if task_ids is None:
            task_ids = torch.randperm(len(self.y))[:len(ids)]
        x, y = self.batch(task_ids)
        xa, ya = self.batch(ids)
        z = self.model(x)
        za = self.model(xa)
        direct = objective(za, ya)
        loss = cfg["transfer_weight" if transfer else "warm_weight"] * direct
        loss = loss + 1.5 * F.cross_entropy(z, y) + 4 * preservation(z, self.clean(x), y)
        loss = loss + visibility(za, ya, cfg)
        pending = []
        if transfer:
            query, meta, auxiliary = [], [], []
            for _ in range(cfg["repeats"]):
                qi, _ = self.batch(next(inner))
                qo, yo = self.batch(next(outer))
                g, opt = self.bank[self.cursor % len(self.bank)]
                self.cursor += 1
                # Reuse q_in and its logits. Only the discrete mapping label is detached.
                zi = self.model(qi)
                pseudo = zi.detach().argmax(1)
                query.append(objective(zi, pseudo))
                auxiliary.append(visibility(zi, pseudo, cfg)
                                 + 2 * preservation(zi, self.clean(qi), pseudo))
                target = (zi / cfg["kd_temperature"]).softmax(1)
                temp = unroll(g, qi, target, cfg)
                meta.append(objective(functional_call(g, temp, (qo,)), yo.detach()))
                pending.append((g, opt, qi))
            query_loss = torch.stack(query).mean() + torch.stack(auxiliary).mean()
            loss = loss + cfg["query_weight"] * query_loss
            loss = loss + cfg["shadow_weight"] * torch.stack(meta).mean()
        if not loss.isfinite():
            raise FloatingPointError("non-finite victim loss")
        loss.backward(inputs=self.params)
        nn.utils.clip_grad_norm_(self.params, .35, error_if_nonfinite=True)
        self.opt.step()
        for g, opt, qi in pending:
            persist(self.model, g, opt, qi, cfg)
        return loss.detach().item()

    @torch.no_grad()
    def mine(self):
        def margin(m):
            return self.signs * read(m, self.x, self.y, self.ids["anchors"],
                                     self.table, self.cfg, self.device)
        joint = .5 * (margin(self.model) + torch.stack([margin(g) for g, _ in self.bank]).mean(0))
        k = math.ceil(64 * self.cfg["weak_fraction"])
        self.weights.fill_(1.)
        self.weights[joint.topk(k, largest=False).indices] = self.cfg["weak_boost"]

    def fit(self):
        def stream(field):
            items = torch.tensor(self.ids[field])
            while True:
                order = items[torch.randperm(len(items))] if field == "inner" else items
                yield from order.split(self.cfg["meta_batch"])

        inner, outer = stream("inner"), stream("outer")
        anchors = torch.tensor(self.ids["anchors"])
        for stage in ("warmup", "transfer"):
            for epoch in range(self.cfg[stage]):
                self.cursor = 0
                # One pass over A per epoch, paired with independent draws from D.
                size = self.cfg["batch"]
                batches = anchors[torch.randperm(len(anchors))].split(size)
                tasks = torch.randperm(len(self.y)).split(size)
                for ids, task_ids in zip(batches, tasks):
                    value = self.step(ids, stage == "transfer", inner, outer, task_ids=task_ids)
                if stage == "transfer":
                    self.mine()
                print(stage, epoch+1, "last loss", value, flush=True)
