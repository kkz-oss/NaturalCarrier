"""Owner-side records. Never publish these or the reference tensors."""
import hashlib
import hmac
import json
import random
import secrets

import torch
import torch.nn.functional as F

from . import codec, maps, profile


def normalize(x, cfg):
    mean, std = (torch.tensor(cfg[k], device=x.device).view(1, 3, 1, 1)
                 for k in ("mean", "std"))
    return (x.float()/255 - mean) / std


def validate_data(x, y, cfg):
    if x.dtype != torch.uint8 or x.shape != (len(y), 3, 32, 32):
        raise ValueError("expected NCHW uint8 CIFAR images")
    if (not len(y) or y.dtype != torch.long or y.ndim != 1
            or y.min() < 0 or y.max() >= cfg["classes"]):
        raise ValueError("invalid labels")


def digest(manifest, x, y):
    h = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    ids = manifest["anchors"]
    # Bind the manifest to the selected labels and image bytes.
    h.update(bytes(y[ids].tolist()))
    h.update(bytes(x[ids].flatten().tolist()))
    return h.hexdigest()


def diverse(features, confidence, k):
    low = round(k * .1875)
    high = round(k * .0625)
    boundary = confidence.argsort()[:low].tolist()
    excluded = set(boundary)
    stable = [i for i in confidence.argsort(descending=True).tolist() if i not in excluded]
    reserved = boundary + stable[:high]
    pool = [i for i in range(len(features)) if i not in reserved]
    f = F.normalize(features[pool])
    similarity = f @ F.normalize(f.mean(0), dim=0)
    chosen = [int(similarity.argmax())]
    dist = 1 - f @ f[chosen[0]]
    while len(chosen) < k - len(reserved):
        dist[chosen] = -1
        chosen.append(int(dist.argmax()))
        dist = torch.minimum(dist, 1 - f @ f[chosen[-1]])
    return [pool[i] for i in chosen] + reserved


@torch.no_grad()
def features_for_selection(model, head, x, y, cfg, device):
    features, confidence = [], []

    def capture(_, inputs):
        f = inputs[0].flatten(1).float()
        if f.size(1) > 64:
            f = F.adaptive_avg_pool1d(f[:, None], 64).squeeze(1)
        features.append(F.normalize(f).cpu())

    handle = model.get_submodule(head).register_forward_pre_hook(capture)
    try:
        for images, labels in zip(x.split(256), y.split(256)):
            probs = model(normalize(images.to(device), cfg)).softmax(1).cpu()
            confidence.append(probs.gather(1, labels[:, None]).flatten())
    finally:
        handle.remove()
    return torch.cat(features), torch.cat(confidence)


def index_hash(indices):
    return hashlib.sha256(",".join(map(str, indices)).encode("ascii")).hexdigest()


def fixed_split(ids, cfg):
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(1771))
    return [ids[i] for i in order[:cfg["inner"] + cfg["outer"]].tolist()]


def random_anchors(y, cfg, seed):
    generator = torch.Generator().manual_seed(seed)
    ids = []
    for label in range(cfg["classes"]):
        candidates = (y == label).nonzero().flatten()
        order = torch.randperm(len(candidates), generator=generator)
        ids.extend(candidates[order[:cfg["per_class"]]].tolist())
    return ids


def sampling_info(manifest, seed):
    ids = manifest["anchors"]
    positions = {index: i for i, index in enumerate(ids)}
    split = manifest["inner"] + manifest["outer"]
    return dict(selection_seed=seed, split_seed=1771, anchor_sha256=index_hash(ids),
                split_sha256=index_hash(positions[i] for i in split))


def issue(name, x, y, model, head, device, payload=None, sampling_key=None,
          *, research_seed=None, paper_sampling=False, anchor_seed=None):
    cfg = profile(name)
    validate_data(x, y, cfg)
    if paper_sampling and research_seed is None:
        raise ValueError("fixed sampling requires a research seed")
    if anchor_seed is not None and (not paper_sampling or name != "cifar100"
                                    or type(anchor_seed) is not int or not 0 <= anchor_seed < 2**63):
        raise ValueError("anchor seed requires fixed CIFAR-100 sampling and a 63-bit seed")
    rng = None
    if research_seed is not None:
        if type(research_seed) is not int or not 0 <= research_seed < 2**63:
            raise ValueError("expected a nonnegative 63-bit research seed")
        if payload is not None or sampling_key is not None:
            raise ValueError("research mode cannot use private payloads or keys")

        def derive(field):
            tag = f"natural-carrier-demo-v1:{research_seed}:{field}"
            return hashlib.sha256(tag.encode("ascii")).digest()

        payload = format(int.from_bytes(derive("payload")[:4], "big"), "032b")
        sampling_key = derive("selection")
        rng = random.Random(derive("maps"))
    if payload is None:
        payload = format(secrets.randbits(32), "032b")
    codec.check(payload, 32)
    if sampling_key is None:
        sampling_key = secrets.token_bytes(32)
    if len(sampling_key) != 32:
        raise ValueError("expected a 32-byte private sampling key")

    def shuffled(values, domain):
        prefix = (name + ":" + domain + ":").encode()
        return sorted(values, key=lambda i: hmac.digest(
            sampling_key, prefix + str(i).encode(), "sha256"))

    model.eval()
    if name == "cifar10":
        features, conf = features_for_selection(model, head, x, y, cfg, device)
    if (y.bincount(minlength=cfg["classes"]) == 0).any():
        raise ValueError("missing reference class")
    if paper_sampling and name == "cifar100":
        seed = research_seed if anchor_seed is None else anchor_seed
        ids = random_anchors(y, cfg, seed)
    else:
        # The CIFAR-10 protocol records seed 4242. The feature ranking itself
        # is deterministic once the candidate order and clean model are fixed.
        seed = 4242
        ids = []
        for label in range(cfg["classes"]):
            candidates = (y == label).nonzero().flatten().tolist()
            k = min(len(candidates), cfg["per_class"])
            if not paper_sampling:
                candidates = shuffled(candidates, "anchors")
            if name == "cifar10" and k < len(candidates):
                chosen = diverse(features[candidates], conf[candidates], k)
                ids.extend(candidates[i] for i in chosen)
            else:
                ids.extend(candidates[:k])
    if len(ids) < cfg["inner"] + cfg["outer"]:
        raise ValueError("insufficient anchors for the configured split")
    if paper_sampling:
        perm = fixed_split(ids, cfg)
    else:
        perm = shuffled(ids, "partition")[:cfg["inner"] + cfg["outer"]]
    manifest = dict(anchors=ids, inner=perm[:cfg["inner"]], outer=perm[cfg["inner"]:])
    record = dict(version=1, profile=name, settings=cfg, payload=payload, manifest=manifest,
                  sha256=digest(manifest, x, y), maps=maps.generate(cfg, rng=rng))
    if research_seed is not None:
        record["research_seed"] = research_seed
    if paper_sampling:
        record["sampling"] = sampling_info(manifest, seed)
    return record


def recover(record, x, y, device):
    cfg = profile(record["profile"])
    if record["version"] != 1 or cfg != record["settings"]:
        raise ValueError("incompatible verifier settings")
    codec.check(record["payload"], 32)
    validate_data(x, y, cfg)
    m = record["manifest"]
    ids = m["anchors"]
    split = m["inner"] + m["outer"]
    if (not ids or not all(type(i) is int and 0 <= i < len(y) for i in ids)
            or len(set(ids)) != len(ids) or not all(type(i) is int for i in split)
            or not set(split).issubset(ids)
            or len(set(split)) != len(split)
            or any(len(m[k]) != cfg[k] for k in ("inner", "outer"))):
        raise ValueError("invalid anchor partition")
    if not secrets.compare_digest(digest(m, x, y), record["sha256"]):
        raise ValueError("anchor hash mismatch")
    if "sampling" in record:
        info = record["sampling"]
        seed = info.get("selection_seed") if isinstance(info, dict) else None
        if ("research_seed" not in record or type(seed) is not int or not 0 <= seed < 2**63
                or info != sampling_info(m, seed) or split != fixed_split(ids, cfg)
                or (cfg["classes"] == 10 and seed != 4242)
                or (cfg["classes"] == 100 and ids != random_anchors(y, cfg, seed))):
            raise ValueError("sampling metadata mismatch")
    budget = y.bincount(minlength=cfg["classes"]).clamp_max(cfg["per_class"])
    if (budget == 0).any() or not torch.equal(y[ids].bincount(minlength=cfg["classes"]), budget):
        raise ValueError("invalid class budget")
    return cfg, maps.tensors(cfg, record["maps"], device)
