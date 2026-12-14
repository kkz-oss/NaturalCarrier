"""Class-conditioned slot assignments for the pair and centered channels."""
from math import gcd
from secrets import SystemRandom

import torch


def generate(cfg, *, rng=None):
    if rng is None:
        rng = SystemRandom()
    c = cfg["classes"]
    order = rng.sample(range(c), c)
    strides = [n for n in range(1, c) if gcd(n, c) == 1]
    preferences = []
    if cfg["code_weight"]:
        # Resolve collisions with the protected label separately for each class.
        left, dark = (rng.sample(range(c), cfg["slots"]) for _ in range(2))
        for a, d in zip(left, dark):
            preferences.append((a, rng.choice(strides), rng.randrange(1, c),
                                rng.choice(strides), d, rng.choice(strides)))
    return build(cfg, order, preferences, rng.sample(range(64), 64),
                 rng.sample(range(64), 64))


def build(cfg, order, preferences, pair_bits, code_bits):
    c, r = cfg["classes"], cfg["slots"]
    dual = cfg["scheme"] == "global_hybrid"
    table = dict(left=[], right=[], pair=[])
    if dual:
        table.update(dark=[], code=[])
    for label in range(c):
        if not dual:
            path = [v for v in order if v != label]
            left, right = path[:r], path[1:r+1]
            bits = [pair_bits[(label*r+k) % 64] for k in range(r)]
        else:
            def available(start, stride, exclude=None):
                for i in range(c):
                    v = (start + stride*i) % c
                    if v not in (label, exclude):
                        return v
                raise ValueError("no eligible dark class")

            left, right, dark = [], [], []
            for k, (a, sa, offset, sb, d, sd) in enumerate(preferences):
                x = available(a, sa)
                z = available(x + offset, sb, x)
                dark.append(available(d, sd))
                if (label + k) % 2:
                    x, z = z, x
                left.append(x)
                right.append(z)
            bits = pair_bits[:r]
            table["dark"].append(dark)
            table["code"].append(code_bits[:r])
        table["left"].append(left)
        table["right"].append(right)
        table["pair"].append(bits)
    return table


def tensors(cfg, table, device):
    c = cfg["classes"]
    fields = {"left", "right", "pair"}
    if cfg["code_weight"]:
        fields.update(("dark", "code"))
    if set(table) != fields:
        raise ValueError("wrong channels")
    result = {}
    for field, values in table.items():
        t = torch.as_tensor(values, device=device)
        is_bit = field in ("pair", "code")
        if (t.dtype != torch.long or t.shape != (c, cfg["slots"])
                or t.min() < 0 or t.max() >= (64 if is_bit else c)):
            raise ValueError("invalid map")
        if not is_bit and (t == torch.arange(c, device=device)[:, None]).any():
            raise ValueError("protected class in map")
        result[field] = t
    if (result["left"] == result["right"]).any():
        raise ValueError("degenerate pair")
    # Each label has at least one anchor. Check coverage before querying.
    covered = torch.zeros(cfg["code_bits"], dtype=torch.bool, device=device)
    for field in ("pair", "code"):
        if cfg[field + "_weight"] > 0:
            covered[result[field].flatten()] = True
    if not covered.all():
        raise ValueError("uncovered code bit in owner map")
    return result
