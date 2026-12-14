"""Shared channel operations for embedding and readout."""
import math

import torch
import torch.nn.functional as F


def slots(lp, y, maps):
    a, b = maps["left"][y], maps["right"][y]
    margin = lp.gather(1, a) - lp.gather(1, b)
    centered = None
    if "dark" in maps:
        u = lp.gather(1, maps["dark"][y])
        centered = u - u.mean(1, keepdim=True)
    return margin, centered


def votes(margin, cfg):
    return torch.tanh(margin / max(.05, .80 / cfg["carrier_temperature"]))


def reduce_bits(values, indices):
    j = indices.flatten()
    return (values.new_zeros(64).scatter_add(0, j, values.flatten()),
            torch.bincount(j, minlength=64).to(values.dtype))


def evidence(lp, labels, maps, cfg, *, strict=False):
    margin, centered = slots(lp, labels, maps)
    if strict and centered is not None:
        # A uniform dark row has zero contrast. A float32 mean of identical
        # log probabilities can otherwise leave a small, one-sided residue.
        flat = (centered == centered[:, :1]).all(dim=1, keepdim=True)
        centered = centered.masked_fill(flat, 0.)
    total, count = lp.new_zeros(64), lp.new_zeros(64)
    for channel, value in (("pair", votes(margin, cfg)), ("code", centered)):
        weight = min(1., max(0., cfg[channel + "_weight"]))
        if weight:
            s, n = reduce_bits(value, maps[channel][labels])
            total += weight * s
            count += weight * n
    if (count <= 0).any():
        raise ValueError("uncovered code bit")
    return total / count


def carrier(z, y, maps, signs, cfg, transfer, weights=None):
    tc = cfg["carrier_temperature"]
    lp = F.log_softmax(z / tc, dim=1)
    margin, centered = slots(lp, y, maps)
    mix = cfg["prob_weight"]
    if weights is None:
        weights = torch.ones_like(signs)

    def match(shift):
        target = (lp + shift).detach().softmax(1)
        return tc**2 * F.kl_div(lp, target, reduction="batchmean")

    def weighted(loss, w):
        return (loss * w).sum() / w.sum().clamp_min(1.)

    def with_tail(loss, w):
        items = (loss * w).flatten()
        k = math.ceil(cfg["hard_fraction"] * items.numel())
        base = weighted(loss, w)
        return base + cfg["hard_weight"] * items.topk(k).values.mean() if k else base

    j = maps["pair"][y]
    mu = cfg["pair_margin"]
    w = weights[j]
    w = w / w.mean().clamp_min(1e-6)
    signed = margin * signs[j]
    shift = torch.zeros_like(z)
    amount = .5 * mu * signs[j] * w.clamp_max(3.)
    shift.scatter_add_(1, maps["left"][y], amount)
    shift.scatter_add_(1, maps["right"][y], -amount)
    hinge = with_tail(F.relu(mu - signed), w)
    smooth = weighted(F.softplus(-signed / max(.05, mu/2)), w)
    pair = (1-mix)*hinge + mix*match(shift) + .35*mu*smooth
    if transfer and cfg["aggregate"]:
        sums, counts = reduce_bits(votes(margin, cfg), j)
        a = cfg["aggregate_margin"]
        residual = a - signs * sums / counts.clamp_min(1.)
        pair += cfg["aggregate"] * weighted(
            F.softplus(residual / max(.05, a/2)), weights * (counts > 0))
    loss = cfg["pair_weight"] * pair
    if cfg["selected_mass_weight"]:  # pair-only profile
        p = (z / tc).softmax(1)
        a, b = maps["left"][y], maps["right"][y]
        winners = torch.where(signs[j] > 0, a, b)

        def deficit(ids, floor):
            mask = torch.zeros_like(p).scatter_(1, ids, 1.)
            return F.relu(floor - (p * mask).sum(1)).square().mean()

        floor = cfg["selected_mass_floor"]
        loss += cfg["selected_mass_weight"] * (
            deficit(torch.cat([a, b], dim=1), floor) + deficit(winners, .55 * floor))
    if centered is not None:
        j = maps["code"][y]
        s = signs[j]
        target = (.80/tc) * (s - s.mean(1, keepdim=True))
        reg = with_tail(F.smooth_l1_loss(centered, target, reduction="none"), weights[j])
        delta = torch.zeros_like(z).scatter_add_(1, maps["dark"][y], target)
        loss = loss + cfg["code_weight"] * ((1-mix)*reg + mix*match(delta))
    return loss
