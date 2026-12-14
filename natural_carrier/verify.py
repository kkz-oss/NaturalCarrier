"""Algorithm 2 and the CIFAR-100 matched-interface experiment (Table I.3)."""
import torch

from .carrier import evidence
from .codec import score
from .records import normalize, recover

MATCHED = ("none", "round3", "round2", "noise001", "noise003", "top50", "top20")


def check_setting(setting, seed):
    if setting is not None and setting not in MATCHED:
        raise ValueError("unknown matched setting")
    if setting in ("noise001", "noise003"):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Gaussian noise requires a nonnegative 63-bit noise seed")
    elif seed is not None:
        raise ValueError("noise seed requires noise001 or noise003")


def matched_log_probs(logits, setting, seed=None):
    """Transform all anchors together so the noise stream spans batch boundaries."""
    check_setting(setting, seed)
    if (setting is None or logits.ndim != 2 or logits.size(1) != 100
            or not logits.is_floating_point() or not logits.isfinite().all()):
        raise ValueError("expected a matched setting and finite CIFAR-100 logits")
    p = logits.detach().cpu().double().softmax(1)
    if setting.startswith("round"):
        scale = 10 ** int(setting[-1])
        p = (p * scale).round() / scale
    elif setting.startswith("noise"):
        rng = torch.Generator().manual_seed(seed + 92000)
        sigma = .001 if setting == "noise001" else .003
        p += sigma * torch.randn(p.shape, generator=rng, dtype=p.dtype)
    elif setting.startswith("top"):
        values, indices = p.topk(int(setting[3:]), dim=1)
        p = torch.zeros_like(p).scatter_(1, indices, values)
    p.clamp_min_(1e-8)
    return (p / p.sum(1, keepdim=True)).float().log().to(logits.device)


def log_readout(output, cfg, interface):
    if (not output.is_floating_point() or output.ndim != 2
            or output.size(1) != cfg["classes"] or not output.isfinite().all()):
        raise ValueError("invalid model output")
    z = output.float()
    if not z.isfinite().all():
        raise ValueError("model output exceeds float32 range")
    if interface == "logits":
        return (z / cfg["carrier_temperature"]).log_softmax(1)
    if interface == "probabilities":
        if (z <= 0).any() or not torch.allclose(z.sum(1), torch.ones_like(z[:, 0]), atol=1e-5):
            raise ValueError("expected strictly positive full probabilities at T=1")
        return (z.log() / cfg["carrier_temperature"]).log_softmax(1)
    if interface == "matched":
        if (z < 0).any() or (z > 1).any() or not (z > 0).any(dim=1).all():
            raise ValueError("matched rows require values in [0, 1] and positive mass")
        p = z.clamp_min(1e-8)
        return (p / p.sum(1, keepdim=True)).log()
    raise ValueError("unknown interface")


@torch.no_grad()
def read(model, x, y, ids, table, cfg, device, interface="logits", *, strict=False,
         matched_setting=None, noise_seed=None):
    check_setting(matched_setting, noise_seed)
    if matched_setting is not None and (interface != "logits" or cfg["classes"] != 100):
        raise ValueError("matched simulation requires CIFAR-100 logits")
    if isinstance(model, torch.nn.Module):
        model.eval()
    batches = []
    for start in range(0, len(ids), 256):
        part = ids[start:start+256]
        out = model(normalize(x[part].to(device), cfg))
        if (not isinstance(out, torch.Tensor) or not out.is_floating_point()
                or out.shape != (len(part), cfg["classes"]) or not out.isfinite().all()):
            raise ValueError("invalid response")
        batches.append(out.to(device))
    outputs = torch.cat(batches)
    if matched_setting is None:
        lp = log_readout(outputs, cfg, interface)
    else:
        lp = matched_log_probs(outputs, matched_setting, noise_seed)
    if not lp.isfinite().all():
        raise ValueError("non-finite log probabilities")
    if strict and ((lp == lp[:1]).all() or (lp == lp[:, :1]).all()):
        raise ValueError("uninformative classifier responses")
    ev = evidence(lp, y[ids].to(device), table, cfg, strict=strict)
    if not ev.isfinite().all():
        raise ValueError("non-finite evidence")
    if strict and (ev == 0).any():
        raise ValueError("ambiguous verification: zero evidence for a code bit")
    return ev


@torch.no_grad()
def verify(record, x, y, suspect, device="cpu", interface="logits", victim=None,
           *, victim_interface=None, policy="paper", matched_setting=None, noise_seed=None):
    if policy not in ("paper", "strict"):
        raise ValueError("unknown verification policy")
    if victim is None and victim_interface is not None:
        raise ValueError("victim_interface requires a victim")
    if victim is not None and victim_interface is None:
        victim_interface = interface
    for mode in ([interface, victim_interface] if victim is not None else [interface]):
        if mode not in ("logits", "probabilities", "matched"):
            raise ValueError("unknown interface")
    cfg, table = recover(record, x, y, device)
    ids = record["manifest"]["anchors"]

    def run(model, mode, setting=None, seed=None):
        ev = read(model, x, y, ids, table, cfg, device, mode, strict=policy == "strict",
                  matched_setting=setting, noise_seed=seed)
        # Algorithm 2 assigns an exact tie to bit one.
        bits = "".join(str(v) for v in (ev >= 0).int().tolist())
        return score(bits, record["payload"], cfg["tau"])

    result = run(suspect, interface, matched_setting, noise_seed)
    result.update(interface=interface, victim_interface=victim_interface,
                  research_demo="research_seed" in record,
                  readout_policy=policy, matched_setting=matched_setting,
                  noise_seed=noise_seed, end_to_end=None)
    if victim is not None:
        original = run(victim, victim_interface)
        result["victim"] = original
        if cfg["tau"] is not None:
            result["end_to_end"] = original["flag"] and result["flag"]
    return result
