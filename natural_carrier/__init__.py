"""Local reference implementation. All owner records are sensitive."""
import json
from pathlib import Path


PROFILES = ("cifar10", "cifar100")


def profile(name):
    if name not in PROFILES:
        raise ValueError("unknown profile")
    path = Path(__file__).resolve().parents[1] / "configs" / (name + ".json")
    return json.loads(path.read_text(encoding="utf8"))
