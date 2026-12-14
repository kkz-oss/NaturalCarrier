"""Embed and read a demonstration payload on synthetic CPU inputs."""
import json
import tempfile
from pathlib import Path

import torch
from torch import nn

from natural_carrier import profile
from natural_carrier.records import issue
from natural_carrier.train import Trainer
from natural_carrier.verify import verify


def tiny(name, classes):
    width = {"resnet18": 9, "resnet34": 11, "densenet121": 13}[name]
    return nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                         nn.Linear(12, width), nn.Tanh(), nn.Linear(width, classes))


def setup(name):
    cfg = profile(name)
    c = cfg["classes"]
    x = torch.randint(256, (c*(cfg["per_class"]+1), 3, 32, 32), dtype=torch.uint8)
    y = torch.arange(len(x)) % c
    model = tiny("resnet18", c)
    record = issue(name, x, y, model, "4", "cpu")
    return Trainer(model, "4", ["2"], tiny, x, y, record), record


def demo(name):
    trainer, record = setup(name)
    m = trainer.ids
    trainer.step(m["anchors"][:8], False)
    inner = iter(torch.tensor(m["inner"]).split(8))
    outer = iter(torch.tensor(m["outer"]).split(8))
    trainer.step(m["anchors"][:8], True, inner, outer)
    trainer.mine()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "owner.json").write_text(json.dumps(record))
        torch.save(trainer.model.state_dict(), root / "model.pt")
        model = tiny("resnet18", trainer.cfg["classes"])
        model.load_state_dict(torch.load(root / "model.pt", weights_only=True))
        recovered = json.loads((root / "owner.json").read_text())
        result = verify(recovered, trainer.x, trainer.y, model)
    print(name, "synthetic round trip, payload agreement:", result["payload_wsr"])
    return trainer, recovered, result


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in ("cifar10", "cifar100"):
        demo(name)
