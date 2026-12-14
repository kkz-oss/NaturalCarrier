"""Optional CPU integration checks on real model architectures, synthetic inputs."""
import unittest

import torch
from torch.func import functional_call

from natural_carrier import maps, profile
from natural_carrier.carrier import carrier
from natural_carrier.models import make
from natural_carrier.train import persist, unroll


class Classifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(71)

    def test_factories(self):
        for c in (10, 100):
            for name in profile("cifar10")["shadows"]:
                with self.subTest(classes=c, architecture=name), torch.no_grad():
                    model = make(name, c).eval()
                    fresh = make(name, c).eval()
                    if name.startswith("resnet"):
                        self.assertEqual(model.conv1.kernel_size, (3, 3))
                        self.assertEqual(model.conv1.stride, (1, 1))
                        self.assertIsInstance(model.maxpool, torch.nn.Identity)
                    else:
                        self.assertEqual(model.features.conv0.kernel_size, (7, 7))
                        self.assertEqual(model.features.conv0.stride, (2, 2))
                    self.assertFalse(torch.equal(next(model.parameters()), next(fresh.parameters())))
                    fresh.load_state_dict(model.state_dict(), strict=True)
                    x = torch.randn(2, 3, 32, 32)
                    out = model(x)
                    self.assertEqual(out.shape, (2, c))
                    torch.testing.assert_close(out, fresh(x))

    def check_shadow(self, cfg, name):
        # Exercise one shadow at a time to limit test memory.
        c = cfg["classes"]
        victim = make("resnet18", c).eval().requires_grad_(False)
        victim.fc.requires_grad_(True)
        shadow = make(name, c)
        table = maps.tensors(cfg, maps.generate(cfg), "cpu")
        inner, outer = torch.randn(2, 2, 3, 32, 32)
        teacher = (victim(inner) / cfg["kd_temperature"]).softmax(1)
        temp = unroll(shadow, inner, teacher, cfg)
        output = functional_call(shadow, temp, (outer,))
        signs = torch.arange(64).remainder(2).float() * 2 - 1
        loss = carrier(output, torch.arange(2), table, signs, cfg, True)
        gradient, = torch.autograd.grad(loss, victim.fc.weight)
        self.assertTrue(gradient.isfinite().all())
        self.assertGreater(gradient.abs().sum().item(), 0)
        del temp, output, loss, teacher
        before = next(shadow.parameters()).detach().clone()
        opt = torch.optim.AdamW(shadow.parameters(), lr=cfg["shadow_lr"],
                                weight_decay=cfg["weight_decay"])
        persist(victim, shadow, opt, inner, cfg)
        self.assertFalse(torch.equal(before, next(shadow.parameters())))
        self.assertIsNone(victim.fc.weight.grad)

    def test_real_shadow_steps(self):
        for dataset in ("cifar10", "cifar100"):
            cfg = profile(dataset)
            for name in cfg["shadows"]:
                with self.subTest(dataset=dataset, architecture=name):
                    self.check_shadow(cfg, name)


if __name__ == "__main__":
    unittest.main()
