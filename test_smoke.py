import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch.func import functional_call

from example import demo, tiny
from natural_carrier import codec, maps, profile
from natural_carrier.__main__ import main
from natural_carrier.carrier import carrier, evidence
from natural_carrier.train import unroll
from natural_carrier.verify import log_readout, verify


def toggle(bits, *positions):
    return "".join(str(int(v) ^ (i in positions)) for i, v in enumerate(bits))


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_codec(self):
        message = "00110101"*4
        bits = codec.encode(message)
        for i in range(64):
            self.assertEqual(codec.decode(toggle(bits, i)), (message, 1, 0))
        self.assertEqual(codec.decode(toggle(bits, 0, 8)), (message, 0, 1))
        for n in (25, 26):
            score = codec.score(codec.encode(toggle(message, *range(n, 32))), message, .8)
            self.assertEqual(score["payload_wsr"], n/32)
            self.assertEqual(score["flag"], n == 26)

    def test_cli(self):
        # Exercise both entry points on synthetic tensors and tiny models only.
        for name in ("cifar10", "cifar100"):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = profile(name)
                c = cfg["classes"]
                y = torch.arange(c).repeat(cfg["per_class"])
                x = torch.randint(256, (len(y), 3, 32, 32), dtype=torch.uint8)
                torch.save(dict(images=x, labels=y), root / "data.pt")
                torch.save(tiny("resnet18", c).state_dict(), root / "clean.pt")
                common = ["--factory", "example:tiny", "--data", str(root / "data.pt")]
                out = root / "out"
                seeds = (["--research-seed", "2026", "--paper-sampling", "--anchor-seed", "7"]
                         if name == "cifar100" else ["--train-seed", "19"])
                args = ["nc", "embed", *common, "--profile", name, *seeds,
                        "--clean", str(root / "clean.pt"), "--head", "4", "--blocks", "2",
                        "--out", str(out)]
                log = io.StringIO()
                with patch.object(sys, "argv", args), redirect_stdout(log):
                    main()
                self.assertEqual(len(log.getvalue().splitlines()), cfg["warmup"] + cfg["transfer"])
                args = ["nc", "verify", *common, "--record", str(out / "owner.json"),
                        "--architecture", "resnet18", "--suspect", str(out / "model.pt")]
                if name == "cifar100":
                    args += ["--matched-setting", "noise001", "--noise-seed", "2026"]
                log = io.StringIO()
                with patch.object(sys, "argv", args), redirect_stdout(log):
                    main()
                result = json.loads(log.getvalue())
                self.assertEqual(result["readout_policy"], "paper")
                self.assertEqual(result["matched_setting"], "noise001" if name == "cifar100" else None)
                self.assertNotIn("decoded", result)
                self.assertTrue(0 <= result["payload_wsr"] <= 1)

    def test_paths(self):
        for name in ("cifar10", "cifar100"):
            t, record, result = demo(name)
            cfg = t.cfg
            self.assertEqual(len(record["manifest"]["anchors"]), cfg["classes"]*cfg["per_class"])
            self.assertIsNone(result["end_to_end"])
            self.assertEqual(result["flag"] is None, name == "cifar10")
            self.assertEqual("code" in t.table, name == "cifar100")
            self.assertTrue(all(opt.state for _, opt in t.bank))
            repeated = verify(record, t.x, t.y, t.model, victim=t.model)
            self.assertEqual(repeated["victim"], {k: v for k, v in result.items()
                                                  if k not in ("interface", "victim_interface",
                                                               "readout_policy", "research_demo",
                                                               "matched_setting", "noise_seed", "end_to_end")})
            self.assertEqual(repeated["end_to_end"], result["flag"])
            spy = Mock()
            bad = copy.deepcopy(record)
            bad["sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify(bad, t.x, t.y, spy, victim=spy)
            t.x[t.ids["anchors"][0], 0, 0, 0] ^= 1
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify(record, t.x, t.y, spy)
            spy.assert_not_called()

    def test_meta_gradient_alone(self):
        for name in ("cifar10", "cifar100"):
            cfg = profile(name)
            c = cfg["classes"]
            table = maps.tensors(cfg, maps.generate(cfg), "cpu")
            x, q = torch.randn(2, 4, 3, 32, 32)
            victim, g = tiny("resnet18", c), tiny("resnet34", c)
            initial = copy.deepcopy(g.state_dict())
            target = (victim(x)/2).softmax(1)
            temp = unroll(g, x, target, cfg)
            out = functional_call(g, temp, (q,))
            loss = carrier(out, torch.arange(4), table, torch.ones(64), cfg, True)
            grads = torch.autograd.grad(loss, tuple(victim.parameters()))
            self.assertTrue(all(p.isfinite().all() for p in grads))
            self.assertGreater(sum(p.abs().sum() for p in grads), 0)
            self.assertTrue(all(torch.equal(p, initial[k]) for k, p in g.state_dict().items()))

    def test_readouts(self):
        cfg = profile("cifar100")
        table = maps.tensors(cfg, maps.generate(cfg), "cpu")
        z = torch.randn(5, 100)
        y = torch.arange(5)
        lp = log_readout(z, cfg, "logits")
        torch.testing.assert_close(lp, log_readout(z.softmax(1), cfg, "probabilities"))
        z = z.softmax(1)
        z[:, 2] = 0
        p = z.clamp_min(1e-8)
        matched = log_readout(z, cfg, "matched")
        torch.testing.assert_close(matched, (p / p.sum(1, keepdim=True)).log())
        for data in (lp, matched):
            total = torch.zeros(64)
            for i in range(len(y)):
                u = data[i, table["dark"][i]]
                total[table["code"][i]] += .25 * (u - u.mean())
                d = data[i, table["left"][i]] - data[i, table["right"][i]]
                total[table["pair"][i]] += .75 * (d/.2).tanh()
            custom = dict(cfg, pair_weight=.75, code_weight=.25)
            torch.testing.assert_close(evidence(data, y, table, custom), total / len(y))
        table["pair"].zero_()
        table["code"].zero_()
        with self.assertRaisesRegex(ValueError, "uncovered"):
            evidence(lp, y, table, cfg)


if __name__ == "__main__":
    unittest.main()
