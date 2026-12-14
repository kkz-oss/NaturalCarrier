"""Regression tests for the public verification entry points."""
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
from torch import nn

from example import tiny
from natural_carrier.__main__ import main
from natural_carrier.records import issue
from natural_carrier.verify import MATCHED, log_readout, matched_log_probs, verify


def probability_factory(name, classes):
    return nn.Sequential(*tiny(name, classes), nn.Softmax(dim=1))


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.x = torch.randint(256, (1300, 3, 32, 32), dtype=torch.uint8)
        cls.y = torch.arange(100).repeat(13)
        cls.model = tiny("resnet18", 100)
        cls.record = issue("cifar100", cls.x, cls.y, cls.model, "4", "cpu",
                           research_seed=17)

    def test_empty_or_invalid_matched_row(self):
        for bad in (0., -1., 1.1, float("nan"), float("inf")):
            with self.subTest(value=bad):
                rows = torch.full((2, 100), .01)
                rows[1].fill_(bad)
                for policy in ("paper", "strict"):
                    with self.assertRaises(ValueError):
                        log_readout(rows, self.record["settings"], "matched")
                    with self.assertRaises(ValueError):
                        verify(self.record, self.x, self.y, lambda x: rows[:1].new_full(
                            (len(x), 100), bad), interface="matched", policy=policy)
        sparse = torch.zeros(2, 100)
        sparse[:, 5] = .2
        self.assertTrue(log_readout(sparse, self.record["settings"], "matched").isfinite().all())

    def test_uninformative(self):
        record = issue("cifar100", self.x, self.y, self.model, "4", "cpu", payload="1"*32)
        def flat(x):
            return torch.zeros(len(x), 100)
        for mode, model in (("logits", flat), ("probabilities", lambda x: flat(x) + .01),
                            ("matched", lambda x: flat(x) + .01),
                            ("logits", lambda x: torch.arange(100.).expand(len(x), -1))):
            with self.assertRaisesRegex(ValueError, "uninformative"):
                verify(record, self.x, self.y, model, interface=mode, policy="strict")
        replay = verify(record, self.x, self.y, flat)
        self.assertEqual(replay["readout_policy"], "paper")
        self.assertTrue(replay["flag"])

    def test_top_one_without_dark_signal(self):
        # Outputs vary by image but all non-target classes have the same value.
        labels = self.y[self.record["manifest"]["anchors"]]
        for mass in (1., .5, .03):
            batches = iter(labels.split(256))
            def top_one(x):
                return torch.zeros(len(x), 100).scatter_(1, next(batches)[:, None], mass)
            with self.assertRaisesRegex(ValueError, "zero evidence"):
                verify(self.record, self.x, self.y, top_one, interface="matched", policy="strict")

    def test_partial_tie_is_inconclusive(self):
        ev = torch.ones(64)
        ev[9] = 0.
        with patch("natural_carrier.verify.evidence", return_value=ev):
            with self.assertRaisesRegex(ValueError, "zero evidence"):
                verify(self.record, self.x, self.y, self.model, policy="strict")
            replay = verify(self.record, self.x, self.y, self.model)
            self.assertEqual(replay["decoded"], "1"*32)

    def test_missing_coverage_precedes_both_queries(self):
        record = copy.deepcopy(self.record)
        for key in ("pair", "code"):
            record["maps"][key] = [[0]*64 for _ in range(100)]
        spy = Mock()
        with self.assertRaisesRegex(ValueError, "uncovered"):
            verify(record, self.x, self.y, spy, victim=spy)
        spy.assert_not_called()

    def test_matched_transform(self):
        z = torch.linspace(-12., 2., 100).expand(513, -1)
        for mode in MATCHED:
            seed = 2026 if mode.startswith("noise") else None
            lp = matched_log_probs(z, mode, seed)
            self.assertTrue(lp.isfinite().all())
            torch.testing.assert_close(lp.exp().sum(1), torch.ones(len(z)))
            p = z.double().softmax(1)
            if seed is not None:
                noise = torch.randn(p.shape, dtype=torch.double,
                                    generator=torch.Generator().manual_seed(94026))
                p += noise * {"noise001": .001, "noise003": .003}[mode]
                self.assertTrue((p < 0).any())
            elif mode.startswith("top"):
                p[:, :-int(mode[3:])] = 0
            elif mode.startswith("round"):
                p = p.round(decimals=int(mode[-1]))
            p[p < 1e-8] = 1e-8
            torch.testing.assert_close(lp, (p / p.sum(1, keepdim=True)).float().log())
        spy = Mock()
        for args in (dict(matched_setting="noise001"), dict(noise_seed=1),
                     dict(interface="matched", matched_setting="none"), dict(policy="other")):
            with self.assertRaises(ValueError):
                verify(self.record, self.x, self.y, spy, **args)
        spy.assert_not_called()

    def test_matched_suspect_only(self):
        with patch("natural_carrier.verify.matched_log_probs", wraps=matched_log_probs) as fn:
            result = verify(self.record, self.x, self.y, self.model, victim=self.model,
                            matched_setting="noise003", noise_seed=2026)
        fn.assert_called_once()
        self.assertEqual(fn.call_args.args[0].shape, (1300, 100))
        normal = verify(self.record, self.x, self.y, self.model)
        self.assertEqual(result["victim"]["decoded"], normal["decoded"])

    def test_probability_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            torch.save(dict(images=self.x, labels=self.y), p / "images.pt")
            torch.save(self.model.state_dict(), p / "model.pt")
            (p / "record.json").write_text(json.dumps(self.record))
            args = ["nc", "verify", "--data", str(p/"images.pt"), "--architecture", "resnet18",
                    "--record", str(p/"record.json"), "--suspect", str(p/"model.pt"),
                    "--victim", str(p/"model.pt"), "--factory", __name__ + ":probability_factory",
                    "--suspect-interface", "probabilities"]
            for mode, extra in (("probabilities", []), ("logits", ["--victim-factory",
                                  "example:tiny", "--victim-interface", "logits"])):
                out = io.StringIO()
                with patch.object(sys, "argv", args + extra), redirect_stdout(out):
                    main()
                result = json.loads(out.getvalue())
                self.assertTrue(result["research_demo"])
                self.assertEqual(result["victim_interface"], mode)
                for field in ("code_wsr", "payload_wsr", "flag"):
                    self.assertEqual(result[field], result["victim"][field])
                self.assertNotIn("decoded", out.getvalue())
