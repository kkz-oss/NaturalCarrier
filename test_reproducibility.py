"""Public demo reproducibility and CIFAR-100 transfer updates."""
import unittest
from unittest.mock import patch
import torch

from example import tiny
from natural_carrier import profile
from natural_carrier.carrier import carrier
from natural_carrier.records import issue, recover
from natural_carrier.train import Trainer, unroll


class Reproducibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_research_records(self):
        for name in ("cifar10", "cifar100"):
            cfg = profile(name)
            c = cfg["classes"]
            y = torch.arange(c).repeat(cfg["per_class"]+2)
            x = torch.randint(256, (len(y), 3, 32, 32), dtype=torch.uint8)
            args = name, x, y, tiny("resnet18", c), "4", "cpu"
            first = issue(*args, research_seed=7)
            torch.rand(3)
            self.assertEqual(first, issue(*args, research_seed=7))
            other = issue(*args, research_seed=8)
            self.assertNotEqual(first["manifest"], other["manifest"])
            self.assertNotEqual(first["maps"], other["maps"])
            for extra in (dict(payload="0"*32), dict(sampling_key=bytes(32))):
                with self.assertRaises(ValueError):
                    issue(*args, research_seed=7, **extra)
            self.assertNotIn("research_seed", issue(*args))

    def test_reference_sampling(self):
        hashes = {
            "cifar10": "44e5810ac1d391fec93d42cb121dee10e113d193e8da6ca73183c199c2084087",
            "cifar100": "0f8e00023ccb44f7eb1951108cf4634ba14f51f93630b92962686efe65af2fb8",
        }
        for name, expected in hashes.items():
            cfg = profile(name)
            c = cfg["classes"]
            y = torch.arange(c).repeat(cfg["per_class"] + 3)
            x = torch.randint(256, (len(y), 3, 32, 32), dtype=torch.uint8)
            args = name, x, y, tiny("resnet18", c), "4", "cpu"
            with self.assertRaises(ValueError):
                issue(*args, paper_sampling=True)
            opts = {"anchor_seed": 17} if c == 100 else {}
            a, b = [issue(*args, research_seed=i, paper_sampling=True, **opts) for i in (7, 8)]
            self.assertEqual(a["manifest"], b["manifest"])
            self.assertNotEqual(a["maps"], b["maps"])
            self.assertEqual(a["sampling"]["split_sha256"], expected)
            recover(a, x, y, "cpu")
            a["sampling"]["anchor_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "sampling metadata"):
                recover(a, x, y, "cpu")

    def test_class_budget_is_an_upper_bound(self):
        y = torch.arange(100).repeat(13)[:-1]
        x = torch.zeros(len(y), 3, 32, 32, dtype=torch.uint8)
        model = tiny("resnet18", 100)
        record = issue("cifar100", x, y, model, "4", "cpu", research_seed=1)
        self.assertEqual(len(record["manifest"]["anchors"]), 1299)
        recover(record, x, y, "cpu")
        with self.assertRaisesRegex(ValueError, "insufficient anchors"):
            issue("cifar100", x[:1279], y[:1279], model, "4", "cpu")

    def test_algorithm_one_inputs(self):
        y = torch.arange(100).repeat(14)
        x = torch.randint(256, (len(y), 3, 32, 32), dtype=torch.uint8)
        model = tiny("resnet18", 100)
        record = issue("cifar100", x, y, model, "4", "cpu", research_seed=8)
        t = Trainer(model, "4", ["2"], tiny, x, y, record)
        anchors = t.ids["anchors"][:8]
        task = sorted(set(range(len(y))) - set(t.ids["anchors"]))[:8]
        calls = []

        def capture(_, inputs, logits):
            calls.append((inputs[0], logits))

        model.register_forward_hook(capture)
        inner, outer = [torch.tensor(t.ids[key]).split(16) for key in ("inner", "outer")]
        with patch("natural_carrier.train.carrier", wraps=carrier) as obj, \
                patch("natural_carrier.train.unroll", wraps=unroll) as kd:
            t.step(anchors, True, iter(inner), iter(outer), task_ids=task)
        torch.testing.assert_close(calls[0][0], t.batch(task)[0])
        torch.testing.assert_close(calls[1][0], t.batch(anchors)[0])
        self.assertIs(obj.call_args_list[0].args[0], calls[1][1])
        self.assertEqual(kd.call_count, 4)
        for i, call in enumerate(kd.call_args_list):
            qi, target = call.args[1:3]
            logits, pseudo = obj.call_args_list[1 + 2*i].args[:2]
            self.assertIs(logits, calls[2+i][1])
            torch.testing.assert_close(qi, t.batch(inner[i])[0])
            torch.testing.assert_close(qi, calls[2+i][0])
            torch.testing.assert_close(pseudo, logits.detach().argmax(1))
            torch.testing.assert_close(target, (logits / 2).softmax(1))
            self.assertTrue(target.requires_grad)
            torch.testing.assert_close(obj.call_args_list[2+2*i].args[1], y[outer[i]])
            torch.testing.assert_close(qi, calls[6+i][0])
            self.assertFalse(calls[6+i][1].requires_grad)

    def test_cifar100_query_and_shadow_updates(self):
        cfg = profile("cifar100")
        self.assertEqual(cfg["query_weight"], .75)
        self.assertEqual(cfg["shadow_weight"], .75)
        y = torch.arange(100).repeat(13)
        x = torch.randint(256, (len(y), 3, 32, 32), dtype=torch.uint8)

        def run(query_offset=0.):
            torch.manual_seed(8)
            model = tiny("resnet18", 100)
            record = issue("cifar100", x, y, model, "4", "cpu", research_seed=8)
            t = Trainer(model, "4", ["2"], tiny, x, y, record)
            def batches(key):
                count = cfg["repeats"]
                return iter(torch.tensor(t.ids[key]).split(cfg["meta_batch"])[:count])
            inner = batches("inner")
            def objective(z, *args):
                loss = carrier(z, *args)
                # Direct, then alternating inner query and outer shadow losses.
                return loss + query_offset if mock.call_count % 2 == 0 else loss

            with patch("natural_carrier.train.carrier", side_effect=objective) as mock:
                value = t.step(t.ids["anchors"][:32], True, inner, batches("outer"))
            self.assertEqual(mock.call_count, 1 + 2 * cfg["repeats"])
            self.assertIsNone(next(inner, None))
            self.assertTrue(all(opt.state for _, opt in t.bank))
            return model.state_dict(), value
        (a, baseline), (b, shifted) = run(), run(query_offset=1.)
        self.assertAlmostEqual(shifted - baseline, .75, places=5)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
