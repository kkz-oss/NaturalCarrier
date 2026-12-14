"""Local entry points. Load trusted user model definitions only."""
import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

from . import PROFILES, profile
from .records import issue
from .train import Trainer
from .verify import MATCHED, check_setting, verify


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def resolve_factory(spec):
    if spec:
        module, fn = spec.split(":")
        return getattr(importlib.import_module(module), fn)
    from .models import make
    return make


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    emb, ver = cmds.add_parser("embed"), cmds.add_parser("verify")
    for parser in (emb, ver):
        parser.add_argument("--factory", help="trusted module:function; default: built-in classifiers")
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--device", default="cpu")
    emb.add_argument("--profile", choices=PROFILES, required=True)
    emb.add_argument("--clean", type=Path, required=True)
    emb.add_argument("--head", default="fc")
    emb.add_argument("--blocks", nargs="+", default=["layer4"])
    emb.add_argument("--payload-file", type=Path)
    emb.add_argument("--sampling-key", type=Path)
    emb.add_argument("--train-seed", type=int, help="PyTorch seed only; not an owner key")
    emb.add_argument("--research-seed", type=int,
                     help="repeatable public demo payload, anchors, maps and PyTorch seed")
    emb.add_argument("--out", type=Path, required=True)
    emb.add_argument("--paper-sampling", action="store_true",
                     help="use fixed reference sampling in research mode")
    emb.add_argument("--anchor-seed", type=int,
                     help="CIFAR-100 paper sampling only, defaults to the research seed")
    ver.add_argument("--record", type=Path, required=True)
    ver.add_argument("--suspect", type=Path, required=True)
    ver.add_argument("--architecture", required=True)
    ver.add_argument("--victim", type=Path)
    interfaces = ["logits", "probabilities", "matched"]
    ver.add_argument("--interface", "--suspect-interface", choices=interfaces, default="logits")
    ver.add_argument("--victim-interface", choices=interfaces, help="default: same as suspect")
    ver.add_argument("--victim-factory", help="trusted module:function; default: same as suspect")
    ver.add_argument("--policy", choices=["paper", "strict"], default="paper",
                     help="Algorithm 2 (default) or reject constant responses and tied bits")
    ver.add_argument("--matched-setting", choices=MATCHED,
                     help="simulate Table I.3 on suspect logits only")
    ver.add_argument("--noise-seed", type=int, help="required for Gaussian noise")
    args = cli.parse_args()
    if args.action == "verify":
        check_setting(args.matched_setting, args.noise_seed)
        if args.matched_setting and args.interface != "logits":
            cli.error("--matched-setting requires suspect logits")
        if not args.victim and (args.victim_interface or args.victim_factory):
            cli.error("victim options require --victim")
        if not args.factory and args.interface != "logits":
            cli.error("built-in classifiers return logits; supply --factory for a probability interface")
        if args.victim and not (args.victim_factory or args.factory) and args.victim_interface not in (None, "logits"):
            cli.error("built-in victim returns logits; supply --victim-factory")
    elif args.anchor_seed is not None and (not args.paper_sampling or args.profile != "cifar100"
                                           or not 0 <= args.anchor_seed < 2**63):
        cli.error("--anchor-seed requires --paper-sampling, cifar100 and a nonnegative 63-bit seed")
    elif args.paper_sampling and args.research_seed is None:
        cli.error("--paper-sampling requires --research-seed")
    elif args.research_seed is not None:
        if not 0 <= args.research_seed < 2**63:
            cli.error("--research-seed must be a nonnegative 63-bit integer")
        if args.train_seed is not None or args.payload_file or args.sampling_key:
            cli.error("--research-seed cannot be combined with --train-seed, --payload-file or --sampling-key")
        print("Research mode: predictable demonstration material. Do not use for ownership.", file=sys.stderr)
        args.train_seed = args.research_seed
    factory = resolve_factory(args.factory)
    data = load(args.data)
    x, y = data["images"], data["labels"]

    def classifier(name, classes, path, make=factory):
        model = make(name, classes)
        model.load_state_dict(load(path), strict=True)
        return model.to(args.device).eval()

    if args.action == "embed":
        if args.train_seed is not None:
            torch.manual_seed(args.train_seed)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        model = classifier("resnet18", profile(args.profile)["classes"], args.clean)
        payload = args.payload_file.read_text().strip() if args.payload_file else None
        key = args.sampling_key.read_bytes() if args.sampling_key else None
        record = issue(args.profile, x, y, model, args.head, args.device, payload, key,
                       research_seed=args.research_seed, paper_sampling=args.paper_sampling,
                       anchor_seed=args.anchor_seed)
        trainer = Trainer(model, args.head, args.blocks, factory, x, y, record, args.device)
        trainer.fit()
        torch.save(model.state_dict(), args.out / "model.pt")
        (args.out / "owner.json").write_text(json.dumps(record), encoding="utf8")
    else:
        record = json.loads(args.record.read_text(encoding="utf8"))
        classes = profile(record["profile"])["classes"]
        suspect = classifier(args.architecture, classes, args.suspect)
        victim = None
        if args.victim:
            make = resolve_factory(args.victim_factory) if args.victim_factory else factory
            victim = classifier("resnet18", classes, args.victim, make)
        result = verify(record, x, y, suspect, args.device, args.interface, victim,
                        victim_interface=args.victim_interface, policy=args.policy,
                        matched_setting=args.matched_setting, noise_seed=args.noise_seed)
        # Do not log decoded payloads.
        if victim is not None:
            result["victim"].pop("decoded")
        result.pop("decoded")
        print(json.dumps(result))


def run():
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    run()
