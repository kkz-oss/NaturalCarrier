# Natural Carrier

**Multi-Bit Ownership Evidence in Dark-Class Relations under Soft-Label Model Extraction**

Natural Carrier encodes a 32-bit message in the relative scores of non-target
classes. The owner selects unmodified training images as anchors and records
which classes to compare for each label. To recover the message, the owner
queries a suspect classifier on the same anchors and decodes 64 evidence bits.

This repository implements embedding and local verification for CIFAR-10
and CIFAR-100. It includes the shadow models used during embedding. Supply
your own trained clean ResNet18 and training split for embedding, or an
existing owner record and a compatible checkpoint for verification.
The extraction experiments, baseline methods and original checkpoints are
outside the scope of this repository.

## Quick start

Run these commands in a fresh Python environment from the repository root.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -v
```

The example runs one warm-up step and one transfer step on each dataset
profile, reloads a small model and checks the decoded message. It uses
synthetic data, so the printed agreement has no experimental significance.
The tests also exercise ResNet18, ResNet34 and DenseNet121 on CPU. Neither
command downloads training data or model weights.

See [Reproducibility](REPRODUCIBILITY.md) for tested versions, sampling
seeds, split hashes and the correspondence with Algorithms 1 and 2.

## Prepare local inputs

### Classifiers

The [built-in factory](natural_carrier/models.py) returns independent
models for 32×32 RGB images and 10 or 100 output classes.

| CLI name | Role | First convolution and pooling | Classifier |
|---|---|---|---|
| `resnet18` | Victim, shadow or suspect | 3×3, stride 1, no initial max pool | `fc` |
| `resnet34` | Shadow or suspect | 3×3, stride 1, no initial max pool | `fc` |
| `densenet121` | Shadow or suspect | Standard torchvision 7×7, stride 2, initial max pool | `classifier` |

Supply a plain `state_dict` saved with `torch.save(model.state_dict(), path)`.
The loader uses `weights_only=True` and strict key and shape matching. A
ResNet18 with the default ImageNet stem is incompatible. The default victim
updates `layer4` and `fc`. Shadow weights are never copied from the victim.

For a different implementation, pass `--factory my_models:make`. A trusted
importable `make(name, classes)` must return a fresh module each time. For
embedding it must support all three names and return raw logits of shape
N × classes. Use `--head` and `--blocks` to name disjoint trainable layers.
The head input also supplies CIFAR-10 selection features.

### Reference tensors

Use an owner-only directory. The examples use `private/` for illustration.
Prepare CPU tensors from your local CIFAR training set. The following example
uses the entire CIFAR-10 training pool. For CIFAR-100, set `classes = 100`
and provide `private/train_indices.pt`, a 1-D int64 tensor containing the
45,000 training indices from **your clean model's split**, in the same order.
Exclude the 5,000 validation rows. Never use official test images.

```python
from pathlib import Path
import torch
from torchvision.datasets import CIFAR10, CIFAR100

classes = 10
root = Path("private")
root.mkdir(mode=0o700, exist_ok=True)
dataset = {10: CIFAR10, 100: CIFAR100}[classes](
    root=str(root / "data"), train=True, download=False
)
images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
labels = torch.tensor(dataset.targets, dtype=torch.long)
if classes == 100:
    ids = torch.load(root / "train_indices.pt", map_location="cpu", weights_only=True)
    assert ids.dtype == torch.long and ids.shape == (45000,)
    assert ids.unique().numel() == 45000 and ids.min() >= 0 and ids.max() < len(labels)
    images, labels = images[ids], labels[ids]
    assert (labels.bincount(minlength=100) == 450).all()
with (root / f"cifar{classes}.pt").open("xb") as f:
    torch.save({"images": images.contiguous(), "labels": labels}, f)
```

The reference file contains RGB `images` (uint8, N × 3 × 32 × 32, 0–255)
and zero-based `labels` (int64, N). The profile handles normalization.
Keep this file unchanged for verification. Use only trusted files and code.

## Embed

Choose one profile and a new output directory. The default device is CPU.
For GPU training, add `--device cuda:0`. The two differentiable inner steps
retain a computation graph for each rehearsal and can require substantial memory.

```sh
python -m natural_carrier embed --profile cifar10 --data private/cifar10.pt --clean private/clean10.pt --out private/run10
python -m natural_carrier embed --profile cifar100 --data private/cifar100.pt --clean private/clean100.pt --out private/run100
```

| Table B.1 setting | [CIFAR-10](configs/cifar10.json) | [CIFAR-100](configs/cifar100.json) |
|---|---:|---:|
| Anchors per class (total) | 128 (1,280) | 13 (1,300) |
| Pair / centered slots per image | 7 / 0 | 64 / 64 |
| Warm-up / transfer epochs | 30 / 12 | 3 / 39 |
| Direct weight, warm-up / transfer | 1.75 / 1.50 | 1.75 / 1.25 |
| Query-view weight (`query_weight`) | 0.80 | **0.75** |
| Shadow weight (`shadow_weight`) | 1.25 | **0.75** |
| Rehearsals per batch / persistent steps per rehearsal | 8 / 4 | 4 / 3 |

Training pairs task examples with an independently sampled anchor batch.
During transfer, each rehearsal uses the same inner images for query-view
regularization and shadow distillation. The outer images come from a
disjoint pool. Both profiles reserve 1,024 inner and 256 outer anchors.
The remaining 20 CIFAR-100 anchors still contribute to direct embedding
and verification.

The command saves the final weights in `model.pt` and the private verification
record in `owner.json`. Keep the record and the original tensor file together.
The default mode creates a random payload, sampling key and layout. You can
supply `--payload-file` (32 binary digits), `--sampling-key` (32 raw bytes)
and `--train-seed` (PyTorch). Reusing a sampling key does not recreate the
layout. For repeatable research runs, see [fixed sampling](REPRODUCIBILITY.md#fixed-sampling).

## Verify

The first command checks the saved model against its own record. The second
checks an independently supplied ResNet34 and reports the victim score as well.

```sh
python -m natural_carrier verify --architecture resnet18 --data private/cifar10.pt --record private/run10/owner.json --suspect private/run10/model.pt
python -m natural_carrier verify --architecture resnet34 --data private/cifar100.pt --record private/run100/owner.json --suspect private/suspect34.pt --victim private/run100/model.pt
```

Before querying either model, the verifier checks the settings, partition,
anchor digest, class maps and coverage of all 64 code bits. The digest binds
the selected images and labels to the manifest. Protect the record itself
against replacement.

| JSON field | Interpretation |
|---|---|
| `code_wsr` | Fraction of 64 interleaved code bits that agree before decoding |
| `payload_wsr` | Fraction of 32 payload bits that agree after decoding |
| `flag` | CIFAR-100 passes at 26 or more matching payload bits (τ = 0.80) |
| `end_to_end` | Both victim and suspect pass. Requires `--victim` |

CIFAR-10 reports both fractions and leaves the decisions null. The CLI
omits decoded messages. The Python function `natural_carrier.verify.verify`
returns them, so treat its output as private.

**Ties matter.** The default `--policy paper` maps zero evidence to one
(Algorithm 2). A constant classifier can therefore produce a misleading
match. Use `--policy strict` to reject constant responses and tied bits.
Report the policy and any rejected runs separately.

### Output interfaces

Built-in models return logits. The standard verifier uses temperature 4.
For the matched-interface experiment in Table I.3, append one of the
following options to the CIFAR-100 verification command.

```text
--matched-setting none
--matched-setting round3
--matched-setting round2
--matched-setting noise001 --noise-seed 2026
--matched-setting noise003 --noise-seed 2026
--matched-setting top50
--matched-setting top20
```

These options transform the suspect's output only. Even `none` uses the
matched temperature of 1. Omit `--matched-setting` for standard verification.
See [readout details](REPRODUCIBILITY.md#output-interfaces) for custom
probability interfaces and the treatment of zero and negative values.

## Citation

If you use Natural Carrier in your research, please cite the software
version you used. [CITATION.cff](CITATION.cff) contains the citation
metadata for version 1.0.0.

> Zhang, Kun. *Natural Carrier: Multi-Bit Ownership Evidence in Dark-Class
> Relations under Soft-Label Model Extraction*. Version 1.0.0. Computer software.

## Private files

Keep owner records, keys, payloads, reference tensors, model checkpoints and
experiment logs out of version control. Only load trusted files and factories.

## License

Natural Carrier is distributed under the [MIT License](LICENSE).
See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream copyright
notices and license terms.
