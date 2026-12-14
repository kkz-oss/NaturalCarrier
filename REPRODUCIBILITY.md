# Reproducing an embedding run

The [CIFAR-100 profile](configs/cifar100.json) follows Table B.1 and uses
`query_weight = 0.75` and `shadow_weight = 0.75` during transfer. The tests
check the implementation. Reproducing the paper's performance metrics
requires training and evaluating models with this configuration.

## Environment

The CPU tests ran on Windows with Python 3.9.13, PyTorch 2.8.0+cpu,
torchvision 0.23.0+cpu, NumPy 2.0.2 and Pillow 11.3.0. To install the same
main dependencies in a fresh environment, run the following commands from
the repository root.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements-tested.txt
python -m unittest discover -v
python example.py
```

The [CI workflow](.github/workflows/tests.yml) targets Linux and Python 3.11.
The tests use synthetic inputs. They cover training and verification logic,
including an end-to-end CLI run with small networks for both profiles.
Model accuracy, post-extraction agreement and false-positive rates require
separate experiments.

## Fixed sampling

Prepare the [training tensors and clean checkpoint](README.md#prepare-local-inputs).
Keep the evaluation queries separate from the embedding pool. CIFAR-100
uses the class-balanced training portion of a 45,000/5,000 split. Index
order is part of the input. The official test set stays out of embedding.

```sh
python -m natural_carrier embed --profile cifar100 --data private/cifar100.pt --clean private/clean100.pt --research-seed 2026 --paper-sampling --anchor-seed 7 --out private/demo100
python -m natural_carrier verify --architecture resnet18 --data private/cifar100.pt --record private/demo100/owner.json --suspect private/demo100/model.pt
```

The example uses the paper's primary CIFAR-100 victim training seed and an
illustrative anchor seed of 7. A research seed also determines a predictable
demo payload and maps. Never use research mode for a private ownership claim.
The CLI seeds PyTorch before model construction. Python callers must seed it
themselves before creating models. A research seed cannot be combined with
a private key, a payload file or a separate training seed.

- With `--paper-sampling`, CIFAR-100 draws a random permutation within each
  class from one CPU generator. `--anchor-seed` defaults to the research seed.
  Set it explicitly to hold the anchors fixed across runs.
- CIFAR-10 records the protocol seed 4242. For a full class budget, the
  selector reserves 24 low-confidence and 8 high-confidence examples.
  Cosine farthest-first traversal selects 96 representatives from the rest.
  The ranking uses the clean model and input order. Changing the checkpoint
  can change the anchors even with the same seed.
- Each class contributes at most the configured budget. The implementation
  requires every class and at least 1,280 distinct anchors. A CPU permutation
  with seed 1771 assigns the first 1,024 positions to the inner set and the
  next 256 to the outer set.
- Without `--paper-sampling`, a keyed ordering controls both candidate order
  and partitioning. Research mode derives this key from the research seed.
  In private mode, the owner must retain the generated maps in `owner.json`.

### Checking the partition

In fixed sampling mode, `owner.json` includes a `sampling` object. The
`anchor_sha256` field hashes the ordered dataset indices. The `split_sha256`
field hashes the inner positions followed by the outer positions **within
the ordered anchor list**. Both use comma-separated decimal integers encoded
as ASCII, without spaces or a trailing newline.

| Anchor count | SHA-256 of the 1,280 split positions |
|---:|---|
| 1,280 | `44e5810ac1d391fec93d42cb121dee10e113d193e8da6ca73183c199c2084087` |
| 1,300 | `0f8e00023ccb44f7eb1951108cf4634ba14f51f93630b92962686efe65af2fb8` |

Matching split hashes only establishes the ordering of positions. To compare
runs, check the anchor digest, clean checkpoint, data order, maps and payload
privately. Keep the command, software versions, hardware, logs and hashes of
all inputs and outputs. Floating-point kernels and near-tied rankings can vary
across devices. Historical private layouts and model selection are outside
this implementation.

## Embedding details

[Trainer](natural_carrier/train.py) runs one shuffled pass over the anchor
pool per epoch. Each step pairs a direct anchor batch with a separate draw
from the full training set. These draws may overlap. The task and anchor
batch size is 128 and the inner and outer batch size is 16.

- The victim updates `layer4` and `fc` with AdamW at 2e-5 and 3e-5, weight
  decay 1e-4 and frozen BatchNorm statistics. The saved model is the last
  epoch. Warm-up uses the task and direct carrier terms.
- In transfer, the victim's detached argmax selects the query map (Eq. 9).
  The same logits supply differentiable soft targets at temperature 2.
  Each temporary shadow takes two SGD steps at 0.01 with elementwise
  gradient clipping at ±0.1. The outer loss uses the recorded labels.
  Rehearsal losses are averaged before the victim update.
- The three independently initialized shadows rotate in the order listed
  in the profile. After the victim step, the updated victim supplies fresh
  targets without gradients for each persistent AdamW update sequence
  (learning rate 0.001). Temporary parameters are discarded.
- The task loss uses 1.5 times cross-entropy and a clean-logit preservation
  term weighted by 4. The query branch includes preservation weighted by 2
  inside the query coefficient. CIFAR-10 adds visibility penalties.
  During transfer, the weakest quarter of the code bits receives extra
  weight for the next epoch.

[Carrier losses](natural_carrier/carrier.py) use temperature 4. CIFAR-10
adds a per-bit margin of 0.12 during transfer only. CIFAR-100 uses a pair
channel and a centered channel with equal weight. Eq. 7 combines 30% Smooth
L1 regression, including a penalty on the hardest quarter of slots, with
70% KL matching against a detached target over all 100 classes.

## Output interfaces

`--interface logits` computes log-softmax at temperature 4. For a custom
factory, `--interface probabilities` accepts complete, strictly positive
probability vectors at temperature 1 and applies log-softmax to log
probabilities divided by 4. A victim inherits the suspect factory and
interface. To use a built-in logits victim alongside a custom probability
suspect, add `--victim-factory natural_carrier.models:make --victim-interface logits`.

For Table I.3, `--matched-setting` starts from CIFAR-100 suspect logits at
temperature 1. Rounding keeps two or three decimals. Gaussian noise uses
standard deviation 0.001 or 0.003 and a single CPU generator seeded with
`noise_seed + 92000` for the full ordered anchor set. Top-k retains 20 or
50 classes. Every setting, including `none`, floors entries at 1e-8,
normalizes each row and takes the logarithm once. The pair scale stays at
0.20. The victim, if supplied, uses its own unperturbed interface.

For externally transformed outputs use `--interface matched` instead.
Supply full-width rows in class order, with zeros for omitted classes,
entries in [0, 1] and positive mass per row. This path applies the same
floor and normalization without simulating a perturbation.

## Decisions

[Algorithm 2](natural_carrier/verify.py) divides each bit's weighted vote
sum by its weighted observation count and assigns one to nonnegative
evidence. Both policies require coverage of all 64 bits. The optional
`strict` policy treats identical dark scores as zero contrast and rejects
constant responses or any tied bit. Errors raise `ValueError` in Python
and exit nonzero on the command line.

The [extended Hamming decoder](natural_carrier/codec.py) deinterleaves
eight blocks, corrects single errors and uses the received data positions
when it detects a double error. Larger errors can escape detection.
Report Code WSR and Payload WSR separately from task accuracy. Record
rejections alongside the number of attempted checks, the policy, the
interface and any noise seed.
