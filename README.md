# Galaxy Chirality CNN

Classifying the handedness of spiral galaxies (clockwise **S** / anti-clockwise **Z**, "CW / ACW") from
Sloan Digital Sky Survey image cutouts, with convolutional neural networks trained on Galaxy Zoo 1 labels.

The repository holds two approaches to the same task:

| | Approach | Labels needed | Folder |
|---|---|---|---|
| 1 | **Labeled BCE classifier** with optional pseudo-labeling | yes | `labeled_galaxy_classifier/` |
| 2 | **Blind (label-free) anti-symmetric network** that is mirror-odd by construction | none (optional small anchor) | `Galaxy_model_v3/` |

> **Status:** the labeled classifier reaches **99.5% accuracy** on the held-out test set (see [Results](#results)).
> The blind, label-free approach did not work well and is kept as a documented negative result.

## Why this is hard

A galaxy and its mirror image have opposite handedness, so a chirality classifier must be **odd under reflection**
and **invariant under rotation**. Galaxy orientation is random, so the only signal is the winding direction of the
arms, a global pattern. Both approaches are built around those two symmetries.

## Data

* **Labels:** [Galaxy Zoo 1](https://arxiv.org/abs/1007.3265) CW / ACW volunteer classifications. This project uses a
  subset of spirals with high-agreement, debiased CW/ACW votes (about 10,000 training and 1,000 test galaxies,
  roughly class-balanced).
* **Images:** SDSS JPEG cutouts fetched by `download_images.py`.
* **Not included in this repository** (large; see `.gitignore`). Rebuild it with the data-preparation scripts.

Expected layout, relative to the repository root (the scripts locate data as `<parent of script folder>/GalaxyZoo_data`):

```
GalaxyZoo_data/
├── gz1_train_subset.csv     # columns used: OBJID, label (1 = CW, 0 = ACW), optional filepath
├── gz1_test_subset.csv
├── galaxy_images/train/<OBJID>.jpg
├── galaxy_images/test/<OBJID>.jpg
└── cache_*.npy              # preprocessed image caches, created automatically on first run
```

## Repository layout

```
.
├── README.md  requirements.txt  .gitignore
├── data_prep/                   extract_data.py, download_images.py  (build the CSVs and image folders)
├── labeled_galaxy_classifier/   bce_common.py, train_bce_cnn.py, test_bce_cnn.py
├── Galaxy_model_v3/             galaxy_common.py, galaxy_preprocess.py, train_unlabeled_cnn_v2.py,
│                                test_unlabeled_model_v2.py, check_data.py
├── results/                     final figures (confusion matrices, histograms, montages)
└── GalaxyZoo_data/              NOT committed
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with TensorFlow / Keras 3. A GPU is optional; the labeled classifier is sized to train on a laptop CPU.

## Usage

### 1. Labeled BCE classifier (`labeled_galaxy_classifier/`)

```bash
cd labeled_galaxy_classifier
python train_bce_cnn.py --sanity     # ~5 min: data check + "can it learn?" test for both input representations
python train_bce_cnn.py              # full run, log-polar input (default)
python train_bce_cnn.py --cartesian  # full run on plain images
python test_bce_cnn.py               # evaluate on the held-out test CSV
```

Useful options: `--epochs N`, `--max-images N` (quick smoke test), `--deep` (two convs per block, about 3.5x compute),
`--no-flip-aug`, `--no-pseudo`. The default image size is 64 px; set `GALAXY_IMG_SIZE=96` (environment variable)
to change it. Models are written to the repository root as `galaxy_bce_polar.keras` / `galaxy_bce_cnn.keras`
(plus `_pseudo` versions after phase 3).

**What it does**

1. **Preprocessing** (once, cached): central 70% crop, resize, centre the galaxy on its bright core, apply a circular
   mask so rotations add no corner artifacts.
2. **Input representation.** *Log-polar* (default): the image is resampled onto a (log radius, angle) grid. A
   logarithmic spiral arm becomes a straight stripe whose slope sign is the handedness, and rotating the galaxy is a
   cyclic shift along the angle axis. *Cartesian*: the centred image itself.
3. **Model:** three Conv-BatchNorm-ReLU-MaxPool blocks, Dense(64), Dropout(0.3), one logit output. Global average
   pooling head in log-polar mode, Flatten head in cartesian mode. Trained with binary cross-entropy on logits.
4. **Augmentation:** random rotations (label unchanged) and random mirroring **with the label flipped**, since a
   reflection swaps CW and ACW.
5. **Schedule:** Adam, gradient clipping, 2-epoch warm-up, cosine decay, early stopping on validation loss.
6. **Phases:** (1) supervised training on 75% of the train CSV with 10% validation; (2) predict the remaining 15% with
   labels hidden and compare to truth; (3) pseudo-label the benchmark images predicted with at least 90% confidence,
   fine-tune and re-evaluate.
7. **Evaluation:** `test_bce_cnn.py` averages 8 views (4 rotations x mirror with sign flip) and also reports
   single-view accuracy and the spread of the raw logits, which exposes a collapsed model.

### 2. Blind anti-symmetric network (`Galaxy_model_v3/`)

```bash
cd Galaxy_model_v3
python check_data.py                                      # label / leakage / image sanity checks
python train_unlabeled_cnn_v2.py --anchor 300             # blind loss + 300 labeled galaxies
python train_unlabeled_cnn_v2.py --supervised             # fully supervised baseline
python test_unlabeled_model_v2.py --model ../galaxy_anchor_v2.keras
```

The network scores an image and its mirror and outputs the difference, `d(X) = s(X) - s(flip X)`, so
`d(flip X) = -d(X)` holds exactly. Training without labels uses a rotation-consistency loss with a variance term that
prevents the scores collapsing to zero. The global sign (which handedness is "+") is arbitrary unless anchored with
labels; the test script chooses it from the training labels.

## Results

Measured on the 1,000-image held-out test set unless noted. Earlier code versions, listed in the order they were run.

| Run | Test accuracy | AUC | Notes |
|---|---|---|---|
| Blind anti-symmetric, no labels | 54.6% | 0.561 | train 56.9% / AUC 0.588: weak signal, no memorisation |
| Blind + 300 labeled anchors | 47.8% | 0.476 | chance |
| Labeled BCE, first version (cartesian, sigmoid output) | 48.8% | 0.500 | **collapsed to a constant output**, see below |
| **Labeled BCE, revised (default run: log-polar input)** | **99.5%** | **1.000** | 8-view TTA. Single view: 99.4% / AUC 0.999. Errors: 5 of 488 S misclassified, 0 of 512 Anti-S |
| Labeled BCE, revised, `--cartesian` | _TBD (optional ablation)_ | _TBD_ | |

The 99.5% figure is for clean, high-agreement spirals on a 1,000-image test set (95% Wilson interval about
98.8-99.8%). Train and test share no `OBJID`s (checked with `Galaxy_model_v3/check_data.py`). The revision changed
several things at once (logit output with gradient clipping, learning-rate schedule, log-polar input), so it is not
known which one fixed the earlier collapse; `python train_bce_cnn.py --cartesian` is a one-command ablation.

Final figures (`galaxy_bce_confusion.png`, `galaxy_bce_histogram.png`) go in `results/`.

## Lessons and known pitfalls

* **A constant-output model looks like "all predicted S, AUC 0.500".** Averaging a view with its mirror (`p` and
  `1 - p'`) turns any constant output into exactly 0.5. `test_bce_cnn.py` therefore prints the raw single-view logit
  spread and flags a collapse instead of relying on accuracy alone.
* **Sigmoid + BCE can saturate** at exactly 0 or 1, where the gradient vanishes. The classifier now outputs logits and
  uses `BinaryCrossentropy(from_logits=True)`, with gradient clipping.
* **The blind objective does not mention spiral arms.** Any rotation-consistent, mirror-odd score satisfies it, so it
  can latch onto other asymmetries (companions, stars). That is why the labeled classifier is the main line.
* **Scope of the result.** It holds for high-agreement, debiased spirals at 64 px from one survey. Ambiguous or
  low-agreement galaxies, other surveys and lower-resolution images are untested.
* Per-sample normalisation (GroupNorm) is used in the anti-symmetric model; BatchNorm statistics would differ between
  the original and mirrored branches.

## Reproducibility

Seeds are fixed (`numpy`, `tensorflow` = 42) and the train / validation / benchmark split is a fixed permutation.
Exact reruns can still differ across TensorFlow versions and hardware. Image caches are keyed by CSV name, image
size, crop fraction and row count; delete `GalaxyZoo_data/cache_*.npy` if you change the preprocessing.

## Acknowledgements and references

* Lintott, C. et al. 2011, *Galaxy Zoo 1: data release of morphological classifications for nearly 900,000 galaxies*,
  MNRAS 410, 166. [arXiv:1007.3265](https://arxiv.org/abs/1007.3265)
* Land, K. et al. 2008, *Galaxy Zoo: the large-scale spin statistics of spiral galaxies in the Sloan Digital Sky
  Survey*, MNRAS 388, 1686. [arXiv:0803.3247](https://arxiv.org/abs/0803.3247) (the CW / ACW classifications and
  their bias correction)
* Images: Sloan Digital Sky Survey.

Please check the Galaxy Zoo and SDSS data-use terms before redistributing any data or images.

## License

_Choose one (for example MIT) and add a `LICENSE` file._
