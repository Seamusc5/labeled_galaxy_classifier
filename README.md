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

Useful options: `--epochs N`, `--max-images N` (quick test), `--deep` (two convs per block, about 3.5x compute),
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

