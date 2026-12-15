"""
Evaluate a BCE galaxy chirality model on the holdout test CSV.

    python test_bce_cnn.py                         # newest of galaxy_bce_polar.keras / galaxy_bce_cnn.keras
    python test_bce_cnn.py --model ../galaxy_bce_polar_pseudo.keras
    python test_bce_cnn.py --check-train 1000      # also score 1000 training images (overfitting check)
The input representation (log-polar or cartesian) is read from the model itself.
"""
import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score

import bce_common as bc
import tensorflow as tf


def newest_model():
    cands = [os.path.join(bc.RESEARCH_DIR, n) for n in ("galaxy_bce_polar.keras", "galaxy_bce_cnn.keras")]
    cands = [c for c in cands if os.path.exists(c)]
    return max(cands, key=os.path.getmtime) if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--check-train", type=int, default=0)
    args = ap.parse_args()
    path = args.model or newest_model()
    if not path or not os.path.exists(path):
        raise FileNotFoundError("No model found. Run train_bce_cnn.py first (or pass --model).")

    model = tf.keras.models.load_model(path)
    polar = bc.is_polar(model)
    if model.input_shape[1] != bc.IMG_SIZE:
        raise SystemExit(f"Model expects {model.input_shape[1]}px but GALAXY_IMG_SIZE={bc.IMG_SIZE}. "
                         f"Set GALAXY_IMG_SIZE={model.input_shape[1]} and rerun.")

    X, y = bc.load_xy("gz1_test_subset.csv", "test", polar=polar)
    yb = y.ravel().astype(int)
    print(f"Model: {os.path.basename(path)} | input: {'log-polar' if polar else 'cartesian'}")
    print(f"Test set: {len(X)} images | {int(y.sum())} CW (S) / {int((1 - y).sum())} ACW (Anti-S)")

    z1 = bc.predict_logits(model, X, tta=False)
    z8 = bc.predict_logits(model, X, tta=True)
    print(f"\nRaw single-view logits: mean {z1.mean():+.3f} | std {z1.std():.3f} | min {z1.min():+.2f} | max {z1.max():+.2f}")
    if z1.std() < 0.05:
        print("  >>> COLLAPSED: the model outputs (almost) the same number for every image, so it ignores its input.")
        print("      Retrain (train_bce_cnn.py now stops and tells you when this happens) or run --sanity.")

    acc1 = float(np.mean((z1 > 0) == (yb == 1)))
    print(f"Single view : accuracy {acc1 * 100:.2f}%  AUC {roc_auc_score(yb, z1):.3f}")
    acc = bc.confusion_text("Test set (8-view TTA)", y, 1 / (1 + np.exp(-np.clip(z8, -30, 30))))
    print(f"AUC (8-view TTA): {roc_auc_score(yb, z8):.3f}")

    if args.check_train > 0:
        Xt, yt = bc.load_xy("gz1_train_subset.csv", "train", polar=polar)
        sel = np.random.RandomState(0).choice(len(Xt), min(args.check_train, len(Xt)), replace=False)
        bc.confusion_text("Train subset (seen during training)", yt[sel], bc.predict_probs(model, Xt[sel], tta=True))

    pred = (z8 > 0).astype(int)
    print("\n" + classification_report(yb, pred, target_names=["Anti-S (0)", "S (1)"], zero_division=0))

    cm = np.array([[((pred == 0) & (yb == 0)).sum(), ((pred == 1) & (yb == 0)).sum()],
                   [((pred == 0) & (yb == 1)).sum(), ((pred == 1) & (yb == 1)).sum()]])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Anti-S (0)", "S (1)"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Anti-S (0)", "S (1)"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (Accuracy: {acc * 100:.2f}%)")
    plt.colorbar(im, ax=ax); plt.tight_layout()
    cm_path = os.path.join(bc.SCRIPT_DIR, "galaxy_bce_confusion.png")
    plt.savefig(cm_path, dpi=150); plt.close(fig)

    p = 1 / (1 + np.exp(-np.clip(z1, -30, 30)))
    bins = np.linspace(0.0, 1.0, 41)
    plt.figure(figsize=(9, 5))
    plt.hist(p[yb == 0], bins=bins, alpha=0.75, color="#d95f02", edgecolor="black", label="True Anti-S (target 0)")
    plt.hist(p[yb == 1], bins=bins, alpha=0.75, color="#1b9e77", edgecolor="black", label="True S (target 1)")
    plt.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Decision boundary (0.5)")
    plt.xlim(-0.02, 1.02); plt.xlabel("Predicted P(S), single view"); plt.ylabel("Image count")
    plt.title(f"Predicted chirality probabilities (test set, n={len(yb)})")
    plt.legend(loc="upper center"); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    hist_path = os.path.join(bc.SCRIPT_DIR, "galaxy_bce_histogram.png")
    plt.savefig(hist_path, dpi=150); plt.close()
    print(f"Saved {cm_path}\nSaved {hist_path}")


if __name__ == "__main__":
    main()
