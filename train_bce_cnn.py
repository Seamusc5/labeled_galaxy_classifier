"""
Labeled BCE galaxy chirality classifier (S / Anti-S), revised.

    python train_bce_cnn.py --sanity          # ~5 min. RUN THIS FIRST: checks the data, then tests whether
                                              # cartesian or log-polar input can learn
    python train_bce_cnn.py                   # full run, log-polar input (default)
    python train_bce_cnn.py --cartesian       # full run on plain images
    python train_bce_cnn.py --epochs 3 --max-images 2000     # smoke test
    options: --deep  --lr 1e-3  --no-flip-aug  --no-pseudo

Phase 1  supervised BCE training (rotation + mirror-with-label-flip augmentation)
Phase 2  predict the held-back "unlabeled benchmark" split with labels hidden, compare to truth
Phase 3  pseudo-label confident benchmark predictions, fine-tune, re-evaluate
The separate test CSV is never touched here; use test_bce_cnn.py for it.
"""
import argparse
import os
import time

import numpy as np

import bce_common as bc
import tensorflow as tf

np.random.seed(42)
tf.random.set_seed(42)
AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------
def augment(x_u8, y, polar, flip_aug):
    """Batch augmentation. A rotation keeps the label (handedness is rotation-invariant): rot90 for
    images, a cyclic shift along the angle axis for log-polar. A mirror swaps CW and ACW, so mirrored
    samples get label 1 - y (free extra data, and no way to cheat on image statistics)."""
    x = tf.cast(x_u8, tf.float32) / 255.0
    if polar:
        x = tf.roll(x, shift=tf.random.uniform([], 0, tf.shape(x)[2], tf.int32), axis=2)
    else:
        x = tf.image.rot90(x, tf.random.uniform([], 0, 4, tf.int32))
    if flip_aug:
        flip = tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < 0.5
        x = tf.where(flip, tf.reverse(x, axis=[2]), x)
        y = tf.where(tf.reshape(flip, [-1, 1]), 1.0 - y, y)
    return x, y


def make_ds(X, y, batch_size, train, polar=False, flip_aug=True, aug=True):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    plain = lambda a, b: (tf.cast(a, tf.float32) / 255.0, b)          # noqa: E731
    if train:
        ds = ds.shuffle(min(len(X), 4096), reshuffle_each_iteration=True)
        ds = ds.batch(batch_size, drop_remainder=True)
        ds = ds.map((lambda a, b: augment(a, b, polar, flip_aug)) if aug else plain, num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.batch(256).map(plain, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr, clipnorm=1.0),        # clipping avoids early blow-ups
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),   # stable: no saturating sigmoid
        metrics=[tf.keras.metrics.BinaryAccuracy(threshold=0.0, name="accuracy")],   # logit > 0  <=>  P > 0.5
    )


def lr_schedule(base, epochs, warmup=2):
    def fn(epoch, lr):                                               # noqa: ARG001
        if epoch < warmup:
            return base * (epoch + 1) / (warmup + 1)
        t = (epoch - warmup) / max(1, epochs - warmup)
        return base * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * t)))
    return tf.keras.callbacks.LearningRateScheduler(fn)


class Brief(tf.keras.callbacks.Callback):
    """One line per epoch, including the spread (std) of the validation logits. A std near 0 means the
    network has collapsed to a constant output and is ignoring the image."""
    def __init__(self, X_val=None, every=1, tag=""):
        super().__init__()
        self.X = None if X_val is None else X_val[:512]
        self.every, self.tag = every, tag

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if (epoch + 1) % self.every:
            return
        s = f"   {self.tag}ep {epoch + 1:>2}  loss {logs.get('loss', float('nan')):.3f}  acc {logs.get('accuracy', float('nan')):.3f}"
        if "val_accuracy" in logs:
            s += f"  | val loss {logs['val_loss']:.3f}  acc {logs['val_accuracy']:.3f}"
        if self.X is not None:
            z = self.model(self.X.astype(np.float32) / 255.0, training=False).numpy().ravel()
            s += f"  | val logit std {z.std():.2f}"
        print(s, flush=True)


class StopAtAcc(tf.keras.callbacks.Callback):
    def __init__(self, thr):
        super().__init__()
        self.thr = thr

    def on_epoch_end(self, epoch, logs=None):
        if (logs or {}).get("accuracy", 0.0) >= self.thr:
            self.model.stop_training = True


# ---------------------------------------------------------------------
# Sanity mode
# ---------------------------------------------------------------------
def data_stats(X, y):
    n = len(X)
    mean, std, mx = np.empty(n), np.empty(n), np.empty(n)
    for s in range(0, n, 500):
        c = np.asarray(X[s:s + 500]).astype(np.float32)
        mean[s:s + 500], std[s:s + 500], mx[s:s + 500] = c.mean((1, 2, 3)), c.std((1, 2, 3)), c.max((1, 2, 3))
    blank = (mx < 15) | (std < 2)
    cw = y.ravel() > 0.5
    print(f"   {n} images {X.shape[1:]} | pixel mean {mean.mean():.1f} | image max (min/median) {mx.min():.0f}/{np.median(mx):.0f}")
    print(f"   blank-looking images (max<15 or std<2): {blank.sum()} ({blank.mean() * 100:.1f}%)")
    print(f"   mean brightness  CW: {mean[cw].mean():.1f}   ACW: {mean[~cw].mean():.1f}   (a big gap means labels correlate with exposure)")
    if blank.mean() > 0.05:
        print("   >>> MANY BLANK IMAGES: the cache is broken. Delete the cache_*.npy files in GalaxyZoo_data and rerun.")


def save_montage(X, y, path, k=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.RandomState(0)
    pos = rng.choice(np.where(y.ravel() > 0.5)[0], k, replace=False)
    neg = rng.choice(np.where(y.ravel() <= 0.5)[0], k, replace=False)
    rows = [("CW (S)  image", X[pos]), ("CW (S)  log-polar", bc.to_logpolar(X[pos])),
            ("ACW  image", X[neg]), ("ACW  log-polar", bc.to_logpolar(X[neg]))]
    fig, axes = plt.subplots(4, k, figsize=(1.6 * k, 6.8))
    for r, (name, imgs) in enumerate(rows):
        for c in range(k):
            axes[r, c].imshow(imgs[c]); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)
    print(f"   saved {path}")


def quick_fit(Xc, y, polar, deep, tr_idx, ev_idx, epochs, aug, tag, every):
    conv = (lambda a: bc.to_logpolar(a)) if polar else (lambda a: np.array(a))
    Xtr, Xev = conv(Xc[tr_idx]), conv(Xc[ev_idx])
    model = bc.build_model(bc.IMG_SIZE, polar=polar, deep=deep)
    compile_model(model, 1e-3)
    cbs = [Brief(tag=tag, every=every), lr_schedule(1e-3, epochs, warmup=1)]
    if not aug:
        cbs.append(StopAtAcc(0.98))
    model.fit(make_ds(Xtr, y[tr_idx], 32, True, polar, True, aug), epochs=epochs, verbose=0, callbacks=cbs)
    z = model(Xev.astype(np.float32) / 255.0, training=False).numpy().ravel()
    return float(np.mean((z > 0) == (y[ev_idx].ravel() > 0.5))), float(z.std())


def run_sanity(X, y, deep):
    print("\n[1/3] Data check")
    data_stats(X, y)
    save_montage(X, y, os.path.join(bc.SCRIPT_DIR, "bce_input_montage.png"))
    rng = np.random.RandomState(0)

    print("\n[2/3] Can the network memorise 256 images (no augmentation)? Any working pipeline can.")
    pos, neg = np.where(y.ravel() > 0.5)[0], np.where(y.ravel() <= 0.5)[0]
    small = np.concatenate([rng.choice(pos, 128, replace=False), rng.choice(neg, 128, replace=False)])
    fits = {}
    for polar in (False, True):
        name = "log-polar" if polar else "cartesian"
        acc, std = quick_fit(X, y, polar, deep, small, small, 60, False, f"[{name}] ", 10)
        fits[name] = acc
        print(f"   -> {name}: accuracy on the 256 training images {acc * 100:.1f}%  (logit std {std:.2f})")

    print("\n[3/3] Can it GENERALISE? Train on up to 3,000 images (with augmentation), score 600 unseen ones.")
    perm = rng.permutation(len(X))
    n_tr = min(3000, int(0.8 * len(X)))
    tr_idx, ev_idx = perm[:n_tr], perm[n_tr:n_tr + 600]
    gens = {}
    for polar in (False, True):
        name = "log-polar" if polar else "cartesian"
        acc, std = quick_fit(X, y, polar, deep, tr_idx, ev_idx, 8, True, f"[{name}] ", 1)
        gens[name] = acc
        print(f"   -> {name}: held-out accuracy {acc * 100:.1f}%  (logit std {std:.2f})")

    print("\n=========== VERDICT ===========")
    if max(fits.values()) < 0.9:
        print("The network cannot even memorise 256 images. That is a data or plumbing problem, not a modelling one:")
        print("look at bce_input_montage.png (are the images real galaxies? do CW and ACW rows differ?).")
    else:
        print("Memorisation works, so the data and training plumbing are fine.")
    best = max(gens, key=gens.get)
    print(f"Held-out accuracy after 8 epochs: cartesian {gens['cartesian'] * 100:.1f}% | log-polar {gens['log-polar'] * 100:.1f}%")
    if gens[best] >= 0.6:
        print(f"-> Use {'the default (log-polar)' if best == 'log-polar' else '--cartesian'} for the full run.")
    else:
        print("Neither representation generalises yet. Send me this whole output and bce_input_montage.png.")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--cartesian", action="store_true", help="plain images instead of log-polar")
    ap.add_argument("--deep", action="store_true", help="two convs per block (about 3.5x compute)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-images", type=int, default=None, help="use a random subset (smoke test)")
    ap.add_argument("--no-flip-aug", action="store_true", help="disable mirror-with-label-flip augmentation")
    ap.add_argument("--no-pseudo", action="store_true")
    ap.add_argument("--pseudo-threshold", type=float, default=0.90)
    ap.add_argument("--pseudo-epochs", type=int, default=5)
    args = ap.parse_args()
    polar = not args.cartesian

    print(f"1. Loading cached {bc.IMG_SIZE}px galaxies (first run at this size builds the cache)...")
    X, y = bc.load_xy("gz1_train_subset.csv", "train", polar=False)
    if args.max_images and args.max_images < len(X):
        keep = np.random.RandomState(0).choice(len(X), args.max_images, replace=False)
        X, y = X[keep], y[keep]

    if args.sanity:
        run_sanity(X, y, args.deep)
        raise SystemExit(0)

    if polar:
        X = bc.to_logpolar(X)
    mode = "log-polar" if polar else "cartesian"

    # 75% labeled train | 10% validation | 15% unlabeled benchmark (labels hidden in phase 2)
    perm = np.random.RandomState(0).permutation(len(X))
    n_tr, n_va = int(0.75 * len(X)), int(0.10 * len(X))
    tr, va, ub = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    X_tr, y_tr, X_va, y_va, X_ub, y_ub = X[tr], y[tr], X[va], y[va], X[ub], y[ub]
    print(f"   {mode} input | {len(X_tr)} train | {len(X_va)} val | {len(X_ub)} unlabeled benchmark | "
          f"train CW fraction {y_tr.mean():.3f}")

    model = bc.build_model(bc.IMG_SIZE, polar=polar, deep=args.deep)
    print(f"   model: {model.count_params():,} parameters")
    compile_model(model, args.lr)

    print(f"\n--- Phase 1: supervised BCE training ({args.epochs} epochs max) ---")
    t0 = time.time()
    model.fit(
        make_ds(X_tr, y_tr, args.batch_size, True, polar, not args.no_flip_aug),
        validation_data=make_ds(X_va, y_va, args.batch_size, False),
        epochs=args.epochs, verbose=0,
        callbacks=[
            lr_schedule(args.lr, args.epochs),
            Brief(X_va),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, start_from_epoch=8,
                                             restore_best_weights=True),
        ],
    )
    print(f"   phase 1 took {(time.time() - t0) / 60:.1f} min")
    out1 = os.path.join(bc.RESEARCH_DIR, "galaxy_bce_polar.keras" if polar else "galaxy_bce_cnn.keras")
    model.save(out1)
    print(f"   ✓ saved {out1}")

    z_va = bc.predict_logits(model, X_va, tta=False)
    acc_va = bc.confusion_text("Phase 1: validation split", y_va, bc.predict_probs(model, X_va, tta=True))
    print(f"   validation logit std (single view): {z_va.std():.3f}")
    if z_va.std() < 0.05 or acc_va < 0.55:
        print("\n   The model did not learn (output is constant or at chance). Stopping before pseudo-labeling.")
        print("   Run:  python train_bce_cnn.py --sanity    and send me the output.")
        raise SystemExit(1)

    print("\n--- Phase 2: unlabeled benchmark (labels hidden during prediction) ---")
    p_ub = bc.predict_probs(model, X_ub, tta=True)
    acc_before = bc.confusion_text("Phase 2: benchmark, before pseudo-labeling (8-view TTA)", y_ub, p_ub)

    if args.no_pseudo:
        raise SystemExit(0)

    print("\n--- Phase 3: pseudo-labeling ---")
    conf = (p_ub >= args.pseudo_threshold) | (p_ub <= 1.0 - args.pseudo_threshold)
    n_sel = int(conf.sum())
    print(f"   {n_sel} / {len(X_ub)} benchmark images are >= {args.pseudo_threshold:.0%} confident")
    if n_sel < 20:
        print("   Too few confident predictions to be worth fine-tuning. Skipping.")
        raise SystemExit(0)
    y_pseudo = (p_ub[conf] >= 0.5).astype(np.float32).reshape(-1, 1)
    print(f"   pseudo-label precision (vs hidden truth, reporting only): {(y_pseudo == y_ub[conf]).mean() * 100:.1f}%")

    X_all, y_all = np.concatenate([X_tr, X_ub[conf]]), np.concatenate([y_tr, y_pseudo])
    compile_model(model, args.lr * 0.3)
    model.fit(make_ds(X_all, y_all, args.batch_size, True, polar, not args.no_flip_aug),
              validation_data=make_ds(X_va, y_va, args.batch_size, False),
              epochs=args.pseudo_epochs, verbose=0, callbacks=[Brief(X_va, tag="[pseudo] ")])

    acc_after = bc.confusion_text("Phase 3: benchmark, after pseudo-labeling (8-view TTA)",
                                  y_ub, bc.predict_probs(model, X_ub, tta=True))
    out3 = out1.replace(".keras", "_pseudo.keras")
    model.save(out3)
    print(f"\n   benchmark accuracy: {acc_before * 100:.2f}% -> {acc_after * 100:.2f}%")
    print(f"   ✓ saved {out3}  (the pre-pseudo model stays in {os.path.basename(out1)})")
