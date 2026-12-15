"""
Shared, SELF-CONTAINED pieces for the plain-BCE galaxy chirality classifier (S / Anti-S).
Needs only bce_common.py, train_bce_cnn.py and test_bce_cnn.py in one folder.

Data are expected at   <parent of this folder>/GalaxyZoo_data/   (same as the other scripts).
Default image size is 64 (laptop friendly). Override:  export GALAXY_IMG_SIZE=96   (Windows: set ...)

Two input representations:
  * cartesian : the centred, disk-masked galaxy image (what the first version used)
  * log-polar : the same image resampled to (log radius, angle). A logarithmic spiral arm becomes a
                straight stripe whose slope SIGN is the handedness, and rotating the galaxy becomes a
                cyclic shift along the angle axis. This makes chirality a local, easy-to-learn pattern.
"""
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

for _gpu in tf.config.list_physical_devices("GPU"):      # don't grab all GPU memory up front
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
GALAXY_DATA_DIR = os.path.join(RESEARCH_DIR, "GalaxyZoo_data")

IMG_SIZE = int(os.environ.get("GALAXY_IMG_SIZE", 64))
CHANNELS = 3
CROP_FRAC = 0.7          # keep the central 70% of each cutout before resizing

_LUMA = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)


# ---------------------------------------------------------------------
# Preprocessing (identical to galaxy_preprocess.py)
# ---------------------------------------------------------------------
def disk_mask(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (yy - (h - 1) / 2.0) ** 2 + (xx - (w - 1) / 2.0) ** 2
    return r2 <= (min(h, w) / 2.0) ** 2


def shift_zero_fill(img, dy, dx):
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = img[sy0:sy1, sx0:sx1]
    return out


def center_and_mask(images_u8, noise_threshold=0.15, core_frac=0.3, max_shift_frac=0.25):
    """Shift each galaxy so its bright-core centre of mass sits at the canvas centre, then apply a
    circular mask (so rotations add no corner artifacts)."""
    n, h, w, _ = images_u8.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    core = ((yy - (h - 1) / 2.0) ** 2 + (xx - (w - 1) / 2.0) ** 2) <= (core_frac * h) ** 2
    disk = disk_mask(h, w)[..., None]
    max_dy, max_dx = int(max_shift_frac * h), int(max_shift_frac * w)
    out = np.zeros_like(images_u8)
    for i in range(n):
        img = images_u8[i]
        lum = (img.astype(np.float32) @ _LUMA) / 255.0
        mass = np.maximum(lum - noise_threshold, 0.0) * core
        tot = mass.sum()
        dy = dx = 0
        if tot > 1e-6:
            cy = float((mass * yy).sum() / tot)
            cx = float((mass * xx).sum() / tot)
            dy = int(np.clip(round((h - 1) / 2.0 - cy), -max_dy, max_dy))
            dx = int(np.clip(round((w - 1) / 2.0 - cx), -max_dx, max_dx))
        out[i] = shift_zero_fill(img, dy, dx)
    return out * disk


def to_logpolar(X_u8, n_r=None, n_t=None, r_min=1.5, chunk=256):
    """
    uint8 [N,H,W,C] (centred galaxy) -> uint8 [N,n_r,n_t,C] sampled on a (log radius, angle) grid.
    Axis 1 = log radius (centre -> edge), axis 2 = angle. Rotation of the galaxy = np.roll along axis 2;
    a horizontal mirror = reversal of axis 2 (up to a roll), so the same flip code works in both modes.
    """
    n, h, w, c = X_u8.shape
    n_r, n_t = n_r or h, n_t or w
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.exp(np.linspace(np.log(r_min), np.log(min(h, w) / 2.0 - 1.0), n_r))
    th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
    yy = cy + r[:, None] * np.sin(th)[None, :]
    xx = cx + r[:, None] * np.cos(th)[None, :]
    y0 = np.clip(np.floor(yy).astype(np.int64), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(xx).astype(np.int64), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1)
    fy = (yy - np.floor(yy)).astype(np.float32)[None, :, :, None]
    fx = (xx - np.floor(xx)).astype(np.float32)[None, :, :, None]
    out = np.empty((n, n_r, n_t, c), np.uint8)
    for s in range(0, n, chunk):
        xb = np.asarray(X_u8[s:s + chunk]).astype(np.float32)
        top = xb[:, y0, x0] * (1 - fx) + xb[:, y0, x1] * fx
        bot = xb[:, y1, x0] * (1 - fx) + xb[:, y1, x1] * fx
        out[s:s + chunk] = np.clip(np.rint(top * (1 - fy) + bot * fy), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------
# Data loading (identical to galaxy_common.load_split)
# ---------------------------------------------------------------------
def resolve_image_paths(df, fallback_subdir):
    resolved = []
    for _, row in df.iterrows():
        raw_path = str(row.get("filepath", ""))
        if os.path.exists(raw_path):
            resolved.append(raw_path)
        else:
            fallback = os.path.join(GALAXY_DATA_DIR, "galaxy_images", fallback_subdir,
                                    f"{int(row['OBJID'])}.jpg")
            resolved.append(fallback if os.path.exists(fallback) else None)
    df["filepath"] = resolved
    return df.dropna(subset=["filepath"]).reset_index(drop=True)


def _load_one(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.central_crop(img, CROP_FRAC)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(img), 0.0, 255.0), tf.uint8)


def load_split(csv_path, fallback_subdir):
    """Returns (uint8 memmap [N,H,W,3], df). Decodes/crops/resizes/centres once, then caches as .npy."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata CSV '{csv_path}' not found.")
    df = resolve_image_paths(pd.read_csv(csv_path), fallback_subdir)
    if len(df) == 0:
        raise ValueError(f"No valid image files found from paths in '{csv_path}'.")

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    cache = os.path.join(GALAXY_DATA_DIR, f"cache_{stem}_{IMG_SIZE}_{CROP_FRAC}_{len(df)}.npy")
    if os.path.exists(cache):
        print(f"   (loading cached preprocessed images: {cache})")
        return np.load(cache, mmap_mode="r"), df

    n = len(df)
    tmp = cache + ".tmp.npy"
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, IMG_SIZE, IMG_SIZE, 3))
    ds = (tf.data.Dataset.from_tensor_slices(df["filepath"].values)
          .map(_load_one, num_parallel_calls=4).batch(128).prefetch(1))
    i = 0
    for b in ds:
        b = center_and_mask(b.numpy())
        X[i:i + len(b)] = b
        i += len(b)
        if (i // 128) % 20 == 0:
            print(f"   preprocessed {i}/{n}", flush=True)
    X.flush()
    del X
    os.replace(tmp, cache)
    return np.load(cache, mmap_mode="r"), df


def load_xy(csv_name, subdir, polar=False):
    """uint8 images in RAM and float32 labels [N,1] (1 = CW / 'S', 0 = ACW). polar=True -> log-polar."""
    X, df = load_split(os.path.join(GALAXY_DATA_DIR, csv_name), fallback_subdir=subdir)
    if "label" not in df.columns:
        raise SystemExit(f"{csv_name} has no 'label' column.")
    y = (df["label"].values > 0.5).astype(np.float32).reshape(-1, 1)
    X = to_logpolar(X) if polar else np.array(X)       # np.array copies the memmap into RAM
    return X, y


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
def build_model(size=IMG_SIZE, polar=False, deep=False):
    """
    Your 35x35 net (Conv-Pool blocks, Dense64, Dropout .3) grown to 3 blocks with BatchNorm.
    The output is a LOGIT (no sigmoid): train with BinaryCrossentropy(from_logits=True). A sigmoid
    output + BCE can saturate to exactly 0 or 1, where the gradient vanishes and the net gets stuck
    emitting a constant.
      cartesian: Flatten head (keeps position, as in your original)
      polar    : GlobalAveragePooling head (counts +slope vs -slope stripes anywhere in the image)
      deep     : two convs per block (about 3.5x the compute)
    """
    stack = [layers.Input(shape=(size, size, CHANNELS))]
    for filters in (32, 64, 96):
        for _ in range(2 if deep else 1):
            stack += [layers.Conv2D(filters, 3, padding="same", use_bias=False),
                      layers.BatchNormalization(), layers.ReLU()]
        stack.append(layers.MaxPooling2D(2))
    stack += [layers.GlobalAveragePooling2D() if polar else layers.Flatten(),
              layers.Dense(64, activation="relu"),
              layers.Dropout(0.3),
              layers.Dense(1)]
    return models.Sequential(stack, name="galaxy_bce_cnn_polar" if polar else "galaxy_bce_cnn")


# ---------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------
def is_polar(model):
    return str(getattr(model, "name", "")).endswith("_polar")


def _outputs_are_probs(model):
    try:                                               # models from the first version ended in a sigmoid
        return getattr(model.layers[-1].activation, "__name__", "") == "sigmoid"
    except Exception:                                  # noqa: BLE001
        return False


def predict_logits(model, X_u8, tta=True, batch_size=256):
    """
    Logit of P(CW) per image. With tta=True it averages 8 views: the 4 lossless rotations (handedness
    is rotation-invariant) and the 4 mirrored rotations, which count with the sign flipped (a mirror
    swaps CW and ACW). In log-polar mode a rotation is a roll along the angle axis.
    """
    polar, is_prob, t = is_polar(model), _outputs_are_probs(model), X_u8.shape[2]
    views = [(k, m) for m in ((False, True) if tta else (False,)) for k in (range(4) if tta else (0,))]
    z = np.zeros(len(X_u8), np.float64)
    for s in range(0, len(X_u8), batch_size):
        xb = np.asarray(X_u8[s:s + batch_size])
        for k, mirrored in views:
            v = xb if k == 0 else (np.roll(xb, k * t // 4, axis=2) if polar else np.rot90(xb, k, axes=(1, 2)))
            if mirrored:
                v = v[:, :, ::-1]
            out = model(np.ascontiguousarray(v).astype(np.float32) / 255.0, training=False).numpy().ravel()
            out = out.astype(np.float64)
            if is_prob:
                out = np.clip(out, 1e-6, 1 - 1e-6)
                out = np.log(out / (1 - out))
            z[s:s + batch_size] += -out if mirrored else out
    return (z / len(views)).astype(np.float32)


def predict_probs(model, X_u8, tta=True, batch_size=256):
    z = np.clip(predict_logits(model, X_u8, tta, batch_size), -30, 30)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def confusion_text(name, y, p):
    y = np.asarray(y).astype(int).ravel()
    pred = (np.asarray(p).ravel() >= 0.5).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    acc = (tn + tp) / max(1, len(y))
    print(f"\n--- {name}: accuracy {acc * 100:.2f}%  (n={len(y)}) ---")
    print(f"                 pred Anti-S   pred S")
    print(f"   true Anti-S   {tn:>10d}  {fp:>8d}")
    print(f"   true S        {fn:>10d}  {tp:>8d}")
    return acc
