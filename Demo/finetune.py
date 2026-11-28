"""Fine-tune the ASL CNN on YOUR webcam samples (recorded with demo.py -> R key).

Run:  python finetune.py
Needs: sign_language_model.keras and webcam_samples.npz in this folder.
Optional: archive.zip or sign_mnist_train.csv (mixed in so letters you did not record are not forgotten).
Output: sign_language_model_webcam.keras  (demo.py picks it up automatically; --base ignores it)
"""
import io
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'sign_language_model.keras'
OUT = ROOT / 'sign_language_model_webcam.keras'
SAMPLES = ROOT / 'webcam_samples.npz'
CSV, ZIP = ROOT / 'sign_mnist_train.csv', ROOT / 'archive.zip'
LABEL_IDS = list(range(0, 9)) + list(range(10, 25))   # A-I, K-Y -> 24 classes
LABELS = [chr(65 + i) for i in LABEL_IDS]
EPOCHS = 14
WEBCAM_COPIES = 8          # augmented copies of every webcam sample per epoch
ORIG_PER_CLASS = 120       # original Sign MNIST images per class mixed in
VAL_FRACTION = 0.2
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- data (numpy only, no TF needed)
def load_original():
    """Original Sign MNIST subset (or empty if the csv/zip is not next to this script)."""
    import pandas as pd
    df = None
    if CSV.is_file():
        df = pd.read_csv(CSV)
    elif ZIP.is_file():
        with zipfile.ZipFile(ZIP) as z:
            names = [n for n in z.namelist() if n.endswith('sign_mnist_train.csv')]
            if names:
                with z.open(names[0]) as f:
                    df = pd.read_csv(io.BytesIO(f.read()))
    if df is None:
        return np.zeros((0, 28, 28), np.uint8), np.zeros((0,), np.int64)
    m = {lab: i for i, lab in enumerate(LABEL_IDS)}
    keep = []
    for lab in LABEL_IDS:
        idx = np.flatnonzero(df['label'].to_numpy() == lab)
        keep.extend(rng.choice(idx, size=min(ORIG_PER_CLASS, len(idx)), replace=False))
    sub = df.iloc[keep]
    X = sub.drop(columns='label').to_numpy(np.uint8).reshape(-1, 28, 28)
    return X, sub['label'].map(m).to_numpy(np.int64)


def split_webcam(X, y, frac=VAL_FRACTION):
    """Per class: first 80% of the recording -> train, last 20% -> validation (chronological,
    so near-identical neighbouring frames do not leak into validation)."""
    tr, va = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) < 10:
            tr.extend(idx); continue
        cut = int(len(idx) * (1 - frac))
        tr.extend(idx[:cut]); va.extend(idx[cut:])
    return np.array(tr, int), np.array(va, int)


def augment(img, strong=True):
    """img uint8 28x28 -> uint8 28x28 with small random pose / lighting / blur changes."""
    ang = rng.uniform(-12, 12) if strong else rng.uniform(-4, 4)
    sc = rng.uniform(0.88, 1.12) if strong else 1.0
    tx, ty = rng.uniform(-2, 2, 2) if strong else (0, 0)
    M = cv2.getRotationMatrix2D((13.5, 13.5), ang, sc)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (28, 28), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    out += rng.normal(0, 3, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def build_epoch(Xw, yw, Xo, yo):
    xs, ys = [], []
    for img, lab in zip(Xw, yw):
        xs.append(img); ys.append(lab)
        for _ in range(WEBCAM_COPIES):
            xs.append(augment(img)); ys.append(lab)
    for img, lab in zip(Xo, yo):
        xs.append(augment(img, strong=False)); ys.append(lab)
    X = (np.stack(xs).astype(np.float32) / 255.0)[..., None]
    y = np.array(ys, np.int64)
    p = rng.permutation(len(X))
    return X[p], y[p]


# ---------------------------------------------------------------- main
def main():
    for p in (BASE, SAMPLES):
        if not p.is_file():
            raise FileNotFoundError(f'Missing {p.name}. Record samples first: python demo.py, press R.')
    import tensorflow as tf

    d = np.load(SAMPLES)
    X, y = d['X'], d['y'].astype(np.int64)
    counts = np.bincount(y, minlength=24)
    print('Webcam samples per letter:', {LABELS[i]: int(c) for i, c in enumerate(counts) if c})
    Xo, yo = load_original()
    if len(Xo) == 0 and (counts > 0).sum() < 24:
        print('WARNING: no Sign MNIST csv/zip found and not all 24 letters recorded -> the model will '
              'forget letters you did not record. Put archive.zip next to this script.')
    elif len(Xo):
        print(f'Mixing in {len(Xo)} original Sign MNIST images so unrecorded letters are kept.')

    tr, va = split_webcam(X, y)
    Xw, yw = X[tr], y[tr]
    Xv = (X[va].astype(np.float32) / 255.0)[..., None] if len(va) else None
    yv = y[va] if len(va) else None

    model = tf.keras.models.load_model(BASE, compile=False)
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    best_w, best = model.get_weights(), -1.0
    if Xv is not None:
        base_acc = model.evaluate(Xv, yv, verbose=0)[1]
        print(f'\nORIGINAL model on your held-out webcam frames: {base_acc:.1%}')
        best = base_acc
    else:
        print('\nNot enough samples per letter for a validation split (need >= 10 each).')

    for ep in range(EPOCHS):
        Xe, ye = build_epoch(Xw, yw, Xo, yo)
        h = model.fit(Xe, ye, batch_size=64, epochs=1, verbose=0)
        msg = f'epoch {ep + 1:2d}/{EPOCHS}  train acc {h.history["accuracy"][-1]:.1%}'
        if Xv is not None:
            acc = model.evaluate(Xv, yv, verbose=0)[1]
            msg += f'  webcam-val acc {acc:.1%}'
            if acc >= best:
                best, best_w = acc, model.get_weights()
        print(msg)
    if Xv is not None:
        model.set_weights(best_w)
        print(f'\nBest webcam-val accuracy: {best:.1%}')
    model.save(OUT)
    print('Saved', OUT.name, '-> run python demo.py (it loads this model automatically).')
    print('Note: validation frames come from the same recording session, so this is optimistic. '
          'The real test is the live demo, ideally with a different lighting/background.')


if __name__ == '__main__':
    main()
