"""Diagnostic of saved ASL CNN on original Sign Language MNIST training images.
Place this script, sign_language_model.keras and archive.zip (or sign_mnist_train.csv)
in the same folder. Run: python test_saved_model.py
"""
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'sign_language_model.keras'
CSV = ROOT / 'sign_mnist_train.csv'
ZIP = ROOT / 'archive.zip'
LABEL_IDS = list(range(0, 9)) + list(range(10, 26))
# Dataset contains 24 labels: letters A-I, K-Y (no J or Z)
LABEL_IDS.remove(25)  # Exclude Z
LABELS = [chr(i + 65) for i in LABEL_IDS]

def read_training_csv():
    if CSV.is_file():
        return pd.read_csv(CSV)
    if ZIP.is_file():
        with zipfile.ZipFile(ZIP) as z:
            matches = [name for name in z.namelist() if name.endswith('sign_mnist_train.csv')]
            if not matches:
                raise FileNotFoundError('archive.zip does not contain sign_mnist_train.csv')
            with z.open(matches[0]) as f:
                return pd.read_csv(f)
    raise FileNotFoundError('Place archive.zip or sign_mnist_train.csv next to this script.')

def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f'Missing model: {MODEL}')
    df = read_training_csv()
    if 'label' not in df.columns or len(df.columns) != 785:
        raise ValueError('Expected Sign Language MNIST CSV with label + 784 pixels.')
    observed = sorted(int(v) for v in df['label'].unique())
    if observed != LABEL_IDS:
        raise ValueError(f'Unexpected labels: {observed}')
    model = tf.keras.models.load_model(MODEL, compile=False)
    print('Model input:', model.input_shape, '| output:', model.output_shape)
    if model.output_shape[-1] != 24:
        raise ValueError('Model must have 24 outputs.')

    # Reproduce the exact training image preprocessing from the notebook.
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(df), size=min(480, len(df)), replace=False)
    sample = df.iloc[sample_idx]
    X = sample.drop(columns='label').to_numpy(dtype=np.float32).reshape(-1, 28, 28, 1) / 255.0
    y = sample['label'].map({label: i for i, label in enumerate(LABEL_IDS)}).to_numpy(dtype=np.int32)
    probs = model.predict(X, batch_size=32, verbose=0)
    pred = probs.argmax(axis=1)
    print(f'\nAccuracy on 480 sampled ORIGINAL TRAINING CSV images: {accuracy_score(y, pred):.2%}')
    print('This is a diagnostic, NOT an independent test-set score.')
    print('\nPrediction counts:')
    for idx, count in sorted(zip(*np.unique(pred, return_counts=True)), key=lambda x: -x[1]):
        print(f'  {LABELS[idx]}: {count}')
    print('\nClassification report:')
    print(classification_report(y, pred, labels=range(24), target_names=LABELS, zero_division=0))
    print('\nFirst 12 predictions (actual -> predicted):')
    for a, b, p in zip(y[:12], pred[:12], probs[:12]):
        print(f'  {LABELS[a]} -> {LABELS[b]} ({p[b]:.1%})')

if __name__ == '__main__':
    main()
