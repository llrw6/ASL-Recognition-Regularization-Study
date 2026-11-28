"""ASL webcam demo (fixed version).

What changed vs. the old demo
  * Orientation bug fixed: the old demo cropped from the mirrored display image and
    fed that to a model trained on normal (non-mirrored) camera images. The crop is now
    un-mirrored, and left hands are flipped to look like right hands (MediaPipe handedness).
  * Crops are averaged over 3 zoom levels (test-time augmentation) + probabilities are
    smoothed over the last frames, so the letter stops flickering.
  * Auto-contrast preprocessing (default) to make dim webcam frames look more like the dataset.
  * HUD shows what the model would say with the OTHER orientation, so you can see at a glance
    whether M (mirror toggle) helps.
  * Built-in RECORD mode: capture your own webcam samples, then run finetune.py. This is the
    real fix for "99% on the test but bad on webcam" (see README).

Keys:  1/2/3 preprocessing | M flip orientation | S save preview | R record mode | Q quit
Record mode:  , and . change letter | SPACE start/stop recording | X delete this letter's samples | W save now
"""
import argparse
import os
import sys
from collections import deque

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = os.path.join(ROOT, 'sign_language_model.keras')
TUNED_MODEL = os.path.join(ROOT, 'sign_language_model_webcam.keras')
TASK_PATH = os.path.join(ROOT, 'hand_landmarker.task')
SAMPLES_PATH = os.path.join(ROOT, 'webcam_samples.npz')
LABELS = list('ABCDEFGHIKLMNOPQRSTUVWXY')   # Sign MNIST: no J, no Z
MODES = ('Plain grayscale', 'CLAHE contrast', 'Auto-contrast')
PADS = (0.15, 0.25, 0.35)                   # crop zoom levels averaged together
CONF_MIN = 0.45                             # below this the stable letter shows '?'
SMOOTH_FRAMES = 8


# ----------------------------------------------------------------------------- image helpers
def square_crop(frame, pts, pad):
    """Square crop around the hand landmarks. Returns (crop, rect-in-frame)."""
    h, w = frame.shape[:2]
    xs = np.array([p.x * w for p in pts])
    ys = np.array([p.y * h for p in pts])
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(int(np.ceil(max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * pad))), 16)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x1 - w), max(0, y1 - h)
    if left or top or right or bottom:  # replicate edges: never crashes, no black borders
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)
    crop = frame[y0 + top:y1 + top, x0 + left:x1 + left]
    rect = (max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1))
    return crop, rect


def preprocess(crop, mode, flip):
    """BGR crop -> 28x28 uint8 grayscale exactly as the CNN will see it."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if flip:
        g = cv2.flip(g, 1)
    if mode == 1:
        g = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)).apply(g)
    elif mode == 2:
        lo, hi = np.percentile(g, (2, 98))
        if hi - lo >= 8:
            g = np.clip((g.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return cv2.resize(g, (28, 28), interpolation=cv2.INTER_AREA)


def to_batch(smalls):
    return (np.stack(smalls).astype(np.float32) / 255.0)[..., None]


# ----------------------------------------------------------------------------- hand detection
class HandFinder:
    def __init__(self, task_path):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.ts = 0
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.det = vision.HandLandmarker.create_from_options(opts)

    def find(self, frame_bgr):
        """frame_bgr must be the MIRRORED (selfie) frame so MediaPipe's handedness is correct."""
        self.ts += 33
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.det.detect_for_video(img, self.ts)
        if not res.hand_landmarks:
            return None
        is_left = bool(res.handedness) and res.handedness[0][0].category_name == 'Left'
        return res.hand_landmarks[0], is_left

    def close(self):
        self.det.close()


# ----------------------------------------------------------------------------- samples file
def load_samples(path=None):
    path = path or SAMPLES_PATH
    if os.path.isfile(path):
        d = np.load(path)
        return list(d['X']), list(d['y']), list(d['mode'])
    return [], [], []


def save_samples(X, y, modes, path=None):
    if not X:
        return
    path = path or SAMPLES_PATH
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, X=np.stack(X).astype(np.uint8), y=np.array(y, np.int16),
                        mode=np.array(modes, np.int8))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- app logic
class Demo:
    def __init__(self, model, finder, mode=2, flip_base=True):
        self.model, self.finder = model, finder
        self.mode, self.flip_base = mode, flip_base
        self.recent = deque(maxlen=SMOOTH_FRAMES)
        self.latest = None          # (28x28 preview, crop) for the S key
        self.record = False
        self.rec_idx = 0
        self.rec_now = False        # SPACE currently held
        self.sx, self.sy, self.sm = load_samples()
        self.dirty = False

    # -- prediction for one frame --------------------------------------------------------
    def classify(self, frame, landmarks, is_left):
        flip = self.flip_base ^ is_left      # un-mirror; left hands become right-hand-like
        smalls, rect = [], None
        for pad in PADS:
            crop, r = square_crop(frame, landmarks, pad)
            if crop.size == 0:
                return None
            if pad == PADS[1]:
                rect, main_crop = r, crop
            smalls.append(preprocess(crop, self.mode, flip))
        alt = preprocess(main_crop, self.mode, not flip)       # other orientation, diagnostic
        probs = np.asarray(self.model(to_batch(smalls + [alt]), training=False))
        p = probs[:len(PADS)].mean(axis=0)
        return p, probs[-1], smalls[1], main_crop, rect

    def step(self, frame):
        """frame = mirrored webcam frame. Draws on it and returns it."""
        h, w = frame.shape[:2]
        status = 'No hand detected'
        found = self.finder.find(frame)
        self.rec_ok = False
        if found is not None:
            out = self.classify(frame, *found)
            if out is not None:
                p, p_alt, small, crop, rect = out
                self.latest = (small.copy(), crop.copy())
                self.recent.append(p)
                avg = np.mean(self.recent, axis=0)
                best, stable = int(np.argmax(p)), int(np.argmax(avg))
                shown = LABELS[stable] if avg[stable] >= CONF_MIN else '?'
                status = f'{shown}  ({avg[stable]:.0%})   raw: {LABELS[best]} {p[best]:.0%}'
                top = np.argsort(avg)[-3:][::-1]
                cv2.rectangle(frame, rect[:2], rect[2:], (60, 220, 110), 2)
                if w >= 135 and h >= 175:
                    tile = cv2.cvtColor(cv2.resize(small, (112, 112), interpolation=cv2.INTER_NEAREST),
                                        cv2.COLOR_GRAY2BGR)
                    frame[50:162, w - 122:w - 10] = tile
                cv2.putText(frame, 'Top 3: ' + ' '.join(f'{LABELS[int(i)]}:{avg[i]:.0%}' for i in top),
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                a = int(np.argmax(p_alt))
                cv2.putText(frame, f'Other orientation would say: {LABELS[a]} {p_alt[a]:.0%}  (M to swap)',
                            (10, 92), cv2.FONT_HERSHEY_SIMPLEX, .45, (180, 180, 255), 1)
                if self.record and self.rec_now:
                    self.sx.append(small.copy()); self.sy.append(self.rec_idx); self.sm.append(self.mode)
                    self.dirty = True
        else:
            self.recent.clear()
            self.latest = None
        cv2.rectangle(frame, (0, 0), (w, 42), (24, 24, 24), -1)
        cv2.putText(frame, status, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        if self.record:
            n = sum(1 for v in self.sy if v == self.rec_idx)
            col = (0, 0, 255) if self.rec_now else (0, 200, 255)
            cv2.putText(frame, f'{"RECORDING" if self.rec_now else "RECORD (paused)"}  letter {LABELS[self.rec_idx]}  samples: {n}  (total {len(self.sy)})',
                        (10, h - 70), cv2.FONT_HERSHEY_SIMPLEX, .55, col, 2)
            cv2.putText(frame, ', . letter | SPACE rec on/off | X delete letter | W save | R exit',
                        (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        else:
            cv2.putText(frame, '1/2/3 preprocess | M orientation | S save preview | R record | Q quit',
                        (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        cv2.putText(frame, f'Mode {self.mode + 1}: {MODES[self.mode]} | Orientation flip base: {self.flip_base}',
                    (10, h - 43), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        return frame

    # -- keyboard ----------------------------------------------------------------------
    def key(self, k):
        """Returns False to quit."""
        c = chr(k).lower() if 0 <= k < 128 else ''
        if c == 'q':
            return False
        if c in ('1', '2', '3'):
            self.mode = int(c) - 1; self.recent.clear()
        elif c == 'm':
            self.flip_base = not self.flip_base; self.recent.clear()
        elif c == 'r':
            self.record = not self.record
            self.rec_now = False
            if not self.record:
                self.flush()
        elif c == 's':
            self.save_preview()
        elif self.record:
            if c == ',':
                self.rec_idx = (self.rec_idx - 1) % len(LABELS); self.rec_now = False
            elif c == '.':
                self.rec_idx = (self.rec_idx + 1) % len(LABELS); self.rec_now = False
            elif k == 32:
                self.rec_now = not self.rec_now
            elif c == 'x':
                self.rec_now = False
                keep = [i for i, v in enumerate(self.sy) if v != self.rec_idx]
                self.sx = [self.sx[i] for i in keep]; self.sy = [self.sy[i] for i in keep]
                self.sm = [self.sm[i] for i in keep]; self.dirty = True
            elif c == 'w':
                self.flush()
        return True

    def save_preview(self):
        if self.latest is None:
            print('No hand detected: nothing to save'); return
        small, crop = self.latest
        a, b = os.path.join(ROOT, 'model_input_preview.png'), os.path.join(ROOT, 'hand_crop_preview.png')
        cv2.imwrite(a, small); cv2.imwrite(b, crop)
        print('Saved:', a, 'and', b)

    def flush(self):
        if self.dirty:
            save_samples(self.sx, self.sy, self.sm)
            self.dirty = False
            print(f'Saved {len(self.sy)} samples -> {SAMPLES_PATH}')


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--base', action='store_true', help='ignore the webcam-tuned model, use the original')
    args = ap.parse_args()

    for p, name in ((BASE_MODEL, 'sign_language_model.keras'), (TASK_PATH, 'hand_landmarker.task')):
        if not os.path.isfile(p):
            raise FileNotFoundError(f'Missing {name} in the demo folder')
    import tensorflow as tf
    use_tuned = os.path.isfile(TUNED_MODEL) and not args.base
    path = TUNED_MODEL if use_tuned else BASE_MODEL
    model = tf.keras.models.load_model(path, compile=False)
    if model.input_shape[-3:] != (28, 28, 1) or model.output_shape[-1] != 24:
        raise ValueError(f'Unexpected model shapes: {model.input_shape}, {model.output_shape}')
    print('Loaded model:', os.path.basename(path))

    demo_mode = 2
    if use_tuned:   # use the preprocessing the webcam samples were recorded with
        _, _, sm = load_samples()
        if sm:
            demo_mode = int(np.bincount(np.array(sm, dtype=int)).argmax())
            print(f'Preprocessing set to mode {demo_mode + 1} (what your samples used)')

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
    if not cap.isOpened():
        raise RuntimeError('Webcam unavailable; close other camera apps and check camera permissions')
    finder = HandFinder(TASK_PATH)
    demo = Demo(model, finder, mode=demo_mode)
    print(__doc__.split('Keys:')[1].strip())
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)   # selfie view (also what MediaPipe expects)
            cv2.imshow('ASL webcam demo', demo.step(frame))
            k = cv2.waitKey(1) & 0xFF
            if k != 255 and not demo.key(k):
                break
    finally:
        demo.flush()
        finder.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
