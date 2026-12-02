"""Prediction helpers shared by the CLI and the Streamlit app."""
import os
import numpy as np
import joblib
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE, "models")


def load_artifacts(model_file="best_model.joblib"):
    model = joblib.load(os.path.join(MODELS_DIR, model_file))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    return model, scaler


def canvas_to_features(rgba, box=28, threshold=0.3):
    """Convert a drawn canvas (H×W×4 RGBA / H×W×3 / H×W, bright ink on dark
    background) into the 64-feature, 0–16 vector used by scikit-learn digits.

    The dataset was produced from 32×32 NIST bitmaps that were divided into
    non-overlapping 4×4 blocks, each block holding the number of 'on' pixels
    (0–16). The same procedure is reproduced here:
    binarise -> crop to bounding box -> scale (aspect kept) to `box` px ->
    centre on a 32×32 grid -> count on-pixels in each 4×4 block.
    """
    arr = np.asarray(rgba).astype(float)
    if arr.ndim == 3 and arr.shape[2] == 4:
        gray = arr[..., :3].mean(axis=2) * (arr[..., 3] / 255.0)
    elif arr.ndim == 3:
        gray = arr.mean(axis=2)
    else:
        gray = arr
    if gray.max() <= 0:
        return None
    ink = (gray / gray.max()) > threshold
    if not ink.any():
        return None
    ys, xs = np.where(ink)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # bounding box
    h, w = ink.shape
    k = box / max(h, w)
    img = Image.fromarray((ink * 255).astype(np.uint8)).resize(
        (max(1, round(w * k)), max(1, round(h * k))), Image.BILINEAR)
    small = np.asarray(img) / 255.0 > 0.5
    grid = np.zeros((32, 32), dtype=bool)
    hh, ww = small.shape
    oy, ox = (32 - hh) // 2, (32 - ww) // 2
    grid[oy:oy + hh, ox:ox + ww] = small
    feats = grid.reshape(8, 4, 8, 4).sum(axis=(1, 3)).astype(float)   # 4×4 block counts
    return feats.reshape(1, -1)


def predict_digit(model, scaler, features):
    Xs = scaler.transform(features)
    pred = int(model.predict(Xs)[0])
    proba = model.predict_proba(Xs)[0] if hasattr(model, "predict_proba") else None
    return pred, proba
