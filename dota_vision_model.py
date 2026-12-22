"""
AeroScan AI — Real DOTA Computer Vision Feature Extractor, Classifier & Detector.

Provides vectorized HOG + color/edge feature extraction, L2-regularized
multi-class softmax training (via SciPy L-BFGS-B), and multi-scale
sliding-window detection with Non-Maximum Suppression (NMS) for DOTA
'plane' and 'helicopter' targets.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.optimize import minimize

PATCH_SIZE = 64
CLASSES = ("background", "plane", "helicopter")


def extract_patch_features(patch_rgb: np.ndarray) -> np.ndarray:
    """
    Extract a compact, rotation-tolerant HOG + color/gradient descriptor
    from a 64x64x3 uint8/float RGB image patch.

    Returns a 1D float32 feature vector.
    """
    if patch_rgb.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
        img = Image.fromarray(patch_rgb.astype(np.uint8)).resize(
            (PATCH_SIZE, PATCH_SIZE), Image.BILINEAR
        )
        arr = np.asarray(img, dtype=np.float32) / 255.0
    else:
        arr = patch_rgb.astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0

    # Luminance for gradient / HOG computation
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    mag = np.hypot(gx, gy)
    # Unsigned orientation [0, pi) in 9 bins
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    n_bins = 9
    bin_idx = np.clip((ang / np.pi * n_bins).astype(np.int32), 0, n_bins - 1)

    # 8x8 spatial cells of size 8x8 pixels -> 8 * 8 * 9 = 576 HOG features
    cell_size = 8
    n_cells = PATCH_SIZE // cell_size
    hog_cells = np.zeros((n_cells, n_cells, n_bins), dtype=np.float32)
    for b in range(n_bins):
        masked_mag = np.where(bin_idx == b, mag, 0.0)
        # Reshape into (n_cells, cell_size, n_cells, cell_size) and sum
        blocks = masked_mag.reshape(n_cells, cell_size, n_cells, cell_size)
        hog_cells[:, :, b] = blocks.sum(axis=(1, 3))

    # L2-normalize each cell histogram + global L2 norm
    cell_norms = np.linalg.norm(hog_cells, axis=2, keepdims=True) + 1e-5
    hog_norm = (hog_cells / cell_norms).ravel()

    # Rotation-invariant summary: mean & std of orientation energy across cells
    orient_mean = hog_cells.mean(axis=(0, 1))
    orient_mean = orient_mean / (np.linalg.norm(orient_mean) + 1e-5)

    # Center vs border contrast & color statistics (airplanes are often bright/metallic on darker tarmac)
    center = arr[16:48, 16:48]
    color_stats = np.concatenate([
        arr.mean(axis=(0, 1)),
        arr.std(axis=(0, 1)),
        center.mean(axis=(0, 1)) - arr.mean(axis=(0, 1)),
        np.array([mag[16:48, 16:48].mean(), mag.mean(), gray.std()], dtype=np.float32),
    ])

    return np.concatenate([hog_norm, orient_mean, color_stats]).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def train_softmax_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int = len(CLASSES),
    l2_reg: float = 1e-3,
    maxiter: int = 200,
) -> Dict[str, np.ndarray]:
    """
    Fit an L2-regularized multinomial logistic regression model with feature
    standardization using SciPy L-BFGS-B.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-5
    Xn = (X_train - mean) / std

    n_samples, n_features = Xn.shape
    Y_onehot = np.eye(n_classes, dtype=np.float64)[y_train]

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        W = params[: n_features * n_classes].reshape(n_features, n_classes)
        b = params[n_features * n_classes :]
        logits = Xn @ W + b
        probs = _softmax(logits)
        # Cross-entropy + L2 penalty
        log_probs = np.log(np.clip(probs, 1e-12, 1.0))
        loss = -np.sum(Y_onehot * log_probs) / n_samples + 0.5 * l2_reg * np.sum(W * W)

        diff = (probs - Y_onehot) / n_samples
        grad_W = Xn.T @ diff + l2_reg * W
        grad_b = diff.sum(axis=0)
        return float(loss), np.concatenate([grad_W.ravel(), grad_b])

    init_params = np.zeros(n_features * n_classes + n_classes, dtype=np.float64)
    res = minimize(
        loss_and_grad,
        init_params,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter},
    )

    W = res.x[: n_features * n_classes].reshape(n_features, n_classes).astype(np.float32)
    b = res.x[n_features * n_classes :].astype(np.float32)

    return {
        "W": W,
        "b": b,
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "classes": np.array(CLASSES),
    }


def predict_proba(model: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Return class probability matrix (N, n_classes) for feature matrix X."""
    Xn = (X - model["mean"]) / model["std"]
    logits = Xn @ model["W"] + model["b"]
    return _softmax(logits)


def save_model(model: Dict[str, np.ndarray], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **model)


def load_model(path: str) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def nms_boxes(boxes: List[Dict], iou_threshold: float = 0.35) -> List[Dict]:
    """Apply greedy Non-Maximum Suppression to a list of detection dicts."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict] = []
    while ordered:
        best = ordered.pop(0)
        kept.append(best)
        remaining = []
        for cand in ordered:
            if cand["class"] != best["class"]:
                remaining.append(cand)
                continue
            ix1 = max(best["x1"], cand["x1"])
            iy1 = max(best["y1"], cand["y1"])
            ix2 = min(best["x2"], cand["x2"])
            iy2 = min(best["y2"], cand["y2"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = (best["x2"] - best["x1"]) * (best["y2"] - best["y1"])
            area_b = (cand["x2"] - cand["x1"]) * (cand["y2"] - cand["y1"])
            iou = inter / (area_a + area_b - inter + 1e-6)
            if iou < iou_threshold:
                remaining.append(cand)
        ordered = remaining
    return kept


def detect_on_image(
    image_rgb: np.ndarray,
    model: Dict[str, np.ndarray],
    window_sizes: Tuple[int, ...] = (48, 80, 128),
    stride_ratio: float = 0.5,
    conf_threshold: float = 0.65,
    max_dim: int = 1024,
) -> List[Dict]:
    """
    Run multi-scale sliding-window detection on an RGB aerial image and return
    NMS-filtered detections in original image coordinates.
    """
    orig_h, orig_w = image_rgb.shape[:2]
    scale = 1.0
    work_img = image_rgb
    if max(orig_h, orig_w) > max_dim:
        scale = max_dim / float(max(orig_h, orig_w))
        new_w = max(64, int(round(orig_w * scale)))
        new_h = max(64, int(round(orig_h * scale)))
        work_img = np.asarray(
            Image.fromarray(image_rgb).resize((new_w, new_h), Image.BILINEAR)
        )

    h, w = work_img.shape[:2]
    classes = [str(c) for c in model["classes"]]

    coords: List[Tuple[int, int, int, int]] = []
    feats: List[np.ndarray] = []

    for win in window_sizes:
        if win > min(h, w):
            continue
        stride = max(16, int(win * stride_ratio))
        for y in range(0, h - win + 1, stride):
            for x in range(0, w - win + 1, stride):
                patch = work_img[y : y + win, x : x + win]
                feats.append(extract_patch_features(patch))
                coords.append((x, y, x + win, y + win))

    if not feats:
        return []

    probs = predict_proba(model, np.vstack(feats))
    raw_boxes: List[Dict] = []
    for (x1, y1, x2, y2), p in zip(coords, probs):
        cls_idx = int(np.argmax(p))
        cls_name = classes[cls_idx]
        conf = float(p[cls_idx])
        if cls_name != "background" and conf >= conf_threshold:
            raw_boxes.append(
                {
                    "class": cls_name,
                    "confidence": conf,
                    "x1": x1 / scale,
                    "y1": y1 / scale,
                    "x2": x2 / scale,
                    "y2": y2 / scale,
                }
            )

    return nms_boxes(raw_boxes, iou_threshold=0.35)
