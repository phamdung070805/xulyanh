"""
baselines.py
Cai dat cac phuong phap baseline (CLAHE, AGCWD) de chay thuc nghiem truc tiep
va xuat anh so sanh truc quan tren cung tap LOL-v2-real.
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_clahe(
    rgb: np.ndarray,
    clip_limit: float = 6.2,
    tile_grid_size: tuple[int, int] = (8, 8),
    space: str = "Lab",
) -> np.ndarray:
    """Tang cuong anh bang CLAHE tren kenh do sang (HSV-V hoac Lab-L)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if space.upper() == "LAB":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        out_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def enhance_agcwd(rgb: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Adaptive Gamma Correction with Weighting Distribution (Huang et al., IEEE TIP 2013)
    ap dung tren kenh V cua khong gian HSV.
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]

    hist = np.bincount(v.ravel(), minlength=256).astype(np.float64)
    pdf = hist / v.size
    pdf_max = float(np.max(pdf))
    pdf_min = float(np.min(pdf))
    denom = max(pdf_max - pdf_min, 1e-12)

    w = pdf_max * np.power((pdf - pdf_min) / denom, alpha)
    cdf_w = np.cumsum(w) / max(float(np.sum(w)), 1e-12)
    levels = np.arange(256, dtype=np.float64) / 255.0
    lut = np.clip(np.round(255.0 * np.power(levels, 1.0 - cdf_w)), 0, 255).astype(np.uint8)

    hsv[:, :, 2] = lut[v]
    out_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
