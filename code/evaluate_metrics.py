"""
evaluate_metrics.py
Module danh gia chuan cho cuoc thi Tang cuong chat luong anh thieu sang (LOL-v2-real).
Khop 100% voi so lieu Slide 4 (CuocThi_XLA_1.pdf):
  - Chuyen anh sang khong gian CIELAB, lay kenh L chuan hoa [0, 1] (L / 100.0).
  - MLI = mean(L)
  - CI  = std(L, ddof=0)
  - E   = Shannon Entropy tren L luong tu hoa 256 muc [0..255]
  - AG  = mean(sqrt(dx^2 + dy^2)) voi sai phan tien tren L
  - SD qua tap anh dung ddof=1; z-score qua tap thuat toan dung ddof=0.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.measure import shannon_entropy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET_ROOT = os.path.join(REPO_ROOT, "LOL-v2", "LOL-v2", "Real_captured")


def get_dataset_root(data_dir: Optional[str] = None) -> str:
    """
    Xac dinh duong dan goc cua bo du lieu LOL-v2-real theo thu tu uu tien:
      1. Tham so truyen vao (data_dir / --data-dir)
      2. Bien moi truong LOLV2_DIR
      3. <repo>/LOL-v2/LOL-v2/Real_captured hoac <repo>/LOL-v2/Real_captured
    """
    if data_dir:
        return os.path.abspath(data_dir)
    env_dir = os.environ.get("LOLV2_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    if os.path.isdir(DEFAULT_DATASET_ROOT):
        return DEFAULT_DATASET_ROOT
    alt_root = os.path.join(REPO_ROOT, "LOL-v2", "Real_captured")
    if os.path.isdir(alt_root):
        return alt_root
    return DEFAULT_DATASET_ROOT

# So lieu moc chuan tu Slide 4 (CuocThi_XLA_1.pdf) tren 100 anh test LOL-v2-real.
SLIDE4_BASELINES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "AWF": {
        "MLI": (0.3317, 0.0798),
        "CI": (0.1963, 0.0482),
        "E": (7.2184, 0.4370),
        "AG": (0.1052, 0.0424),
    },
    "AGCWD": {
        "MLI": (0.2259, 0.0706),
        "CI": (0.2085, 0.0307),
        "E": (6.8703, 0.5093),
        "AG": (0.0793, 0.0361),
    },
    "SDD": {
        "MLI": (0.2425, 0.0695),
        "CI": (0.1192, 0.0313),
        "E": (6.5764, 0.3861),
        "AG": (0.0240, 0.0143),
    },
    "CLAHE": {
        "MLI": (0.1948, 0.0748),
        "CI": (0.1273, 0.0452),
        "E": (6.4399, 0.7977),
        "AG": (0.0647, 0.0340),
    },
    "RRM": {
        "MLI": (0.2724, 0.0629),
        "CI": (0.0922, 0.0262),
        "E": (6.2910, 0.3663),
        "AG": (0.0207, 0.0138),
    },
}

SLIDE4_INPUT: Dict[str, Tuple[float, float]] = {
    "MLI": (0.0500, 0.0314),
    "CI": (0.0443, 0.0286),
    "E": (4.5533, 0.7764),
    "AG": (0.0129, 0.0067),
}

METRIC_NAMES = ("MLI", "CI", "E", "AG")


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Chuyen anh dau vao ve RGB uint8 [0, 255]."""
    if img.dtype == np.uint8:
        arr = img
    else:
        arr = np.clip(img, 0.0, 255.0 if img.max() > 1.5 else 1.0)
        if arr.max() <= 1.0 and img.dtype.kind == "f":
            arr = arr * 255.0
        arr = np.round(arr).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr


def _extract_lab_l_norm(rgb_u8: np.ndarray) -> np.ndarray:
    """Lay kenh CIELAB L* chuan hoa [0, 1] khop chinh xac voi Slide 4."""
    return rgb2lab(rgb_u8.astype(np.float64) / 255.0)[:, :, 0] / 100.0


def compute_mli(l_norm: np.ndarray) -> float:
    """Mean Luminance Intensity (MLI): mean(L* / 100)."""
    return float(np.mean(l_norm))


def compute_ci(l_norm: np.ndarray) -> float:
    """Contrast Index (CI): std(L* / 100, ddof=0)."""
    return float(np.std(l_norm, ddof=0))


def compute_entropy(l_norm: np.ndarray) -> float:
    """Shannon Entropy (E) tren kenh L* luong tu hoa 256 muc [0..255]."""
    l_u8 = np.clip(np.round(l_norm * 255.0), 0, 255).astype(np.uint8)
    return float(shannon_entropy(l_u8))


def compute_ag(l_norm: np.ndarray) -> float:
    """
    Average Gradient (AG) tren kenh L* [0, 1]:
    mean(sqrt(dx^2 + dy^2)) voi sai phan tien.
    """
    dx = np.diff(l_norm, axis=1)[:-1, :]
    dy = np.diff(l_norm, axis=0)[:, :-1]
    return float(np.mean(np.sqrt(dx * dx + dy * dy)))


def compute_image_metrics(rgb: np.ndarray) -> Dict[str, float]:
    """Tinh 4 chi so (MLI, CI, E, AG) theo chuan Slide 4 va chi so phu bao hoa."""
    rgb_u8 = _to_uint8_rgb(rgb)
    l_norm = _extract_lab_l_norm(rgb_u8)

    sat_high = float(np.mean(np.max(rgb_u8, axis=-1) >= 254))
    sat_low = float(np.mean(np.max(rgb_u8, axis=-1) <= 1))

    return {
        "MLI": compute_mli(l_norm),
        "CI": compute_ci(l_norm),
        "E": compute_entropy(l_norm),
        "AG": compute_ag(l_norm),
        "sat_high": sat_high,
        "sat_low": sat_low,
    }


def compute_noise_penalty(
    input_rgb: np.ndarray,
    enhanced_rgb: np.ndarray,
    dark_thresh: float = 0.15,
) -> float:
    """Uoc luong do nhieu vung nen tron/toi (P_noise) tren anh da tang cuong."""
    in_gray = cv2.cvtColor(_to_uint8_rgb(input_rgb), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    out_gray = cv2.cvtColor(_to_uint8_rgb(enhanced_rgb), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0

    gx = cv2.Sobel(in_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(in_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_in = np.sqrt(gx * gx + gy * gy)
    smooth_thresh = np.percentile(grad_in, 45)
    dark_smooth_mask = (in_gray <= dark_thresh) & (grad_in <= smooth_thresh)

    if np.sum(dark_smooth_mask) < 50:
        dark_smooth_mask = grad_in <= np.percentile(grad_in, 35)

    blur = cv2.GaussianBlur(out_gray, (5, 5), sigmaX=1.0)
    residual = np.abs(out_gray - blur)
    return float(np.mean(residual[dark_smooth_mask]))


def compute_z_scores(
    methods_means: Dict[str, Dict[str, float]],
    metrics: Tuple[str, ...] = METRIC_NAMES,
) -> Dict[str, Dict[str, float]]:
    """
    Tinh z-score theo cong thuc Slide 3 & 4:
      z_m = (x_m - mu_m) / sigma_m   (ddof=0 tren tap cac thuat toan so sanh)
      z_bar = mean(z_m)
    """
    names = list(methods_means.keys())
    matrix = np.array([[methods_means[n][m] for m in metrics] for n in names], dtype=np.float64)

    mu = np.mean(matrix, axis=0)
    sigma = np.std(matrix, axis=0, ddof=0)
    sigma_safe = np.where(sigma > 1e-12, sigma, 1.0)
    z_mat = (matrix - mu) / sigma_safe

    results: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(names):
        entry = {m: float(z_mat[idx, j]) for j, m in enumerate(metrics)}
        entry["z_bar"] = float(np.mean(z_mat[idx]))
        results[name] = entry
    return results


def compute_z_against_slide4_fixed_scale(
    method_means: Dict[str, float],
    metrics: Tuple[str, ...] = METRIC_NAMES,
) -> float:
    """
    Tinh z_bar cua phuong phap moi theo dung (mu, sigma) co dinh cua 5 moc Slide 4,
    giu nguyen thang diem Slide 4 (AWF = +1.4477, moc vuot > 1.45).
    """
    base_mat = np.array(
        [[SLIDE4_BASELINES[b][m][0] for m in metrics] for b in SLIDE4_BASELINES],
        dtype=np.float64,
    )
    mu = np.mean(base_mat, axis=0)
    sigma = np.std(base_mat, axis=0, ddof=0)
    cand = np.array([method_means[m] for m in metrics], dtype=np.float64)
    return float(np.mean((cand - mu) / np.where(sigma > 1e-12, sigma, 1.0)))


def evaluate_against_slide4(
    method_name: str,
    method_means: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """
    Tinh z-score cua thuat toan moi khi gop chung vao bang 6 thuat toan
    (Proposed + 5 moc chuan Slide 4) — tinh lai mu, sigma tren ca 6 thuat toan.
    """
    table: Dict[str, Dict[str, float]] = {}
    for base_name, vals in SLIDE4_BASELINES.items():
        table[base_name] = {m: vals[m][0] for m in METRIC_NAMES}
    table[method_name] = {m: float(method_means[m]) for m in METRIC_NAMES}
    return compute_z_scores(table)


def estimate_z_bar_fixed_baselines(method_means: Dict[str, float]) -> float:
    """Tinh z_bar khi dat canh 5 moc chuan Slide 4 (6 thuat toan)."""
    z_res = evaluate_against_slide4("Candidate", method_means)
    return z_res["Candidate"]["z_bar"]


def summarize_metrics(per_image_metrics: List[Dict[str, float]]) -> Dict[str, Tuple[float, float]]:
    """Tong hop mean va std (ddof=1 khop Slide 4) qua tap anh."""
    keys = list(per_image_metrics[0].keys())
    summary: Dict[str, Tuple[float, float]] = {}
    for k in keys:
        vals = np.array([item[k] for item in per_image_metrics], dtype=np.float64)
        summary[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    return summary


def list_image_paths(folder: str, limit: Optional[int] = None) -> List[str]:
    """Liet ke danh sach anh PNG/JPG theo thu tu ten file."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    paths: List[str] = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(folder, ext)))
    paths = sorted(paths)
    if limit is not None:
        paths = paths[:limit]
    return paths


def load_rgb(path: str) -> np.ndarray:
    """Doc anh theo thu tu kenh RGB uint8."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def evaluate_folder(folder: str, limit: Optional[int] = None) -> Dict[str, Tuple[float, float]]:
    """Do 4 chi so tren toan bo anh trong mot thu muc (vi du Test/Low, Test/Normal)."""
    paths = list_image_paths(folder, limit=limit)
    if not paths:
        raise ValueError(f"Khong tim thay anh trong {folder}")
    records = [compute_image_metrics(load_rgb(p)) for p in paths]
    return summarize_metrics(records)


def format_summary_line(name: str, summary: Dict[str, Tuple[float, float]], z_bar: Optional[float] = None) -> str:
    """In mot dong ket qua theo dinh dang mean +/- SD."""
    parts = [f"{name:22s}"]
    for m in METRIC_NAMES:
        mu, sd = summary[m]
        parts.append(f"{mu:.4f}+/-{sd:.4f}")
    if z_bar is not None:
        parts.append(f"z={z_bar:+.4f}")
    return " | ".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kiem chung z-score Slide 4 va benchmark bo du lieu LOL-v2-real.")
    parser.add_argument("--data-dir", type=str, default=None, help="Duong dan toi thu muc Real_captured (mac dinh tu tim trong repo)")
    args = parser.parse_args()

    base_dir = os.path.join(get_dataset_root(args.data_dir), "Test")
    low_dir = os.path.join(base_dir, "Low")
    norm_dir = os.path.join(base_dir, "Normal")

    print("=== Kiem chung Slide 4 z-score (ddof=0) ===")
    slide4_means = {k: {m: v[m][0] for m in METRIC_NAMES} for k, v in SLIDE4_BASELINES.items()}
    z_slide4 = compute_z_scores(slide4_means)
    ranked = sorted(z_slide4.items(), key=lambda kv: kv[1]["z_bar"], reverse=True)
    for rank, (name, zvals) in enumerate(ranked, 1):
        print(f"Hang {rank}: {name:8s} -> z_bar = {zvals['z_bar']:+.4f}")

    print("\n=== Benchmark LOL-v2-real Test (100 anh, CIELAB L*) ===")
    low_summary = evaluate_folder(low_dir)
    norm_summary = evaluate_folder(norm_dir)
    print(format_summary_line("Test/Low (Input)", low_summary))
    print(format_summary_line("Test/Normal (GT)", norm_summary))
