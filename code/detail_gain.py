"""
detail_gain.py
Khoi Noise-Aware Detail Gain tren 3 dai tan cao DWT (LH, HL, HH).
Tham khao: Chang, Yu, Vetterli (IEEE TIP, 2000) ve uoc luong nhieu MAD
va loc nguong mem Wavelet truoc khi khuech dai chi tiet co kiem soat
nham tang Average Gradient (AG) ma van giu vung nen toi sach nhieu, khong halo.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def estimate_noise_mad(hh: np.ndarray) -> float:
    """
    Uoc luong do lech chuan nhieu Gaussian (sigma_n) tu dai cheo HH
    bang cong thuc Donoho-Johnstone MAD: sigma_n = median(|HH|) / 0.6745.
    """
    med = float(np.median(np.abs(hh)))
    return med / 0.6745


def soft_threshold(coeffs: np.ndarray, thresh: float) -> np.ndarray:
    """Loc nguong mem Wavelet: sign(c) * max(|c| - thresh, 0)."""
    if thresh <= 0.0:
        return coeffs
    return np.sign(coeffs) * np.maximum(np.abs(coeffs) - thresh, 0.0)


def enhance_high_bands(
    high_bands: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ll_orig: np.ndarray,
    ll_enhanced: np.ndarray,
    ll_max: float = 510.0,
    tau_noise: float = 1.4,
    g_detail: float = 2.6,
    dark_gate_floor: float = 0.25,
    dark_pivot: float = 0.14,
    hi_guard: float = 0.88,
    edge_soft_cap: float = 220.0,
    illum_weight: float = 0.85,
    illum_cap: float = 7.5,
    edge_floor: float = 0.10,
    edge_pct: float = 68.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loc nhieu nguong mem va khuech dai chi tiet co kiem soat tren (LH, HL, HH).

    Co che bao ve 3 lop:
    1. Nguong mem thich nghi theo uoc luong MAD (sigma_n) de cat nhieu cam bien bien do nho.
    2. Ty le khuech dai theo do sang cuc bo (LL_enhanced / LL_orig) de tuong thich vat ly
       khi vung toi duoc nang sang nhieu lan, ket hop g_detail de lam net bien.
    3. Gating theo vung cuc toi (dark_gate) va vung gan bao hoa (hi_gate) + nen tanh chong halo.
    """
    lh, hl, hh = high_bands
    sigma_n = estimate_noise_mad(hh)

    ll_orig_norm = np.clip(ll_orig / max(ll_max, 1e-6), 0.0, 1.0)
    ll_enh_norm = np.clip(ll_enhanced / max(ll_max, 1e-6), 0.0, 1.0)

    # Ty le tang sang cuc bo tren LL (giam nhay o vung cuc toi nho mau so + 0.06)
    illum_ratio = np.clip((ll_enh_norm + 0.06) / (ll_orig_norm + 0.06), 1.0, illum_cap)
    illum_scale = (1.0 - illum_weight) + illum_weight * illum_ratio

    # Dark gate muot (han che khuech dai hat nhieu trong nen qua toi)
    dark_gate = dark_gate_floor + (1.0 - dark_gate_floor) * (
        ll_orig_norm / (ll_orig_norm + dark_pivot + 1e-6)
    ) * (1.0 + dark_pivot)
    dark_gate = np.clip(dark_gate, dark_gate_floor, 1.0)

    # Highlight guard: giam gain khi LL_enhanced tien sat muc bao hoa
    hi_gate = np.where(
        ll_enh_norm <= hi_guard,
        1.0,
        np.clip((1.0 - ll_enh_norm) / max(1.0 - hi_guard, 1e-4), 0.15, 1.0),
    )

    spatial_gain = illum_scale * (1.0 + (g_detail - 1.0) * dark_gate * hi_gate)

    # Mat na cau truc bien (edge-aware mask): chi khuech dai manh o vung co nang luong bien thuc su,
    # giu vung nen phang it bi hat nhieu khi tang sang manh
    energy = np.sqrt(lh * lh + hl * hl)
    edge_ref = max(float(np.percentile(energy, edge_pct)), sigma_n * 2.5, 1e-4)
    edge_mask = np.clip(energy / edge_ref, edge_floor, 1.0)
    spatial_gain = 1.0 + (spatial_gain - 1.0) * edge_mask

    taus = (
        tau_noise * sigma_n,
        tau_noise * sigma_n,
        tau_noise * 1.35 * sigma_n,
    )
    band_gains = (1.0, 1.0, 0.70)

    out_bands = []
    for band, tau, b_gain in zip((lh, hl, hh), taus, band_gains):
        denoised = soft_threshold(band, tau)
        effective_gain = 1.0 + (spatial_gain - 1.0) * b_gain
        boosted = denoised * effective_gain
        if edge_soft_cap > 0:
            delta = boosted - denoised
            delta_capped = edge_soft_cap * np.tanh(delta / edge_soft_cap)
            boosted = denoised + delta_capped
        out_bands.append(boosted)

    return out_bands[0], out_bands[1], out_bands[2]


def guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 4,
    eps: float = 80.0,
) -> np.ndarray:
    """
    Bo loc Guided Filter bao toan bien (He et al., IEEE TPAMI 2013) bang boxFilter.
    Toc do < 3 ms/anh, khong gay vien halo quanh canh manh.
    """
    ksize = (2 * radius + 1, 2 * radius + 1)
    I = guide.astype(np.float64)
    p = src.astype(np.float64)

    mean_I = cv2.boxFilter(I, cv2.CV_64F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_64F, ksize)
    corr_I = cv2.boxFilter(I * I, cv2.CV_64F, ksize)
    corr_Ip = cv2.boxFilter(I * p, cv2.CV_64F, ksize)

    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_64F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_64F, ksize)
    return mean_a * I + mean_b


def guided_detail_boost(
    lum_enh: np.ndarray,
    lum_orig: np.ndarray,
    g_guided: float = 4.80,
    radius: int = 3,
    eps_rel: float = 0.042,
    dark_gate_floor: float = 0.22,
    dark_pivot: float = 0.14,
    hi_guard: float = 0.86,
    detail_soft_cap: float = 28.0,
    var_floor: float = 0.22,
) -> np.ndarray:
    """
    Tang cuong chi tiet chong halo bang phan tach Base-Detail qua Guided Filter:
      base = GuidedFilter(lum_enh)
      detail = lum_enh - base
    Ket hop cong phuong sai cuc bo (var_gate) de uu tien bien that, nguong nhieu MAD,
    bao ve vung cuc toi / vung bao hoa va chan undershoot am quanh nguon sang.
    """
    if g_guided <= 0.0:
        return lum_enh

    ksize = (2 * radius + 1, 2 * radius + 1)
    lum_f = lum_enh.astype(np.float64)
    mean_i = cv2.boxFilter(lum_f, cv2.CV_64F, ksize)
    corr_i = cv2.boxFilter(lum_f * lum_f, cv2.CV_64F, ksize)
    local_std = np.sqrt(np.maximum(corr_i - mean_i * mean_i, 0.0))
    std_ref = max(float(np.percentile(local_std, 72)), 4.0)
    var_gate = np.clip(local_std / std_ref, var_floor, 1.0)

    eps = (eps_rel * 255.0) ** 2
    base = guided_filter_gray(lum_enh, lum_enh, radius=radius, eps=eps)
    detail = lum_enh - base

    # Triet tieu hat nhieu cuc nho o vung nen phang
    sigma_d = float(np.median(np.abs(detail))) / 0.6745
    detail_clean = soft_threshold(detail, 0.70 * sigma_d)

    orig_norm = np.clip(lum_orig / 255.0, 0.0, 1.0)
    enh_norm = np.clip(lum_enh / 255.0, 0.0, 1.0)

    dark_gate = dark_gate_floor + (1.0 - dark_gate_floor) * (
        orig_norm / (orig_norm + dark_pivot + 1e-6)
    ) * (1.0 + dark_pivot)
    dark_gate = np.clip(dark_gate, dark_gate_floor, 1.0)

    hi_gate = np.where(
        enh_norm <= hi_guard,
        1.0,
        np.clip((1.0 - enh_norm) / max(1.0 - hi_guard, 1e-4), 0.10, 1.0),
    )

    delta = g_guided * var_gate * dark_gate * hi_gate * detail_clean
    if detail_soft_cap > 0.0:
        delta = detail_soft_cap * np.tanh(delta / detail_soft_cap)
    # Chan vien den (negative halo undershoot) canh nguon sang manh
    neg_limit = np.where(enh_norm > 0.55, -0.35 * detail_soft_cap, -detail_soft_cap)
    delta = np.maximum(delta, neg_limit)
    return np.clip(lum_enh + delta, 0.0, 255.0)
