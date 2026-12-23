"""
dwt_svd.py
Khoi tang cuong mien tan so DWT-SVD cho dai tan thap LL.
Tham khao nen tang: Demirel, Ozcinar, Anbarjafari (IEEE GRSL, 2010),
mo rong voi he so ti le thich nghi va dieu chinh gamma/singular-value mem
de khac phuc nhược diem can bang sang/toi cua DWT-SVD thuan tuy.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pywt


def get_ll_scale(wavelet: str = "haar", level: int = 1) -> float:
    """He so bien do cua dai tan thap LL sau DWT 2D bac `level` (bang (sum(dec_lo))^(2*level))."""
    w = pywt.Wavelet(wavelet)
    s = float(np.sum(w.dec_lo))
    return max((s * s) ** level, 1e-6)


def dwt2_wavedec(
    channel: np.ndarray,
    wavelet: str = "sym4",
    level: int = 2,
    mode: str = "symmetric",
) -> List:
    """Phan tach DWT 2D da muc (tra ve [cAn, (cHn, cVn, cDn), ..., (cH1, cV1, cD1)])."""
    return pywt.wavedec2(channel.astype(np.float64), wavelet, mode=mode, level=level)


def idwt2_waverec(
    coeffs: List,
    wavelet: str = "sym4",
    mode: str = "symmetric",
    target_shape: Tuple[int, int] | None = None,
) -> np.ndarray:
    """Tai tao kenh anh 2D tu danh sach he so DWT da muc."""
    rec = pywt.waverec2(coeffs, wavelet, mode=mode)
    if target_shape is not None:
        h, w = target_shape
        rec = rec[:h, :w]
    return rec


def dwt2_decompose(
    channel: np.ndarray,
    wavelet: str = "haar",
    mode: str = "symmetric",
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Phan tach DWT 2D bac 1 cho mot kenh anh 2D."""
    cA, (cH, cV, cD) = pywt.dwt2(channel.astype(np.float64), wavelet, mode=mode)
    return cA, (cH, cV, cD)


def idwt2_reconstruct(
    ll: np.ndarray,
    high_bands: Tuple[np.ndarray, np.ndarray, np.ndarray],
    wavelet: str = "haar",
    mode: str = "symmetric",
    target_shape: Tuple[int, int] | None = None,
) -> np.ndarray:
    """Tai tao kenh anh 2D tu LL va (LH, HL, HH) bang IDWT 2D."""
    lh, hl, hh = high_bands
    rec = pywt.idwt2((ll, (lh, hl, hh)), wavelet, mode=mode)
    if target_shape is not None:
        h, w = target_shape
        rec = rec[:h, :w]
    return rec


def enhance_ll_svd(
    ll: np.ndarray,
    ll_max: float = 510.0,
    gamma_svd: float = 0.55,
    svd_power: float = 0.92,
    xi_max: float = 8.0,
    target_mean: float = 0.44,
    gamma_mix: float = 0.35,
    mode: str = "adaptive",
) -> np.ndarray:
    """
    Tang cuong dai tan thap LL bang phan tach SVD: LL = U * Sigma * V^T.

    Tham so:
    - ll_max: Gia tri tran ly thuyet cua LL (510.0 cho Haar tren anh [0, 255]).
    - gamma_svd: Gamma nen muc tham chieu de tao phan bo muc tieu cho xi.
    - svd_power: Mu nen nhe cac gia tri ky di thu cap (< 1.0 giup tang dong luc tuong phan).
    - xi_max: Gioi han he so khuech dai xi tranh chay sang cuc bo.
    - target_mean: Muc sang chuan hoa muc tieu [0, 1] dung cho che do adaptive.
    - gamma_mix: Ty le hoa tron mem voi phan bo gamma phi tuyen de nang vung cuc toi.
    - mode: 'classic' (Demirel 2010 voi GHE reference) hoac 'adaptive'.
    """
    ll_clipped = np.clip(ll, 0.0, ll_max)
    ll_norm = ll_clipped / max(ll_max, 1e-6)

    # Phan tach SVD cua LL dau vao
    U, s, Vt = np.linalg.svd(ll_clipped, full_matrices=False)
    s_max = float(s[0]) if s.size > 0 else 1.0
    if s_max < 1e-8:
        return ll_clipped.copy()

    if mode == "classic":
        # Demirel et al. (2010): tham chieu tu anh can bang histogram toan cuc
        u8 = np.clip(np.round(ll_norm * 255.0), 0, 255).astype(np.uint8)
        hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
        cdf = np.cumsum(hist) / u8.size
        ll_ref = cdf[u8] * ll_max
        _, s_ref, _ = np.linalg.svd(ll_ref, full_matrices=False)
        xi = float(s_ref[0]) / (s_max + 1e-8)
    else:
        # Adaptive SVD: ket hop phan bo gamma thich nghi theo do toi cua anh
        mean_in = float(np.mean(ll_norm))
        if mean_in > 1e-4 and target_mean > 0:
            auto_gamma = np.log(np.clip(target_mean, 0.15, 0.78)) / np.log(np.clip(mean_in, 1e-3, 0.95))
            eff_gamma = float(np.clip(0.25 * gamma_svd + 0.75 * auto_gamma, 0.18, 1.15))
        else:
            eff_gamma = float(gamma_svd)

        ll_ref = np.power(np.clip(ll_norm, 0.0, 1.0), eff_gamma) * ll_max
        _, s_ref, _ = np.linalg.svd(ll_ref, full_matrices=False)
        xi = float(s_ref[0]) / (s_max + 1e-8)

    xi = float(np.clip(xi, 0.8, xi_max))

    if svd_power < 0.999:
        s_ratio = np.clip(s / (s_max + 1e-8), 0.0, 1.0)
        s_new = xi * s_max * np.power(s_ratio, svd_power)
    else:
        s_new = xi * s

    ll_svd = np.clip((U * s_new) @ Vt, 0.0, ll_max)
    if mode != "classic" and gamma_mix > 0.0:
        ll_svd = (1.0 - gamma_mix) * ll_svd + gamma_mix * ll_ref
    return np.clip(ll_svd, 0.0, ll_max)


def run_dwt_svd(
    channel: np.ndarray,
    wavelet: str = "haar",
    gamma_svd: float = 0.55,
    svd_power: float = 0.92,
    target_mean: float = 0.44,
    gamma_mix: float = 0.35,
    mode: str = "adaptive",
) -> np.ndarray:
    """Chay doc lap khoi DWT-SVD tren mot kenh do sang [0, 255]."""
    ll_max = 255.0 * get_ll_scale(wavelet)
    ll, high_bands = dwt2_decompose(channel, wavelet=wavelet)
    ll_enh = enhance_ll_svd(
        ll,
        ll_max=ll_max,
        gamma_svd=gamma_svd,
        svd_power=svd_power,
        target_mean=target_mean,
        gamma_mix=gamma_mix,
        mode=mode,
    )
    rec = idwt2_reconstruct(ll_enh, high_bands, wavelet=wavelet, target_shape=channel.shape)
    return np.clip(rec, 0.0, 255.0)
