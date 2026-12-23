"""
ldr_2d.py
Cai dat thuat toan 2D-LDR (Layered Difference Representation of 2D Histograms)
theo bai bao Lee, Lee, Kim (IEEE TIP, 2013) voi toi uu hoa vector hoa toc do cao.
Dung de tang cuong do tuong phan (CI) va Entropy (E) tren dai tan thap LL
hoac tren kenh do sang 2D.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.optimize import lsq_linear

_N_BINS = 256
_N_DIFF = 255
_ATA_STACK: Optional[np.ndarray] = None


def _get_ata_stack() -> np.ndarray:
    """
    Khoi tao lazy stack (255, 255, 255) cua A_l^T A_l theo dang float32.
    Chi tinh 1 lan duy nhat (~50 ms, ~63 MB RAM) de moi anh sau chay < 5 ms.
    """
    global _ATA_STACK
    if _ATA_STACK is not None:
        return _ATA_STACK

    idx = np.arange(_N_DIFF, dtype=np.int32)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    imin = np.minimum(ii, jj)
    jmax = np.maximum(ii, jj)

    stack = np.zeros((_N_DIFF, _N_DIFF, _N_DIFF), dtype=np.float32)
    for l in range(1, _N_BINS):
        hi = np.minimum(imin, _N_DIFF - l)
        lo = np.maximum(0, jmax - l + 1)
        cnt = np.maximum(0, hi - lo + 1)
        stack[l - 1] = cnt.astype(np.float32)

    _ATA_STACK = stack
    return _ATA_STACK


def compute_2d_histogram(img_u8: np.ndarray) -> np.ndarray:
    """
    Xay dung bieu do 2D h(k, l) cua cac cap pixel lan can (ngang & doc),
    voi k = min(p, q) va l = |p - q| >= 1.
    Tra ve ma tran (256, 256) trong do hang k, cot l luu so cap (k, k+l).
    """
    arr = img_u8.astype(np.int32)
    # Cap ngang
    p_h = arr[:, :-1].ravel()
    q_h = arr[:, 1:].ravel()
    # Cap doc
    p_v = arr[:-1, :].ravel()
    q_v = arr[1:, :].ravel()

    p = np.concatenate([p_h, p_v])
    q = np.concatenate([q_h, q_v])

    k = np.minimum(p, q)
    l = np.abs(p - q)
    mask = l > 0
    k = k[mask]
    l = l[mask]

    flat_idx = k * _N_BINS + l
    h2d = np.bincount(flat_idx, minlength=_N_BINS * _N_BINS).reshape(_N_BINS, _N_BINS)
    return h2d.astype(np.float64)


def _solve_bounded_simplex_qp(
    H: np.ndarray,
    b: np.ndarray,
    x_min: float = 0.05,
    total_sum: float = 255.0,
) -> np.ndarray:
    """
    Giai bai toan toi uu loi:
      min_x 0.5 * x^T H x - b^T x
      s.t.  x >= x_min, sum(x) = total_sum
    Dung Projected Gradient Descent nhanh voi Newton/Cholesky warm-start.
    """
    n = b.shape[0]
    # Duong cheo Cholesky / solve khong rang buoc lam diem khoi tao
    try:
        x_unc = np.linalg.solve(H, b)
        if np.all(x_unc >= x_min) and abs(np.sum(x_unc) - total_sum) < 1e-4:
            return x_unc
    except np.linalg.LinAlgError:
        pass

    # Dung giai thuat chieu len don hinh co can duoi x >= x_min (Water-filling / KKT)
    def project_capped_simplex(v: np.ndarray) -> np.ndarray:
        # Chieu v len {x >= x_min, sum(x) = total_sum}
        rem = total_sum - n * x_min
        u = v - x_min
        # Tim tau sao cho sum(max(u - tau, 0)) = rem
        u_sorted = np.sort(u)[::-1]
        cssv = np.cumsum(u_sorted) - rem
        ind = np.arange(1, n + 1)
        cond = u_sorted - cssv / ind > 0
        if not np.any(cond):
            return np.full(n, total_sum / n, dtype=np.float64)
        rho = ind[cond][-1]
        tau = cssv[cond][-1] / float(rho)
        return np.maximum(u - tau, 0.0) + x_min

    # Gershgorin upper bound cho step size (nhanh hon nhieu so voi eigvalsh)
    L = float(np.max(np.sum(np.abs(H), axis=1)))
    L = max(L, 1e-6)
    step = 1.0 / L

    try:
        x_init = np.linalg.solve(H, b)
        x = project_capped_simplex(x_init)
    except np.linalg.LinAlgError:
        x = np.full(n, total_sum / n, dtype=np.float64)

    y = x.copy()
    t = 1.0
    for _ in range(50):
        grad = H @ y - b
        x_next = project_capped_simplex(y - step * grad)
        if np.max(np.abs(x_next - x)) < 1e-5:
            x = x_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next

    return x


def build_ldr_lut(
    img_u8: np.ndarray,
    alpha_ldr: float = 0.65,
    lambda_ldr: float = 0.25,
    u_floor: float = 0.02,
    layer_gamma: float = 0.5,
    x_min: float = 0.05,
) -> np.ndarray:
    """
    Xay dung bang anh xa don dieu T(0..255) -> [0..255] bang 2D-LDR.

    Tham so:
    - alpha_ldr: Mu nen tan suat histogram 2D (0 = identity, 0.5..1.0 = tang tuong phan manh).
    - lambda_ldr: He so dieu chuan ve anh xa dong nhat (chong meo histogram).
    - u_floor: Nguong san tuong doi cho moi lop de tranh xep vung it pixel.
    - layer_gamma: Trong so cac lop theo tong tan suat cua lop.
    - x_min: Do doc toi thieu moi muc xam (>= 0 de giu tinh don dieu va tranh mat bac mau).
    """
    h2d = compute_2d_histogram(img_u8)
    total_pairs = float(np.sum(h2d))
    if total_pairs < 10.0:
        return np.arange(_N_BINS, dtype=np.float64)

    ata_stack = _get_ata_stack()
    weights = np.zeros(_N_DIFF, dtype=np.float64)
    b_vec = np.zeros(_N_DIFF, dtype=np.float64)

    for l in range(1, _N_BINS):
        hl = h2d[: _N_BINS - l, l]
        layer_sum = float(np.sum(hl))
        if layer_sum <= 0.0:
            continue

        # Trong so lop: chuan hoa theo l*(256-l) de cac lop can bang nhau
        norm_factor = float(l * l * (_N_BINS - l))
        w_l = ((layer_sum / total_pairs) ** layer_gamma) / max(norm_factor, 1.0)
        weights[l - 1] = w_l

        # Muc tieu sai phan trong lop l
        hl_norm = hl / layer_sum
        ml = np.power(hl_norm + u_floor, alpha_ldr)
        ml_sum = float(np.sum(ml))
        target_sum = float(l * (_N_BINS - l))
        dl = (ml / ml_sum) * target_sum

        # Tinh A_l^T * dl hieu qua bang cumsum (do A_l la ma tran tong truot do rong l)
        # (A_l^T dl)_i = sum_{k = max(0, i-l+1)}^{min(255-l, i)} dl[k]
        cs = np.concatenate([[0.0], np.cumsum(dl)])
        idx = np.arange(_N_DIFF)
        lo = np.maximum(0, idx - l + 1)
        hi = np.minimum(_N_BINS - l - 1, idx)
        at_dl = cs[hi + 1] - cs[lo]
        b_vec += w_l * at_dl

    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return np.arange(_N_BINS, dtype=np.float64)

    # Chuan hoa quy mo he so de lambda_ldr on dinh tren moi kich thuoc anh
    weights = weights / w_sum
    b_vec = b_vec / w_sum

    H = np.tensordot(weights.astype(np.float32), ata_stack, axes=(0, 0)).astype(np.float64)
    # Them rang buoc muot lambda * ||x - 1||^2
    H += lambda_ldr * np.eye(_N_DIFF, dtype=np.float64)
    b_vec += lambda_ldr * np.ones(_N_DIFF, dtype=np.float64)

    # Rang buoc tong = 255 qua he so phat mem + chieu don hinh chinh xac
    x = _solve_bounded_simplex_qp(H, b_vec, x_min=x_min, total_sum=255.0)
    lut = np.concatenate([[0.0], np.cumsum(x)])
    return np.clip(lut, 0.0, 255.0)


def enhance_2d_ldr(
    channel: np.ndarray,
    value_max: float = 255.0,
    alpha_ldr: float = 0.65,
    lambda_ldr: float = 0.25,
    u_floor: float = 0.02,
    layer_gamma: float = 0.5,
    x_min: float = 0.05,
) -> np.ndarray:
    """
    Ap dung 2D-LDR tren mang 2D co dai gia tri [0, value_max].
    Su dung noi suy tuyen tinh lien tuc tren LUT de bao toan do muot cua LL.
    """
    arr = np.clip(channel.astype(np.float64), 0.0, value_max)
    scaled = (arr / max(value_max, 1e-6)) * 255.0
    u8 = np.clip(np.round(scaled), 0, 255).astype(np.uint8)

    lut = build_ldr_lut(
        u8,
        alpha_ldr=alpha_ldr,
        lambda_ldr=lambda_ldr,
        u_floor=u_floor,
        layer_gamma=layer_gamma,
        x_min=x_min,
    )
    xp = np.arange(_N_BINS, dtype=np.float64)
    mapped = np.interp(scaled.ravel(), xp, lut).reshape(arr.shape)
    return (mapped / 255.0) * value_max
