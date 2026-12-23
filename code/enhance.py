"""
enhance.py
Pipeline lai gep 5 buoc: DWT-SVD + 2D-LDR + Noise-Aware Detail Gain
cho bai toan tang cuong anh thieu sang LOL-v2-real.
Ho tro day du cac che do Ablation:
  - 'ldr_only'        : Chi 2D-LDR
  - 'dwt_svd_only'    : Chi DWT-SVD
  - 'hybrid_no_detail': DWT-SVD + 2D-LDR (khong co Detail Gain)
  - 'full'            : Day du DWT-SVD + 2D-LDR + Detail Gain (de xuat)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
import sys
import time
from typing import Any, Dict, Literal, Optional, Tuple
import warnings

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from detail_gain import enhance_high_bands, guided_detail_boost
from dwt_svd import (
    dwt2_decompose,
    dwt2_wavedec,
    enhance_ll_svd,
    get_ll_scale,
    idwt2_reconstruct,
    idwt2_waverec,
)
from ldr_2d import enhance_2d_ldr

ColorSpace = Literal["Lab", "LabFloat", "HSV", "YCrCb", "LumRatio"]
AblationMode = Literal["ldr_only", "dwt_svd_only", "hybrid_no_detail", "full"]
FusionMode = Literal["parallel", "cascade"]


@dataclass
class EnhanceConfig:
    """Bo sieu tham so cau hinh cho pipeline DWT-SVD + 2D-LDR + Detail Gain."""

    color_space: ColorSpace = "LabFloat"
    wavelet: str = "sym4"
    dwt_levels: int = 1
    fusion_mode: FusionMode = "cascade"

    # Nhanh DWT-SVD tren LL
    gamma_svd: float = 0.30
    svd_power: float = 1.00
    target_mean: float = 0.565
    gamma_mix: float = 0.28
    xi_max: float = 10.0

    # Nhanh 2D-LDR tren LL
    alpha_ldr: float = 0.94
    lambda_ldr: float = 0.036
    u_floor: float = 3e-4
    layer_gamma: float = 0.50
    x_min_ldr: float = 0.04

    # Hoa tron SVD va 2D-LDR tren LL
    alpha_blend: float = 0.77

    # Nhanh Detail Gain tren dai tan cao (DWT 1 muc) + Guided Anti-Halo (var_gate)
    tau_noise: float = 0.88
    g_detail: float = 15.00
    g_detail_l2: float = 0.00
    dark_gate_floor: float = 0.22
    dark_pivot: float = 0.14
    hi_guard: float = 0.85
    edge_soft_cap: float = 220.0
    illum_weight: float = 0.85
    edge_floor: float = 0.10
    edge_pct: float = 68.0
    g_guided: float = 4.80
    guided_radius: int = 3
    guided_eps: float = 0.042
    guided_soft_cap: float = 28.0
    var_gate_floor: float = 0.22

    # Tien xu ly khu nhieu bao toan bien vung toi & Phuc hoi mau sac sau IDWT
    pre_denoise: float = 0.50
    bilateral_d: int = 5
    bilateral_sigma_color: float = 8.5
    color_boost: float = 0.88
    sat_cap: float = 6.50

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_luminance(rgb_u8: np.ndarray, color_space: ColorSpace) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Buoc 1: Tach kenh do sang [0, 255] float64 va luu thong tin mau goc."""
    if color_space == "LabFloat":
        # Chuyen sang khong gian CIELAB chuan float64 (khop truc tiep kenh L* cua Slide 4)
        lab = rgb2lab(rgb_u8.astype(np.float64) / 255.0)
        lum = lab[:, :, 0] * 2.55  # quy doi L* [0, 100] -> [0, 255]
        return lum, {"space": "LabFloat", "lab": lab}
    if color_space == "LumRatio":
        rgb_f = rgb_u8.astype(np.float64)
        # Do sang chuan ITU-R BT.601 o do chinh xac float64 (tranh luong tu hoa uint8)
        lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        return lum, {"space": "LumRatio", "rgb": rgb_f}
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if color_space == "Lab":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lum = lab[:, :, 0].astype(np.float64)
        return lum, {"space": "Lab", "data": lab}
    if color_space == "YCrCb":
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        lum = ycrcb[:, :, 0].astype(np.float64)
        return lum, {"space": "YCrCb", "data": ycrcb}
    # Default: HSV
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lum = hsv[:, :, 2].astype(np.float64)
    return lum, {"space": "HSV", "data": hsv}


def _reconstruct_rgb(
    lum_enh: np.ndarray,
    lum_orig: np.ndarray,
    ctx: Dict[str, Any],
    color_boost: float = 0.85,
    sat_cap: float = 3.50,
) -> np.ndarray:
    """
    Buoc 5: Phuc hoi mau sac tu nhien va xuat anh RGB uint8 an toan [0, 255].
    Khi do sang tang nhieu lan (vi du 5x-10x), kenh sac do (Cr, Cb hoac a, b)
    duoc loc nhieu nhe va khuech dai ty le theo do sang de giu mau sac tu nhien nhu GT,
    tranh bac mau (gray wash-out) hoac loang nhieu mau.
    """
    lum_u8 = np.clip(np.round(lum_enh), 0, 255).astype(np.uint8)
    space = ctx["space"]

    if space == "LabFloat":
        lab = ctx["lab"]
        a = lab[:, :, 1]
        b = lab[:, :, 2]
        # Khu nhieu sac do nhe tren a*, b* truoc khi bu ty le theo do sang L*
        a_sm = 0.20 * a + 0.80 * cv2.GaussianBlur(a, (5, 5), sigmaX=1.4)
        b_sm = 0.20 * b + 0.80 * cv2.GaussianBlur(b, (5, 5), sigmaX=1.4)
        lum_c = np.clip(lum_enh, 0.0, 255.0)
        ratio = (lum_c + 8.0) / (lum_orig + 8.0)
        hi_taper = np.clip((255.0 - lum_c) / 65.0, 0.25, 1.0)
        scale = np.clip(
            1.0 + color_boost * hi_taper * (np.maximum(ratio, 1.0) - 1.0),
            1.0,
            sat_cap,
        )
        lab_out = np.stack([lum_c / 2.55, a_sm * scale, b_sm * scale], axis=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rgb_out = np.clip(lab2rgb(lab_out) * 255.0, 0.0, 255.0)
        return np.round(rgb_out).astype(np.uint8)

    if space == "LumRatio":
        rgb_f = ctx["rgb"]
        # Ty le sac do RGB / (Y_orig + eps), loc muot nhe tren sac do de giam nhieu mau vung toi
        denom = np.maximum(lum_orig, 2.0)[:, :, None]
        chroma = rgb_f / denom
        # Loc Gaussian nhe tren khong gian sac do (khong lam mo bien do sang Y_enh)
        chroma_sm = cv2.GaussianBlur(chroma, (5, 5), sigmaX=1.0)
        chroma_clean = 0.35 * chroma + 0.65 * chroma_sm
        # Giam nhe do bao hoa o vung highlight (>205) de tranh chay mau / clipping kenh
        lum_c = np.clip(lum_enh, 0.0, 255.0)
        hi_taper = np.clip((255.0 - lum_c) / 60.0, 0.25, 1.0)[:, :, None]
        eff_boost = color_boost * hi_taper
        chroma_adj = 1.0 + eff_boost * (chroma_clean - 1.0)
        out = chroma_adj * lum_c[:, :, None]
        # Neu mot kenh vuot 255, nen mem do bao hoa ve phia lum_c thay vi cat cung gay lech mau
        max_ch = np.max(out, axis=-1, keepdims=True)
        over = max_ch > 255.0
        if np.any(over):
            diff = out - lum_c[:, :, None]
            scale_down = np.where(over, (255.0 - lum_c[:, :, None]) / np.maximum(max_ch - lum_c[:, :, None], 1e-6), 1.0)
            scale_down = np.clip(scale_down, 0.0, 1.0)
            out = lum_c[:, :, None] + diff * scale_down
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    if space == "Lab":
        lab = ctx["data"].copy()
        a_sm = cv2.GaussianBlur(lab[:, :, 1].astype(np.float64), (5, 5), 1.0)
        b_sm = cv2.GaussianBlur(lab[:, :, 2].astype(np.float64), (5, 5), 1.0)
        ratio = (lum_enh + 18.0) / (lum_orig + 18.0)
        scale = np.clip(1.0 + color_boost * (ratio - 1.0), 1.0, sat_cap)
        a_f = (a_sm - 128.0) * scale + 128.0
        b_f = (b_sm - 128.0) * scale + 128.0
        lab[:, :, 1] = np.clip(np.round(a_f), 0, 255).astype(np.uint8)
        lab[:, :, 2] = np.clip(np.round(b_f), 0, 255).astype(np.uint8)
        lab[:, :, 0] = lum_u8
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if space == "YCrCb":
        ycrcb = ctx["data"].copy()
        # Lam muot nhe kenh sac do Cr, Cb de triet nhieu mau vung toi truoc khi bu ty le
        cr_sm = cv2.bilateralFilter(ycrcb[:, :, 1], d=5, sigmaColor=16, sigmaSpace=16).astype(np.float64)
        cb_sm = cv2.bilateralFilter(ycrcb[:, :, 2], d=5, sigmaColor=16, sigmaSpace=16).astype(np.float64)
        ratio = (lum_enh + 20.0) / (lum_orig + 20.0)
        scale = np.clip(1.0 + color_boost * (ratio - 1.0), 1.0, sat_cap)
        cr = (cr_sm - 128.0) * scale + 128.0
        cb = (cb_sm - 128.0) * scale + 128.0
        ycrcb[:, :, 1] = np.clip(np.round(cr), 0, 255).astype(np.uint8)
        ycrcb[:, :, 2] = np.clip(np.round(cb), 0, 255).astype(np.uint8)
        ycrcb[:, :, 0] = lum_u8
        bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # HSV: S da la ty le tuong doi nen chi can dieu chinh nhe neu can
    hsv = ctx["data"].copy()
    hsv[:, :, 2] = lum_u8
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def enhance_image(
    rgb: np.ndarray,
    config: Optional[EnhanceConfig] = None,
    ablation: AblationMode = "full",
) -> np.ndarray:
    """
    Thuc hien tang cuong mot anh RGB uint8 theo pipeline 5 buoc.
    Ho tro che do ablation de do dong gop tung thanh phan.
    """
    cfg = config if config is not None else EnhanceConfig()

    # Buoc 1: Tach kenh do sang & khu nhieu bao toan bien vung toi (truoc khi nang sang)
    lum_orig, ctx = _extract_luminance(rgb, cfg.color_space)
    if cfg.pre_denoise > 0.0:
        d_bilat = max(3, int(cfg.bilateral_d))
        lum_bilat = cv2.bilateralFilter(
            lum_orig.astype(np.float32),
            d=d_bilat,
            sigmaColor=float(cfg.bilateral_sigma_color),
            sigmaSpace=float(d_bilat),
        ).astype(np.float64)
        # Chi lam min vung toi (lum < 62), giu nguyen hoan toan vung sang ro
        dark_mask = np.clip((62.0 - lum_orig) / 48.0, 0.0, 1.0) * float(cfg.pre_denoise)
        lum_proc = (1.0 - dark_mask) * lum_orig + dark_mask * lum_bilat
    else:
        lum_proc = lum_orig

    if ablation == "ldr_only":
        # Chay 2D-LDR doc lap tren kenh do sang khong gian goc
        lum_enh = enhance_2d_ldr(
            lum_proc,
            value_max=255.0,
            alpha_ldr=cfg.alpha_ldr,
            lambda_ldr=cfg.lambda_ldr,
            u_floor=cfg.u_floor,
            layer_gamma=cfg.layer_gamma,
            x_min=cfg.x_min_ldr,
        )
        return _reconstruct_rgb(lum_enh, lum_orig, ctx, cfg.color_boost, cfg.sat_cap)

    # Buoc 2: Phan tach 2D-DWT (1 hoac 2 muc)
    levels = max(1, int(cfg.dwt_levels))
    ll_max = 255.0 * get_ll_scale(cfg.wavelet, level=levels)
    coeffs = dwt2_wavedec(lum_proc, wavelet=cfg.wavelet, level=levels)
    ll = coeffs[0]
    bands_list = coeffs[1:]  # [(cHn, cVn, cDn), ..., (cH1, cV1, cD1)]

    # Buoc 3: Tang cuong dai tan thap nhat (LL_n)
    ll_svd = enhance_ll_svd(
        ll,
        ll_max=ll_max,
        gamma_svd=cfg.gamma_svd,
        svd_power=cfg.svd_power,
        xi_max=cfg.xi_max,
        target_mean=cfg.target_mean,
        gamma_mix=cfg.gamma_mix,
        mode="adaptive",
    )

    if ablation == "dwt_svd_only":
        ll_enh = ll_svd
        bands_out = list(bands_list)
    else:
        ldr_in = ll_svd if cfg.fusion_mode == "cascade" else ll
        ll_ldr = enhance_2d_ldr(
            ldr_in,
            value_max=ll_max,
            alpha_ldr=cfg.alpha_ldr,
            lambda_ldr=cfg.lambda_ldr,
            u_floor=cfg.u_floor,
            layer_gamma=cfg.layer_gamma,
            x_min=cfg.x_min_ldr,
        )
        ll_enh = (1.0 - cfg.alpha_blend) * ll_svd + cfg.alpha_blend * ll_ldr
        ll_enh = np.clip(ll_enh, 0.0, ll_max)

        # Buoc 4: Detail Gain 2 muc tren dai tan cao
        if ablation == "hybrid_no_detail":
            bands_out = list(bands_list)
        else:
            bands_out = []
            # Duyet tu muc tho nhat (level=levels) xuong muc min nhat (level=1)
            ll_cur_orig = ll
            ll_cur_enh = ll_enh
            cur_scale = get_ll_scale(cfg.wavelet, level=levels)

            for idx, high_bands in enumerate(bands_list):
                is_finest = idx == (len(bands_list) - 1)
                cur_g = cfg.g_detail if is_finest else cfg.g_detail_l2
                cur_tau = cfg.tau_noise if is_finest else cfg.tau_noise * 0.85
                cur_ll_max = 255.0 * cur_scale

                # Cat/khop kich thuoc neu le pixel do bien sym4
                h_b, w_b = high_bands[0].shape
                ll_o_fit = ll_cur_orig[:h_b, :w_b]
                ll_e_fit = ll_cur_enh[:h_b, :w_b]

                hb_enh = enhance_high_bands(
                    high_bands=high_bands,
                    ll_orig=ll_o_fit,
                    ll_enhanced=ll_e_fit,
                    ll_max=cur_ll_max,
                    tau_noise=cur_tau,
                    g_detail=cur_g,
                    dark_gate_floor=cfg.dark_gate_floor,
                    dark_pivot=cfg.dark_pivot,
                    hi_guard=cfg.hi_guard,
                    edge_soft_cap=cfg.edge_soft_cap,
                    illum_weight=cfg.illum_weight,
                    edge_floor=cfg.edge_floor,
                    edge_pct=cfg.edge_pct,
                )
                bands_out.append(hb_enh)

                if not is_finest:
                    # Tai tao LL muc ke tiep (cho tang min hon)
                    ll_cur_orig = idwt2_reconstruct(ll_cur_orig, high_bands, wavelet=cfg.wavelet)
                    ll_cur_enh = idwt2_reconstruct(ll_cur_enh, hb_enh, wavelet=cfg.wavelet)
                    cur_scale = cur_scale / get_ll_scale(cfg.wavelet, level=1)

    # Buoc 5: Tai tao IDWT da muc & Guided Filter Detail chong halo + phuc hoi mau sac
    lum_enh = idwt2_waverec(
        [ll_enh] + bands_out,
        wavelet=cfg.wavelet,
        target_shape=lum_orig.shape,
    )
    lum_enh = np.clip(lum_enh, 0.0, 255.0)

    if ablation == "full" and cfg.g_guided > 0.0:
        lum_enh = guided_detail_boost(
            lum_enh=lum_enh,
            lum_orig=lum_proc,
            g_guided=cfg.g_guided,
            radius=cfg.guided_radius,
            eps_rel=cfg.guided_eps,
            dark_gate_floor=cfg.dark_gate_floor,
            dark_pivot=cfg.dark_pivot,
            hi_guard=0.86,
            detail_soft_cap=cfg.guided_soft_cap,
            var_floor=cfg.var_gate_floor,
        )

    return _reconstruct_rgb(lum_enh, lum_orig, ctx, cfg.color_boost, cfg.sat_cap)


def load_config(config_path: Optional[str] = None) -> EnhanceConfig:
    """Doc cau hinh tu file JSON (mac dinh dung code/best_config.json neu ton tai)."""
    path = config_path or os.path.join(_CODE_DIR, "best_config.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return EnhanceConfig(**json.load(f))
    return EnhanceConfig()


def _main_cli() -> None:
    from evaluate_metrics import compute_image_metrics, list_image_paths, load_rgb

    parser = argparse.ArgumentParser(
        description="Tang cuong anh thieu sang bang 2-Level DWT-SVD + 2D-LDR + Guided Detail Gain."
    )
    parser.add_argument("input", help="Duong dan 1 anh dau vao hoac 1 thu muc chua anh")
    parser.add_argument("-o", "--output", default=None, help="Duong dan anh hoac thu muc dau ra")
    parser.add_argument("--config", default=None, help="File cau hinh JSON (mac dinh code/best_config.json)")
    parser.add_argument(
        "--ablation",
        choices=["full", "hybrid_no_detail", "dwt_svd_only", "ldr_only"],
        default="full",
        help="Che do pipeline / ablation (mac dinh: full)",
    )
    parser.add_argument("--metrics", action="store_true", help="In chi so MLI, CI, E, AG truoc va sau khi tang cuong")
    args = parser.parse_args()

    cfg = load_config(args.config)
    in_path = os.path.abspath(args.input)

    if os.path.isdir(in_path):
        paths = list_image_paths(in_path)
        if not paths:
            raise ValueError(f"Khong tim thay anh trong thu muc: {in_path}")
        out_dir = os.path.abspath(args.output or os.path.join(in_path, "enhanced"))
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.perf_counter()
        for p in paths:
            rgb = load_rgb(p)
            out = enhance_image(rgb, cfg, ablation=args.ablation)
            out_file = os.path.join(out_dir, os.path.basename(p))
            cv2.imwrite(out_file, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            if args.metrics:
                m_out = compute_image_metrics(out)
                print(f"{os.path.basename(p)}: MLI={m_out['MLI']:.4f} CI={m_out['CI']:.4f} E={m_out['E']:.4f} AG={m_out['AG']:.4f}")
        dt = (time.perf_counter() - t0) * 1000.0 / len(paths)
        print(f"Da xu ly {len(paths)} anh ({dt:.1f} ms/anh) -> {out_dir}")
        return

    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"Khong tim thay file dau vao: {in_path}")

    if args.output:
        out_file = os.path.abspath(args.output)
        out_parent = os.path.dirname(out_file)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
    else:
        stem, ext = os.path.splitext(in_path)
        out_file = f"{stem}_enhanced{ext or '.png'}"

    rgb = load_rgb(in_path)
    t0 = time.perf_counter()
    out = enhance_image(rgb, cfg, ablation=args.ablation)
    dt = (time.perf_counter() - t0) * 1000.0
    cv2.imwrite(out_file, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"Da xuat anh tang cuong ({dt:.1f} ms): {out_file}")
    if args.metrics:
        m_in = compute_image_metrics(rgb)
        m_out = compute_image_metrics(out)
        print(f"  Input   : MLI={m_in['MLI']:.4f} | CI={m_in['CI']:.4f} | E={m_in['E']:.4f} | AG={m_in['AG']:.4f}")
        print(f"  Enhanced: MLI={m_out['MLI']:.4f} | CI={m_out['CI']:.4f} | E={m_out['E']:.4f} | AG={m_out['AG']:.4f}")


if __name__ == "__main__":
    _main_cli()
