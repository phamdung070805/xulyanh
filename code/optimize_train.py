"""
optimize_train.py
Giai doan 4: Toi uu sieu tham so tren tap con cua LOL-v2-real/Train (khong cham vao Test).
Toi uu cho kien truc nang cap:
  DWT 2 muc (sym4) + DWT-SVD + 2D-LDR + Detail Gain 2 muc + Guided Filter chong halo + LumRatio.
Su dung Differential Evolution + Nelder-Mead polish voi ham muc tieu:
  L = z_bar_est - beta_sat * P_sat - beta_noise * P_noise - P_mli_bound
Dong thoi kiem tra tinh tat dinh (deterministic).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import differential_evolution, minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enhance import EnhanceConfig, enhance_image
from evaluate_metrics import (
    METRIC_NAMES,
    compute_image_metrics,
    compute_noise_penalty,
    estimate_z_bar_fixed_baselines,
    format_summary_line,
    get_dataset_root,
    list_image_paths,
    load_rgb,
    summarize_metrics,
)

TRAIN_LOW_DIR = os.path.join(get_dataset_root(), "Train", "Low")
CONFIG_OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_config.json")


def select_diverse_train_subset(folder: str, n_images: int = 30) -> List[np.ndarray]:
    """
    Chon tap con da dang do sang tu Train/Low (chia theo quantile do sang mean)
    de dai dien cho anh cuc toi, toi vua, va nguoc sang/nhieu chi tiet.
    """
    paths = list_image_paths(folder)
    step = max(len(paths) // 120, 1)
    candidates = paths[::step][:120]
    scored = []
    for p in candidates:
        im = load_rgb(p)
        scored.append((float(np.mean(im)) / 255.0, im))
    scored.sort(key=lambda x: x[0])

    idxs = np.linspace(0, len(scored) - 1, n_images, dtype=int)
    return [scored[i][1] for i in idxs]


def build_config_from_vector(
    vec: np.ndarray,
    color_space: str = "LabFloat",
    wavelet: str = "sym4",
) -> EnhanceConfig:
    """Anh xa vector tham so lien tuc thanh EnhanceConfig (DWT 1 muc EdgeGate + var_gate Anti-Halo)."""
    (
        alpha_blend,
        gamma_svd,
        target_mean,
        alpha_ldr,
        lambda_ldr,
        g_detail,
        g_detail_l2,
        g_guided,
        tau_noise,
    ) = [float(v) for v in vec]

    return EnhanceConfig(
        color_space=color_space,  # type: ignore[arg-type]
        wavelet=wavelet,
        dwt_levels=1,
        fusion_mode="cascade",
        gamma_svd=gamma_svd,
        svd_power=1.00,
        target_mean=target_mean,
        gamma_mix=0.28,
        xi_max=10.0,
        alpha_ldr=alpha_ldr,
        lambda_ldr=lambda_ldr,
        u_floor=3e-4,
        layer_gamma=0.50,
        x_min_ldr=0.04,
        alpha_blend=alpha_blend,
        tau_noise=tau_noise,
        g_detail=g_detail,
        g_detail_l2=0.0,
        dark_gate_floor=0.22,
        dark_pivot=0.14,
        hi_guard=0.85,
        edge_soft_cap=220.0,
        illum_weight=0.85,
        edge_floor=0.10,
        edge_pct=68.0,
        g_guided=g_guided,
        guided_radius=3,
        guided_eps=0.042,
        guided_soft_cap=28.0,
        var_gate_floor=0.22,
        pre_denoise=0.50,
        bilateral_d=5,
        bilateral_sigma_color=8.5,
        color_boost=0.88,
        sat_cap=6.50,
    )


def evaluate_config_on_subset(
    cfg: EnhanceConfig,
    imgs: List[np.ndarray],
    beta_sat: float = 10.0,
    beta_noise: float = 10.0,
) -> Tuple[float, Dict[str, Tuple[float, float]], float, float, float]:
    """
    Danh gia cau hinh tren tap con Train va tinh ham muc tieu L (cang lon cang tot):
      L = z_bar_est - beta_sat * P_sat - beta_noise * P_noise - P_mli_bound
    """
    mets = []
    noises = []
    for im in imgs:
        out = enhance_image(im, cfg)
        mets.append(compute_image_metrics(out))
        noises.append(compute_noise_penalty(im, out))

    summ = summarize_metrics(mets)
    means = {m: summ[m][0] for m in METRIC_NAMES}
    z_bar = estimate_z_bar_fixed_baselines(means)

    # Phat bao hoa khi ty le cham tran > 4.0% hoac cham day > 2%
    p_sat = max(0.0, summ["sat_high"][0] - 0.040) + 0.5 * max(0.0, summ["sat_low"][0] - 0.02)
    # Phat nhieu vung nen toi khi residual vuot nguong sach 0.020
    mean_noise = float(np.mean(noises))
    p_noise = max(0.0, mean_noise - 0.020)

    # Giu MLI trong dai tu nhien [0.42, 0.485] tranh hack metric bang cach day sang qua muc
    mli = means["MLI"]
    p_mli = 0.0
    if mli < 0.42:
        p_mli = 4.0 * (0.42 - mli)
    elif mli > 0.485:
        p_mli = 6.0 * (mli - 0.485)

    loss_score = z_bar - beta_sat * p_sat - beta_noise * p_noise - p_mli
    return loss_score, summ, z_bar, summ["sat_high"][0], mean_noise


def run_optimization(
    train_dir: Optional[str] = None,
    out_config_path: Optional[str] = None,
) -> None:
    target_train_dir = train_dir or TRAIN_LOW_DIR
    target_out_cfg = out_config_path or CONFIG_OUT_PATH

    print(f"Dang tai 30 anh dai dien tu {target_train_dir}...")
    train_imgs = select_diverse_train_subset(target_train_dir, n_images=30)

    chosen_cs, chosen_wv = "LabFloat", "sym4"
    print(f"Toi uu pipeline nang cap 2-level DWT + Guided Anti-Halo ({chosen_cs}, {chosen_wv})")

    opt_imgs = train_imgs[::3]  # 10 anh dai dien trai deu tu toi den sang
    val_imgs = [im for i, im in enumerate(train_imgs) if i % 3 != 0]  # 20 anh con lai de cross-check

    bounds = [
        (0.35, 0.78),   # alpha_blend
        (0.25, 0.60),   # gamma_svd
        (0.45, 0.58),   # target_mean (chinh nhe len de MLI dat 0.44-0.47)
        (0.70, 1.00),   # alpha_ldr
        (0.01, 0.08),   # lambda_ldr
        (6.0, 16.0),    # g_detail (level 1)
        (3.0, 9.0),     # g_detail_l2 (level 2)
        (1.2, 4.0),     # g_guided (anti-halo detail boost)
        (0.55, 1.25),   # tau_noise
    ]

    def objective(vec: np.ndarray) -> float:
        cfg = build_config_from_vector(vec, color_space=chosen_cs, wavelet=chosen_wv)
        score, _, _, _, _ = evaluate_config_on_subset(cfg, opt_imgs)
        return -score

    print("\n=== Chay Differential Evolution (seed=42) tren 10 anh Train-opt ===")
    t0 = time.perf_counter()
    res_de = differential_evolution(
        objective,
        bounds=bounds,
        seed=42,
        maxiter=6,
        popsize=3,
        tol=1e-3,
        polish=False,
    )
    print(f"DE hoan tat sau {time.perf_counter() - t0:.1f}s, best obj={-res_de.fun:+.4f}")

    res_nm = minimize(
        objective,
        x0=res_de.x,
        method="Nelder-Mead",
        options={"maxiter": 25, "xatol": 1e-3, "fatol": 1e-3},
    )
    best_vec = np.clip(res_nm.x, [b[0] for b in bounds], [b[1] for b in bounds])
    best_cfg = build_config_from_vector(best_vec, color_space=chosen_cs, wavelet=chosen_wv)

    _, summ_opt, zb_opt, sat_opt, ns_opt = evaluate_config_on_subset(best_cfg, opt_imgs)
    _, summ_val, zb_val, sat_val, ns_val = evaluate_config_on_subset(best_cfg, val_imgs)
    print("\n=== Ket qua toi uu tren Train ===")
    print(format_summary_line("Train-opt (10 anh)", summ_opt, zb_opt) + f" | sat={sat_opt:.4f} | noise={ns_opt:.4f}")
    print(format_summary_line("Train-val (20 anh)", summ_val, zb_val) + f" | sat={sat_val:.4f} | noise={ns_val:.4f}")

    out1 = enhance_image(train_imgs[0], best_cfg)
    out2 = enhance_image(train_imgs[0], best_cfg)
    assert np.array_equal(out1, out2), "Loi: Thuat toan khong tat dinh!"
    print("Kiem chung tat dinh (deterministic): PASS (bit-exact)")

    with open(target_out_cfg, "w", encoding="utf-8") as f:
        json.dump(best_cfg.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"Da luu bo tham so toi uu tai: {target_out_cfg}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Toi uu sieu tham so tren tap con LOL-v2-real/Train/Low.")
    parser.add_argument("--data-dir", type=str, default=None, help="Duong dan toi thu muc Real_captured (mac dinh tu tim trong repo)")
    parser.add_argument("--train-dir", type=str, default=None, help="Duong dan truc tiep toi thu muc Train/Low")
    parser.add_argument("--out-config", type=str, default=CONFIG_OUT_PATH, help="Duong dan luu file JSON cau hinh toi uu")
    args = parser.parse_args()

    resolved_train_dir = args.train_dir or os.path.join(get_dataset_root(args.data_dir), "Train", "Low")
    run_optimization(train_dir=resolved_train_dir, out_config_path=args.out_config)
