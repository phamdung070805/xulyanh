"""
run_experiment.py
Giai doan 5: Danh gia chinh thuc tren toan bo 100 anh LOL-v2-real/Test/Low,
thuc hien Ablation Study (4 bien the), so sanh voi moc chuan Slide 4 (z-score ddof=0),
xuat bang so lieu (CSV/JSON/Markdown) va cac bieu do/anh so sanh truc quan.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baselines import enhance_agcwd, enhance_clahe
from enhance import AblationMode, EnhanceConfig, enhance_image
from evaluate_metrics import (
    METRIC_NAMES,
    SLIDE4_BASELINES,
    SLIDE4_INPUT,
    compute_image_metrics,
    compute_noise_penalty,
    compute_z_against_slide4_fixed_scale,
    compute_z_scores,
    evaluate_against_slide4,
    format_summary_line,
    get_dataset_root,
    list_image_paths,
    load_rgb,
    summarize_metrics,
)

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_ROOT = get_dataset_root()
TEST_LOW_DIR = os.path.join(DEFAULT_DATA_ROOT, "Test", "Low")
TEST_NORM_DIR = os.path.join(DEFAULT_DATA_ROOT, "Test", "Normal")
CONFIG_PATH = os.path.join(CODE_DIR, "best_config.json")
RESULTS_DIR = os.path.join(os.path.dirname(CODE_DIR), "results")


def load_best_config(config_path: Optional[str] = None) -> EnhanceConfig:
    """Doc bo tham so toi uu tu best_config.json (neu co)."""
    path = config_path or CONFIG_PATH
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return EnhanceConfig(**data)
    return EnhanceConfig()


def run_method_on_dataset(
    name: str,
    fn: Callable[[np.ndarray], np.ndarray],
    low_imgs: List[np.ndarray],
) -> Tuple[Dict[str, Tuple[float, float]], List[np.ndarray], float, float]:
    """Chay mot phuong phap tren 100 anh Test va do 4 chi so + thoi gian + nhieu nen."""
    # Warmup nhe de tranh tinh chi phi khoi tao stack 1 lan
    _ = fn(low_imgs[0])

    outputs: List[np.ndarray] = []
    metrics_list: List[Dict[str, float]] = []
    noises: List[float] = []

    t0 = time.perf_counter()
    for im in low_imgs:
        out = fn(im)
        outputs.append(out)
    elapsed_ms = ((time.perf_counter() - t0) / len(low_imgs)) * 1000.0

    for im, out in zip(low_imgs, outputs):
        metrics_list.append(compute_image_metrics(out))
        noises.append(compute_noise_penalty(im, out))

    summary = summarize_metrics(metrics_list)
    mean_noise = float(np.mean(noises))
    return summary, outputs, elapsed_ms, mean_noise


def _safe_savefig(fig: plt.Figure, out_path: str, dpi: int = 180) -> None:
    """Luu hinh anh qua file tam roi doi ten de tranh loi khoa file tren Windows."""
    tmp_path = out_path + ".tmp.png"
    fig.savefig(tmp_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp_path, out_path)


def save_visual_comparison(
    low_imgs: List[np.ndarray],
    gt_imgs: List[np.ndarray],
    clahe_outs: List[np.ndarray],
    agcwd_outs: List[np.ndarray],
    proposed_outs: List[np.ndarray],
    out_path: str,
) -> None:
    """Xuat luoi anh so sanh truc quan (Input | CLAHE | AGCWD | Proposed | GT) cho 4 ca tieu bieu."""
    # Chon 4 anh dai dien theo muc do sang goc: cuc toi, toi vua, tuong phan, nhieu chi tiet
    means = np.array([float(np.mean(im)) for im in low_imgs])
    order = np.argsort(means)
    pick_indices = [
        int(order[5]),                  # cuc toi
        int(order[len(order) // 3]),    # toi vua
        int(order[2 * len(order) // 3]),# nguoc sang / nhieu chi tiet
        int(order[-6]),                 # anh sang hon trong tap test
    ]

    cols = [
        ("Input", low_imgs),
        ("CLAHE", clahe_outs),
        ("AGCWD", agcwd_outs),
        ("Proposed (Ours)", proposed_outs),
        ("GT (Normal)", gt_imgs),
    ]

    fig, axes = plt.subplots(len(pick_indices), len(cols), figsize=(18, 10.5))
    for r, idx in enumerate(pick_indices):
        for c, (title, imgs) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(imgs[idx])
            if r == 0:
                ax.set_title(title, fontsize=12, fontweight="bold")
            ax.axis("off")

    plt.tight_layout(pad=0.6)
    _safe_savefig(fig, out_path, dpi=180)


def save_ablation_visual(
    low_imgs: List[np.ndarray],
    gt_imgs: List[np.ndarray],
    ablation_outs: Dict[str, List[np.ndarray]],
    out_path: str,
) -> None:
    """Xuat anh so sanh Ablation Study tren 3 ca tieu bieu."""
    means = np.array([float(np.mean(im)) for im in low_imgs])
    order = np.argsort(means)
    pick_indices = [int(order[8]), int(order[len(order) // 2]), int(order[-10])]

    cols = [
        ("Input", low_imgs),
        ("2D-LDR only", ablation_outs["2D-LDR only"]),
        ("DWT-SVD only", ablation_outs["DWT-SVD only"]),
        ("SVD + 2D-LDR", ablation_outs["DWT-SVD + 2D-LDR"]),
        ("Full (+Detail Gain)", ablation_outs["Proposed (Full)"]),
        ("GT (Normal)", gt_imgs),
    ]

    fig, axes = plt.subplots(len(pick_indices), len(cols), figsize=(21, 8.2))
    for r, idx in enumerate(pick_indices):
        for c, (title, imgs) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(imgs[idx])
            if r == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            ax.axis("off")

    plt.tight_layout(pad=0.6)
    _safe_savefig(fig, out_path, dpi=180)


def save_dark_zoom_visual(
    low_imgs: List[np.ndarray],
    gt_imgs: List[np.ndarray],
    no_detail_outs: List[np.ndarray],
    proposed_outs: List[np.ndarray],
    out_path: str,
) -> None:
    """Xuat anh zoom vung toi de minh hoa tac dung khu nhieu + giu chi tiet cua Detail Gain."""
    means = np.array([float(np.mean(im)) for im in low_imgs])
    order = np.argsort(means)
    pick = [int(order[10]), int(order[len(order) // 3])]

    fig, axes = plt.subplots(len(pick), 4, figsize=(15, 6.2))
    titles = ["Input (Dark Crop)", "SVD + 2D-LDR (No Detail)", "Proposed (+MAD Detail Gain)", "GT (Normal)"]
    for r, idx in enumerate(pick):
        h, w, _ = low_imgs[idx].shape
        y0, x0 = h // 3, w // 3
        crops = [
            low_imgs[idx][y0 : y0 + 160, x0 : x0 + 220],
            no_detail_outs[idx][y0 : y0 + 160, x0 : x0 + 220],
            proposed_outs[idx][y0 : y0 + 160, x0 : x0 + 220],
            gt_imgs[idx][y0 : y0 + 160, x0 : x0 + 220],
        ]
        for c, crop in enumerate(crops):
            ax = axes[r, c]
            ax.imshow(crop)
            if r == 0:
                ax.set_title(titles[c], fontsize=11, fontweight="bold")
            ax.axis("off")

    plt.tight_layout(pad=0.6)
    _safe_savefig(fig, out_path, dpi=180)


def save_zscore_chart(
    z_table_6: Dict[str, Dict[str, float]],
    z_table_s4_ref: Dict[str, float],
    out_path: str,
) -> None:
    """Ve bieu do cot xep hang z_bar: (Trai) thang Slide 4 co dinh; (Phai) chuan hoa 6 thuat toan."""
    ranked = sorted(z_table_6.items(), key=lambda kv: kv[1]["z_bar"])
    names = [k for k, _ in ranked]
    vals_6 = [v["z_bar"] for _, v in ranked]
    vals_ref = [z_table_s4_ref[k] for k in names]
    colors = [
        "#0f766e" if "Proposed" in n else ("#ea580c" if n == "AWF" else "#94a3b8")
        for n in names
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
    panels = [
        (axes[0], vals_ref, "Thang Slide 4 co dinh (AWF = +1.4477, moc > 1.45)"),
        (axes[1], vals_6, "Chuan hoa lai tren ca 6 thuat toan (Slide 3)"),
    ]
    for ax, vals, title in panels:
        bars = ax.barh(names, vals, color=colors, height=0.58)
        ax.axvline(0.0, color="#334155", linewidth=0.9)
        ax.set_xlabel("z_bar (ddof=0)", fontsize=10.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for bar, val in zip(bars, vals):
            offset = 0.05 if val >= 0 else -0.05
            ha = "left" if val >= 0 else "right"
            ax.text(val + offset, bar.get_y() + bar.get_height() / 2.0, f"{val:+.4f}", va="center", ha=ha, fontsize=9.5, fontweight="bold")
        ax.set_xlim(min(vals) - 0.55, max(vals) + 0.70)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    _safe_savefig(fig, out_path, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chay thuc nghiem danh gia 100 anh LOL-v2-real Test va Ablation Study.")
    parser.add_argument("--data-dir", type=str, default=None, help="Duong dan toi thu muc Real_captured (mac dinh tu tim trong repo)")
    parser.add_argument("--low-dir", type=str, default=None, help="Duong dan truc tiep toi thu muc Test/Low")
    parser.add_argument("--norm-dir", type=str, default=None, help="Duong dan truc tiep toi thu muc Test/Normal")
    parser.add_argument("--config", type=str, default=None, help="Duong dan toi file cau hinh JSON (mac dinh code/best_config.json)")
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR, help="Thu muc luu ket qua va bieu do")
    args = parser.parse_args()

    data_root = get_dataset_root(args.data_dir)
    low_dir = args.low_dir or os.path.join(data_root, "Test", "Low")
    norm_dir = args.norm_dir or os.path.join(data_root, "Test", "Normal")
    results_dir = os.path.abspath(args.results_dir)

    os.makedirs(results_dir, exist_ok=True)
    cfg = load_best_config(args.config)
    print("=== Cau hinh dang su dung ===")
    print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))

    low_paths = list_image_paths(low_dir)
    norm_paths = list_image_paths(norm_dir)
    assert len(low_paths) > 0 and len(low_paths) == len(norm_paths), (
        f"Du lieu Test khong hop le tai {low_dir} ({len(low_paths)} anh) va {norm_dir} ({len(norm_paths)} anh)"
    )

    low_imgs = [load_rgb(p) for p in low_paths]
    gt_imgs = [load_rgb(p) for p in norm_paths]

    # Do Input va GT
    input_summary = summarize_metrics([compute_image_metrics(im) for im in low_imgs])
    gt_summary = summarize_metrics([compute_image_metrics(im) for im in gt_imgs])

    # Chay baselines local
    clahe_sum, clahe_outs, clahe_ms, clahe_ns = run_method_on_dataset("CLAHE (local)", enhance_clahe, low_imgs)
    agcwd_sum, agcwd_outs, agcwd_ms, agcwd_ns = run_method_on_dataset("AGCWD (local)", enhance_agcwd, low_imgs)

    # Chay 4 cau hinh Ablation Study
    ablation_specs: List[Tuple[str, AblationMode]] = [
        ("2D-LDR only", "ldr_only"),
        ("DWT-SVD only", "dwt_svd_only"),
        ("DWT-SVD + 2D-LDR", "hybrid_no_detail"),
        ("Proposed (Full)", "full"),
    ]
    ablation_summaries: Dict[str, Dict[str, Tuple[float, float]]] = {}
    ablation_outs: Dict[str, List[np.ndarray]] = {}
    ablation_times: Dict[str, float] = {}
    ablation_noises: Dict[str, float] = {}

    for label, mode in ablation_specs:
        summ, outs, ms, ns = run_method_on_dataset(
            label,
            lambda im, m=mode: enhance_image(im, cfg, ablation=m),
            low_imgs,
        )
        ablation_summaries[label] = summ
        ablation_outs[label] = outs
        ablation_times[label] = ms
        ablation_noises[label] = ns

    # Tinh z-score cho Proposed khi dat canh 5 moc chuan Slide 4
    prop_means = {m: ablation_summaries["Proposed (Full)"][m][0] for m in METRIC_NAMES}
    z_vs_slide4 = evaluate_against_slide4("Proposed (Ours)", prop_means)
    z_fixed_ref = compute_z_against_slide4_fixed_scale(prop_means)
    slide4_only_z = compute_z_scores({k: {m: v[m][0] for m in METRIC_NAMES} for k, v in SLIDE4_BASELINES.items()})

    # Tinh z-score cho cac phuong phap chay truc tiep tren 100 anh Test (Local + Ablation)
    local_means_table = {
        "CLAHE (local)": {m: clahe_sum[m][0] for m in METRIC_NAMES},
        "AGCWD (local)": {m: agcwd_sum[m][0] for m in METRIC_NAMES},
        "2D-LDR only": {m: ablation_summaries["2D-LDR only"][m][0] for m in METRIC_NAMES},
        "DWT-SVD only": {m: ablation_summaries["DWT-SVD only"][m][0] for m in METRIC_NAMES},
        "DWT-SVD + 2D-LDR": {m: ablation_summaries["DWT-SVD + 2D-LDR"][m][0] for m in METRIC_NAMES},
        "Proposed (Full)": prop_means,
    }
    z_local = compute_z_scores(local_means_table)

    print("\n=== Bang A: So sanh voi 5 moc chuan Slide 4 (ddof=0) ===")
    print(f"[z_bar theo thang chuan co dinh 5 moc Slide 4 (AWF=+1.4477): Proposed = {z_fixed_ref:+.4f}]")
    ranked_s4 = sorted(z_vs_slide4.items(), key=lambda kv: kv[1]["z_bar"], reverse=True)
    for rank, (name, zv) in enumerate(ranked_s4, 1):
        if name == "Proposed (Ours)":
            summ = ablation_summaries["Proposed (Full)"]
            line = format_summary_line(f"#{rank} {name}", summ, zv["z_bar"]) + f" | z_s4_ref={z_fixed_ref:+.4f}"
        else:
            summ = {m: SLIDE4_BASELINES[name][m] for m in METRIC_NAMES}
            line = format_summary_line(f"#{rank} {name} (Slide4)", summ, zv["z_bar"]) + f" | z_s4_ref={slide4_only_z[name]['z_bar']:+.4f}"
        print(line)

    print("\n=== Bang B: Ablation Study & Baselines chay truc tiep tren 100 anh Test/Low ===")
    print(format_summary_line("Input (Test/Low)", input_summary))
    print(format_summary_line("GT (Test/Normal)", gt_summary))
    for name in ("CLAHE (local)", "AGCWD (local)", "2D-LDR only", "DWT-SVD only", "DWT-SVD + 2D-LDR", "Proposed (Full)"):
        summ = clahe_sum if name == "CLAHE (local)" else (agcwd_sum if name == "AGCWD (local)" else ablation_summaries[name])
        ms = clahe_ms if name == "CLAHE (local)" else (agcwd_ms if name == "AGCWD (local)" else ablation_times[name])
        ns = clahe_ns if name == "CLAHE (local)" else (agcwd_ns if name == "AGCWD (local)" else ablation_noises[name])
        print(
            format_summary_line(name, summ, z_local[name]["z_bar"])
            + f" | {ms:.1f} ms/img | sat={summ['sat_high'][0]:.4f} | noise={ns:.4f}"
        )

    # Xuat CSV & JSON
    csv_path = os.path.join(results_dir, "metrics_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "MLI_mean", "MLI_sd", "CI_mean", "CI_sd", "E_mean", "E_sd", "AG_mean", "AG_sd", "z_bar_vs_Slide4", "z_bar_local", "ms_per_img", "sat_high", "noise_res"])
        for name in ("CLAHE (local)", "AGCWD (local)", "2D-LDR only", "DWT-SVD only", "DWT-SVD + 2D-LDR", "Proposed (Full)"):
            summ = clahe_sum if name == "CLAHE (local)" else (agcwd_sum if name == "AGCWD (local)" else ablation_summaries[name])
            ms = clahe_ms if name == "CLAHE (local)" else (agcwd_ms if name == "AGCWD (local)" else ablation_times[name])
            ns = clahe_ns if name == "CLAHE (local)" else (agcwd_ns if name == "AGCWD (local)" else ablation_noises[name])
            z_s4 = evaluate_against_slide4(name, {m: summ[m][0] for m in METRIC_NAMES})[name]["z_bar"]
            writer.writerow([
                name,
                f"{summ['MLI'][0]:.4f}", f"{summ['MLI'][1]:.4f}",
                f"{summ['CI'][0]:.4f}", f"{summ['CI'][1]:.4f}",
                f"{summ['E'][0]:.4f}", f"{summ['E'][1]:.4f}",
                f"{summ['AG'][0]:.4f}", f"{summ['AG'][1]:.4f}",
                f"{z_s4:+.4f}", f"{z_local[name]['z_bar']:+.4f}",
                f"{ms:.2f}", f"{summ['sat_high'][0]:.4f}", f"{ns:.4f}",
            ])

    json_path = os.path.join(results_dir, "metrics_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": cfg.to_dict(),
                "slide4_ranking": z_vs_slide4,
                "local_ranking": z_local,
                "ablation": {
                    k: {m: list(v[m]) for m in ("MLI", "CI", "E", "AG", "sat_high", "sat_low")}
                    for k, v in ablation_summaries.items()
                },
                "runtimes_ms": {"CLAHE": clahe_ms, "AGCWD": agcwd_ms, **ablation_times},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Xuat cac hinh anh minh hoa
    save_visual_comparison(low_imgs, gt_imgs, clahe_outs, agcwd_outs, ablation_outs["Proposed (Full)"], os.path.join(results_dir, "visual_comparison.png"))
    save_ablation_visual(low_imgs, gt_imgs, ablation_outs, os.path.join(results_dir, "ablation_comparison.png"))
    save_dark_zoom_visual(low_imgs, gt_imgs, ablation_outs["DWT-SVD + 2D-LDR"], ablation_outs["Proposed (Full)"], os.path.join(results_dir, "dark_zoom_denoising.png"))
    z_s4_ref_map = {"Proposed (Ours)": z_fixed_ref}
    for base_name in SLIDE4_BASELINES:
        z_s4_ref_map[base_name] = slide4_only_z[base_name]["z_bar"]
    save_zscore_chart(z_vs_slide4, z_s4_ref_map, os.path.join(results_dir, "zscore_chart.png"))

    print(f"\nDa xuat toan bo ket qua & bieu do vao thu muc: {results_dir}")


if __name__ == "__main__":
    main()
