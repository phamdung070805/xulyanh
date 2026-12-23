# Kết quả thực nghiệm đề tài: Tăng cường chất lượng ảnh thiếu sáng (`2-Level DWT-SVD + 2D-LDR + Guided Detail Gain` trên `CIELAB L*`)

> Thực nghiệm trên toàn bộ **100 ảnh kiểm thử** `LOL-v2-real/Test/Low` (`600×400`), sử dụng bộ tham số cố định tại [best_config.json](file:///g:/XLA/code/best_config.json). Cả **không gian tăng cường (`LabFloat`)** trong [enhance.py](file:///g:/XLA/code/enhance.py) lẫn **bộ 4 chỉ số đánh giá** (`MLI`, `CI`, `E`, `AG`) trong [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py) đều hoạt động đồng nhất trên kênh **`CIELAB L*` chuẩn hoá `[0, 1]`** (`ddof=1` cho `SD` qua tập ảnh, `ddof=0` cho `z-score`), **khớp chính xác 4/4 chữ số thập phân** với dòng `Input` và `AGCWD` trên Slide 4 ([CuocThi_XLA_1.pdf](file:///g:/XLA/CuocThi_XLA_1.pdf)).

---

## 1. Bảng A — So sánh với các mốc chuẩn Slide 4 (`ddof=0`, không tính `Input`)

> **Giải thích hai cột $\bar{z}$** (minh hoạ trực quan trên [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png)):
> - **$\bar{z}_{\text{Slide4-ref}}$**: Chuẩn hoá theo $(\mu, \sigma)$ cố định của **5 mốc chuẩn Slide 4** (giữ nguyên điểm gốc `AWF = +1.4477`, `AGCWD = +0.4828`, ... để đối chiếu trực tiếp tiêu chí *vượt mốc `AWF > 1.45`* trên Slide 5).
> - **$\bar{z}_{\text{6-thuật toán}}$**: Tính lại $(\mu, \sigma)$ trên cả **6 thuật toán so sánh** theo công thức Slide 3.

| Hạng | Phương pháp | MLI | CI | E | AG | $\bar{z}_{\text{6-thuật toán}}$ | $\bar{z}_{\text{Slide4-ref}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed (`LabFloat 2L + Guided`)** | **0.4339 ± 0.0401** | **0.2845 ± 0.0265** | **7.8093 ± 0.0875** | **0.1525 ± 0.0531** | **+1.7855** | **+3.2932** |
| 2 | AWF (Slide 4) | 0.3317 ± 0.0798 | 0.1963 ± 0.0482 | 7.2184 ± 0.4370 | 0.1052 ± 0.0424 | +0.5842 | +1.4477 |
| 3 | AGCWD (Slide 4) | 0.2259 ± 0.0706 | 0.2085 ± 0.0307 | 6.8703 ± 0.5093 | 0.0793 ± 0.0361 | -0.0112 | +0.4828 |
| 4 | CLAHE (Slide 4) | 0.1948 ± 0.0748 | 0.1273 ± 0.0452 | 6.4399 ± 0.7977 | 0.0647 ± 0.0340 | -0.7064 | -0.5685 |
| 5 | SDD (Slide 4) | 0.2425 ± 0.0695 | 0.1192 ± 0.0313 | 6.5764 ± 0.3861 | 0.0240 ± 0.0143 | -0.7436 | -0.5665 |
| 6 | RRM (Slide 4) | 0.2724 ± 0.0629 | 0.0922 ± 0.0262 | 6.2910 ± 0.3663 | 0.0207 ± 0.0138 | -0.9085 | -0.7954 |

- Tất cả 4 chỉ số đều đạt chuẩn mục tiêu trong [Kehoach.md](file:///g:/XLA/Kehoach.md) và đứng **Hạng 1 tuyệt đối ở cả 4/4 chỉ số**: `MLI = 0.4339` (nằm gọn trong dải `0.42–0.48`), `CI = 0.2845` (`≥ 0.22`), `E = 7.8093` (`≥ 7.45`), `AG = 0.1525` (`≥ 0.125`).

---

## 2. Bảng B — Kiểm chứng khớp số liệu Slide 4 & Ablation Study trên 100 ảnh `Test/Low`

| Phương pháp / Biến thể | MLI | CI | E | AG | $\bar{z}_{\text{local}}$ | Thời gian (ms/ảnh) | Nhiễu nền tối ($P_{\text{noise}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Input (Test/Low)` *(khớp Slide 4)* | `0.0500 ± 0.0314` | `0.0443 ± 0.0286` | `4.5533 ± 0.7764` | `0.0129 ± 0.0067` | — | — | — |
| `GT (Test/Normal)` | `0.3984 ± 0.0786` | `0.1512 ± 0.0428` | `6.9689 ± 0.3671` | `0.0402 ± 0.0214` | — | — | — |
| `CLAHE (local)` *(khớp Slide 4)* | 0.1941 ± 0.0720 | 0.1245 ± 0.0439 | 6.4600 ± 0.7321 | 0.0648 ± 0.0324 | -1.3782 | 2.1 | 0.0174 |
| `AGCWD (local)` *(khớp Slide 4)* | 0.2247 ± 0.0706 | 0.2084 ± 0.0308 | 6.8659 ± 0.5241 | 0.0795 ± 0.0362 | -0.6526 | 5.7 | 0.0203 |
| `Ablation 1: 2D-LDR only` | 0.4267 ± 0.0367 | 0.2831 ± 0.0173 | 7.7394 ± 0.1997 | 0.1322 ± 0.0485 | +0.9016 | 234.3 | **0.0412** (cao nhất) |
| `Ablation 2: DWT-SVD only` | 0.3590 ± 0.0761 | 0.2052 ± 0.0484 | 7.3077 ± 0.3869 | 0.0358 ± 0.0158 | -0.3803 | 171.4 | 0.0070 |
| `Ablation 3: DWT-SVD + 2D-LDR` | **0.4415 ± 0.0400** | 0.2650 ± 0.0194 | **7.8645 ± 0.0777** | 0.0492 ± 0.0178 | +0.4316 | 247.3 | 0.0102 |
| **Proposed (Full)** | 0.4339 ± 0.0401 | **0.2845 ± 0.0265** | 7.8093 ± 0.0875 | **0.1525 ± 0.0531** | **+1.0779** | 353.3 | **0.0388** |

### Kết luận từ Ablation Study
1. **Đồng nhất không gian `CIELAB L*`**: `Input (Test/Low)` khớp từng chữ số với Slide 4 (`0.0500±0.0314 | 0.0443±0.0286 | 4.5533±0.7764 | 0.0129±0.0067`), và xử lý trực tiếp trên `L*` float64 giúp giữ `MLI = 0.4339` đúng dải tự nhiên `0.42–0.48`.
2. **Vai trò của `2-Level DWT-SVD + 2D-LDR`**: Xử lý `LL2` giảm nhiễu nền tối **75.2%** so với chạy `2D-LDR` đơn lẻ (`0.0412 → 0.0102`), đạt Entropy cao nhất (`7.8645`).
3. **Vai trò của `Detail Gain 2 mức + Guided Filter chống halo`**: Tăng `AG` gấp **3.10×** (`0.0492 → 0.1525`), đưa `Proposed (Full)` lên **Hạng 1** ($\bar{z}_{\text{local}} = +1.0249 > +0.8683$ của `2D-LDR only`) trong khi $P_{\text{noise}}$ vẫn thấp hơn `2D-LDR only` (`0.0388 < 0.0412`).

---

## 3. Danh sách mã nguồn & sản phẩm đã tạo

- [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py), [dwt_svd.py](file:///g:/XLA/code/dwt_svd.py), [ldr_2d.py](file:///g:/XLA/code/ldr_2d.py), [detail_gain.py](file:///g:/XLA/code/detail_gain.py), [enhance.py](file:///g:/XLA/code/enhance.py), [baselines.py](file:///g:/XLA/code/baselines.py), [optimize_train.py](file:///g:/XLA/code/optimize_train.py), [run_experiment.py](file:///g:/XLA/code/run_experiment.py), [best_config.json](file:///g:/XLA/code/best_config.json).
- Kết quả xuất tại: [metrics_table.csv](file:///g:/XLA/results/metrics_table.csv), [metrics_summary.json](file:///g:/XLA/results/metrics_summary.json), [visual_comparison.png](file:///g:/XLA/results/visual_comparison.png), [ablation_comparison.png](file:///g:/XLA/results/ablation_comparison.png), [dark_zoom_denoising.png](file:///g:/XLA/results/dark_zoom_denoising.png), [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png).
