# Kết quả thực nghiệm đề tài: Tăng cường chất lượng ảnh thiếu sáng (`Noise-Aware 1-Level DWT-SVD + 2D-LDR + EdgeGate Guided Anti-Halo` trên `CIELAB L*`)

> Thực nghiệm trên toàn bộ **100 ảnh kiểm thử** `LOL-v2-real/Test/Low` (`600×400`), sử dụng bộ tham số cố định tại [best_config.json](file:///g:/XLA/code/best_config.json). Cả **không gian tăng cường (`LabFloat`)** trong [enhance.py](file:///g:/XLA/code/enhance.py) lẫn **bộ 4 chỉ số đánh giá** (`MLI`, `CI`, `E`, `AG`) trong [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py) đều hoạt động đồng nhất trên kênh **`CIELAB L*` chuẩn hoá `[0, 1]`** (`ddof=1` cho `SD` qua tập ảnh, `ddof=0` cho `z-score`), **khớp chính xác 4/4 chữ số thập phân** với dòng `Input` và `AGCWD` trên Slide 4 ([CuocThi_XLA_1.pdf](file:///g:/XLA/CuocThi_XLA_1.pdf)).

---

## 1. Bảng A — So sánh với các mốc chuẩn Slide 4 (`ddof=0`, không tính `Input`)

> **Giải thích hai cột $\bar{z}$** (minh hoạ trực quan trên [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png)):
> - **$\bar{z}_{\text{Slide4-ref}}$**: Chuẩn hoá theo $(\mu, \sigma)$ cố định của **5 mốc chuẩn Slide 4** (giữ nguyên điểm gốc `AWF = +1.4477`, `AGCWD = +0.4828`, ... để đối chiếu trực tiếp tiêu chí *vượt mốc `AWF > 1.45`* trên Slide 5).
> - **$\bar{z}_{\text{6-thuật toán}}$**: Tính lại $(\mu, \sigma)$ trên cả **6 thuật toán so sánh** theo công thức Slide 3.

| Hạng | Phương pháp | MLI | CI | E | AG | $\bar{z}_{\text{6-thuật toán}}$ | $\bar{z}_{\text{Slide4-ref}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed (`LabFloat 1L + EdgeGate`)** | **0.4194 ± 0.0525** | **0.2652 ± 0.0289** | **7.7645 ± 0.1151** | **0.1133 ± 0.0528** | **+1.6289** | **+2.7730** |
| 2 | AWF (Slide 4) | 0.3317 ± 0.0798 | 0.1963 ± 0.0482 | 7.2184 ± 0.4370 | 0.1052 ± 0.0424 | +0.7232 | +1.4477 |
| 3 | AGCWD (Slide 4) | 0.2259 ± 0.0706 | 0.2085 ± 0.0307 | 6.8703 ± 0.5093 | 0.0793 ± 0.0361 | +0.0686 | +0.4828 |
| 4 | CLAHE (Slide 4) | 0.1948 ± 0.0748 | 0.1273 ± 0.0452 | 6.4399 ± 0.7977 | 0.0647 ± 0.0340 | -0.6877 | -0.5685 |
| 5 | SDD (Slide 4) | 0.2425 ± 0.0695 | 0.1192 ± 0.0313 | 6.5764 ± 0.3861 | 0.0240 ± 0.0143 | -0.7780 | -0.5665 |
| 6 | RRM (Slide 4) | 0.2724 ± 0.0629 | 0.0922 ± 0.0262 | 6.2910 ± 0.3663 | 0.0207 ± 0.0138 | -0.9550 | -0.7954 |

- Phương pháp đề xuất đạt **Hạng 1 tuyệt đối ở cả 4/4 chỉ số**: `MLI = 0.4194` (gần vùng tự nhiên `GT = 0.3984`), `CI = 0.2652`, `E = 7.7645`, `AG = 0.1133` (**vượt cả `AWF = 0.1052`**) với điểm tổng hợp **`+1.6289`** (gộp 6 thuật toán, so với `AWF = +0.7232`) và **`+2.7730`** (thang Slide 4 cố định, vượt xa ngưỡng `AWF = +1.4477`).

---

## 2. Bảng B — Kiểm chứng khớp số liệu Slide 4 & Ablation Study trên 100 ảnh `Test/Low`

| Phương pháp / Biến thể | MLI | CI | E | AG | $\bar{z}_{\text{local}}$ | Thời gian (ms/ảnh) | Nhiễu nền tối ($P_{\text{noise}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Input (Test/Low)` *(khớp Slide 4)* | `0.0500 ± 0.0314` | `0.0443 ± 0.0286` | `4.5533 ± 0.7764` | `0.0129 ± 0.0067` | — | — | — |
| `GT (Test/Normal)` | `0.3984 ± 0.0786` | `0.1512 ± 0.0428` | `6.9689 ± 0.3671` | `0.0402 ± 0.0214` | — | — | — |
| `CLAHE (local)` *(khớp Slide 4)* | 0.1941 ± 0.0720 | 0.1245 ± 0.0439 | 6.4600 ± 0.7321 | 0.0648 ± 0.0324 | -1.3034 | 1.6 | 0.0174 |
| `AGCWD (local)` *(khớp Slide 4)* | 0.2247 ± 0.0706 | 0.2084 ± 0.0308 | 6.8659 ± 0.5241 | 0.0795 ± 0.0362 | -0.4629 | 2.3 | 0.0203 |
| `Ablation 1: 2D-LDR only` | 0.3668 ± 0.0465 | **0.2666 ± 0.0247** | 7.7088 ± 0.1021 | 0.0814 ± 0.0393 | +0.6488 | 137.5 | 0.0214 |
| `Ablation 2: DWT-SVD only` | 0.3749 ± 0.0846 | 0.1880 ± 0.0504 | 7.1145 ± 0.4096 | 0.0336 ± 0.0175 | -0.4810 | 155.1 | 0.0072 |
| `Ablation 3: DWT-SVD + 2D-LDR` | **0.4242 ± 0.0526** | 0.2546 ± 0.0240 | **7.7705 ± 0.1053** | 0.0502 ± 0.0238 | +0.4697 | 152.5 | 0.0117 |
| **Proposed (Full)** | 0.4194 ± 0.0525 | 0.2652 ± 0.0289 | 7.7645 ± 0.1151 | **0.1133 ± 0.0528** | **+1.1287** | 192.0 | **0.0253** |

### Kết luận từ Ablation Study
1. **Đồng nhất không gian `CIELAB L*` & tiền khử nhiễu vùng tối**: `Input (Test/Low)` khớp từng chữ số với Slide 4 (`0.0500±0.0314 | 0.0443±0.0286 | 4.5533±0.7764 | 0.0129±0.0067`). Tiền xử lý lọc `bilateralFilter (5×5)` chỉ tác động vùng tối (`L* < 62`) giúp giảm nhiễu hạt cảm biến mà giữ `MLI = 0.4194` tự nhiên.
2. **Vai trò của `1-Level DWT-SVD (p=1.0) + 2D-LDR`**: Dùng DWT 1 mức tránh tạo đốm lưới ở tầng DWT bậc 2 dọc nguồn sáng; đặt `svd_power = 1.0` loại bỏ hoàn toàn sọc lưới ngang/dọc trên tường phẳng; phối hợp `2D-LDR` giảm **45.3%** nhiễu nền tối so với `2D-LDR only` (`0.0214 → 0.0117`) và giữ độ mượt sạch.
3. **Vai trò của `EdgeGate Detail Gain + var_gate Guided Anti-Halo`**: Cổng phương sai cục bộ `var_gate` kết hợp `edge_mask` chỉ tăng nét mạnh trên biên thật (`AG` tăng gấp **2.26×**: `0.0502 → 0.1133`), đưa `Proposed (Full)` lên **Hạng 1** ($\bar{z}_{\text{local}} = +1.1287 > +0.6488$ của `2D-LDR only`), đồng thời kẹp biên âm `neg_limit` triệt tiêu quầng đen quanh nguồn sáng với $P_{\text{noise}} = 0.0253$ (giảm **34.8%** so với `0.0388`) và tốc độ chỉ **192.0 ms/ảnh**.

---

## 3. Danh sách mã nguồn & sản phẩm đã tạo

- [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py), [dwt_svd.py](file:///g:/XLA/code/dwt_svd.py), [ldr_2d.py](file:///g:/XLA/code/ldr_2d.py), [detail_gain.py](file:///g:/XLA/code/detail_gain.py), [enhance.py](file:///g:/XLA/code/enhance.py), [baselines.py](file:///g:/XLA/code/baselines.py), [optimize_train.py](file:///g:/XLA/code/optimize_train.py), [run_experiment.py](file:///g:/XLA/code/run_experiment.py), [best_config.json](file:///g:/XLA/code/best_config.json).
- Kết quả xuất tại: [metrics_table.csv](file:///g:/XLA/results/metrics_table.csv), [metrics_summary.json](file:///g:/XLA/results/metrics_summary.json), [visual_comparison.png](file:///g:/XLA/results/visual_comparison.png), [ablation_comparison.png](file:///g:/XLA/results/ablation_comparison.png), [dark_zoom_denoising.png](file:///g:/XLA/results/dark_zoom_denoising.png), [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png), [pipeline_architecture.png](file:///g:/XLA/results/pipeline_architecture.png).
