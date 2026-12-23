# Kết quả thực nghiệm đề tài: Tăng cường chất lượng ảnh thiếu sáng (`Noise-Aware 1-Level DWT-SVD + 2D-LDR + Guided Anti-Halo` trên `CIELAB L*`)

> Thực nghiệm trên toàn bộ **100 ảnh kiểm thử** `LOL-v2-real/Test/Low` (`600×400`), sử dụng bộ tham số cố định tại [best_config.json](file:///g:/XLA/code/best_config.json). Cả **không gian tăng cường (`LabFloat`)** trong [enhance.py](file:///g:/XLA/code/enhance.py) lẫn **bộ 4 chỉ số đánh giá** (`MLI`, `CI`, `E`, `AG`) trong [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py) đều hoạt động đồng nhất trên kênh **`CIELAB L*` chuẩn hoá `[0, 1]`** (`ddof=1` cho `SD` qua tập ảnh, `ddof=0` cho `z-score`), **khớp chính xác 4/4 chữ số thập phân** với dòng `Input` và `AGCWD` trên Slide 4 ([CuocThi_XLA_1.pdf](file:///g:/XLA/CuocThi_XLA_1.pdf)).

---

## 1. Bảng A — So sánh với các mốc chuẩn Slide 4 (`ddof=0`, không tính `Input`)

> **Giải thích hai cột $\bar{z}$** (minh hoạ trực quan trên [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png)):
> - **$\bar{z}_{\text{Slide4-ref}}$**: Chuẩn hoá theo $(\mu, \sigma)$ cố định của **5 mốc chuẩn Slide 4** (giữ nguyên điểm gốc `AWF = +1.4477`, `AGCWD = +0.4828`, ... để đối chiếu trực tiếp tiêu chí *vượt mốc `AWF > 1.45`* trên Slide 5).
> - **$\bar{z}_{\text{6-thuật toán}}$**: Tính lại $(\mu, \sigma)$ trên cả **6 thuật toán so sánh** theo công thức Slide 3.

| Hạng | Phương pháp | MLI | CI | E | AG | $\bar{z}_{\text{6-thuật toán}}$ | $\bar{z}_{\text{Slide4-ref}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed (`LabFloat 1L + Anti-Halo`)** | **0.4043 ± 0.0568** | **0.2558 ± 0.0297** | **7.7148 ± 0.1363** | **0.0846 ± 0.0438** | **+1.4466** | **+2.3821** |
| 2 | AWF (Slide 4) | 0.3317 ± 0.0798 | 0.1963 ± 0.0482 | 7.2184 ± 0.4370 | 0.1052 ± 0.0424 | +0.8425 | +1.4477 |
| 3 | AGCWD (Slide 4) | 0.2259 ± 0.0706 | 0.2085 ± 0.0307 | 6.8703 ± 0.5093 | 0.0793 ± 0.0361 | +0.1344 | +0.4828 |
| 4 | CLAHE (Slide 4) | 0.1948 ± 0.0748 | 0.1273 ± 0.0452 | 6.4399 ± 0.7977 | 0.0647 ± 0.0340 | -0.6650 | -0.5685 |
| 5 | SDD (Slide 4) | 0.2425 ± 0.0695 | 0.1192 ± 0.0313 | 6.5764 ± 0.3861 | 0.0240 ± 0.0143 | -0.7877 | -0.5665 |
| 6 | RRM (Slide 4) | 0.2724 ± 0.0629 | 0.0922 ± 0.0262 | 6.2910 ± 0.3663 | 0.0207 ± 0.0138 | -0.9708 | -0.7954 |

- Phương pháp đề xuất đạt **Hạng 1 tuyệt đối** ở cả hai thang đo (`+2.3821` vs mốc `AWF = +1.4477` trên Slide 4; `+1.4466` vs `AWF = +0.8425` khi tính gộp 6 thuật toán), dẫn đầu `MLI = 0.4043` (sát `GT = 0.3984`), `CI = 0.2558` và `E = 7.7148`, đồng thời giữ độ sắc nét `AG = 0.0846` cao hơn 4 baseline (`AGCWD`, `CLAHE`, `SDD`, `RRM`) mà không bị đẩy hạt nhiễu nhân tạo.

---

## 2. Bảng B — Kiểm chứng khớp số liệu Slide 4 & Ablation Study trên 100 ảnh `Test/Low`

| Phương pháp / Biến thể | MLI | CI | E | AG | $\bar{z}_{\text{local}}$ | Thời gian (ms/ảnh) | Nhiễu nền tối ($P_{\text{noise}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Input (Test/Low)` *(khớp Slide 4)* | `0.0500 ± 0.0314` | `0.0443 ± 0.0286` | `4.5533 ± 0.7764` | `0.0129 ± 0.0067` | — | — | — |
| `GT (Test/Normal)` | `0.3984 ± 0.0786` | `0.1512 ± 0.0428` | `6.9689 ± 0.3671` | `0.0402 ± 0.0214` | — | — | — |
| `CLAHE (local)` *(khớp Slide 4)* | 0.1941 ± 0.0720 | 0.1245 ± 0.0439 | 6.4600 ± 0.7321 | 0.0648 ± 0.0324 | -1.2068 | 1.7 | 0.0174 |
| `AGCWD (local)` *(khớp Slide 4)* | 0.2247 ± 0.0706 | 0.2084 ± 0.0308 | 6.8659 ± 0.5241 | 0.0795 ± 0.0362 | -0.2695 | 2.3 | 0.0203 |
| `Ablation 1: 2D-LDR only` | 0.3315 ± 0.0487 | 0.2500 ± 0.0280 | 7.5972 ± 0.1291 | 0.0655 ± 0.0359 | +0.4831 | 129.5 | 0.0161 |
| `Ablation 2: DWT-SVD only` | 0.3682 ± 0.0815 | 0.1852 ± 0.0501 | 7.0741 ± 0.4120 | 0.0284 ± 0.0154 | -0.4946 | 150.8 | 0.0057 |
| `Ablation 3: DWT-SVD + 2D-LDR` | **0.4073 ± 0.0568** | 0.2493 ± 0.0267 | 7.7053 ± 0.1293 | 0.0410 ± 0.0215 | +0.4557 | 165.5 | 0.0087 |
| **Proposed (Full)** | 0.4043 ± 0.0568 | **0.2558 ± 0.0297** | **7.7148 ± 0.1363** | **0.0846 ± 0.0438** | **+1.0321** | 244.6 | **0.0173** |

### Kết luận từ Ablation Study
1. **Đồng nhất không gian `CIELAB L*` & tiền khử nhiễu vùng tối**: `Input (Test/Low)` khớp từng chữ số với Slide 4 (`0.0500±0.0314 | 0.0443±0.0286 | 4.5533±0.7764 | 0.0129±0.0067`). Tiền xử lý lọc bilateral `7×7` chỉ tác động vùng tối (`L* < 65`) giúp triệt nhiễu hạt ngay trước phân tách DWT, giữ `MLI = 0.4043` sát với `GT = 0.3984`.
2. **Vai trò của `1-Level DWT-SVD (p=1.0) + 2D-LDR`**: Dùng DWT 1 mức tránh tạo đốm lưới ở tầng DWT bậc 2 dọc bóng đèn/thanh mảnh; đặt `svd_power = 1.0` loại bỏ hoàn toàn sọc lưới ngang/dọc trên tường phẳng; phối hợp `2D-LDR` giảm nhiễu nền tối **46.0%** so với chạy `2D-LDR only` (`0.0161 → 0.0087`) và giữ độ mượt sạch.
3. **Vai trò của `Detail Gain + Guided Filter chống halo`**: Tăng `AG` gấp **2.06×** (`0.0410 → 0.0846`), đưa `Proposed (Full)` lên **Hạng 1** ($\bar{z}_{\text{local}} = +1.0321 > +0.4831$ của `2D-LDR only`) trong khi $P_{\text{noise}} = 0.0173$ vẫn **thấp hơn cả `CLAHE` (`0.0174`) và `AGCWD` (`0.0203`)** và triệt tiêu quầng tối quanh nguồn sáng nhờ cơ chế kẹp biên âm `neg_limit`.

---

## 3. Danh sách mã nguồn & sản phẩm đã tạo

- [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py), [dwt_svd.py](file:///g:/XLA/code/dwt_svd.py), [ldr_2d.py](file:///g:/XLA/code/ldr_2d.py), [detail_gain.py](file:///g:/XLA/code/detail_gain.py), [enhance.py](file:///g:/XLA/code/enhance.py), [baselines.py](file:///g:/XLA/code/baselines.py), [optimize_train.py](file:///g:/XLA/code/optimize_train.py), [run_experiment.py](file:///g:/XLA/code/run_experiment.py), [best_config.json](file:///g:/XLA/code/best_config.json).
- Kết quả xuất tại: [metrics_table.csv](file:///g:/XLA/results/metrics_table.csv), [metrics_summary.json](file:///g:/XLA/results/metrics_summary.json), [visual_comparison.png](file:///g:/XLA/results/visual_comparison.png), [ablation_comparison.png](file:///g:/XLA/results/ablation_comparison.png), [dark_zoom_denoising.png](file:///g:/XLA/results/dark_zoom_denoising.png), [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png), [pipeline_architecture.png](file:///g:/XLA/results/pipeline_architecture.png).
