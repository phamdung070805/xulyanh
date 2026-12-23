# Tăng cường chất lượng ảnh thiếu sáng: `Noise-Aware 1-Level DWT-SVD + 2D-LDR + Guided Anti-Halo`

Đồ án / Bài tập lớn học phần **Xử lý ảnh** — Khoa Công nghệ thông tin, Trường Đại học Thủy Lợi (2026).

- **Nhóm thực hiện**: Nhóm 12
  - Phạm Tiến Dũng (`2351060433`)
  - Nguyễn Văn Hải (`2351060441`)
- **Giảng viên hướng dẫn**: TS. Đinh Phú Hùng
- **Bộ dữ liệu**: `LOL-v2-real` (`689` cặp ảnh Train, `100` cặp ảnh Test `600×400`)

---

## 1. Kiến trúc đề xuất (`LabFloat` trên `CIELAB L*`)

Thuật toán xử lý tất định theo pipeline 5 bước chống nhiễu & chống halo:
1. **Tiền xử lý vùng tối & Tách không gian màu (`LabFloat`)**: Chuyển RGB sang `CIELAB` độ chính xác `float64` (`rgb2lab`), trích kênh $L^*$ quy đổi `[0, 255]`, lọc song phương bảo toàn biên `bilateralFilter (5×5)` chỉ trên vùng tối ($L < 62$) và giữ lại $(a^*, b^*)$.
2. **Phân tách `1-Level 2D-DWT` (`sym4`)**: Thu dải tần thấp `LL1` và 3 dải tần cao `(LH1, HL1, HH1)`, tránh hiện tượng đốm lưới của tầng wavelet bậc 2 quanh nguồn sáng mạnh.
3. **Tăng cường `LL1` (`DWT-SVD → 2D-LDR`)**: Nâng nền sáng thích nghi qua SVD (`svd_power = 1.0` triệt hoàn toàn sọc lưới tường phẳng, `target_mean = 0.565`) rồi tối ưu phân bố 2D histogram phân lớp bằng `2D-LDR` (Lee et al., 2013), hoà trộn theo trọng số $\alpha_{\text{blend}} = 0.77$.
4. **`EdgeGate Detail Gain` & `var_gate Guided Anti-Halo`**: Lọc ngưỡng mềm ước lượng MAD trên `HH1` ($\tau = 0.88\,\hat{\sigma}_n$), khuếch đại chi tiết có mặt nạ biên (`edge_floor = 0.10`), cổng phương sai cục bộ `var_gate` (`r = 3`, `g_guided = 4.8`) ưu tiên biên thật trên nền sạch và kẹp thành phần âm (`neg_limit`) chống quầng tối quanh bóng đèn.
5. **Tái tạo `IDWT` & Phục hồi sắc độ**: Làm mượt mạnh $(a^*, b^*)$ (`0.20·orig + 0.80·Gaussian σ=1.4`), nhân bù tỷ lệ theo độ tăng sáng $L_{\text{enh}}/L_{\text{orig}}$ (có nén vùng highlight) và chuyển ngược sang RGB `uint8`.

![Kiến trúc pipeline 5 bước](results/pipeline_architecture.png)

---

## 2. Kết quả thực nghiệm trên 100 ảnh `LOL-v2-real/Test/Low`

Bộ 4 chỉ số (`MLI`, `CI`, `E`, `AG`) tính trên kênh `CIELAB L*` chuẩn hoá `[0, 1]` khớp **100%** với số liệu `Input` trên Slide 4 (`0.0500 ± 0.0314 | 0.0443 ± 0.0286 | 4.5533 ± 0.7764 | 0.0129 ± 0.0067`).

| Hạng | Phương pháp | MLI | CI | E | AG | $\bar{z}$ (6 TT) | $\bar{z}$ (Slide4-ref) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Proposed (`LabFloat 1L + EdgeGate`)** | **0.4194 ± 0.0525** | **0.2652 ± 0.0289** | **7.7645 ± 0.1151** | **0.1133 ± 0.0528** | **+1.6289** | **+2.7730** |
| 2 | AWF (Slide 4) | 0.3317 ± 0.0798 | 0.1963 ± 0.0482 | 7.2184 ± 0.4370 | 0.1052 ± 0.0424 | +0.7232 | +1.4477 |
| 3 | AGCWD (Slide 4) | 0.2259 ± 0.0706 | 0.2085 ± 0.0307 | 6.8703 ± 0.5093 | 0.0793 ± 0.0361 | +0.0686 | +0.4828 |
| 4 | CLAHE (Slide 4) | 0.1948 ± 0.0748 | 0.1273 ± 0.0452 | 6.4399 ± 0.7977 | 0.0647 ± 0.0340 | -0.6877 | -0.5685 |
| 5 | SDD (Slide 4) | 0.2425 ± 0.0695 | 0.1192 ± 0.0313 | 6.5764 ± 0.3861 | 0.0240 ± 0.0143 | -0.7780 | -0.5665 |
| 6 | RRM (Slide 4) | 0.2724 ± 0.0629 | 0.0922 ± 0.0262 | 6.2910 ± 0.3663 | 0.0207 ± 0.0138 | -0.9550 | -0.7954 |

Xem thêm báo cáo chi tiết tại [results/RESULTS_REPORT.md](results/RESULTS_REPORT.md) và kế hoạch thực hiện tại [Kehoach.md](Kehoach.md).

---

## 3. Cấu trúc thư mục & Hướng dẫn chạy

```text
├── code/
│   ├── evaluate_metrics.py   # Bộ đo chuẩn CIELAB L* (MLI, CI, E, AG, z-score ddof=0)
│   ├── dwt_svd.py            # Phân tách/tái tạo DWT đa mức & SVD thích nghi cho LL
│   ├── ldr_2d.py             # Thuật toán 2D-LDR (Lee et al., 2013) vector hóa
│   ├── detail_gain.py        # Lọc ngưỡng MAD, Detail Gain 2 mức & Guided Filter
│   ├── enhance.py            # Pipeline 5 bước & các chế độ Ablation Study
│   ├── baselines.py          # Cài đặt CLAHE & AGCWD đối chứng
│   ├── optimize_train.py     # Tối ưu siêu tham số trên Train/Low (DE + Nelder-Mead)
│   ├── best_config.json      # Bộ siêu tham số cố định
│   └── run_experiment.py     # Đánh giá 100 ảnh Test, Ablation Study & xuất biểu đồ
├── results/                  # Bảng số liệu CSV/JSON, báo cáo & hình ảnh trực quan
├── Kehoach.md
├── CuocThi_XLA_1.pdf
└── requirements.txt
```

### Cài đặt & Chạy thử nghiệm
```bash
pip install -r requirements.txt

# 1. Tăng cường nhanh 1 ảnh lẻ hoặc 1 thư mục ảnh (kèm in chỉ số nếu cần)
python code/enhance.py path/to/low_light.png -o enhanced.png --metrics
python code/enhance.py path/to/low_folder/ -o enhanced_folder/

# 2. Kiểm chứng công thức đo trên Test/Low và Test/Normal
python code/evaluate_metrics.py
# (Hoặc chỉ định đường dẫn bộ LOL-v2-real nếu để ngoài thư mục repo:)
python code/evaluate_metrics.py --data-dir /path/to/LOL-v2/Real_captured

# 3. (Tuỳ chọn) Tối ưu lại siêu tham số trên tập con Train/Low
python code/optimize_train.py

# 4. Chạy thực nghiệm chính thức trên 100 ảnh Test/Low & xuất kết quả
python code/run_experiment.py
```

> Lưu ý: Hệ thống tự động dò tìm thư mục dữ liệu theo thứ tự `--data-dir` $\rightarrow$ biến môi trường `LOLV2_DIR` $\rightarrow$ `<repo>/LOL-v2/LOL-v2/Real_captured` $\rightarrow$ `<repo>/LOL-v2/Real_captured`.
