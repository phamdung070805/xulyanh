# Kế hoạch thực hiện đề tài: Tăng cường chất lượng ảnh thiếu sáng bằng phương pháp lai ghép `Noise-Aware 1-Level DWT-SVD + 2D-LDR + Guided Anti-Halo` trên không gian `CIELAB L*`

> Tài liệu bám sát yêu cầu cuộc thi trong [CuocThi_XLA_1.pdf](file:///g:/XLA/CuocThi_XLA_1.pdf), cấu trúc dữ liệu thực tế tại [LOL-v2/Real_captured](file:///g:/XLA/LOL-v2/LOL-v2/Real_captured) và kết quả thực nghiệm chính thức tại [RESULTS_REPORT.md](file:///g:/XLA/results/RESULTS_REPORT.md).

---

## 1. Mục tiêu và Tiêu chí đánh giá

- **Bộ dữ liệu**: `LOL-v2-real` (`689` cặp ảnh trong `Train`, `100` ảnh kiểm thử kích thước `600×400` trong `Test/Low` và `Test/Normal`).
- **4 chỉ số không tham chiếu (no-reference, tính trên kênh `CIELAB L*` chuẩn hoá `[0, 1]` khớp 100% số liệu `Input` Slide 4)**:
  1. **MLI**: Cường độ sáng trung bình — $\text{mean}(L^*/100)$.
  2. **CI**: Độ tương phản — $\text{std}(L^*/100, \text{ddof}=0)$.
  3. **E**: Entropy — Shannon Entropy trên $L^*$ lượng tử hoá 256 mức `[0..255]`.
  4. **AG**: Average Gradient — $\text{mean}(\sqrt{\Delta_x L^2 + \Delta_y L^2})$ trên $L^*/100$.
  - *(Độ lệch chuẩn `± SD` qua tập 100 ảnh dùng `ddof=1`; khi đối chiếu `Input` thu được `0.0500±0.0314 | 0.0443±0.0286 | 4.5533±0.7764 | 0.0129±0.0067` — trùng khớp từng chữ số với Bảng 1 Slide 4.)*
- **Thước đo xếp hạng**:
  $$z_m = \frac{x_m - \mu_m}{\sigma_m}, \qquad \bar{z} = \frac{1}{4}\left(z_{\text{MLI}} + z_{\text{CI}} + z_{\text{E}} + z_{\text{AG}}\right)$$
  (chuẩn hoá với độ lệch chuẩn tổng thể `ddof=0` trên tập các thuật toán so sánh, không tính `Input`).
  - Báo cáo song song cả **$\bar{z}_{\text{Slide4-ref}}$** (theo $(\mu, \sigma)$ cố định của 5 mốc Slide 4, giữ nguyên `AWF = +1.4477`) và **$\bar{z}_{\text{6-thuật toán}}$** (chuẩn hoá lại trên cả 6 thuật toán).
- **Mục tiêu & Kết quả đạt được trên 100 ảnh `Test/Low`**:
  - Vượt toàn bộ 4 baseline (`CLAHE`, `AGCWD`, `RRM`, `SDD`) và vượt mốc chuẩn `AWF` trên cả 4/4 chỉ số (hướng tới **Hạng 1 — 10 điểm**):
    - `MLI`: mục tiêu `0.41 – 0.48` $\rightarrow$ **đạt `0.4194 ± 0.0525`** (mốc `AWF`: `0.3317`, gần `GT = 0.3984`)
    - `CI`: mục tiêu `≥ 0.22` $\rightarrow$ **đạt `0.2652 ± 0.0289`** (mốc `AWF`: `0.1963`, `AGCWD`: `0.2085`)
    - `E`: mục tiêu `≥ 7.45` $\rightarrow$ **đạt `7.7645 ± 0.1151`** (mốc `AWF`: `7.2184`)
    - `AG`: cân bằng nét tự nhiên $\rightarrow$ **đạt `0.1133 ± 0.0528`** (**vượt cả `AWF = 0.1052`**, gấp ~1.4–5.5× 4 baseline còn lại, kiểm soát nhiễu `P_noise = 0.0253`)
    - $\bar{z}_{\text{6-thuật toán}} = \mathbf{+1.6289}$ (`AWF = +0.7232`); $\bar{z}_{\text{Slide4-ref}} = \mathbf{+2.7730}$ (`AWF = +1.4477`).
  - Giữ màu sắc tự nhiên theo `GT`, hạn chế nhiễu hạt vùng tối và chống viền halo trắng để thuyết phục trong phần **phản biện trực quan trước lớp**.

---

## 2. Cơ sở khoa học & Điểm cải tiến riêng của nhóm

### 2.1. Bài báo nền tảng & Tài liệu tham khảo (IEEE Xplore)
> *Lưu ý*: Các link `doi.org` có thể bị lỗi chuyển hướng hoặc yêu cầu tài khoản trường khi truy cập IEEE Xplore. Dưới đây đã gắn kèm **link tra cứu trực tiếp trên Google Scholar** (có nút tải `[PDF]` miễn phí bên phải nếu có bản mở), **link tìm trên IEEE Xplore**, **PubMed** và **GitHub mã nguồn tham khảo**; giữ nguyên mã DOI để trích dẫn trong báo cáo.

1. **DWT-SVD (nền tảng miền tần số & giá trị kỳ dị)**:
   - H. Demirel, C. Ozcinar, G. Anbarjafari (2010), *"Satellite Image Contrast Enhancement Using Discrete Wavelet Transform and Singular Value Decomposition"*, *IEEE Geoscience and Remote Sensing Letters*, vol. 7, no. 2, pp. 333–337. (DOI: `10.1109/LGRS.2009.2034873`)
   - Tra cứu PDF/tóm tắt: [Google Scholar](https://scholar.google.com/scholar?q=Satellite+Image+Contrast+Enhancement+Using+Discrete+Wavelet+Transform+and+Singular+Value+Decomposition) | [IEEE Xplore Search](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=10.1109%2FLGRS.2009.2034873)
2. **2D-LDR (nền tảng biểu đồ 2D & tối ưu độ tương phản)**:
   - C. Lee, C. Lee, C.-S. Kim (2013), *"Contrast Enhancement Based on Layered Difference Representation of 2D Histograms"*, *IEEE Transactions on Image Processing*, vol. 22, no. 12, pp. 5372–5384. (DOI: `10.1109/TIP.2013.2284059`, bản ICIP 2012: `10.1109/ICIP.2012.6467022`)
   - Tra cứu PDF/tóm tắt: [PubMed (ID: 24108715)](https://pubmed.ncbi.nlm.nih.gov/24108715/) | [Google Scholar](https://scholar.google.com/scholar?q=Contrast+Enhancement+Based+on+Layered+Difference+Representation+of+2D+Histograms) | [IEEE Xplore Search](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=10.1109%2FTIP.2013.2284059)
   - Mã nguồn Python tham khảo: [GitHub - JoshuaEbenezer/LDR](https://github.com/JoshuaEbenezer/LDR) | [GitHub - Jensen-JZ/CE_LDR](https://github.com/Jensen-JZ/CE_LDR)
3. **Tài liệu tham khảo bổ sung (khử nhiễu wavelet, Guided Filter chống halo, biến phân 2D & bộ dữ liệu)**:
   - **Ngưỡng lọc nhiễu Wavelet (tham khảo cho bước Detail Gain)**: S. G. Chang, B. Yu, M. Vetterli (2000), *"Adaptive wavelet thresholding for image denoising and compression"*, *IEEE Transactions on Image Processing*, vol. 9, no. 9, pp. 1532–1546. (DOI: `10.1109/83.862633`)
     - Tra cứu: [Google Scholar](https://scholar.google.com/scholar?q=Adaptive+wavelet+thresholding+for+image+denoising+and+compression) | [IEEE Xplore Search](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=10.1109%2F83.862633)
   - **Guided Image Filtering (tham khảo cho lớp Detail chống halo)**: K. He, J. Sun, X. Tang (2013), *"Guided Image Filtering"*, *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 35, no. 6, pp. 1397–1409. (DOI: `10.1109/TPAMI.2012.213`)
     - Tra cứu: [Google Scholar](https://scholar.google.com/scholar?q=Guided+Image+Filtering+Kaiming+He) | [IEEE Xplore Search](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=10.1109%2FTPAMI.2012.213)
   - **Biểu đồ ngữ cảnh 2D CVC (đối chiếu với LDR)**: T. Celik, T. Tjahjadi (2011), *"Contextual and Variational Contrast Enhancement"*, *IEEE Transactions on Image Processing*, vol. 20, no. 12, pp. 3431–3441. (DOI: `10.1109/TIP.2011.2157513`)
     - Tra cứu: [PubMed (ID: 21609884)](https://pubmed.ncbi.nlm.nih.gov/21609884/) | [Google Scholar](https://scholar.google.com/scholar?q=Contextual+and+Variational+Contrast+Enhancement) | [IEEE Xplore Search](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=10.1109%2FTIP.2011.2157513)
   - **Bộ dữ liệu LOL-v2-real (theo Slide 2)**: W. Yang, W. Wang, H. Huang, S. Wang, J. Liu (2021), *"Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement"*, *IEEE Transactions on Image Processing*, vol. 30, pp. 2072–2086. (DOI: `10.1109/TIP.2021.3050850`)
     - Tra cứu: [Google Scholar](https://scholar.google.com/scholar?q=Sparse+Gradient+Regularized+Deep+Retinex+Network+for+Robust+Low-Light+Image+Enhancement) | [IEEE Xplore Search](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=10.1109%2FTIP.2021.3050850)

### 2.2. Phần cải tiến riêng của nhóm (bắt buộc theo Slide 6)
- **Khắc phục nhược điểm thuật toán gốc**:
  - `DWT-SVD` thuần túy chỉ nhân tuyến tính ma trận giá trị kỳ dị $\Sigma_{LL}$, dễ làm phân bố mức xám không tối ưu (`E` chưa cao) hoặc mất cân bằng vùng sáng/tối.
  - `2D-LDR` chạy trực tiếp trên toàn ảnh không gian gốc có thể đẩy mạnh nhiễu ở vùng cực tối và chưa chủ động tách riêng thành phần cấu trúc – chi tiết.
- **Đề xuất lai ghép đa tầng có kiểm soát trên `CIELAB L*` float64**:
  1. **Nối tầng `DWT-SVD → 2D-LDR` trên dải tần thấp bậc 2 `LL2` (`sym4`)**: Làm việc trực tiếp ở độ chính xác `float64` trên kênh $L^*$ (`LabFloat`), giúp giảm `75.2%` nhiễu nền tối so với chạy `2D-LDR` đơn lẻ (`0.0412 → 0.0102`) đồng thời tăng mạnh `E` và `CI`.
  2. **Nhánh `EdgeGate Detail Gain + var_gate Guided Anti-Halo`**: Kết hợp lọc bilateral `5×5` vùng tối trước DWT, lọc ngưỡng mềm MAD trên `(LH1/HL1/HH1)` với mặt nạ biên (`edge_floor = 0.10`) và phân tách Base–Detail qua `Guided Filter` có cổng phương sai cục bộ `var_gate` (ưu tiên biên thật, giữ nền tường sạch, kẹp `neg_limit`) để đạt `AG = 0.1133` vượt cả `AWF`.
  3. **Phục hồi sắc độ $(a^*, b^*)$ & tối ưu tham số tất định trên `Train`**: Khử nhiễu màu nhẹ trên $(a^*, b^*)$, bù sắc độ tỷ lệ theo $L_{\text{enh}}/L_{\text{orig}}$ (giảm bão hòa ở vùng sáng) và tối ưu tham số trên tập `Train/Low` bằng `Differential Evolution` + `Nelder-Mead` với hàm phạt bão hòa và nhiễu.

---

## 3. Kiến trúc thuật toán đề xuất (Pipeline 5 bước)

1. **Bước 1 — Tách không gian màu (`LabFloat`)**:
   - Chuyển ảnh RGB đầu vào sang không gian `CIELAB` độ chính xác `float64` (`skimage.color.rgb2lab`), tách kênh độ sáng $L^* \in [0, 100]$ (quy đổi sang `[0, 255]`) và giữ lại cặp kênh sắc độ $(a^*, b^*)$. (Mã nguồn hỗ trợ so sánh cả `Lab`, `HSV`, `YCrCb`, `LumRatio`).
2. **Bước 2 — Tiền xử lý vùng tối & Phân tách `1-Level 2D-DWT` (`sym4`)**:
   - Lọc `bilateralFilter (5×5)` bảo toàn biên riêng trên vùng tối (`L < 62`) trước phân tách DWT 1 mức với wavelet `sym4` (`dwt2_wavedec`) thu được dải tần thấp `LL1` và tầng dải tần cao `(LH1, HL1, HH1)`, tránh đốm lưới từ tầng DWT bậc 2.
3. **Bước 3 — Tăng cường dải tần thấp `LL1` (`SVD → 2D-LDR` có hoà trộn)**:
   - **Nhánh SVD**: Phân tích $LL_1 = U \Sigma V^T$ (`svd_power = 1.0` tránh sọc lưới tường phẳng), tính hệ số tỉ lệ thích nghi $\xi$ theo phân bố mục tiêu (`target_mean = 0.565`) và hoà trộn phi tuyến (`gamma_mix`).
   - **Nhánh 2D-LDR**: Xây dựng biểu đồ 2D các cặp mức xám lân cận trên `LL_svd` để giải bài toán tối ưu phân lớp (`_solve_bounded_simplex_qp`) tạo đường cong ánh xạ đơn điệu mượt.
   - **Hòa trộn có trọng số $\alpha_{\text{blend}}$**: $LL_{1,\text{enh}} = (1 - \alpha_{\text{blend}}) LL_{\text{SVD}} + \alpha_{\text{blend}} LL_{\text{LDR}}$ (`0.77`).
4. **Bước 4 — Tăng cường chi tiết chọn biên & Guided Anti-Halo (`Detail Gain`)**:
   - Trên tầng `(LH1, HL1, HH1)`: ước lượng nhiễu $\hat{\sigma}_n = \text{median}(|HH_1|) / 0.6745$, áp dụng ngưỡng mềm $\tau_{\text{noise}} \hat{\sigma}_n$ (`0.88`), nhân khuếch đại theo tỷ lệ tăng sáng cục bộ $\times g_{\text{detail}}$ (`15.0`) có mặt nạ biên (`edge_floor = 0.10`), cổng vùng tối (`dark_gate`) và bảo vệ vùng sáng (`hi_guard`).
   - Sau tái tạo IDWT, áp dụng **Guided Filter Base–Detail Boost (`r = 3, g = 4.8`)** kết hợp cổng phương sai cục bộ `var_gate` (tập trung biên thật, giữ nền tường sạch) và kẹp thành phần âm (`neg_limit`) chống quầng tối quanh nguồn sáng.
5. **Bước 5 — Tái tạo `IDWT` & Phục hồi màu sắc**:
   - Biến đổi ngược `idwt2_waverec` thu kênh độ sáng tăng cường $L_{\text{enh}}$.
   - Làm mượt nhẹ $(a^*, b^*)$ để triệt nhiễu màu vùng tối, nhân bù tỷ lệ sắc độ theo $L_{\text{enh}} / L_{\text{orig}}$ (có giảm dần ở vùng highlight `hi_taper`), chuyển ngược qua `lab2rgb`, cắt ngưỡng an toàn `[0, 255]` và xuất ảnh `uint8`.

---

## 4. Lộ trình triển khai theo 6 giai đoạn

### Giai đoạn 1: Chuẩn bị môi trường & Bộ benchmark chuẩn — **[Đã hoàn thành]**
- Đã cài đặt đầy đủ `PyWavelets`, `opencv-python`, `scikit-image` bên cạnh `numpy`, `PIL`, `scipy`, `matplotlib`.
- Đã xây dựng [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py) tính `MLI`, `CI`, `E`, `AG` trên `CIELAB L*`, kiểm tra chéo `z-score` (`ddof=0`) và `Input` khớp từng chữ số với Slide 4 (`0.0500±0.0314 | 0.0443±0.0286 | 4.5533±0.7764 | 0.0129±0.0067`).

### Giai đoạn 2: Cài đặt độc lập các khối nền tảng — **[Đã hoàn thành]**
- [dwt_svd.py](file:///g:/XLA/code/dwt_svd.py): DWT đa mức (`haar`, `db2`, `sym4`) và SVD thích nghi trên `LL`.
- [ldr_2d.py](file:///g:/XLA/code/ldr_2d.py): 2D-LDR vector hoá (`_get_ata_stack` + FISTA trên đơn hình có cận dưới), chạy ~47 ms/ảnh 600×400 và ~15 ms trên `LL`.

### Giai đoạn 3: Tích hợp `DWT-SVD + 2D-LDR + Detail Gain` — **[Đã hoàn thành]**
- [detail_gain.py](file:///g:/XLA/code/detail_gain.py), [enhance.py](file:///g:/XLA/code/enhance.py) và [baselines.py](file:///g:/XLA/code/baselines.py) (`CLAHE`, `AGCWD`) tích hợp hoàn chỉnh pipeline 5 bước với đầy đủ 4 chế độ Ablation và xử lý 2 mức + Guided Filter chống halo.

### Giai đoạn 4: Tối ưu siêu tham số trên tập `Train` — **[Đã hoàn thành]**
- [optimize_train.py](file:///g:/XLA/code/optimize_train.py): Tuyệt đối chỉ tối ưu trên tập con `30` ảnh đa dạng độ tối của `LOL-v2-real/Train/Low` (10 `Train-opt` + 20 `Train-val` kiểm tra chéo), **không tune trên 100 ảnh `Test`**.
- Bộ tham số cố định đã lưu tại [best_config.json](file:///g:/XLA/code/best_config.json) và kiểm chứng **tất định (bit-exact deterministic)**.

### Giai đoạn 5: Đánh giá chính thức trên 100 ảnh `Test` & Nghiên cứu Ablation — **[Đã hoàn thành]**
- [run_experiment.py](file:///g:/XLA/code/run_experiment.py) đã chạy trên toàn bộ 100 ảnh `Test/Low`, xuất đầy đủ bảng số liệu, Ablation Study 4 biến thể (`2D-LDR only`, `DWT-SVD only`, `DWT-SVD + 2D-LDR`, `Proposed Full`) và hình ảnh trực quan tại:
  - Báo cáo số liệu: [RESULTS_REPORT.md](file:///g:/XLA/results/RESULTS_REPORT.md), [metrics_table.csv](file:///g:/XLA/results/metrics_table.csv), [metrics_summary.json](file:///g:/XLA/results/metrics_summary.json)
  - Hình ảnh trực quan & biểu đồ: [visual_comparison.png](file:///g:/XLA/results/visual_comparison.png), [ablation_comparison.png](file:///g:/XLA/results/ablation_comparison.png), [dark_zoom_denoising.png](file:///g:/XLA/results/dark_zoom_denoising.png), [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png).

### Giai đoạn 6: Báo cáo & Chuẩn bị phản biện trước lớp — **[Đang thực hiện]**
- Biên tập báo cáo kỹ thuật và slide thuyết trình dựa trên số liệu thực nghiệm tại [RESULTS_REPORT.md](file:///g:/XLA/results/RESULTS_REPORT.md) và 4 hình ảnh trực quan đã xuất.
- Luyện tập trả lời các câu hỏi phản biện trọng tâm ở Mục 6.

---

## 5. Phân công công việc nhóm (2 thành viên)

| Thành viên | Vai trò chính | Đầu việc cụ thể theo giai đoạn | Sản phẩm bàn giao |
| :--- | :--- | :--- | :--- |
| **Thành viên 1** | **Thuật toán miền tần số (`DWT-SVD + Guided Anti-Halo`) & Tối ưu tham số** | - Nghiên cứu `DWT-SVD` (Demirel et al., 2010), lọc ngưỡng Wavelet (Chang et al., 2000) và Guided Filter (He et al., 2013).<br>- Cài đặt tiền xử lý bilateral vùng tối + `LabFloat`, khối `1-Level DWT-SVD` xử lý `LL1`, khối `Detail Gain + Guided Anti-Halo` (`neg_limit`), và phục hồi sắc độ `(a*, b*)`.<br>- Ghép pipeline [enhance.py](file:///g:/XLA/code/enhance.py), thiết kế hàm mục tiêu có phạt bão hòa/nhiễu và chạy tối ưu trên tập `Train`.<br>- Chuẩn bị phần trình bày lý thuyết pipeline & phản biện kỹ thuật về nhiễu/tần số/chống halo. | [dwt_svd.py](file:///g:/XLA/code/dwt_svd.py), [detail_gain.py](file:///g:/XLA/code/detail_gain.py), [enhance.py](file:///g:/XLA/code/enhance.py), [optimize_train.py](file:///g:/XLA/code/optimize_train.py), [best_config.json](file:///g:/XLA/code/best_config.json). |
| **Thành viên 2** | **Thuật toán `2D-LDR`, Benchmark 4 chỉ số & Thực nghiệm đánh giá** | - Nghiên cứu `2D-LDR` (Lee et al., 2013) và đối chiếu `CVC` (Celik & Tjahjadi, 2011).<br>- Cài đặt & vector hoá `2D-LDR` ([ldr_2d.py](file:///g:/XLA/code/ldr_2d.py)) chạy trên `LL2` và cài baselines đối chứng ([baselines.py](file:///g:/XLA/code/baselines.py)).<br>- Xây dựng bộ đo chuẩn `CIELAB L*` ([evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py)) khớp 100% Slide 4 (`MLI`, `CI`, `E`, `AG`, `z-score` `ddof=0`).<br>- Chạy thực nghiệm chính thức trên 100 ảnh `Test/Low` ([run_experiment.py](file:///g:/XLA/code/run_experiment.py)), **Ablation Study**, xuất hình ảnh trực quan và biên tập báo cáo + slide bảo vệ. | [ldr_2d.py](file:///g:/XLA/code/ldr_2d.py), [baselines.py](file:///g:/XLA/code/baselines.py), [evaluate_metrics.py](file:///g:/XLA/code/evaluate_metrics.py), [run_experiment.py](file:///g:/XLA/code/run_experiment.py), [RESULTS_REPORT.md](file:///g:/XLA/results/RESULTS_REPORT.md) và các biểu đồ/ảnh. |

---

## 6. Rủi ro kỹ thuật & Phương án dự phòng phản biện

| Rủi ro / Câu hỏi phản biện dự kiến | Cách xử lý kỹ thuật & Trả lời thuyết phục |
| :--- | :--- |
| **Tăng `AG` làm khuếch đại nhiễu vùng tối & viền halo?** | Dùng tiền khử nhiễu `bilateral 5×5` vùng tối + ngưỡng mềm MAD trên `HH1`, mặt nạ `edge_floor = 0.10` + cổng phương sai cục bộ `var_gate` để tập trung biên thật, kết hợp `Guided Filter` kẹp thành phần âm `neg_limit` chống quầng đen quanh nguồn sáng; dẫn chứng bằng [dark_zoom_denoising.png](file:///g:/XLA/results/dark_zoom_denoising.png) và số liệu $P_{\text{noise}} = 0.0253$ giảm **34.8%** so với bản cũ (`0.0388`). |
| **Có phải nhóm "hack metric" bằng cách đẩy sáng quá mức?** | Chứng minh thông qua `MLI = 0.4194` gần vùng tự nhiên `GT = 0.3984`, `E = 7.7645` cao (không dồn đỉnh `255`), và tham số được cố định từ `Train` chứ không chỉnh trên `Test`. |
| **Điểm cải tiến khác gì so với ghép nối cơ học 2 bài báo?** | Phối hợp tiền khử nhiễu vùng tối với DWT 1 mức (`svd_power = 1.0` hết sọc tường): `LL1` cân bằng chiếu sáng và trải histogram (`DWT-SVD + 2D-LDR` giảm `45.3%` nhiễu nền so với `2D-LDR` trực tiếp: `0.0214 → 0.0117`); `LH1/HL1/HH1` + `EdgeGate var_gate Guided Anti-Halo` tăng `AG` gấp `2.26×` (`0.0502 → 0.1133`); phục hồi màu `LabFloat` giữ đúng sắc độ `GT`. |
| **Tại sao điểm `AWF` trong bảng 6 thuật toán lại khác Slide 4?** | Slide 4 tính `z-score` trên 5 thuật toán (`AWF = +1.4477`). Khi thêm thuật toán thứ 6 đạt điểm cao hơn vào bảng, $(\mu, \sigma)$ chung dịch chuyển nên `AWF` dịch về `+0.7232` (còn nếu giữ $(\mu, \sigma)$ cố định của 5 mốc Slide 4 thì `Proposed = +2.7730` vs `AWF = +1.4477`). Cả hai cách đều được trình bày minh bạch tại [zscore_chart.png](file:///g:/XLA/results/zscore_chart.png). |
| **Độ phức tạp thời gian có đủ nhanh không?** | Dùng DWT 2 mức + 2D Histogram rời rạc 256 mức trên `LL2` + `boxFilter` Guided Filter $\rightarrow$ độ phức tạp tuyến tính $O(H \cdot W)$, chạy trung bình **~0.31 giây/ảnh** (`600×400`) hoàn toàn trên CPU không cần GPU. |
