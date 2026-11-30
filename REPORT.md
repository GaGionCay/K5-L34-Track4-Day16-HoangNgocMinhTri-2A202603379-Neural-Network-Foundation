# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** 2A202603379   **Seed (in từ set_student):** 1091694979 (`seed_offset = 0` cho mọi lượt trong `runs.csv`)

## 0. Kết quả
Accuracy val của bản nộp **91.68%** (train 99.87%, macro-F1 88.93%) · Số lần chạy trong `runs.csv`: **23** (A và B mỗi lượt ghi 2 lần vì chạy lại để khôi phục output notebook bị ghi đè; cấu hình, seed và kết quả giống hệt).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Loss bước 0 = 3.76 ≈ ln 43:** mô hình lúc khởi tạo đoán đều 43 lớp, tầng đầu ra và hàm loss đúng. Phép kiểm này loại trừ lỗi nhãn, sai tầng output hay trọng số khởi tạo quá lớn.
- **Overfit một batch (16 ảnh, 200 bước):** cấu hình A chỉ giảm loss 3.77 → 1.48; cùng cấu hình nhưng chuẩn hoá đầu vào giảm 3.85 → 0.014. Vòng lặp huấn luyện, kiến trúc và lr không đổi, nên lỗi không nằm ở code huấn luyện mà ở thang đo đầu vào.
- **`feature_stats`:** mọi cột không âm, chưa căn giữa quanh 0; độ lệch chuẩn giữa các cột HOG chênh ~4.4 lần, nhóm màu có thang khác HOG.
- **B so với A (chỉ đổi `normalize=True`):** val 44.83% → **89.48%**, train 53.23% → 97.97%.

Đầu vào HOG và màu chưa chuẩn hóa đều có giá trị dương và độ lệch chuẩn chênh lệch giữa các chiều khiến hướng gradient bị nghiêng, làm bước cập nhật của SGD dao động và tiến chậm qua các epoch. Khi chuẩn hóa về quanh 0 với thang đo đồng đều (`normalize=True`), mặt phẳng hàm mất mát cân đối hơn nên mô hình học nhanh và đạt 89.48% val chỉ sau 10 epoch.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng (underfit / overfit / phân kỳ / ổn) | Vì sao |
|---|---|---|---|---|---|---|
| A | Khởi điểm | — (1×128 ReLU, SGD lr 0.01, batch 128, 10 epoch) | 20.0 | 44.83 | underfit (train 53.2%, loss còn giảm ở epoch 10) | Chưa chuẩn hóa đầu vào nên bước cập nhật chậm, chưa học hết đặc trưng trong 10 epoch. |
| B | A | `normalize=True` | 82.0 | 89.48 | ổn (gap +8.5, val_loss vẫn giảm 0.465 → 0.437) | Chuẩn hóa đầu vào giúp thang đặc trưng đồng đều quanh 0, tối ưu hiệu quả hơn hẳn. |
| C | B | `momentum` 0 → 0.9 | 90.5 | 91.03 | ổn, hội tụ ~epoch 3 (gap +9.0) | Momentum 0.9 gom hướng gradient qua các bước, giúp hội tụ nhanh và cao hơn từ sớm. |
| D | C | `lr` 0.01 → 0.1 | 85.0 | 85.35 | overfit (gap +12.8; val_loss 0.78 → 3.52) | `lr = 0.1` quá lớn cho mô hình hiện tại, làm bước nhảy vượt qua vùng tối ưu và overfit về cuối. |
| D2 | C | `lr` 0.01 → 1e-3 | 88.0 | 89.46 | ổn; gần như trùng B (89.48 / 97.97) | `lr = 1e-3` kết hợp `momentum = 0.9` cho bước hiệu dụng xấp xỉ 0.01 (tương đương B), nên kết quả gần trùng B. |
| E | C | `optimizer` → adam (lr 0.01) | 86.0 | 87.98 | overfit (gap +10.7; val_loss 1.49 → 9.64) | Adam với `lr = 0.01` chưa tinh chỉnh phù hợp khung hiện tại, khiến val_loss tăng mạnh về cuối. |
| F | C | `batch_size` 128 → 1024 | 85.0 | 90.23 | ổn nhưng chưa hội tụ (val_loss vẫn giảm, 0.387) | Batch lớn 1024 giảm số lần cập nhật mỗi epoch nên 10 epoch chưa hội tụ hoàn toàn. |
| F-lr | F | `lr` 0.01 → 0.08 | 90.0 | 91.21 | ổn, đường cong giống C | Tăng `lr = 0.08` bù cho batch lớn giúp tốc độ cập nhật tương đương C. |
| G | C | `hidden` (128,) → (512, 256) | 91.0 | 91.40 | ổn (gap +8.6) | Tăng sức chứa tầng ẩn `(512, 256)` giúp biểu diễn tốt hơn một chút nhưng chưa vượt trội rõ rệt. |
| H | G | `epochs` 10 → 20 | 91.0 | 91.47 | ổn; val_loss nhích 0.291 → 0.313 | Chạy 20 epoch làm mô hình bám sát tập train hơn trong khi val_loss bắt đầu nhích tăng. |
| M | C | `hidden` → (256,)×6, relu | 89.5 | 81.42 | overfit (gap +16.5); khởi động chậm (epoch 1 val 4.7%) | Mạng 6 lớp ẩn dư sức chứa cho tập nhỏ nên dễ học vẹt và khởi động chậm ở epoch đầu. |
| M-tanh | M | `activation` → tanh | 88.5 | 86.54 | overfit (gap +13.5) | `tanh` có tâm 0 nên học tốt hơn `sigmoid` trên mạng 6 lớp nhưng vẫn overfit. |
| M-sigmoid | M | `activation` → sigmoid | 6.0 | 4.65 | không học được; gradient biến mất (đầu/cuối = 6.45e-05) | Tích đạo hàm nhỏ qua 6 lớp làm gradient triệt tiêu gần hết ở lớp đầu. |
| M-sig1 | C | `activation` → sigmoid (1×128) | 88.0 | 91.21 | ổn (gap +7.8) | Chỉ 1 lớp ẩn nên gradient không bị nhân dồn qua nhiều tầng, vẫn giữ được độ chính xác cao. |
| I | C | `dropout` 0 → 0.3 | 91.8 | 91.52 | ổn (gap +8.5) | `dropout = 0.3` ngắt ngẫu nhiên một phần nơ-ron khi train, giảm phụ thuộc lẫn nhau giữa các đặc trưng. |
| J | I | `weight_decay` 0 → 5e-4 | 92.2 | 91.55 | ổn; đường cong gần trùng I | `weight_decay = 5e-4` phạt trọng số lớn, kết hợp `dropout` giữ mô hình gọn và ổn định. |
| K | C | `scheduler` → cosine | 91.5 | 91.03 | ổn; val phẳng 91.0–91.1 từ epoch 4 | `cosine` hạ dần `lr` về cuối nên đường cong val giữ phẳng ổn định từ epoch 4. |
| L | C | `input_noise` 0 → 0.1 | 91.5 | 91.19 | ổn (gap +8.8) | `input_noise = 0.1` tăng tính bền vững trước nhiễu đầu vào khi huấn luyện. |
| L2 | C | `label_smoothing` 0 → 0.1 | 91.4 | 91.14 | ổn; val_loss phẳng ~0.505 | `label_smoothing = 0.1` làm mềm nhãn mục tiêu, giữ `val_loss` ổn định quanh 0.505. |
| X | J | `scheduler` → cosine | 92.5 | 91.68 | ổn (gap +8.2) | Kết hợp chính quy hóa (I, J) với `cosine` scheduler giúp đạt mức val cao nhất (91.68%) và giảm gap. |
| final | X | chạy lại X, `seed_offset=0` | 91.68 | 91.68 | ổn (gap +8.2) | Chạy lại đúng cấu hình X với `seed_offset = 0` để xuất mô hình và tệp nộp bài đồng nhất. |

Dự đoán trong ±2 điểm: **16/23** lượt đạt trong khoảng ±2 điểm (sai số trung bình `+2.8` điểm do thường đoán thấp hơn thực tế; lệch lớn nhất ở `A` khi đoán `20.0%` nhưng kết quả đạt `44.83%`).

### 2b. Ba hình đã chọn để trình chiếu

1. **Underfit (`A`):** Accuracy train `53.23%` và val `44.83%` đều thấp trong khi loss vẫn giảm ở epoch 10 — do đầu vào chưa chuẩn hóa làm bước học quá chậm; sửa bằng cách bật `normalize=True` (như `B`).
2. **Overfit (`M`, `6×256` ReLU):** Train đạt `97.97%` nhưng val chỉ `81.42%` (chênh lệch lớn) — do mạng 6 lớp có nhiều tham số nhưng thiếu chính quy hóa; sửa bằng cách thu gọn kiến trúc hoặc thêm `dropout` và `weight_decay`.
3. **Mất gradient / không học được (`M-sigmoid`, `6×256` sigmoid):** Val chỉ đạt `4.65%` và tỉ số gradient lớp đầu/cuối là `6.45e-05` (không bị phân kỳ, `diverged = 0`, loss giữ hữu hạn quanh `3.58 ≈ ln 43`) — do đạo hàm sigmoid nhỏ hơn 0.25 nhân dồn qua 6 lớp làm tín hiệu tắt dần; sửa bằng cách dùng khởi tạo phù hợp, `BatchNorm`, hoặc `skip/residual connection`.

## 3. Cấu hình cuối
`{hidden: (128,), activation: relu, optimizer: sgd, lr: 0.01, momentum: 0.9, batch_size: 128, epochs: 10, normalize: True, dropout: 0.3, weight_decay: 5e-4, scheduler: cosine}` (= X, `seed_offset=0`).

Giữ nền `C` (`hidden=(128,)`, `relu`, `sgd`, `lr=0.01`, `momentum=0.9`, `batch_size=128`, `epochs=10`, `normalize=True`) vì đã đạt `91.03%` val, chạy nhanh và ổn định; thêm `dropout=0.3` (`I`) và `weight_decay=5e-4` (`J`) để giảm học thuộc tập train (`gap` giảm còn `+8.2` ở `X`), đồng thời thêm `scheduler=cosine` (`X`) để hạ dần tốc độ học về cuối chu kỳ giúp mô hình chốt nghiệm ổn định ở epoch cuối (`91.68%` val, `macro-F1 88.93%`).

- **3 lượt tốt nhất (val):** X 91.68 · J 91.55 · I 91.52
- **3 lượt tệ nhất (val):** M-sigmoid 4.65 · A 44.83 · M 81.42

**Theo từng lớp (bản nộp, val):** accuracy 91.68% · macro-F1 88.93%. Lớp yếu nhất:

| Lớp | Precision | Recall | F1 | Nhầm sang |
|---|---|---|---|---|
| 40 Roundabout mandatory | 1.00 | 0.17 | 0.29 | 42 End of no passing (>3.5 t) ×13, 10 No passing (>3.5 t) ×4 |
| 19 Dangerous curve left | 0.86 | 0.20 | 0.32 | 23 Slippery road ×17, 31 Wild animals crossing ×7 |
| 37 Go straight or left | 0.94 | 0.53 | 0.68 | 35 Ahead only ×13 |
| 34 Turn left ahead | 0.95 | 0.67 | 0.78 | 38 Keep right ×6, 9 No passing ×4 |
| 42 End of no passing (>3.5 t) | 0.68 | 0.93 | 0.79 | precision thấp vì nhận 13 ảnh của lớp 40 |

STOP (lớp 14): precision 1.00 · recall 0.989 (89/90) · F1 ≈ 0.994.

Lớp yếu nhất theo F1 là lớp 40 (`Roundabout mandatory`, F1 `0.29`, precision `1.00`, recall `0.17`), chủ yếu bị nhầm sang lớp 42 (13/30 ảnh val) và lớp 10 (4/30 ảnh val). Do tập `val` chia theo cụm 30 ảnh của từng biển vật lý nên lớp 40 chỉ có duy nhất một biển vật lý trong `val`, khiến sai sót trên cụm ảnh này làm recall giảm mạnh; ngược lại, biển STOP (lớp 14) đạt precision `1.00`, recall `0.989` (89/90 ảnh) và F1 xấp xỉ `0.994`.

## 4. Điều tôi KHÔNG chắc
Số liệu đã đo:
- **Nhiễu theo seed (cấu hình X, seed_offset 0/1/2):** 91.68 / 92.27 / 92.20 → trung bình 92.05, độ lệch chuẩn ≈ 0.32, khoảng 0.59 điểm. Mức tăng so với C: X +0.65, J +0.52, I +0.49, L +0.16, L2 +0.11, K +0.00. Chưa đo dao động seed của C.
- **Giới hạn của val:** tách theo khối 30 ảnh (một biển thật), nên lớp 40, 19, 37 mỗi lớp chỉ có 1 biển thật trong val (30 ảnh), lớp 34 có 2.
- **Chưa thử:** `onecycle`, `adamw`, dropout mạnh hơn 0.3, chính quy hoá trên mạng rộng hơn (G), khởi tạo Xavier/He hay BatchNorm cho mạng sâu.

Mức tăng `91.03%` (`C`) lên `91.68%` (`X`, `+0.65` điểm) nằm cao hơn độ lệch chuẩn theo seed (`~0.32` điểm), nhưng khoảng dao động giữa các seed (`91.68–92.27%`) cho thấy không nên kết luận chênh lệch nhỏ dưới `0.5` điểm chỉ dựa trên một seed duy nhất, nhất là khi một số lớp hiếm trong val chỉ có 1–2 biển vật lý.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
Lấy cấu hình `X` làm mốc và chỉ đổi một tham số `dropout` từ `0.3` sang `0.4` (hoặc thử `adamw` trên cùng nền `X`), dự đoán val đạt khoảng `91.8–92.0%` với khoảng cách train-val thu hẹp thêm.