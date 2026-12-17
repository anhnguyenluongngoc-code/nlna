# Báo cáo bài tập Buổi 8: AI hoạt động như thế nào?

**Nội dung:** Phân loại hoa Iris bằng k-NN và MLP; so sánh hệ chuyên gia, học máy và học sâu.
**Mã nguồn:** `code/15_iris_compare.py` (chạy từ thư mục gốc: `python code/15_iris_compare.py`)

## 1. Thiết lập thí nghiệm

- Dữ liệu: `data/iris.csv`, 150 mẫu, 4 đặc trưng (dài/rộng đài hoa, dài/rộng cánh hoa), 3 lớp (setosa, versicolor, virginica).
- Chia dữ liệu: 70% huấn luyện (105 mẫu) / 30% kiểm tra (45 mẫu), `random_state=42`, `stratify=y` (mỗi lớp 15 mẫu kiểm tra).
- **k-NN:** cài đặt từ đầu bằng NumPy, khoảng cách Euclid, k = 5, bỏ phiếu đa số.
- **MLP:** `MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)`. Đặc trưng được chuẩn hóa bằng `StandardScaler` chỉ học tham số trên tập huấn luyện (tránh rò rỉ dữ liệu).

## 2. Kết quả

| Mô hình | Accuracy (tập kiểm tra) | Số mẫu đúng | Accuracy kiểm tra chéo 5 phần |
|---|---|---|---|
| k-NN (k = 5) | **0,978** | 44/45 | 0,960 ± 0,025 |
| MLP (16, 8) | 0,956 | 43/45 | 0,967 ± 0,030 |

Ma trận nhầm lẫn (hàng = thực tế, cột = dự đoán; thứ tự setosa, versicolor, virginica):

| k-NN | | | | MLP | | |
|---|---|---|---|---|---|---|
| 15 | 0 | 0 | | 15 | 0 | 0 |
| 0 | 15 | 0 | | 0 | 15 | 0 |
| 0 | 1 | 14 | | 0 | 2 | 13 |

### Nhận xét

- Cả hai mô hình đều phân loại đúng hoàn toàn setosa. Lỗi chỉ xảy ra giữa versicolor và virginica, hai loài có số đo cánh hoa gần nhau (xem minh họa k-NN ở slide 27).
- Trên tập kiểm tra, k-NN nhỉnh hơn MLP đúng 1 mẫu (0,978 so với 0,956). Với tập kiểm tra chỉ 45 mẫu, chênh lệch 1 mẫu tương đương khoảng 2,2 điểm phần trăm và **không đủ để kết luận** mô hình nào tốt hơn.
- Kiểm tra chéo 5 phần cho kết quả đảo chiều (MLP 0,967 so với k-NN 0,960), và độ lệch chuẩn (khoảng 0,03) lớn hơn chênh lệch giữa hai mô hình. Kết luận hợp lý: **hai mô hình có hiệu năng tương đương trên Iris**.
- Iris nhỏ, ít chiều, các lớp gần như tách được. Vì vậy mô hình đơn giản như k-NN đã đủ tốt, và mạng nơ-ron không có lợi thế rõ rệt. Điều này phù hợp với nguyên tắc ở slide 76: không mặc định phương pháp phức tạp hơn thì phù hợp hơn.
- Kết quả trùng với kết quả trên slide (0,978 và 0,956); có thể lệch nhẹ nếu khác phiên bản thư viện.

## 3. Trả lời câu hỏi thảo luận

### Câu 1. Khi nào nên dùng hệ chuyên gia thay vì học máy?

Nên dùng hệ chuyên gia khi:

1. **Tri thức rõ ràng, ổn định, phạm vi hẹp:** chuyên gia có thể diễn đạt thành luật NẾU–THÌ (ví dụ cấu hình máy tính, tư vấn thuế, chẩn đoán lỗi thiết bị, MYCIN).
2. **Có ít hoặc không có dữ liệu gán nhãn:** hệ chuyên gia lấy tri thức từ chuyên gia, không từ dữ liệu.
3. **Cần giải thích được và kiểm soát hành vi:** hệ chỉ ra luật nào dẫn đến kết luận, nên dễ kiểm toán. Điều này quan trọng khi hậu quả sai lớn (y tế, pháp lý, tài chính).

Ngược lại, khi luật quá nhiều khó bảo trì, tri thức thay đổi thường xuyên (phải sửa luật thủ công), hoặc dữ liệu là ảnh, tiếng nói, ngôn ngữ tự do (khó viết thành luật) thì học máy phù hợp hơn.

### Câu 2. Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?

**Về dữ liệu:**

- Mạng sâu có hàng triệu đến hàng tỷ tham số (trọng số) cần học. Ít dữ liệu thì mạng dễ **quá khớp**: nhớ dữ liệu huấn luyện nhưng kém trên dữ liệu mới. Minh chứng trong bài: ở slide 66, MLP nhận dạng chữ số đạt Train 1,0 nhưng Test 0,976; ở slide 73, mạng (100, 100) trên dữ liệu nhiễu cao có train 0,906 so với test 0,850.
- Học sâu tự học biểu diễn đặc trưng từ dữ liệu thô (cạnh → nét → bộ phận → đối tượng), nên cần nhiều ví dụ đa dạng để các lớp học được đặc trưng tổng quát.

**Về tính toán:**

- Huấn luyện lặp đi lặp lại nhiều epoch: lan truyền tới, tính mất mát, lan truyền ngược và hạ gradient trên rất nhiều trọng số.
- Phần lớn phép tính là nhân ma trận, rất hợp với xử lý song song trên **GPU/TPU**, giúp rút ngắn thời gian huấn luyện và suy luận.

Đổi lại là chi phí, điện năng và khó giải thích. Trong khi đó, với dữ liệu nhỏ như Iris, k-NN hoặc cây quyết định đã đạt kết quả tương đương.

## 4. Kết luận

- k-NN đạt 0,978 và MLP đạt 0,956 trên tập kiểm tra Iris; sự khác biệt (1 mẫu) nằm trong ngưỡng nhiễu, kiểm tra chéo cho thấy hai mô hình tương đương.
- Việc chọn phương pháp nên dựa trên tri thức sẵn có, lượng và loại dữ liệu, yêu cầu giải thích và hậu quả khi sai, thay vì mặc định chọn mô hình phức tạp nhất.
