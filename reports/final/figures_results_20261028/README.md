# Hình kết quả đã xác minh

Các hình được tạo từ cùng manifest hiện tại, đủ 15 lượt huấn luyện và chín checkpoint cuối. PNG xuất 240 dpi; SVG là vector. Số hình trong báo cáo khác mã tài nguyên theo thứ tự xuất hiện.

| ID | Số hình Markdown | Nội dung |
|---|---|---|
| F09 | 7 | Accuracy/macro-F1/tỷ lệ đúng nguồn của ba seed; CI theo người chỉ ở seed 42 |
| F10 | 6 | Loss và macro-F1 của MLP và MobileNetV3-Small, seed 42 |
| F11a/b | 8a/b | Ma trận nhầm lẫn số đếm và chuẩn hóa theo nhãn thật (%), seed 42 |
| F12 | 9 | Median/p95 CPU theo hai ranh giới; inference-only dùng thang log |

Nguồn, checkpoint, seed và hash trong [figure_sources.json](figure_sources.json). Các hình đã được xem ở chiều rộng 660 pixel để kiểm tra khả năng đọc khi đặt trên A4. Cần kiểm tra bố trí thực tế khi biên tập Word; chưa render DOCX.

F12 không đo FPS webcam. CI trong F09 không phải CI của trung bình ba seed. Các số đo gốc và bảng nguồn được lưu ngoài thư mục hình; không dùng ảnh lịch sử để tạo các biểu đồ này.
