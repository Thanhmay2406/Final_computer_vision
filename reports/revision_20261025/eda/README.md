# Thống kê bộ dữ liệu sửa chữa

Nguồn: HaGRID v1 qua bản sample 384p, giữ trường nhìn nguồn; không trộn bộ crop cũ.
Coverage là tỷ lệ tạo được đầu vào hợp lệ, không phải độ chính xác mô hình.

## Tổng quan

- Nguồn: 32.547 ảnh, 7.438 người.
- Hợp lệ: 29.778; không phát hiện tay: 2.769; coverage 91.49%.
- Tỷ lệ lớp lớn nhất/nhỏ nhất trước detector: 1.055.
- Số ảnh/người: trung vị 1, trung bình 4.38, tối đa 103.

| Lớp | Nguồn | Hợp lệ | Bị loại | Coverage |
|---|---:|---:|---:|---:|
| fist | 5.509 | 4.965 | 544 | 90.13% |
| one | 5.248 | 4.651 | 597 | 88.62% |
| peace | 5.535 | 5.041 | 494 | 91.07% |
| three | 5.269 | 4.810 | 459 | 91.29% |
| four | 5.499 | 5.104 | 395 | 92.82% |
| palm | 5.487 | 5.207 | 280 | 94.90% |

## Hình

![Phân bố dữ liệu](01_dataset_overview.png)

![Đặc điểm nguồn](02_source_characteristics.png)

![Ảnh train minh họa](03_training_examples.png)

## Giới hạn diễn giải

- Không giao người giữa ba tập mới không đồng nghĩa test chưa từng xuất hiện trong toàn dự án. Có 1.084/1.115 người test từng xuất hiện trong dữ liệu lịch sử.
- Mỗi người có số ảnh khác nhau; số người và số ảnh cần được báo cáo riêng.
- Quan hệ giữa diện tích bbox và coverage chỉ là thống kê mô tả, chưa chứng minh nguyên nhân thất bại.
- Bbox diện tích lấy từ annotation nguồn; khung cam trong gallery là ROI từ landmark, không phải cùng loại bbox.
- Gallery chỉ lấy train, một ảnh/lớp theo seed42; không lựa ảnh bằng đánh giá đúng/sai của classifier.
