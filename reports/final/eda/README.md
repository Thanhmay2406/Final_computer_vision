# Ảnh EDA của bộ dữ liệu nguồn data/

Bộ ảnh này mô tả dữ liệu trong `data/`: 11 ảnh trích nguyên bản từ `notebooks/EDA.ipynb` và một biểu đồ phân bố lớp theo split được tạo từ `data/metadata/manifest.csv`.

## Phạm vi và cách đọc

- Bộ dữ liệu nguồn gồm 38.687 ảnh thuộc 6 lớp: fist, one, peace, three, four, palm.
- Split cố định: train 27.080 ảnh, validation 5.803 ảnh, test 5.804 ảnh. EDA không chia lại tập.
- `data/dataset-metadata.json` ghi tên Kaggle `thanhmay2406/hand-gesture`. Cột `source_filepath` trong manifest truy về `innominate817/hagrid-sample-120k-384p` (HaGRID Sample 120k 384p).
- Log no-hand ban đầu gồm 3.747 bản ghi thuộc 6 lớp, nằm ngoài 38.687 mẫu trong manifest. Tỷ lệ trong ảnh 02 dùng mẫu số là số bản ghi thành công cộng số bản ghi no-hand của từng lớp.
- Thống kê lớp và landmark dùng toàn bộ mẫu nguồn hợp lệ. Kích thước và chất lượng ảnh dùng tối đa 200 ảnh/lớp; gallery lấy 5 ảnh/lớp từ mẫu đã đọc.
- PCA nguồn fit trên toàn bộ vector hợp lệ, scatter tối đa 1.000 điểm/lớp, seed 42. Đây là phân tích mô tả, không dùng làm biến đổi huấn luyện hoặc bằng chứng chất lượng mô hình.
- Landmark trong manifest nguồn chưa được xác minh công thức chuẩn hóa từ mã tạo dữ liệu ban đầu; diễn giải các biểu đồ theo đặc trưng được cung cấp.
- Chưa có metadata người/phiên chụp để xác nhận độc lập theo danh tính giữa các split.
- Script không chạy lại detector, không huấn luyện, không sửa notebook hoặc dữ liệu.

## Danh mục

| Ảnh | Nội dung | Nguồn |
|---|---|---|
| [eda_01_class_balance.png](../img/eda_01_class_balance.png) | Phân bố 6 lớp nguồn | notebooks/EDA.ipynb, cell 7, output 3 |
| [eda_02_initial_no_hand.png](../img/eda_02_initial_no_hand.png) | Log phát hiện tay ban đầu | notebooks/EDA.ipynb, cell 9, output 1 |
| [eda_03_source_gallery.png](../img/eda_03_source_gallery.png) | Gallery ảnh nguồn theo lớp | notebooks/EDA.ipynb, cell 13, output 1 |
| [eda_04_image_sizes.png](../img/eda_04_image_sizes.png) | Kích thước ảnh nguồn trong mẫu | notebooks/EDA.ipynb, cell 15, output 2 |
| [eda_05_image_quality.png](../img/eda_05_image_quality.png) | Chất lượng ảnh nguồn trong mẫu | notebooks/EDA.ipynb, cell 15, output 3 |
| [eda_06_source_coordinates.png](../img/eda_06_source_coordinates.png) | Phân bố tọa độ landmark nguồn | notebooks/EDA.ipynb, cell 17, output 3 |
| [eda_07_fingertip_distances.png](../img/eda_07_fingertip_distances.png) | Khoảng cách đầu ngón đến cổ tay | notebooks/EDA.ipynb, cell 17, output 5 |
| [eda_08_representative_skeletons.png](../img/eda_08_representative_skeletons.png) | Khung xương đại diện từng lớp | notebooks/EDA.ipynb, cell 19, output 1 |
| [eda_09_landmark_variability.png](../img/eda_09_landmark_variability.png) | Biến thiên landmark theo khớp và lớp | notebooks/EDA.ipynb, cell 19, output 2 |
| [eda_10_source_pca.png](../img/eda_10_source_pca.png) | PCA landmark nguồn | notebooks/EDA.ipynb, cell 21, output 1 |
| [eda_11_class_distances.png](../img/eda_11_class_distances.png) | Khoảng cách hình học giữa các lớp | notebooks/EDA.ipynb, cell 23, output 2 |
| [eda_12_split_distribution.png](../img/eda_12_split_distribution.png) | Phân bố 6 lớp theo split của data/ | data/metadata/manifest.csv |

## Tái tạo

Chạy tại thư mục gốc bằng môi trường có pandas, NumPy, Matplotlib và Pillow:

```bash
python reports/final/eda/export_eda.py
```

CSV và `provenance.json` trong thư mục này lưu số liệu nền và SHA-256 để đối chiếu.

## Bản lưu

Backup đã được dọn ngày 27/10/2026. Hình ghép nguồn–ROI còn dùng được giữ tại `../img/eda_16_paired_source_roi.png`; danh mục `../references/figure_sources.json` đã cập nhật đường dẫn, giữ nguyên byte hình. DOCX hiện tại nằm trong thư mục `reports/final/`. EDA của phiên chính nằm tại `reports/revision_20261025/eda/`; các hình ở đây là tài nguyên lịch sử của báo cáo hiện tại. Tái tạo từ snapshot notebook và metadata không cần ảnh baseline đã xóa.
