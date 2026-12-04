# Dọn repo ngày 27/10/2026

Phiên chính là `revision_20261025`. Giữ model full `manual_002` để chạy webcam trong khi kết quả full mới chưa được xác minh. Không sửa thuật toán, checkpoint, metric, protocol, manifest, DOCX hoặc byte của hình báo cáo còn dùng.

## Đã dọn

- Dataset `data_v2_local_archive/`, `data_v2/`, ảnh baseline `data/images/` và kết quả baseline `results/`.
- Notebook baseline `notebooks/kaggle/`; công cụ `prepare_data.py`, `reorganize_data.py`, `normalize_results.py`, `build_kaggle_notebooks.py`, `smoke_test_kaggle_notebooks.py` trong `scripts/`.
- Hai file test của prepare/reorganize baseline và năm test chỉ gắn với công cụ/notebook đã bỏ. Giữ test reporting, model và tiện ích dùng chung.
- ZIP Release local trong `.release/`, backup báo cáo và revision, `source_data.layout_probe`, cache dự án.
- Checkpoint trung gian trong `experiment/runs/` và `experiment/candidates/`, ZIP trong `downloads/`, snapshot trong `notebook/` và symlink `dataset` của `results_v2/kaggle_full_manual_002/`.

Tổng dung lượng file giảm **3.234.496.026 byte**, khoảng **3,23 GB (3,01 GiB)**, trước đợt dọn cache tái sinh sau kiểm thử. Đây là dung lượng nội dung file, không phải phép đo dung lượng khối đĩa. Danh sách chi tiết và SHA-256 trước dọn nằm trong hồ sơ local được Git bỏ qua: `docs/implementation/repository_cleanup_20261027.json`.

## Giữ lại và điều chỉnh

Giữ source dùng chung, notebook v2 và bộ sinh, công cụ repair, toàn bộ dữ liệu và hồ sơ revision mới ngoài backup/probe đã nêu; giữ metadata lịch sử trong `data/metadata/` để đối chiếu người. Archive nguồn và gói input revision, detector, weights pretrained, môi trường Python và cấu hình máy được giữ nguyên.

Bộ webcam giữ tại `results_v2/kaggle_full_manual_002/experiment/final/`; benchmark, nghiệm thu và số liệu `reports/manual_002/` còn nguyên. Dataset cũ đã dọn nên đo lại classifier cần khôi phục đúng dataset khớp model; webcam không cần dataset.

Hình báo cáo `eda_16_paired_source_roi.png` được chuyển từ backup sang `reports/final/img/`, giữ nguyên SHA-256 và cập nhật `figure_sources.json`. Giữ DOCX hiện tại, ảnh, EDA, LaTeX và snapshot `notebooks/EDA.ipynb` phục vụ báo cáo. Các đường dẫn backup trong JSON xác minh là provenance lịch sử, không còn là vị trí file hiện hữu.

README và hướng dẫn source/script/notebook đã cập nhật workflow hiện hành. Hai tài liệu hướng dẫn baseline được thay bằng chỉ dẫn tới giao thức revision. Không đổi lịch sử Git, không commit/push và không thực hiện thao tác Kaggle/GitHub.

## Kiểm chứng

- Trước dọn: **128 test đạt**; sau dọn: **106 test đạt**. 22 trường hợp bị bỏ thuộc công cụ/notebook baseline đã xóa.
- Đối chiếu SHA-256 của **63.299 file** được bảo vệ: chỉ năm file tài liệu/bộ xuất EDA được sửa có chủ đích; checkpoint, dữ liệu, manifest, protocol, source dùng chung, notebook v2 và DOCX không đổi.
- `train_v2.py verify` xác minh thành công cả ba model và dự đoán validation/test, không truyền dataset.
- RF, MLP và CNN tải thành công trên CPU và trả phân bố xác suất sáu lớp từ input giả lập. CLI webcam `--help` chạy được; không mở camera.
- Tám notebook v2 hợp lệ, output trống và code biên dịch được; source import được; toàn bộ đường dẫn hình trong danh mục báo cáo tồn tại.
- Liên kết Markdown hiện hành không có đích local bị thiếu; `git diff --check` không báo lỗi.
