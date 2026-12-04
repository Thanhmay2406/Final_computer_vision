# Bản đồ source và dữ liệu hiện hành

Phiên chính: `revision_20261025`. Bộ model `manual_002` được giữ riêng để chạy webcam trong khi chưa có kết quả full mới được xác minh.

| Vị trí | Trách nhiệm |
|---|---|
| `handgesture/` | Preprocessing, dataset, model, train, runtime, webcam và benchmark dùng chung; nguồn theo người, chọn ba seed, đánh giá trên nguồn và input cloud |
| `handgesture/webcam_runtime.py` | Profile triển khai Python 3.14, bảo vệ tiến trình vision, preflight detector và kiểm tra inference sklearn; không đổi pipeline huấn luyện |
| `scripts/` | CLI v2 và repair, notebook generator, smoke, hạ tầng Kaggle; xem [hướng dẫn](../scripts/README.md) |
| `notebooks/kaggle_v2/` | Notebook v2 một seed và bộ sinh được giữ tương thích |
| `requirements/` | Môi trường local, Kaggle, CLI và lock |
| `tests/` | Test source dùng chung, v2 và repair; đã bỏ test công cụ baseline bị xóa |
| `results_v2/revision_20261025/` | Archive nguồn, nguồn chia theo người, padding, dữ liệu dẫn xuất và bằng chứng thực nghiệm hiện hành |
| `reports/revision_20261025/eda/` | Thống kê và hình EDA mới |
| `results_v2/kaggle_full_manual_002/experiment/final/` | Ba checkpoint webcam, scaler, config, metric, dự đoán và comparison |
| `results_v2/kaggle_full_manual_002/benchmarks/`, `acceptance/` | Bằng chứng đo CPU và nghiệm thu webcam cũ |
| `reports/manual_002/` | Bản số liệu gọn, gồm validation của các CNN cũ, không chứa checkpoint |
| `reports/final/` | DOCX hiện tại và tài nguyên hình, EDA, LaTeX, tham chiếu còn dùng |
| `data/metadata/` | Metadata lịch sử phục vụ đối chiếu người; không còn ảnh baseline |
| `notebooks/EDA.ipynb` | Snapshot EDA lịch sử dùng tái tạo hình báo cáo, không phải EDA revision |
| `assets/` | Detector và pretrained weights |

Đã dọn dataset `data_v2/`, archive local cũ, ảnh baseline, kết quả baseline, notebook/công cụ baseline, checkpoint trung gian manual_002, ZIP dư và backup. Không sửa nội dung metric/protocol hoặc hash nguồn để đổi đường dẫn lịch sử. Hồ sơ local về danh sách xóa, dung lượng và SHA-256 nằm tại `docs/implementation/repository_cleanup_20261027.json`.

Dataset và checkpoint local được Git bỏ qua. Bản clone mới tải bộ webcam theo [README](../README.md); dữ liệu revision tái tạo theo [giao thức](Giao_Thuc_Thuc_Nghiem_Sua_Chua.md). Không thay dataset manual_002 bằng dữ liệu revision để benchmark bộ model cũ.
