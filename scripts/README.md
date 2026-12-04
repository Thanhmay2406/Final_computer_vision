# Công cụ chạy từ gốc repo

Kích hoạt môi trường chung bằng `source ~/.venv/bin/activate`. Môi trường hiện tại là Python 3.14.8/MediaPipe 1.1.0. Webcam dùng `--runtime-profile shared-python314`; checkpoint và fingerprint huấn luyện vẫn giữ nguyên, runtime thực thi được ghi riêng. Preprocessing/huấn luyện offline vẫn theo môi trường đã khóa; xem [môi trường dự án](../README.md).

Dùng `~/.venv/bin/python scripts/<tên>.py`. Phiên chính là `revision_20261025`; chi tiết nguồn, phép chia theo người và ba seed tại [giao thức sửa chữa](../docs/Giao_Thuc_Thuc_Nghiem_Sua_Chua.md).

| Nhóm | Script |
|---|---|
| Nguồn và padding revision | `repair_experiment.py` |
| Train revision ba seed | `run_repair_training.py` |
| Đóng gói, gửi và kiểm chứng Kaggle revision | `submit_repair_experiment.py`, `fetch_repair_experiment.py` |
| EDA revision | `visualize_repair_dataset.py` |
| Công cụ v2 dùng chung | `prepare_data_v2.py`, `train_v2.py`, `benchmark_v2.py`, `webcam_demo.py` |
| Sinh notebook v2 | `build_v2_notebooks.py`, `build_interactive_notebook.py` |
| Smoke, môi trường và weights | `smoke_test_v2.py`, `check_runtime.py`, `download_pretrained.py` |
| Hạ tầng Kaggle dùng chung | `submit_kaggle_v2.py`, `fetch_kaggle_v2.py`, `watch_kaggle_v2.py` |
| Reporting được source và notebook dùng chung | `kaggle_notebook_support.py` |

Dữ liệu mới: `results_v2/revision_20261025/derived_data/`; manifest nguồn: `results_v2/revision_20261025/source_data/metadata/manifest.csv`. Công cụ nguồn còn dùng `data/metadata/manifest.csv` để đối chiếu lịch sử; ảnh baseline đã xóa.

Model webcam được giữ tại `results_v2/kaggle_full_manual_002/experiment/final/`. Luôn truyền `--checkpoint-dir` rõ ràng. Kiểm chứng không cần dataset:

```bash
~/.venv/bin/python scripts/train_v2.py verify --results-root results_v2/kaggle_full_manual_002/experiment/final
```

Các CLI v2 có giá trị mặc định cũ như `data_v2` hoặc `results_v2/final`; truyền đường dẫn phiên cụ thể. Dataset manual_002 đã dọn, không thay bằng dữ liệu revision để đo lại bộ model cũ.

Notebook v2 là workflow một seed, được giữ để chạy tách bước; giao thức revision ba seed dùng các script repair. Không sửa đường dẫn provenance trong record huấn luyện.

Chạy webcam bằng bộ model local:

```bash
~/.venv/bin/python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp
```

Đổi `--model rf|mlp|cnn`; đóng Camera/Snapshot nếu camera đang bận. Dependency webcam riêng tại `requirements/webcam.txt` và `requirements/webcam-torch.txt` (CPU). Không cần bộ công cụ Kaggle hoặc pretrained ImageNet để mở webcam.
