# HandGesture — nhận diện cử chỉ tay tĩnh

Dự án so sánh ba pipeline nhận diện sáu cử chỉ tay: **MediaPipe landmark + Random Forest**, **MediaPipe landmark + MLP** và **ảnh ROI RGB + CNN**. Thực nghiệm chính `revision_20261025` chia dữ liệu theo người, huấn luyện với ba seed (42, 43, 44) và chọn MobileNetV3-Small trên tập validation. Kết quả full đã được kiểm chứng từ các artifact lưu lại. Xem [giao thức thực nghiệm](docs/Giao_Thuc_Thuc_Nghiem_Sua_Chua.md) và [hồ sơ kết quả](reports/academic-evidence/20261127-0012-74b0ab3e/README.md).

## 1. Môi trường chạy webcam

Chạy các lệnh từ thư mục gốc repo. Nếu chưa có môi trường Python 3.14, tạo `~/.venv` bằng `python3.14 -m venv ~/.venv` với Python 3.14 đã cài trên máy. Workspace hiện dùng `~/.venv` với Python 3.14.10.

Kích hoạt môi trường và cài thư viện chạy webcam từ [`requirements.txt`](requirements.txt):

```bash
source ~/.venv/bin/activate
python --version
python -m pip install -r requirements.txt
```

Bộ thư viện này gồm MediaPipe 1.1.0, scikit-learn 1.9.1 và PyTorch/Torchvision bản CPU. Khi chạy webcam, chọn `--runtime-profile shared-python314`. Profile mặc định `checkpoint` yêu cầu phiên bản MediaPipe ghi trong checkpoint. CLI lưu fingerprint huấn luyện và fingerprint thực thi trong `protocol.json`. Xem mục 5 để cài đặt môi trường huấn luyện offline.

## 2. Chạy webcam

Trên workspace đã có checkpoint revision, chạy:

```bash
python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp
```

[`webcam_demo.py`](scripts/webcam_demo.py) mặc định tìm bộ RF, MLP và CNN của **revision, seed 42** tại:

```text
results_v2/revision_20261025/report_completion_20261028/retry_locked_bundle/binary_run/full_experiment/seed_42/final
```

Checkpoint revision nằm ngoài Git. Khi checkpoint ở vị trí khác, truyền `--checkpoint-dir` trỏ tới thư mục `final/` chứa các thư mục model hoặc thư mục model chứa `model_config.json`. CLI cần checkpoint và detector `assets/mediapipe/hand_landmarker.task`; chạy webcam không cần dataset, tài khoản Kaggle hoặc trọng số ImageNet riêng.

| Tùy chọn hoặc phím | Tác dụng |
|---|---|
| `--model rf\|mlp\|cnn` | Chọn một model cho phiên chạy |
| `--mode count` | Hiện số 0–5, chế độ mặc định |
| `--mode rps` | Hiện Búa/Kéo/Bao. Cử chỉ 1, 3 và 4 hiện “Ngoài bộ cử chỉ” |
| `m` | Đổi chế độ hiển thị |
| `q` hoặc Esc | Thoát và giải phóng camera |
| `--camera 0 --width 640 --height 480` | Camera và độ phân giải yêu cầu mặc định |

Quy ước lớp là `fist=0/búa`, `one=1`, `peace=2/kéo`, `three=3`, `four=4`, `palm=5/bao`. Bộ lọc mặc định dùng ngưỡng confidence 0,7 và cần 5 phiếu cho cùng nhãn trong cửa sổ 7 frame. Màn hình hiện `no_hand` khi mất tay và `uncertain` khi dự đoán chưa ổn định. Ảnh được lật ở bước hiển thị.

### Chạy bằng checkpoint phát hành `manual_002`

Với bản clone chưa có checkpoint revision, có thể dùng [gói checkpoint manual-002](https://github.com/Thanhmay2406/Final_computer_vision/releases/tag/manual-002). Đặt ZIP ở gốc repo, kiểm tra SHA-256 theo [manifest phát hành](artifacts/manual_002.json), rồi giải nén và chỉ định đường dẫn khi chạy:

```bash
gh release download manual-002 --repo Thanhmay2406/Final_computer_vision --pattern handgesture-webcam-manual-002.zip
python -c "import hashlib,json,pathlib; m=json.loads(pathlib.Path('artifacts/manual_002.json').read_text()); p=pathlib.Path(m['asset']); assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'], 'SHA-256 mismatch'; print('SHA-256 OK')"
python -m zipfile -e handgesture-webcam-manual-002.zip .
python scripts/train_v2.py verify --results-root models/manual_002
python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp --checkpoint-dir models/manual_002
```

Nếu đã tải ZIP qua trình duyệt, bắt đầu từ bước kiểm tra SHA-256. Lệnh `verify` kiểm tra kết quả đã lưu trong gói. Để đối chiếu với dataset gốc, truyền thêm `--data-root`.

## 3. Ghi số liệu webcam

Ví dụ đo 600 frame sau 30 frame khởi động bằng checkpoint revision mặc định:

```bash
python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp \
  --warmup 30 --frames 600 --output-dir results_v2/team/mlp-01
```

Dùng thư mục output riêng cho mỗi lượt. Mặc định CLI ghi `frames.csv`, `summary.json` và `protocol.json` vào `results_v2/webcam/<thời-điểm>/` và không lưu ảnh hoặc video. CLI kiểm tra detector và model trước khi mở camera. Nếu có lỗi ở bước preflight hoặc trong phiên chạy, xem trường `error` trong `protocol.json` nếu file đã được tạo.

Để đo Accuracy webcam cần nhãn thực tế cho đầu vào. Để so sánh các model cần dùng cùng đầu vào. Các lượt quay webcam cũ dùng đầu vào khác nhau. Xem [giao thức webcam](docs/acceptance/webcam_protocol.md) và [biên bản chạy manual_002](reports/manual_002/acceptance/report.md).

## 4. Kết quả thực nghiệm `revision_20261025`

Bảng sau ghi trung bình qua ba seed, kèm độ lệch chuẩn mẫu. Cả ba seed dùng cùng một phép chia theo người. Test có 5.367 ảnh nguồn, trong đó 4.715 ảnh tạo được đầu vào hợp lệ (87,85%). Hai cột có điều kiện được tính trên 4.715 ảnh này. Cột tỷ lệ đúng trên ảnh nguồn tính cả 652 ảnh detector loại vào mẫu số.

| Model | Test Accuracy có điều kiện | Test macro-F1 có điều kiện | Tỷ lệ đúng trên ảnh nguồn |
|---|---:|---:|---:|
| Random Forest | 97,62% ± 0,07 điểm % | 0,9755 ± 0,0008 | 85,76% ± 0,07 điểm % |
| MLP | 98,21% ± 0,06 điểm % | 0,9817 ± 0,0007 | 86,28% ± 0,06 điểm % |
| CNN MobileNetV3-Small | 98,15% ± 0,15 điểm % | 0,9812 ± 0,0015 | 86,23% ± 0,13 điểm % |

Nguồn số liệu: [tổng hợp ba seed](reports/academic-evidence/20261127-0012-74b0ab3e/tables/seed_summary.csv), [đối chiếu tỷ lệ đúng trên ảnh nguồn](reports/academic-evidence/20261127-0012-74b0ab3e/tables/recalculated_source_metrics_summary.csv) và [lựa chọn CNN trên validation](reports/academic-evidence/20261127-0012-74b0ab3e/tables/cnn_validation_candidates.csv).

Benchmark CPU seed 42 dùng cùng 200 ảnh nguồn, batch 1 và một luồng. Cột suy luận đo trên 170 mẫu đã có đầu vào model. Cột pipeline bắt đầu từ RGB đã giải mã và gồm detector, chuẩn bị đầu vào và suy luận khi có đầu vào hợp lệ.

| Model | Suy luận p50 / p95 (ms) | Pipeline trên 200 ảnh p50 / p95 (ms) |
|---|---:|---:|
| Random Forest | 7,581 / 8,108 | 35,650 / 50,952 |
| MLP | 0,028 / 0,031 | 24,488 / 35,006 |
| CNN MobileNetV3-Small | 3,942 / 4,727 | 28,618 / 40,356 |

Xem [bảng benchmark](reports/academic-evidence/20261127-0012-74b0ab3e/tables/benchmark_summary.csv) và [biên bản kiểm chứng lần chạy full](reports/academic-evidence/20261127-0012-74b0ab3e/verification/primary_bundle_verification.json). Phép đối chiếu MediaPipe 0.10.21 và 1.1.0 dùng cùng 300 ảnh validation tĩnh. Vẫn chưa có tập kiểm tra ngoài hoặc video webcam gán nhãn dùng chung để đánh giá khả năng tổng quát hóa. Xem [đối chiếu runtime và giới hạn thực nghiệm](reports/academic-evidence/20261127-0012-74b0ab3e/README.md).

Số liệu của phiên cũ được lưu trong [báo cáo manual_002](reports/manual_002/README.md). Hai phiên dùng dữ liệu, phép chia và tiền xử lý khác nhau.

## 5. Tái tạo thực nghiệm và notebook

- [Notebook nộp bài](final-deliverables/Source_code/notebook.ipynb) dành cho Kaggle. Mặc định notebook dùng checkpoint đã lưu để chạy lại đánh giá test. Xem phần **Cách chạy** trong notebook để gắn dữ liệu và gói tài nguyên. Có thể sinh lại notebook bằng `python scripts/build_submission_notebook.py`.
- [Giao thức revision](docs/Giao_Thuc_Thuc_Nghiem_Sua_Chua.md) ghi nguồn HaGRID, cách khóa manifest, phép chia theo người và bước chuẩn bị dữ liệu. Xem thêm [EDA revision](reports/revision_20261025/eda/README.md).
- [Bộ notebook v2](notebooks/README.md) hỗ trợ workflow lịch sử một seed. Có thể sinh lại bằng `python scripts/build_v2_notebooks.py`.

Để huấn luyện revision, dùng môi trường phù hợp với dữ liệu và giao thức đã khóa. Bước chuẩn bị dữ liệu dùng MediaPipe 0.10.21 và bộ dependency của phiên huấn luyện được ghi trong [requirements/kaggle.txt](requirements/kaggle.txt). Cần `derived_data/`, manifest nguồn và trọng số ImageNet đã kiểm tra SHA-256. [Script tải trọng số](scripts/download_pretrained.py) cung cấp trọng số MobileNetV3-Small cần cho bước này.

```bash
python scripts/run_repair_training.py \
  --data-root results_v2/revision_20261025/derived_data \
  --source-manifest results_v2/revision_20261025/source_data/metadata/manifest.csv \
  --results-root results_v2/revision_20261025/full_experiment \
  --weights assets/pretrained/mobilenet_v3_small-047dcff4.pth --device cuda
```

Lệnh mặc định huấn luyện và chọn cấu hình trên validation. Thêm `--evaluate-test` sau khi đã khóa lựa chọn theo giao thức. Dùng thư mục kết quả mới khi đổi cấu hình. Các script [gửi phiên chạy](scripts/submit_repair_experiment.py) và [tải, kiểm chứng kết quả](scripts/fetch_repair_experiment.py) hỗ trợ workflow Kaggle của revision.

Nếu đã có bundle revision đầy đủ, có thể kiểm tra tải và suy luận CPU trên cả chín checkpoint đã lưu mà không mở camera:

```bash
python scripts/verify_saved_checkpoints.py --output results_v2/checkpoint_load_verification.json
```

## 6. Mã nguồn và kiểm thử

| Đường dẫn | Nội dung |
|---|---|
| [`handgesture/`](handgesture/) | Tiền xử lý, dữ liệu, mô hình, huấn luyện, webcam và benchmark |
| [`scripts/`](scripts/) | CLI, trình sinh notebook và công cụ Kaggle |
| [`requirements.txt`](requirements.txt) | Cài thư viện chạy webcam và suy luận CPU bằng một lệnh |
| [`requirements/`](requirements/) | Các bộ thư viện theo môi trường webcam, Kaggle và workflow local |
| [`reports/academic-evidence/`](reports/academic-evidence/20261127-0012-74b0ab3e/) | Bảng kết quả, giao thức và hồ sơ kiểm chứng revision |

Trong môi trường đã có dependency kiểm thử, chạy:

```bash
python -m pytest -q
```
