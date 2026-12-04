# HandGesture — thực nghiệm webcam và báo cáo

So sánh **landmark + Random Forest**, **landmark + MLP** và **ảnh RGB + CNN** cho sáu cử chỉ tay tĩnh. Repo cung cấp source, notebook Kaggle, checkpoint full qua GitHub Release và số liệu đã đo để nhóm chạy webcam, phân tích kết quả và viết báo cáo.

- **Thực nghiệm chính:** [giao thức revision_20261025](docs/Giao_Thuc_Thuc_Nghiem_Sua_Chua.md), chia tập theo người, ba seed và chọn CNN bằng validation.
- **EDA mới:** [thống kê revision_20261025](reports/revision_20261025/eda/README.md).
- **Chạy webcam:** tiếp tục dùng bộ model `manual_002` đã kiểm chứng, không cần dataset hoặc tài khoản Kaggle.
- **Báo cáo hiện tại:** [số liệu manual_002](reports/manual_002/README.md) và [báo cáo thực nghiệm](docs/reports/full_manual_002.md) là kết quả phiên cũ. DOCX trong `reports/final/` chưa thay bằng kết quả revision mới.

Theo hồ sơ local, kết quả full của revision mới **chưa được xác minh**. Không dùng chỉ số smoke làm kết quả chất lượng và không trộn số liệu hai phiên.

## 1. Dùng môi trường chung `~/.venv`

Workspace này dùng môi trường đã có tại `~/.venv`, hiện là **Python 3.14.8, MediaPipe 1.1.0**. Kích hoạt từ terminal trước khi chạy lệnh trong repo:

```bash
source ~/.venv/bin/activate
python --version
```

Hoặc gọi trực tiếp `~/.venv/bin/python scripts/<tên>.py` từ thư mục gốc dự án. Trong IDE, chọn interpreter `~/.venv/bin/python` (đường dẫn tuyệt đối trên máy này: `/home/dangthanhmay/.venv/bin/python`). Không cần tạo môi trường local hoặc cài lại dependency cho thiết lập này.

**Runtime webcam riêng:** dùng `--runtime-profile shared-python314` để chạy với Python 3.14, MediaPipe 1.1.0 và scikit-learn 1.9.1. Profile `checkpoint` mặc định vẫn yêu cầu phiên bản detector lúc huấn luyện. Checkpoint/fingerprint huấn luyện không bị sửa; phiên webcam ghi riêng fingerprint thực thi và phiên bản thư viện.

Detector VIDEO đã khởi tạo, xử lý ảnh không có tay và sáu ảnh train đại diện; cả ba predictor đã tải và suy luận được trên CPU. Đây là kiểm tra vận hành, không chứng minh tái lập Accuracy cũ. Camera 0 đã chạy đủ 300 frame/model ở 640×480, khoảng 16,6 FPS; m/q/Esc đã kiểm tra trên cửa sổ thật. Các lượt khác đầu vào, MLP/CNN không có tay trong lượt đo nên đây không phải benchmark chất lượng hoặc hiệu năng classifier. Xem [biên bản runtime webcam](docs/webcam_runtime_20261027.md). Đóng ứng dụng khác đang dùng camera trước khi chạy.

Môi trường hiện tại đã đủ thư viện; không cài thêm hoặc nâng dependency trong lần sửa này. Khi cần dựng lại phần chạy webcam, dùng bộ dependency riêng:

```bash
~/.venv/bin/python -m pip install -r requirements/webcam.txt
~/.venv/bin/python -m pip install -r requirements/webcam-torch.txt
```

Torch/Torchvision bản CPU vẫn cần để suy luận MLP/CNN. Bộ webcam không bao gồm Kaggle API, Jupyter, pytest hoặc CUDA. `requirements/local.txt` và `local-torch.txt` vẫn là môi trường tái lập huấn luyện lịch sử Python 3.11; không dùng để cài đè runtime Python 3.14 này.

CLI thiết lập `DISABLE_RTKIT=1` riêng cho tiến trình trước khi import MediaPipe để tránh PipeWire/PortAudio hạ giới hạn realtime xuống 0 trên máy này. Không cần thay cấu hình âm thanh hệ thống. Nếu đã import MediaPipe/sounddevice trong notebook trước đó, chạy CLI trong tiến trình Python mới.

## 2. Tải checkpoint full một lần

Tải [handgesture-webcam-manual-002.zip](https://github.com/Thanhmay2406/Final_computer_vision/releases/download/manual-002/handgesture-webcam-manual-002.zip) từ [Release manual-002](https://github.com/Thanhmay2406/Final_computer_vision/releases/tag/manual-002), đặt ZIP ở gốc repo. Gói chứa ba model RF/MLP/CNN, scaler MLP và hồ sơ kết quả cần để kiểm chứng. CNN là MobileNetV3-Small đã fine-tune; **không cần tải weights ImageNet để chạy webcam**. Detector đã có ở `assets/mediapipe/hand_landmarker.task`.

Nếu dùng GitHub CLI, có thể tải bằng:

```bash
gh release download manual-002 --repo Thanhmay2406/Final_computer_vision --pattern handgesture-webcam-manual-002.zip
```

Kiểm tra SHA-256 theo [manifest](artifacts/manual_002.json), rồi giải nén:

```bash
python -c "import hashlib,json,pathlib; m=json.loads(pathlib.Path('artifacts/manual_002.json').read_text()); p=pathlib.Path(m['asset']); assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'], 'SHA-256 mismatch'; print('SHA-256 OK')"
python -m zipfile -e handgesture-webcam-manual-002.zip .
python scripts/train_v2.py verify --results-root models/manual_002
```

Lệnh verify kiểm tra checkpoint/config/mapping, CSV dự đoán, metric và confusion matrix. Không truyền dataset thì không kiểm chứng ảnh/ID với dataset nguồn. Cấu trúc sau giải nén:

```text
models/manual_002/
  rf/       # model.joblib + config/metrics
  mlp/      # model.pt + scaler.joblib + config/metrics
  cnn/      # MobileNet checkpoint + config/metrics
  comparison/
```

## 3. Chạy webcam

Chạy từ gốc repo, đóng Camera/Snapshot hoặc ứng dụng đang giữ thiết bị. Với checkpoint tải từ Release, dùng:

```bash
python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp --mode count --checkpoint-dir models/manual_002 --camera 0 --width 640 --height 480
```

Nếu đang dùng workspace thực nghiệm với `~/.venv` và checkpoint full tại `results_v2/kaggle_full_manual_002/experiment/final`, dùng lệnh sau trên Linux:

```bash
~/.venv/bin/python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp --mode count --checkpoint-dir results_v2/kaggle_full_manual_002/experiment/final --camera 0 --width 640 --height 480
```

Mặc định `--checkpoint-dir` trỏ tới bộ model local `results_v2/kaggle_full_manual_002/experiment/final`. Chỉ định rõ khi dùng bộ Release ở vị trí khác.

`--checkpoint-dir` phải trỏ đến thư mục checkpoint thực tế: script không tự tải hoặc chuyển checkpoint sang `models/manual_002`. Với các lệnh thực nghiệm ở mục 4 và 6, cũng thay đường dẫn model và Python tương ứng nếu dùng workspace này.

| Tùy chọn/thao tác | Ý nghĩa |
|---|---|
| `--model rf`, `--model mlp`, `--model cnn` | Chạy một model mỗi lượt để so sánh |
| `--mode count` | Chỉ hiện số **0–5**, mặc định |
| `--mode rps` | Chỉ hiện **Búa/Kéo/Bao**; tư thế 1/3/4 hiện “Ngoài bộ cử chỉ” |
| Phím `m` | Đổi count/rps trong lúc chạy |
| Phím `q` hoặc Esc | Đóng cửa sổ và giải phóng camera |
| `--camera 1` | Thử camera khác nếu camera0 không đúng thiết bị |

Quy ước lớp: `fist=0/búa`, `one=1`, `peace=2/kéo`, `three=3`, `four=4`, `palm=5/bao`. Đây là hai cách hiển thị của cùng model sáu lớp, chưa có logic trò chơi.

Confidence mặc định **0,7**; cửa sổ **7 frame**, cần **5 phiếu** cùng nhãn. Không có tay hiện `no_hand`; chưa đủ điều kiện hiện `uncertain`. Chỉ lật hình hiển thị, không lật đầu vào model. Ví dụ chọn MLP để chạy thử, chưa phải model triển khai được chốt.

Trước khi mở camera, CLI kiểm tra detector trong tiến trình riêng và kiểm tra model/scaler. `protocol.json` ghi runtime, cấu hình huấn luyện gốc, cấu hình thực thi, kết quả preflight và kiểm tra tương thích sklearn. Khi lỗi, đọc trường `error`; không coi việc tải model thành công là phiên webcam đã hoàn tất.

Công cụ **không lưu ảnh/video**. Mặc định lưu `frames.csv`, `summary.json`, `protocol.json` tại `results_v2/webcam/<thời-điểm>/`. CSV giữ `label` gốc và thêm `display_mode`, `display_label`; summary ghi chế độ đầu/cuối và số lần đổi. Nếu lỗi mở camera, đóng ứng dụng khác đang dùng camera và kiểm tra quyền truy cập thiết bị.

## 4. Thực nghiệm webcam có lưu số liệu

Mỗi lần chạy chọn output-dir mới; không ghi đè lượt trước. Ví dụ 30 frame warm-up và 600 frame đo:

```bash
python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp --mode count --checkpoint-dir models/manual_002 --camera 0 --width 640 --height 480 --warmup 30 --frames 600 --output-dir results_v2/team/mlp-01
```

Chạy lại với RF/CNN và output-dir khác. Làm sáu cử chỉ, mất tay, đưa tay trở lại, đổi mode và thử q/Esc trong một lượt không giới hạn frame. Ghi rõ cử chỉ đúng/sai/không ổn định, ánh sáng/nền/người thực hiện. Xem [checklist nghiệm thu](docs/acceptance/webcam_protocol.md).

Các lượt live khác động tác chưa phải so sánh cùng đầu vào. Không dùng tỷ lệ `recognized` hoặc số nhãn xuất hiện để tính Accuracy webcam. Cần ground truth và protocol riêng nếu muốn báo Accuracy thực tế.

## 5. Số liệu để viết báo cáo

| Model final | Test Accuracy | Test macro-F1 | CPU classifier median / p95 |
|---|---:|---:|---:|
| RF | 91,63% | 0,8975 | 7,593 / 7,955 ms |
| MLP | 92,83% | 0,9107 | 0,092 / 0,105 ms |
| CNN MobileNetV3-Small | 95,57% | 0,9461 | 3,366 / 3,923 ms |

Nguồn: [comparison CSV](reports/manual_002/final/comparison/comparison.csv), [latency CSV](reports/manual_002/benchmarks/cpu/classifier/classifier_latency.csv), [protocol CPU](reports/manual_002/benchmarks/cpu/classifier/classifier_protocol.json). CPU benchmark: i7-1255U, một thread, batch1, 20 warm-up, cùng 200 mẫu. MLP có scaler; chuẩn bị tensor CNN không thuộc classifier timing.

Các file nên dùng:

- [Báo cáo tổng hợp](docs/reports/full_manual_002.md): phương pháp, chất lượng, CPU, webcam và giới hạn.
- [Metric/history/dự đoán từng model](reports/manual_002/final/): đủ để lập bảng/biểu đồ và tính lại metric.
- [Ba CNN trên validation](reports/manual_002/cnn_candidates/): giải thích vì sao chọn MobileNet; không dùng test để chọn lại.
- [Thống kê dataset](reports/manual_002/dataset/preparation_report.json), [detector theo lớp](reports/manual_002/acceptance/detector_by_class.csv).
- [Ba lượt webcam thực tế](reports/manual_002/acceptance/report.md): 640×480,600 frame/model, khoảng16,65FPS; đầu vào khác nhau, overlay cũ.
- [Đối chiếu đề cương](docs/proposal_audit.md): phân biệt phần đạt, hạn chế và mục còn chờ.

**Giới hạn phải ghi trong báo cáo:** Accuracy95,57% tính trên3.680 ảnh test đã qua detector. Nguồn38.687 ảnh, giữ24.755, loại13.932 `no_hand`; không có subject/session metadata. Nếu coi detector từ chối là thất bại, CNN đúng3.517/5.804 ảnh test nguồn≈60,60%. Đây là chẩn đoán offline theo nhãn nguồn, không phải Webcam Accuracy. Xem [source-test diagnostic](reports/manual_002/acceptance/source_test_diagnostic.csv).

Hiện chưa có benchmark cùng video, xác nhận đầy đủ sáu cử chỉ/phím thoát hoặc deployment cuối. MLP/CNN đạt mục tiêu Accuracy92% trên tập được giữ; RF chưa đạt. Không suy FPS từ nghịch đảo latency classifier, không so mức cải thiện trực tiếp với baseline khác preprocessing/tập đánh giá.

## 6. Dữ liệu và thực nghiệm revision_20261025

Phiên chính trong workspace là `results_v2/revision_20261025/`: `sources/` giữ archive đã xác minh, `source_data/` giữ ảnh và metadata nguồn, `padding/` giữ lựa chọn detector, `derived_data/` giữ đầu vào huấn luyện. Dữ liệu lớn không nằm trong Git; xem [giao thức](docs/Giao_Thuc_Thuc_Nghiem_Sua_Chua.md) để tái tạo đúng nguồn, hash và split.

```bash
~/.venv/bin/python scripts/run_repair_training.py \
  --data-root results_v2/revision_20261025/derived_data \
  --source-manifest results_v2/revision_20261025/source_data/metadata/manifest.csv \
  --results-root results_v2/revision_20261025/full_experiment \
  --weights assets/pretrained/mobilenet_v3_small-047dcff4.pth --device cuda
```

Lệnh mặc định chưa đánh giá test. Chỉ bật `--evaluate-test` sau khi khóa lựa chọn validation theo giao thức. Dùng thư mục phiên mới khi đổi cấu hình; không ghi đè output đã có.

`scripts/submit_repair_experiment.py` tạo gói Kaggle; `scripts/fetch_repair_experiment.py` tải, kiểm chứng và đo CPU khi có kết quả full. Các thao tác này cần tài khoản và được chạy riêng, không thuộc thao tác dọn repo.

Bộ notebook `notebooks/kaggle_v2/` vẫn hỗ trợ workflow v2 một seed; notebook `07_interactive_workflow.ipynb` chạy từng cell. Đây không phải giao thức sửa chữa ba seed; dùng các script `repair` cho revision hiện hành.

Dataset `data_v2/` và bản archive local cũ đã được dọn. Không dùng dataset revision để benchmark model manual_002 vì khác manifest và preprocessing. Muốn đo lại classifier manual_002 phải khôi phục đúng dataset của phiên đó và truyền đường dẫn rõ ràng; chạy webcam không cần khôi phục dataset.

## 7. Source, kiểm thử và phạm vi public

```text
handgesture/           # preprocessing, data, models, train, webcam, benchmark
scripts/               # CLI, notebook generator và Kaggle tools
notebooks/kaggle_v2/    # notebook phân phối, output trống
requirements/          # dependency local/Kaggle/tools
docs/                  # protocol, phân tích và checklist
reports/revision_20261025/ # EDA của phiên chính
reports/manual_002/    # số liệu đối chiếu của bộ model webcam đang dùng
artifacts/manual_002.json  # SHA-256 và thông tin gói checkpoint
assets/mediapipe/      # detector dùng cho webcam
```

```bash
python -m pytest -q
```

Test không cần camera, GPU, mạng hoặc dataset tải ngoài. Để sinh lại notebook v2: `python scripts/build_v2_notebooks.py` (sinh cả notebook tương tác). Notebook đã thực thi chứa ảnh nguồn, gallery ảnh, baseline local, raw dataset, video và đề cương có thông tin sinh viên không được đưa lên phần public này. Checkpoint ở Release, các lượt thực nghiệm mới và venv được gitignore. [Bản đồ source](docs/source_map.md), [CLI](scripts/README.md), [notebook](notebooks/README.md).
