# Runtime webcam Python 3.14 — kiểm chứng ngày 27/10/2026

Dự án chạy webcam trên CPU bằng `~/.venv` hiện có với profile riêng `shared-python314`. Không cài thêm gói, không đổi Python, không huấn luyện lại và không tải CUDA/Kaggle tools.

```bash
~/.venv/bin/python scripts/webcam_demo.py --runtime-profile shared-python314 --model mlp
```

Đổi `--model rf|mlp|cnn`; mặc định dùng checkpoint local `results_v2/kaggle_full_manual_002/experiment/final`. Nhấp vào cửa sổ webcam trước khi bấm m/q/Esc. Đóng ứng dụng khác đang dùng camera nếu thiết bị bận.

## Nguyên nhân và cách sửa

Tiến trình detector ban đầu nhận SIGKILL tại bước khởi tạo native, chưa mở camera, bộ nhớ đỉnh khoảng 154 MB; bộ đếm OOM không ghi nhận sự kiện. Import MediaPipe kéo theo sounddevice/PortAudio/PipeWire và đổi RLIMIT_RTTIME soft/hard từ (-1,-1) thành (0,0). Đặt `DISABLE_RTKIT=1` trước import trong riêng tiến trình chạy vision giữ nguyên giới hạn và detector VIDEO hoạt động. Không chỉnh dịch vụ hoặc cấu hình âm thanh toàn hệ thống. PipeWire mô tả biến này trong [tài liệu môi trường](https://docs.pipewire.org/page_man_pipewire_1.html); [issue MediaPipe tương tự](https://github.com/google-ai-edge/mediapipe/issues/6375) là đầu mối chẩn đoán, không phải xác nhận cùng nguyên nhân cho mọi máy.

CLI kiểm tra native trong tiến trình con trước khi mở camera, ghi rõ lỗi signal/timeout. Nếu MediaPipe đã được import trong tiến trình và hard limit bằng 0, yêu cầu khởi động tiến trình mới. Thư mục font Qt không tồn tại trong OpenCV wheel được thay bằng thư mục font hệ thống có sẵn cho riêng tiến trình.

## Tính toàn vẹn và tương thích

- Profile checkpoint mặc định vẫn khóa runtime huấn luyện. Profile Python 3.14 chỉ thay trường phiên bản detector trong bản cấu hình thực thi; giữ nguyên hình học, ngưỡng, ROI, class mapping và cấu hình huấn luyện gốc.
- 67 file checkpoint/tài nguyên được đối chiếu SHA-256 trước/sau, không đổi. Không chỉnh model, scaler, metric hoặc manifest của thực nghiệm cũ.
- Cảnh báo sklearn 1.6.1 → 1.9.1 của RF/StandardScaler được ghi vào protocol. RF được đối chiếu xác suất với phép duyệt trực tiếp cây đã lưu; scaler được đối chiếu với mean/scale đã lưu trên 67 đầu vào hữu hạn có kiểm soát. Không fit lại estimator và không bỏ qua phiên bản chưa được hỗ trợ.
- Deployment benchmark của runtime cũ không được dùng để chọn model trong runtime mới. Dùng `--model` rõ ràng.
- Dependencies webcam ở `requirements/webcam.txt` và `requirements/webcam-torch.txt`; `pip check` đạt. Torch/Torchvision CPU cần cho suy luận; không gồm notebook, test hoặc Kaggle tools.

## Kiểm tra thực tế

Detector VIDEO xử lý thành công frame trống (`no_hand`) và sáu ảnh train đại diện đã chọn sẵn trong EDA revision. Ba predictor trả phân bố xác suất sáu lớp hợp lệ trên các đầu vào này. Không tính Accuracy từ gallery sáu ảnh.

Camera 0, 640×480, mỗi model 30 frame warm-up và 300 frame đo, có cửa sổ hiển thị:

| Model | Frame đo | Frame có tay | FPS | Median / p95 tổng (ms) |
|---|---:|---:|---:|---:|
| RF | 300 | 241 | 16.64 | 60.24 / 70.61 |
| MLP | 300 | 0 | 16.65 | 60.17 / 72.92 |
| CNN | 300 | 0 | 16.65 | 59.90 / 72.23 |

Các lượt khác đầu vào; MLP/CNN không có tay trong lượt đo giới hạn frame nên không dùng bảng này để so hiệu năng classifier hoặc chứng minh FPS khi nhận diện tay. RF có frame có tay lẫn không có tay; log no_hand không giữ nhãn cũ.

Người dùng xác nhận m đổi count/rps, q và Esc đều thoát được trên cửa sổ thật. Log hai lượt thủ công ghi `complete=true`, `termination_reason=user_exit`; lượt q ghi một lần đổi chế độ. Thử gửi phím tự động ban đầu không đáng tin trên desktop này; chúng không được dùng làm bằng chứng nghiệm thu phím.

Chỉ lưu CSV timing/trạng thái và JSON protocol/summary cùng log. Không lưu ảnh/video webcam. Bằng chứng local tại `results_v2/webcam_runtime_20261027/acceptance.json`, `real_runtime_verification.json`, `camera_rf/`, `camera_mlp/`, `camera_cnn/`, `manual_q/` và `manual_esc/`.

Đây là xác nhận vận hành trên máy hiện tại, không khẳng định Accuracy webcam hoặc tái lập chất lượng của runtime huấn luyện. Các record giữ riêng fingerprint huấn luyện và fingerprint runtime mới.

## Kiểm thử và rà soát

Bộ test cuối: **121 passed, 2 warnings** trong 53,45 giây. Hai cảnh báo multiprocessing/fork có sẵn trên Python 3.14, không phải lỗi kiểm thử. Test mới bảo vệ fingerprint gốc, từ chối runtime chưa hỗ trợ, kiểm tra lỗi SIGKILL/đầu ra native, RF/scaler, artifact bị sửa, deployment benchmark khác runtime và quyền sở hữu việc đóng tài nguyên.

Rà soát độc lập phát hiện nguy cơ đóng detector hai lần trên runtime cũ; đã tái hiện bằng detector không cho đóng lặp, sửa để run_stream sở hữu cleanup sau khi đã kiểm tra đối số. Test hồi quy chuyển từ lỗi sang đạt. Kiểm chứng artifact ba model, liên kết tài liệu và `git diff --check` đều đạt. Không commit hoặc push thay đổi.
