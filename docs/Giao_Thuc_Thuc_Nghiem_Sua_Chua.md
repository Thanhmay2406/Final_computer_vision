# Giao thức thực nghiệm sửa chữa báo cáo nhận diện cử chỉ tay

Ngày cập nhật: 25/10/2026. Tài liệu ghi nhận giao thức đã triển khai và bằng chứng chuẩn bị dữ liệu. Kết quả huấn luyện full mới chưa được xác nhận tại thời điểm lập tài liệu; chỉ số smoke không phải kết quả chất lượng.

## Mục tiêu và quan hệ với báo cáo cũ

So sánh ba pipeline hoàn chỉnh: MediaPipe → landmark → RF; MediaPipe → landmark → MLP; MediaPipe → ROI RGB → CNN. CNN được chọn giữa GAP, spatial và MobileNetV3-Small bằng validation trung bình ba seed. Không diễn giải chênh lệch là tác động riêng của RGB, pretrained hoặc pooling.

Phiên `manual_002` giữ nguyên làm thực nghiệm thăm dò. Phiên sửa chữa dùng dữ liệu, phép chia và padding khác, vì vậy không lấy chênh lệch Accuracy cũ–mới làm bằng chứng cải tiến mô hình trên cùng bài kiểm tra.

## Nguồn và tiêu chí nhận ảnh

Nguồn gốc là HaGRID v1; bản ảnh truy xuất là [HaGRID Sample 120k 384p của cj-mills](https://huggingface.co/datasets/cj-mills/hagrid-sample-120k-384p), revision `61d5663f48cf742257c0ec3666a5bda8a19bc86f`. Đây là ảnh giữ trường nhìn nguồn, đã giảm độ phân giải; không gọi là ảnh FullHD nguyên độ phân giải. Bản ảnh đã crop 224×224 của thực nghiệm cũ không được dùng thay ảnh nguồn trong phiên mới.

- Archive: `hagrid-sample-120k-384p.zip`, 3.487.867.278 byte.
- SHA-256 đã khớp công bố: `4abf80c961c45adfad400d3ca52a4ad0f097d0fc80106ac67875ae118f58bed5`.
- Tham chiếu mã nguồn HaGRID v1: commit `116ee6b548f5611d543768ad9991f33f140f979d` tại [repository tác giả](https://github.com/hukenovs/hagrid/tree/116ee6b548f5611d543768ad9991f33f140f979d).
- Giữ đúng một bounding box được chú thích, nhãn thuộc `fist, one, peace, three, four, palm`, bbox hữu hạn và hợp lệ, có `user_id`, có ảnh tương ứng trong archive.
- Tiêu chí là một bàn tay **được chú thích**; chưa có kiểm tra thủ công toàn bộ ảnh để bảo đảm không còn bàn tay chưa được chú thích.
- Annotation đi kèm bao phủ nhiều ảnh hơn bản sample. Có 97.852 annotation hợp lệ không có ảnh trong archive sample; không đếm chúng là lỗi đọc ảnh hay detector thất bại.

Đã truy xuất [văn bản giấy phép gốc](https://github.com/hukenovs/hagrid/blob/116ee6b548f5611d543768ad9991f33f140f979d/license/en_us.pdf). Văn bản ghi đây không phải giấy phép Creative Commons; metadata CC BY-SA của mirror và CC0 của bản Kaggle đăng lại không thay thế văn bản nguồn. Hồ sơ local giữ nguyên PDF, README và checksum để đối chiếu. Việc tải và chuẩn bị dữ liệu không phải tuyên bố về quyền tái phân phối công khai.

## Phép chia và rà soát ảnh tương tự

Chia ngẫu nhiên **theo người**, seed 42: lấy khoảng 70% người cho train, phần còn lại chia đôi validation/test. Không tìm seed theo kết quả mô hình. Danh sách người được sắp xếp để phép chia không phụ thuộc thứ tự dòng manifest. Mỗi tập phải đủ sáu lớp.

Trước khi khóa manifest, rà soát dHash64 với khoảng cách tối đa3 bit giữa các tập; loại cả hai phía của mỗi cặp ứng viên. Đã loại 75 ảnh trong 32.622 ảnh đủ điều kiện ban đầu. Đây là biện pháp bảo thủ: có thể loại nhầm ảnh khác nhau và không bảo đảm tìm hết ảnh gần trùng, cùng nền hoặc cùng phiên. Danh sách cặp và ảnh loại được giữ để kiểm tra.

| Tập | Ảnh nguồn cuối | Người |
|---|---:|---:|
| Train | 22.269 | 5.207 |
| Validation | 4.911 | 1.116 |
| Test | 5.367 | 1.115 |
| Tổng | 32.547 | 7.438 |

Đã nối 38.687/38.687 UUID lịch sử với annotation người. Có 1.084/1.115 người test mới xuất hiện trong dữ liệu lịch sử; chỉ 32 ảnh thuộc 31 người test chưa xuất hiện. Vì vậy, test mới độc lập theo người với **train mới**, nhưng không phải tập chưa từng được quan sát trong toàn bộ dự án. Không dùng tập32 ảnh này để khẳng định hiệu quả suy rộng ổn định theo lớp.

SHA-256 manifest nguồn đã khóa: `fdd5bf3d422c0fadf973cf5450bda649bdd243a647e800b62a62cc8c4a90dadf`.

## Lựa chọn detector và dữ liệu dẫn xuất

Giữ MediaPipe 0.10.21, IMAGE offline, tối đa một bàn tay, các ngưỡng0,5; ROI scale1,4. Trích xuất landmark và ROI bằng cùng code. Bbox nhãn thật không được dùng tạo ROI cho classifier.

So sánh padding0%,25%,50% trên **toàn 4.911 ảnh validation**. Chọn macro coverage của sáu lớp cao nhất, hòa thì dùng padding nhỏ hơn. Coverage ở đây là tỷ lệ tạo được đầy đủ đầu vào hợp lệ, không phải độ chính xác định vị bbox hoặc landmark.

| Padding mỗi phía | Số hợp lệ | Macro coverage |
|---|---:|---:|
| 0% | 4.621/4.911 | 94,0963% |
| 25% | 4.229/4.911 | 86,1253% |
| 50% | 3.203/4.911 | 65,2357% |

Đã chọn **0%** trước huấn luyện và đánh giá classifier trên test. Kết quả này chỉ áp dụng tập ảnh toàn cảnh và điều kiện probe hiện tại; không suy ra padding0 luôn tốt hơn trên ảnh crop hoặc webcam.

| Tập | Nguồn | Hợp lệ | Bị loại |
|---|---:|---:|---:|
| Train | 22.269 | 20.442 | 1.827 |
| Validation | 4.911 | 4.621 | 290 |
| Test | 5.367 | 4.715 | 652 |
| Tổng | 32.547 | 29.778 | 2.769 |

Toàn bộ 2.769 trường hợp bị loại được ghi `no_hand` trong phiên chuẩn bị này. Manifest hợp lệ và log loại đều giữ `user_id`, nhãn và split; tổng hai phần phải khớp nguồn. Quy trình vẫn phân biệt `invalid` nếu gặp lỗi hình học hoặc ROI ở dữ liệu khác.

## Huấn luyện và mở test

- Giữ cấu hình mô hình tại [pipeline v2](pipeline_v2.md); chỉ thay dữ liệu và preprocessing bằng phiên đã khóa.
- Chạy RF, MLP, GAP, spatial, MobileNetV3-Small cho từng seed 42,43,44 trên cùng split theo người.
- Chọn checkpoint mỗi lượt bằng validation macro-F1 rồi validation loss. Chọn kiến trúc CNN bằng macro-F1 validation trung bình ba seed, hòa dùng validation loss trung bình.
- Lưu `cross_seed_selection.json` trước test. Khóa checkpoint theo seed/architecture và hash, không dựa vào đường dẫn local/Kaggle.
- Chỉ mở test khi truyền `--evaluate-test`. Cùng kiến trúc CNN đã chọn được đánh giá ở cả ba seed; không chọn seed theo test.
- Khi tiếp tục chạy, kết quả final phải khớp seed, cấu hình, protocol và hash checkpoint của các lượt train đã đăng ký; kiểm tra nội bộ file final riêng lẻ chưa đủ.
- Smoke đã hoàn tất trên ảnh thật, MediaPipe thật và trọng số ImageNet chính thức, gồm 15 lượt train và 9 model final. Smoke chỉ kiểm chứng kỹ thuật.

## Chỉ số và ranh giới đo

Bảng chính phải trình bày coverage trên ảnh nguồn, Accuracy/macro-F1 có điều kiện trên ảnh hợp lệ và tỷ lệ đúng trên toàn test nguồn. Recall theo lớp dùng số ảnh đúng chia cho số ảnh nguồn thật của lớp; ảnh detector thất bại là không nhận diện đúng.

Khoảng tin cậy seed 42 dùng 2.000 paired bootstrap theo `user_id`, seed 42; mọi mô hình dùng cùng bội số lấy mẫu người. Báo cáo khoảng 95% cho coverage, Accuracy và macro-F1 có điều kiện, tỷ lệ đúng nguồn, macro-Recall nguồn cùng chênh lệch theo cặp. Biến thiên ba seed được trình bày riêng. Không coi ba seed là ba bộ ảnh test độc lập.

Benchmark mới trên CPU dùng cùng 200 ID ảnh nguồn, seed lấy mẫu 42, batch 1, một luồng, warm-up 20. Hai phạm vi:

1. Đầu vào mô hình đã sẵn sàng → dự đoán; scaler và transform ảnh nằm ngoài timer cho mọi nhánh.
2. RGB đã giải mã trong bộ nhớ → MediaPipe IMAGE → chuẩn bị đầu vào → dự đoán; báo cáo riêng mọi ảnh và ảnh tạo được dự đoán.

Ghi p50/p95, trạng thái và số mẫu thực tế. Không tính camera, đọc/giải mã file hoặc hiển thị; không gọi đây là FPS webcam. Dữ liệu webcam cũ vẫn là ba phiên khác đầu vào, thiếu nhãn từng frame.

## Artifact và lệnh chạy

Cập nhật đường dẫn môi trường local ngày 27/10/2026: dùng `~/.venv` hiện có (Python 3.14.8, MediaPipe 1.1.0), giữ nguyên các dependency. Môi trường này chưa tương thích detector MediaPipe 0.10.21 đã khóa trong giao thức; bước dựng nguồn không dùng detector, còn probe/preprocessing/benchmark cần detector tương thích. Webcam đã có profile riêng `shared-python314` để dùng runtime hiện tại và ghi fingerprint thực thi riêng; profile này không áp dụng cho probe, preprocessing hoặc huấn luyện offline. Việc đổi đường dẫn không thay đổi giao thức hoặc xác nhận môi trường mới tái lập được toàn bộ thực nghiệm.

Workspace tác giả lưu riêng tại `results_v2/revision_20261025/`: `sources/`, `source_data/`, `padding/`, `derived_data/`, các log smoke và kiểm chứng. Dữ liệu lớn và checkpoint không nằm trong Git.

```bash
# Tái tạo nguồn từ archive đã xác minh
~/.venv/bin/python scripts/repair_experiment.py source \
  --archive results_v2/revision_20261025/sources/hagrid-sample-120k-384p.zip \
  --output results_v2/revision_20261025/source_data \
  --source-version hagrid-v1-cjmills-sample120k-384p-sha256-4abf80c961c4 \
  --sha256 4abf80c961c45adfad400d3ca52a4ad0f097d0fc80106ac67875ae118f58bed5 \
  --legacy-manifest data/metadata/manifest.csv

# Probe chỉ trên validation; output phải là thư mục mới
~/.venv/bin/python scripts/repair_experiment.py padding \
  --source results_v2/revision_20261025/source_data \
  --detector assets/mediapipe/hand_landmarker.task \
  --output results_v2/revision_20261025/padding --workers 4

# Huấn luyện và khóa lựa chọn, mặc định chưa mở test
~/.venv/bin/python scripts/run_repair_training.py \
  --data-root results_v2/revision_20261025/derived_data \
  --source-manifest results_v2/revision_20261025/source_data/metadata/manifest.csv \
  --results-root results_v2/revision_20261025/full_experiment \
  --weights assets/pretrained/mobilenet_v3_small-047dcff4.pth --device cuda
```

Các lệnh nguồn và probe từ chối ghi đè; không chạy lại vào output đã hoàn tất. Khi nguồn, cấu hình hoặc mã thay đổi, tạo phiên khác. Test được mở bằng cờ đã nêu sau khi lựa chọn được khóa; mọi lần mở test và thay đổi sau đó phải được ghi nhận.

## Trạng thái thực thi trên Kaggle

Dataset input đã được xác nhận `ready` và `private`. [Notebook thực nghiệm](https://www.kaggle.com/code/thanhmay2406/gesture-grouped-three-seed-20261025) phiên bản 2 được gửi ngày 25/10/2026, có GPU smoke trước full và chưa mở test trong smoke GPU. Việc gửi thành công không đồng nghĩa huấn luyện full đã hoàn tất.

Kaggle tự giải nén archive khi tạo dataset. Bộ đọc input hỗ trợ cả ZIP nguyên và thư mục đã giải nén: trường hợp ZIP kiểm tra hash archive; trường hợp giải nén kiểm tra 11 file metadata theo hash đã khóa, rồi kiểm tra từng ảnh ROI theo manifest. Hash archive gốc được giữ làm định danh nguồn đóng gói, không trình bày là phép hash trực tiếp trên một ZIP không còn tồn tại tại mount Kaggle.

Theo dõi có thời hạn 13 giờ; khi remote hoàn tất sẽ tải output, kiểm tra hash, kiểm chứng seed/checkpoint và số liệu, rồi đo CPU. Trạng thái nằm trong `results_v2/revision_20261025/watcher_state.json`; khi hoàn tất có `retrieval_verification.json` và `verified_results.md`. Báo cáo DOCX chưa được thay bằng kết quả mới trước khi những bước này đạt.
