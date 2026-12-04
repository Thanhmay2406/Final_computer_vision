# Hình chuẩn bị cho báo cáo

F01–F07 đã xuất từ tài nguyên local; chưa chèn vào DOCX. Không mở camera, không huấn luyện hoặc benchmark.

Nguồn: 32.547 ảnh; 29.778 hợp lệ; test hợp lệ 4.715 / test nguồn 5.367. F06/F07 là giao diện lịch sử, không phải kết quả checkpoint mới.

## Danh mục

| ID | Nội dung và phạm vi | File |
|---|---|---|
| F01 | Quy trình ngoại tuyến và suy luận camera theo mã hiện tại; số mẫu classifier lấy từ manifest hợp lệ. Tiêu đề và ghi chú diễn giải nằm trong báo cáo, không đặt trong ảnh. | [F01_quy_trinh_hien_tai.png](F01_quy_trinh_hien_tai.png), [F01_quy_trinh_hien_tai.svg](F01_quy_trinh_hien_tai.svg) |
| F02 | Một mẫu peace thuộc train: ảnh nguồn với hộp ROI, phép chiếu x/y của 21 landmark chuẩn hóa và ROI. Không phải landmark thô chồng lên ảnh; z vẫn thuộc vector 63 chiều. | [F02_landmark_roi.png](F02_landmark_roi.png), [F02_landmark_roi.svg](F02_landmark_roi.svg) |
| F03 | Phân bố ảnh, tỷ lệ tạo đầu vào hợp lệ và số người. Ba tập không giao user_id trong phiên này; coverage không phải Accuracy, không bảo đảm test chưa từng được dự án quan sát. | [F03a_phan_bo_anh.png](F03a_phan_bo_anh.png), [F03a_phan_bo_anh.svg](F03a_phan_bo_anh.svg), [F03b_coverage_nguoi.png](F03b_coverage_nguoi.png), [F03b_coverage_nguoi.svg](F03b_coverage_nguoi.svg) |
| F04 | Đặc điểm ảnh nguồn và coverage. Bbox diện tích lấy từ annotation, khác ROI landmark; quan hệ thống kê này chưa chứng minh nguyên nhân thất bại. | [F04a_anh_theo_nguoi.png](F04a_anh_theo_nguoi.png), [F04a_anh_theo_nguoi.svg](F04a_anh_theo_nguoi.svg), [F04b_ty_le_khung.png](F04b_ty_le_khung.png), [F04b_ty_le_khung.svg](F04b_ty_le_khung.svg), [F04c_coverage_dien_tich.png](F04c_coverage_dien_tich.png), [F04c_coverage_dien_tich.svg](F04c_coverage_dien_tich.svg) |
| F05 | Sáu mẫu train được giữ nguyên từ gallery đã khóa; ảnh nguồn và ROI cùng ID. Khung cam là ROI landmark; ánh xạ lớp phục vụ số 0–5 và ba cử chỉ RPS. | [F05a_nguon_roi.png](F05a_nguon_roi.png), [F05a_nguon_roi.svg](F05a_nguon_roi.svg), [F05b_nguon_roi.png](F05b_nguon_roi.png), [F05b_nguon_roi.svg](F05b_nguon_roi.svg) |
| F06 | Giao diện số đếm · 0–5. Các ảnh lịch sử mang mốc 20/10/2026 trong tên file; chưa xác định đầy đủ checkpoint/runtime, không đại diện chất lượng model mới. | [F06_so_dem.png](F06_so_dem.png) |
| F07 | Giao diện kéo–búa–bao. Các ảnh lịch sử mang mốc 20/10/2026 trong tên file; chưa xác định đầy đủ checkpoint/runtime, không đại diện chất lượng model mới. | [F07_keo_bua_bao.png](F07_keo_bua_bao.png) |

## Trạng thái còn chờ

F08: miễn thu thập no_hand/uncertain theo yêu cầu; ô ngoài bộ ba RPS đã ghép trong F07.

F09–F12: chờ artifact full được xác minh và benchmark mới. Không có hình giả/placeholder kết quả. Trạng thái Kaggle quan sát chỉ đọc ở lượt lập kế hoạch ngày 28/10/2026 là CANCEL_ACKNOWLEDGED; script sinh hình không kiểm tra Kaggle và không gọi retrieval có thể tái nhập huấn luyện.

## Sử dụng trong Word

- F01 nên dành một trang; F03/F04/F05 đã tách ô/dải để bố trí dễ đọc, giữ cùng ID trong caption.
- F06 là hai cột × ba hàng, F07 hai cột × hai hàng. Nếu overlay quá nhỏ ở khổ in, dùng các ảnh riêng trong [webcam_panels](webcam_panels/) ở kích thước lớn hơn. Không suy FPS benchmark từ screenshot.
- SVG giữ vector cho sơ đồ/biểu đồ; SVG có ảnh dataset vẫn chứa bitmap nguồn. PNG xuất 300 dpi; metadata DPI của screenshot không tạo thêm chi tiết gốc.
- Caption phải giữ giới hạn lịch sử và phạm vi coverage. Công thức đầy đủ vẫn là Equation Word, không thay bằng F02.
- Chưa render DOCX; cần kiểm tra bố cục/caption sau khi thực sự chèn hình.

## Tái tạo và kiểm chứng

Từ gốc repository, dùng môi trường chung đã có. Thư mục output phải mới hoặc trống:

```bash
~/.venv/bin/python -B scripts/build_report_figures.py --output /tmp/handgesture-report-figures-new
```

Không có tùy chọn ghi đè. [figure_manifest.json](figure_manifest.json) giữ hash input/output, ID train, crop box và vị trí pixel screenshot trong collage. Tham số --verify-only kiểm tra input mà không xuất hình.

Các liên kết dữ liệu trong manifest phụ thuộc workspace local. Giữ attribution/giấy phép nguồn khi sử dụng ảnh; không coi việc tạo hình là quyền tái phân phối dataset.

## Bản thay thế Hình 1

F01 hiện dùng bản `F01_quy_trinh_hien_tai`: chỉ có các khối và mũi tên, không có tiêu đề chung, nhãn A/B hoặc ghi chú nhỏ bên ngoài. Số 29.778 là tổng đầu vào classifier hợp lệ, gồm train 20.442, validation 4.621 và test 4.715. Tổng 32.547 ảnh nguồn được giải thích trong văn bản báo cáo. Các file F01 trước đó được giữ để đối chiếu, không còn được Markdown tham chiếu.

Nguồn tái tạo riêng: `scripts/build_current_overview.py`; dùng `--output` trỏ tới thư mục mới khi file F01 đã tồn tại. Script tổng `build_report_figures.py` vẫn giữ thiết kế F01 ban đầu; bản thay thế có [hồ sơ nguồn riêng](F01_quy_trinh_hien_tai_source.json). Khi tái tạo cả bộ, dùng script riêng để tạo F01 đang sử dụng.
