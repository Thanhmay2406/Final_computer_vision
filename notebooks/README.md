# Notebook v2

| Vị trí | Vai trò |
|---|---|
| `kaggle_v2/07_interactive_workflow.ipynb` | Chạy từng cell trên Kaggle; smoke mặc định, test có cờ riêng |
| `kaggle_v2/00`–`05` | Preprocessing, RF, MLP, CNN candidates, finalize và compare tách bước |
| `kaggle_v2/06_full_experiment.ipynb` | Workflow v2 tự động |
| `EDA.ipynb` | Snapshot EDA nguồn lịch sử, giữ để tái tạo hình trong báo cáo hiện tại |

Bộ notebook v2 là workflow một seed. Phiên chính `revision_20261025` sử dụng giao thức ba seed và split theo người qua các script repair; xem [giao thức](../docs/Giao_Thuc_Thuc_Nghiem_Sua_Chua.md) và [EDA mới](../reports/revision_20261025/eda/README.md).

Notebook phân phối nhúng source từ `handgesture/` và `scripts/`, không chứa output. Sinh lại bằng `python scripts/build_v2_notebooks.py`; bộ sinh này gọi cả `build_interactive_notebook.py`. Không sửa source nhúng bằng tay.

Notebook baseline và snapshot train manual_002 đã dọn. `EDA.ipynb` chứa output ảnh lịch sử, là tài nguyên báo cáo local được Git bỏ qua; không chạy lại bằng ảnh baseline đã xóa. Bộ xuất `reports/final/eda/export_eda.py` đọc snapshot và metadata còn giữ.

Model webcam vẫn dùng manual_002 như [README](../README.md). Số liệu cũ tại [reports/manual_002](../reports/manual_002/README.md), không trộn với revision mới.
