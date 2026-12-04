# Sơ đồ quy trình tổng thể

`quy_trinh_tong_the.tex` là sơ đồ TikZ độc lập, chữ tiếng Việt UTF-8. Phần A mô tả chuẩn bị dữ liệu, huấn luyện và đánh giá; phần B mô tả suy luận webcam. Ba bộ phân loại là các lựa chọn độc lập, không phải ensemble.

Bố cục hiện tại gồm hai cột đặt cạnh nhau. Cột offline rộng hơn để thể hiện hai dạng biểu diễn; RF và MLP dùng chung nhánh landmark. Cột webcam thể hiện luồng suy luận từ trên xuống. Đường nét đứt giữa hai cột biểu thị việc nạp mô hình và cấu hình đã lưu; đường màu đỏ bỏ qua bộ phân loại khi không có tay hoặc hình học không hợp lệ. Khối mô hình và khối tiền xử lý được rút gọn để dành chi tiết cho phần thuyết minh.

Các số liệu chi tiết không đưa hết lên hình: nguồn train / validation / test là 27.080 / 5.803 / 5.804 ảnh; danh sách lớp là fist, one, peace, three, four, palm. Không có tay được trả về `no_hand`; hình học lỗi hoặc dự đoán chưa đủ tin cậy/ổn định được trả về `uncertain`.

Biên dịch bằng XeLaTeX hoặc Tectonic, cần font DejaVu Serif và DejaVu Sans:

```bash
xelatex -halt-on-error -output-directory=reports/final/latex reports/final/latex/quy_trinh_tong_the.tex
# Hoặc:
tectonic --outdir reports/final/latex reports/final/latex/quy_trinh_tong_the.tex
```

PDF giữ đồ họa vector. PNG trong `../img/quy_trinh_tong_the.png` dùng để chèn vào Word tại mục 3.1.3. Sơ đồ có nhiều bước nên nên đặt rộng toàn trang, tránh thu nhỏ khiến chữ khó đọc.

Chú thích đề xuất: **Hình X. Quy trình tổng thể của hệ thống nhận diện cử chỉ tay tĩnh, gồm chuẩn bị dữ liệu, huấn luyện và đánh giá offline, và suy luận webcam với mô hình đã chọn.**

Khi dùng trong tài liệu LaTeX khác, chèn PDF bằng `graphicx`:

```latex
\begin{figure}[p]
  \centering
  \includegraphics[width=\textwidth,height=0.90\textheight,keepaspectratio]
    {quy_trinh_tong_the.pdf}
  \caption{Quy trình tổng thể của hệ thống nhận diện cử chỉ tay tĩnh.}
  \label{fig:quy-trinh-tong-the}
\end{figure}
```

Đối chiếu nội dung: `handgesture/preprocessing.py`, `handgesture/training.py`, `handgesture/models.py`, `handgesture/live.py`, `docs/pipeline_v2.md` và `reports/manual_002/dataset/preparation_report.json`.

Số lượng mẫu là của phiên full v2 dùng trong báo cáo. Sơ đồ không khẳng định chia tập độc lập theo người hay test chưa từng được xem trong toàn bộ dự án. Hình không thay thế kết quả benchmark và chưa được chèn vào file Word.
