# NHẬN DIỆN CỬ CHỈ BIỂU DIỄN SỐ 0–5 VÀ KÉO–BÚA–BAO

**BỘ CÔNG THƯƠNG**  
**TRƯỜNG ĐẠI HỌC CÔNG NGHIỆP THÀNH PHỐ HỒ CHÍ MINH**  
**KHOA CÔNG NGHỆ THÔNG TIN**

**BÁO CÁO CUỐI KỲ**

**Môn học:** Thị giác máy tính  
**Giảng viên hướng dẫn:** Lê Thị Vĩnh Thanh  
**Lớp:** DHKHMT19A  
**Nhóm thực hiện:** Nhóm 08

| STT | Họ và tên | Mã số sinh viên |
|---|---|---|
| 1 | Đặng Thanh May | 23720441 |
| 2 | Tô Văn Tài | 23718491 |
| 3 | Nguyễn Hữu Thịnh | 23714291 |
| 4 | Nguyễn Minh Thoại | 23682981 |
| 5 | Nguyễn Phan Anh Khoa | 23696801 |
| 6 | Mai Vân Long | 23730631 |
| 7 | Nguyễn Quang Trường | 23734691 |

## MỤC LỤC

- [Tóm tắt](#tom-tat)
- [1. Giới thiệu](#chuong-1)
- [2. Cơ sở phương pháp và công trình liên quan](#chuong-2)
- [3. Phương pháp và thiết kế thực nghiệm](#chuong-3)
- [4. Phân tích dữ liệu và kết quả thực nghiệm](#chuong-4)
- [5. Kết luận và hướng phát triển](#chuong-5)
- [Tài liệu tham khảo](#tai-lieu-tham-khao)

<a id="tom-tat"></a>
## TÓM TẮT

Đồ án xây dựng hệ thống nhận diện cử chỉ bàn tay biểu diễn các số từ 0 đến 5 và ba cử chỉ kéo, búa, bao từ ảnh và luồng camera RGB. Bộ dữ liệu cuối cùng gồm 29.778 ảnh hợp lệ thuộc sáu lớp, được chia theo người thành 20.442 ảnh huấn luyện, 4.621 ảnh xác thực (validation) và 4.715 ảnh kiểm tra. Hệ thống sử dụng MediaPipe để trích xuất 21 điểm mốc và vùng ảnh bàn tay. Nhóm đối chiếu hai dạng biểu diễn: vector 63 đặc trưng hình học cho Random Forest (RF) và mạng perceptron đa lớp (MLP); ảnh RGB của vùng bàn tay cho mạng nơ-ron tích chập (CNN) tự xây dựng và MobileNetV3-Small học chuyển giao. Giao thức thực nghiệm sử dụng ba seed huấn luyện trên cùng phép chia dữ liệu, lựa chọn mô hình bằng validation và đánh giá riêng chất lượng phân loại, độ bao phủ của bước phát hiện tay cùng chi phí xử lý. Ứng dụng cung cấp hai chế độ hiển thị số đếm và kéo–búa–bao từ cùng bộ phân loại sáu lớp. Dự đoán được lọc theo độ tin cậy và sự ổn định giữa các khung hình trước khi hiển thị. Phạm vi đánh giá phân biệt kết quả trên ảnh hợp lệ với tỷ lệ nhận diện đúng trên toàn bộ ảnh nguồn, nhằm phản ánh ảnh hưởng của bước phát hiện tay đến khả năng vận hành của hệ thống. Thực nghiệm ba seed chọn MobileNetV3-Small cho nhánh CNN; MLP đạt macro-F1 test trung bình 98,17%, cao nhất trong ba pipeline được đối chiếu.

**Từ khóa:** cử chỉ bàn tay; số 0–5; kéo–búa–bao; MediaPipe; landmark; Random Forest; MLP; CNN.

<a id="chuong-1"></a>
## 1. GIỚI THIỆU

### 1.1. Bối cảnh và ý nghĩa của đề tài

Cử chỉ bàn tay có thể được sử dụng để truyền đạt thông tin và điều khiển ứng dụng thông qua camera RGB. Trong những tình huống tương tác đơn giản, các tư thế biểu diễn số hoặc kéo–búa–bao tạo ra tập lệnh trực quan mà người dùng có thể thực hiện mà không cần thiết bị đeo. Tuy nhiên, ảnh bàn tay thay đổi theo góc nhìn, khoảng cách, ánh sáng, nền và mức độ che khuất giữa các ngón. Những biến thiên này tác động đến cả bước định vị bàn tay và bước phân loại cử chỉ.

Hai hướng biểu diễn được xem xét trong đồ án là điểm mốc hình học và ảnh RGB. Điểm mốc, gọi tắt là landmark, mô tả cấu trúc bàn tay bằng tập tọa độ có số chiều cố định. Ảnh RGB giữ lại thông tin thị giác của vùng bàn tay để mô hình học đặc trưng. MediaPipe cung cấp công cụ trích xuất landmark từ ảnh, còn các mạng như MobileNetV3 hướng đến bài toán thị giác trong điều kiện tài nguyên hạn chế [1](#ref-1), [6](#ref-6). Việc lựa chọn giữa các pipeline cần dựa trên chất lượng nhận diện và chi phí xử lý trong cùng điều kiện đánh giá.

### 1.2. Phát biểu bài toán

Bài toán của đồ án là nhận diện cử chỉ bàn tay biểu diễn số từ 0 đến 5 và các cử chỉ kéo, búa, bao từ ảnh hoặc khung hình camera RGB. Hệ thống xử lý tối đa một bàn tay tại mỗi thời điểm và phân loại tư thế vào một trong sáu lớp: nắm tay (fist), một ngón (one), hai ngón (peace), ba ngón (three), bốn ngón (four) và bàn tay mở (palm).

Cùng kết quả phân loại được sử dụng cho hai chế độ hiển thị. Ở chế độ số đếm, sáu lớp được ánh xạ lần lượt thành các số 0–5. Ở chế độ kéo–búa–bao, fist tương ứng búa, peace tương ứng kéo và palm tương ứng bao; các lớp còn lại được hiển thị là “Ngoài bộ cử chỉ”. Số hiển thị được xác định từ lớp dự đoán, không phải từ một thuật toán đếm ngón tay bằng luật.

Khi không phát hiện được tay, hệ thống thông báo không có bàn tay trong khung hình. Khi dự đoán chưa đủ tin cậy hoặc chưa ổn định, hệ thống thông báo chưa xác định được cử chỉ. Đây là các trạng thái vận hành, không phải hai lớp cử chỉ được huấn luyện thêm. Phạm vi đề tài chưa bao gồm nhận diện cử chỉ động, nhận diện chữ số in hoặc viết tay, dịch ngôn ngữ ký hiệu và logic xác định thắng thua của trò chơi kéo–búa–bao.

### 1.3. Mục tiêu tổng quát và mục tiêu cụ thể

Mục tiêu tổng quát là xây dựng và đánh giá hệ thống nhận diện cử chỉ biểu diễn số 0–5 và kéo–búa–bao, đồng thời so sánh các pipeline dựa trên landmark và ảnh RGB trong một giao thức thực nghiệm thống nhất.

Các mục tiêu cụ thể gồm:

1. Tổ chức bộ dữ liệu sáu lớp, kiểm soát nguồn và chia tập theo người; lưu được thông tin của cả mẫu hợp lệ và mẫu bị bước xử lý bàn tay từ chối.
2. Trích xuất landmark và vùng ảnh bàn tay bằng MediaPipe; chuẩn hóa đầu vào phù hợp với từng bộ phân loại.
3. Triển khai Random Forest, MLP và ba ứng viên CNN; sử dụng tập xác thực để chọn mô hình và kiến trúc CNN trên ba seed huấn luyện.
4. Đánh giá chất lượng trên ảnh hợp lệ, độ bao phủ trên ảnh nguồn và tỷ lệ nhận diện đúng của toàn pipeline; phân biệt biến thiên do seed với bất định do lấy mẫu người.
5. Cung cấp hai chế độ hiển thị trong ứng dụng camera và đo chi phí xử lý theo ranh giới thời gian được xác định rõ.

Mốc kỳ vọng nội bộ của đồ án là Accuracy từ 92% trên tập ảnh hợp lệ và tốc độ camera từ 15 FPS trong điều kiện đo được công bố. Hai mốc này là mục tiêu dự án, không phải tiêu chuẩn chung cho mọi hệ thống nhận diện cử chỉ. Mốc Accuracy được đối chiếu với kết quả từng seed tại mục 4.6; mốc FPS camera chưa được nghiệm thu định lượng.

### 1.4. Đóng góp và phạm vi so sánh

Nhóm đã tổ chức dữ liệu theo người tham gia và giữ cố định phép chia tập; triển khai quy trình tạo đồng thời landmark và vùng quan tâm của bàn tay (Region of Interest, ROI) cho cùng các mẫu hợp lệ; đồng thời xây dựng các nhánh phân loại và giao thức đánh giá tương ứng. Cách tổ chức này cho phép đối chiếu ba pipeline cuối trên cùng danh sách ảnh, thay vì so sánh các mô hình được đánh giá trên những tập mẫu khác nhau.

Đồ án là nghiên cứu ứng dụng các phương pháp hiện có. Phép so sánh xem xét những cấu hình triển khai cụ thể, trong đó đầu vào, kiến trúc, augmentation và tiền huấn luyện có thể cùng thay đổi. Vì vậy, chênh lệch giữa các nhánh chưa thể được quy riêng cho việc dùng ảnh RGB hay landmark.

### 1.5. Cấu trúc báo cáo

Chương 2 trình bày cơ sở phương pháp và vai trò của các công trình liên quan. Chương 3 mô tả quy trình xử lý, dữ liệu, mô hình và giao thức thực nghiệm. Chương 4 trình bày phân tích dữ liệu, kết quả huấn luyện, chất lượng nhận diện và chi phí xử lý. Chương 5 tổng hợp phần đã thực hiện, giới hạn và hướng phát triển. Phần cuối báo cáo liệt kê các tài liệu tham khảo được sử dụng.

<a id="chuong-2"></a>
## 2. CƠ SỞ PHƯƠNG PHÁP VÀ CÔNG TRÌNH LIÊN QUAN

### 2.1. Nhận diện cử chỉ tĩnh và biểu diễn đầu ra

Nhận diện cử chỉ tĩnh xác định tư thế bàn tay từ một ảnh hoặc một khung hình. Khác với nhận diện cử chỉ động, mô hình phân loại trong đồ án không học chuỗi chuyển động để quyết định nhãn. Thông tin thời gian chỉ được sử dụng ở bước lọc các dự đoán liên tiếp trong ứng dụng camera.

Tư thế và ý nghĩa hiển thị là hai mức biểu diễn khác nhau. Một tư thế như peace có thể được hiển thị thành số 2 hoặc “Kéo” tùy chế độ ứng dụng. Vì vậy, hệ thống duy trì sáu lớp cử chỉ và thực hiện ánh xạ đầu ra sau phân loại. Cách tổ chức này không cần một bộ phân loại chín lớp hoặc một mô hình kéo–búa–bao tách biệt.

### 2.2. MediaPipe và biểu diễn landmark

MediaPipe Hands đề xuất pipeline kết hợp phát hiện lòng bàn tay với ước lượng điểm mốc từ camera RGB [1](#ref-1). Trong triển khai của đồ án, Hand Landmarker cung cấp 21 điểm mốc cho mỗi bàn tay. Mỗi điểm có ba thành phần tọa độ; tọa độ x và y liên hệ với kích thước ảnh, còn z biểu diễn độ sâu tương đối. Bộ điểm này không đồng nghĩa với phép đo khoảng cách vật lý từ camera [2](#ref-2).

Hand Landmarker hỗ trợ các chế độ xử lý ảnh và video. Với ảnh độc lập, mỗi lần xử lý được xem như một đầu vào riêng. Với video, cơ chế theo dõi có thể sử dụng thông tin giữa các khung hình để giảm việc chạy lại bước phát hiện. Vì vậy, không giả định hai chế độ luôn tạo landmark hoàn toàn giống nhau trên cùng một khung hình [2](#ref-2).

Landmark cho phép mô tả bàn tay bằng một vector có kích thước cố định. Tuy nhiên, tọa độ trực tiếp vẫn chịu ảnh hưởng của vị trí và tỷ lệ bàn tay trong ảnh. Đồ án sử dụng phép dịch về cổ tay và chuẩn hóa theo khoảng cách lớn nhất đến cổ tay trước khi phân loại. Đây là lựa chọn xử lý của nhóm; công thức cụ thể được trình bày ở mục 3.2.2. Phép biến đổi giúp giảm ảnh hưởng của tịnh tiến và tỷ lệ, nhưng không bảo đảm bất biến đối với hướng quay hoặc góc nhìn.

### 2.3. Phân loại landmark bằng Random Forest và MLP

Random Forest kết hợp nhiều cây quyết định có thành phần ngẫu nhiên để tạo dự đoán tổng hợp [3](#ref-3). Trong đồ án, RF sử dụng trực tiếp vector hình học của bàn tay. Vai trò của nhánh này là cung cấp một phương án đối chứng không học biểu diễn từ ảnh RGB. Cấu hình số cây và độ sâu được xác định riêng cho thực nghiệm, không suy từ bài gốc thành thông số tối ưu cho mọi dữ liệu.

MLP là mạng truyền thẳng học ánh xạ phi tuyến từ vector đặc trưng đến các điểm số lớp. Các tầng tuyến tính và hàm ReLU cho phép kết hợp quan hệ giữa các tọa độ landmark. Dropout được sử dụng trong huấn luyện để hạn chế sự đồng thích nghi giữa các đơn vị [4](#ref-4). Ở suy luận, mạng được chuyển sang chế độ đánh giá để Dropout không tiếp tục loại ngẫu nhiên các đơn vị.

Đặc trưng của nhánh MLP được chuẩn hóa theo trung bình và độ lệch chuẩn của từng thành phần. Các thống kê được ước lượng trên train và giữ nguyên khi xử lý validation, test hoặc camera. Nhánh RF không sử dụng scaler trong cấu hình của đồ án. RF và bước chuẩn hóa đặc trưng được triển khai bằng scikit-learn; MLP cùng các CNN được triển khai bằng PyTorch [11](#ref-11), [12](#ref-12).

### 2.4. CNN và học chuyển giao

CNN khai thác quan hệ không gian trong ảnh thông qua các phép tích chập. Các khối tích chập, Batch Normalization, ReLU và pooling được kết hợp để tạo biểu diễn trước tầng phân loại. Batch Normalization thực hiện chuẩn hóa trong kiến trúc mạng theo mini-batch khi huấn luyện [5](#ref-5). Số khối, số kênh và cách gom đặc trưng của hai CNN tự xây dựng được mô tả cụ thể ở chương 3.

Global Average Pooling, viết tắt GAP, tổng hợp đặc trưng bằng cách lấy trung bình trên toàn bộ vùng không gian. Phương án spatial trong đồ án giữ một lưới đặc trưng 4×4 trước tầng tuyến tính. Hai phương án còn khác nhau ở phần phân loại và Dropout, nên chúng được xem là hai kiến trúc tổng thể thay vì một thí nghiệm chỉ thay đổi pooling.

MobileNetV3 được phát triển theo hướng cân bằng chất lượng với chi phí tính toán trên thiết bị có tài nguyên hạn chế [6](#ref-6). Nhóm sử dụng MobileNetV3-Small như một ứng viên học chuyển giao, khởi tạo từ trọng số ImageNet rồi thay tầng đầu ra cho sáu lớp cử chỉ. ImageNet là nguồn tiền huấn luyện biểu diễn thị giác, không phải tập dữ liệu cử chỉ được đánh giá trong đồ án [7](#ref-7). Việc chọn MobileNetV3-Small làm ứng viên chưa đồng nghĩa mô hình này có kết quả tốt nhất trong phiên hiện tại.

Nhánh ảnh RGB của đồ án vẫn phụ thuộc MediaPipe để tạo vùng bàn tay. Do đó, CNN không phải một bộ phân loại toàn ảnh độc lập với detector. Khi bước xử lý bàn tay không tạo được đầu vào hợp lệ, cả nhánh landmark và nhánh ảnh đều không đưa ra dự đoán phân loại cho mẫu đó.

### 2.5. Dữ liệu và thiết kế đánh giá

HaGRID là nguồn dữ liệu liên quan trực tiếp đến nhận diện cử chỉ bàn tay, có chú thích cử chỉ và bounding box [8](#ref-8). Đồ án sử dụng một tập con sáu lớp qua bản dữ liệu mẫu có độ phân giải 384p được chia sẻ bởi cj-mills [9](#ref-9). Tập con và phép chia của nhóm khác với thiết lập đánh giá trong công trình gốc; báo cáo không đối chiếu trực tiếp Accuracy giữa hai thiết lập này.

Phép chia theo người nhằm tránh đưa ảnh của cùng một định danh người vào cả train và test trong phiên thực nghiệm. Tuy nhiên, điều đó không tự bảo đảm độc lập theo phiên chụp hoặc độc lập với toàn bộ lịch sử phát triển dự án. Ngoài kiểm tra định danh, nhóm còn rà soát các cặp ảnh tương tự giữa các tập; giới hạn của phép rà soát được nêu ở mục 3.4.

Chất lượng của bộ phân loại trên ảnh qua detector và hiệu quả từ ảnh nguồn cần được báo cáo riêng. Accuracy và macro-F1 trên tập hợp lệ mô tả khả năng phân loại khi đầu vào đã sẵn sàng. Coverage mô tả tỷ lệ ảnh tạo được đầu vào, còn tỷ lệ đúng trên nguồn tính cả những mẫu không vượt qua bước xử lý bàn tay. Các khái niệm này được định nghĩa bằng công thức ở mục 3.6.

### 2.6. Lọc dự đoán theo thời gian và tổng hợp phương pháp

Trong luồng camera, dự đoán từng khung hình có thể thay đổi ngay cả khi người dùng đang giữ một tư thế. Ứng dụng kết hợp ngưỡng confidence với số phiếu cùng nhãn trong một cửa sổ hữu hạn trước khi hiển thị. Cơ chế này hướng đến giảm nhãn dao động, đồng thời tạo ra thời gian chờ để tích lũy đủ bằng chứng. Độ trễ của một khung hình vì vậy không đại diện đầy đủ cho thời gian xuất hiện nhãn ổn định.

Ngưỡng confidence không phải một bộ phát hiện cử chỉ ngoài tập được huấn luyện riêng. Một tư thế chưa có trong sáu lớp vẫn có thể nhận xác suất cao từ bộ phân loại. Tương tự, thông báo “Ngoài bộ cử chỉ” ở chế độ RPS chỉ thể hiện rằng nhãn dự đoán thuộc lớp 1, 3 hoặc 4, không chứng minh hệ thống đã phát hiện mọi tư thế lạ.

**Bảng 1. Vai trò và giới hạn của các pipeline được xem xét.**

| Pipeline | Biểu diễn dùng để phân loại | Vai trò trong so sánh | Giới hạn chính |
|---|---|---|---|
| MediaPipe → RF | Landmark 63 chiều | Đối chứng bằng mô hình cây | Phụ thuộc chất lượng landmark; chi phí phụ thuộc ensemble |
| MediaPipe → MLP | Landmark 63 chiều qua scaler | Học quan hệ phi tuyến trên hình học bàn tay | Phụ thuộc detector, scaler và dữ liệu huấn luyện |
| MediaPipe → CNN | Ảnh RGB của ROI | Học biểu diễn ảnh bằng CNN tự xây hoặc học chuyển giao | Vẫn phụ thuộc detector; khác nhau cả kiến trúc, augmentation và pretraining |
| Camera → pipeline → bộ lọc → hiển thị | Một trong các biểu diễn trên | Vận hành hai chế độ số đếm và RPS | Cần đánh giá đúng nhãn, timing và thời gian ổn định trong điều kiện xác định |

<a id="chuong-3"></a>
## 3. PHƯƠNG PHÁP VÀ THIẾT KẾ THỰC NGHIỆM

### 3.1. Đầu vào, đầu ra và quy trình tổng thể

Đầu vào offline là ảnh RGB có nhãn và thông tin tập phân chia. Đầu vào trực tuyến là khung hình camera sau khi chuyển từ thứ tự kênh BGR của OpenCV sang RGB. Khi có đầu vào bàn tay hợp lệ, bộ phân loại tạo phân bố xác suất trên sáu lớp. Ứng dụng ánh xạ lớp dự đoán sang nội dung hiển thị theo Bảng 2.

**Bảng 2. Quy ước lớp và hai chế độ hiển thị.**

| Cử chỉ (tên lớp trong bộ dữ liệu) | Chế độ số đếm | Chế độ kéo–búa–bao |
|---|---|---|
| Nắm tay (fist) | 0 | Búa |
| Một ngón (one) | 1 | Ngoài bộ cử chỉ |
| Hai ngón (peace) | 2 | Kéo |
| Ba ngón (three) | 3 | Ngoài bộ cử chỉ |
| Bốn ngón (four) | 4 | Ngoài bộ cử chỉ |
| Bàn tay mở (palm) | 5 | Bao |

Quy trình ngoại tuyến giữ nguyên nhãn và cách phân chia các ảnh nguồn. MediaPipe tạo landmark và ROI cho cùng những mẫu hợp lệ. Nhóm thiết kế các lượt huấn luyện trên train, lựa chọn bằng validation và chỉ đánh giá test sau khi khóa lựa chọn. Ở camera, ứng dụng nạp một bộ phân loại cùng cấu hình tương ứng, tạo đầu vào và lọc dự đoán trước khi hiển thị.

Trong luồng ngoại tuyến, bộ nguồn có 32.547 ảnh trước xử lý. MediaPipe tạo được đầy đủ đầu vào cho 29.778 mẫu hợp lệ, gồm 20.442 mẫu train, 4.621 mẫu validation và 4.715 mẫu test. Đây là số mẫu dùng cho classifier, khác với số ảnh nguồn trước khi loại mẫu. Trên test nguồn, mẫu số đánh giá toàn pipeline vẫn là 5.367 ảnh.

![Hình 1. Quy trình ngoại tuyến và suy luận trên camera.](figures_revision_20261025/F01_quy_trinh_hien_tai.png)

*Hình 1. Quy trình xử lý ngoại tuyến ở bên trái và suy luận camera ở bên phải.*

Luồng ngoại tuyến tách các nhánh RF, MLP và CNN, lựa chọn mô hình bằng tập xác thực rồi cố định lựa chọn trước khi đánh giá test. Luồng camera sử dụng mô hình đã được chọn trước khi xử lý khung hình; một bộ phân loại sáu lớp phục vụ hai chế độ hiển thị. Sơ đồ mô tả quy trình xử lý của hệ thống; chất lượng phân loại và phạm vi đánh giá camera được trình bày riêng ở Chương 4.

### 3.2. Tiền xử lý và biểu diễn đầu vào

#### 3.2.1. Phát hiện bàn tay

Quy trình chuẩn bị dữ liệu sử dụng MediaPipe Hand Landmarker 0.10.21 ở chế độ xử lý ảnh tĩnh, xử lý tối đa một bàn tay. Các ngưỡng phát hiện, hiện diện bàn tay và theo dõi đều là 0,5. Nhóm giữ cố định mô hình phát hiện tay và cấu hình tiền xử lý trong toàn bộ thực nghiệm.

Nhóm so sánh ba mức padding đầu vào detector là 0%, 25% và 50% trên validation, sau đó chọn mức 0%. Đây là padding của ảnh đưa vào detector; nó khác với phần đệm cần thiết khi ROI vuông vượt khỏi biên ảnh. Cấu hình được chọn và kết quả coverage trình bày ở mục 4.3. Bbox annotation của nguồn không được dùng để tạo ROI cho classifier.

#### 3.2.2. Chuẩn hóa landmark

Gọi ảnh nguồn có chiều rộng $W$ và chiều cao $H$. Landmark thứ $i$ có tọa độ $(x_i,y_i,z_i)$, với $i=0,\ldots,20$ và điểm 0 là cổ tay. Nhóm chuyển sang hệ tọa độ tương ứng pixel:

$$
\mathbf{p}_i=(W x_i,\ H y_i,\ W z_i)^{\mathsf T}.
$$

Tọa độ tương đối và hệ số chuẩn hóa được xác định bởi:

$$
\mathbf{r}_i=\mathbf{p}_i-\mathbf{p}_0,
\qquad
s=\max_{0\leq j\leq20}\lVert\mathbf{r}_j\rVert_2.
$$

Vector đầu vào được tạo bằng cách ghép lần lượt ba thành phần của từng điểm:

$$
\mathbf{f}=\left[
\left(\frac{\mathbf{r}_0}{s}\right)^{\mathsf T},
\ldots,
\left(\frac{\mathbf{r}_{20}}{s}\right)^{\mathsf T}
\right]^{\mathsf T}\in\mathbb{R}^{63}.
$$

Mẫu bị đánh dấu không hợp lệ khi tọa độ không hữu hạn hoặc $s\leq\varepsilon$, trong đó $\varepsilon=10^{-6}$. Vector được lưu ở kiểu số thực, theo thứ tự x, y, z của điểm 0 đến điểm 20. Hệ số $W$ được dùng cho z để thống nhất với tỷ lệ tọa độ x trong biểu diễn này; z không được diễn giải thành khoảng cách thực tính bằng mét.

#### 3.2.3. Xác định vùng ảnh bàn tay

Với $u_i=W x_i$ và $v_i=H y_i$, nhóm lấy tọa độ nhỏ nhất và lớn nhất của các điểm để hình thành hộp bao landmark. Cạnh ROI vuông được xác định như sau:

$$
L=\left\lceil1.4\max(u_{\max}-u_{\min},\ v_{\max}-v_{\min})\right\rceil.
$$

Tâm hộp là:

$$
c_u=\frac{u_{\min}+u_{\max}}{2},
\qquad
c_v=\frac{v_{\min}+v_{\max}}{2}.
$$

Biên trái và trên được làm tròn xuống; biên phải và dưới được tính bằng cách cộng cạnh $L$. Phần ROI nằm ngoài ảnh được đệm đen, còn phần giao với ảnh giữ nội dung RGB. ROI được lưu PNG nhằm tránh thêm một lần nén mất dữ liệu bằng JPEG. Chỉ những mẫu có đủ landmark và ROI hợp lệ được dùng trong phép so sánh classifier.

![Hình 2. Ảnh train, landmark chuẩn hóa và ROI cùng mã mẫu.](figures_method_clean_20261029/F02_landmark_roi.png)

*Hình 2. Ảnh nguồn, landmark chuẩn hóa và ROI của cùng một mẫu huấn luyện.*

Từ trái sang phải, hình trình bày ảnh RGB của một mẫu thuộc lớp peace trong tập train với hộp ROI màu cam, phép chiếu lên mặt phẳng $x$–$y$ của 21 landmark đã chuẩn hóa và ảnh ROI tương ứng. Điểm màu cam ở ô giữa là cổ tay tại gốc tọa độ $(0,0)$; các tọa độ được dịch về cổ tay và chuẩn hóa theo khoảng cách lớn nhất đến cổ tay trong không gian ba chiều. Vector đầu vào bộ phân loại vẫn gồm cả thành phần $z$, tổng cộng 63 đặc trưng. Ô giữa biểu diễn tọa độ đã chuẩn hóa, không phải landmark thô được chồng lên ảnh nguồn.

#### 3.2.4. Chuẩn bị đầu vào mô hình

Đặc trưng đầu vào của MLP được chuẩn hóa bằng trung bình và độ lệch chuẩn ước lượng trên tập huấn luyện. Với thành phần đặc trưng thứ $j$, phép chuẩn hóa được viết:

$$
\widetilde f_j=\frac{f_j-\mu_j^{\mathrm{train}}}{\sigma_j^{\mathrm{train}}},
\qquad j=1,\ldots,63.
$$

Trong đó, $\mu_j^{\mathrm{train}}$ và $\sigma_j^{\mathrm{train}}$ lần lượt là trung bình và độ lệch chuẩn của đặc trưng thứ $j$ trên tập huấn luyện; độ lệch chuẩn được tính với mẫu số là số mẫu huấn luyện. Các thống kê được giữ nguyên cho tập xác thực, tập kiểm tra và suy luận. Khi đặc trưng có phương sai bằng 0, hệ số chia được đặt bằng 1. RF sử dụng vector landmark trực tiếp, không qua bước chuẩn hóa này.

CNN GAP và spatial nhận ROI RGB được resize trực tiếp về 128×128, sau đó chia giá trị pixel cho 255. MobileNetV3-Small dùng kích thước 224×224 và chuẩn hóa thêm theo từng kênh:

$$
X_c=\frac{I_c}{255},
\qquad
\widehat X_c=\frac{X_c-\mu_c}{\sigma_c},
\qquad c\in\{R,G,B\},
$$

Trong đó, $I_c$ là giá trị điểm ảnh của kênh màu $c$ trong miền 0–255; $\mu_c$ và $\sigma_c$ là các hằng số chuẩn hóa tương ứng với thứ tự kênh R, G, B: $\boldsymbol\mu=(0.485,0.456,0.406)$ và $\boldsymbol\sigma=(0.229,0.224,0.225)$. Mô hình được khởi tạo bằng trọng số đã tiền huấn luyện trên ImageNet-1K. Nhóm thay đổi trực tiếp kích thước ROI, khác với quy trình thay đổi kích thước rồi cắt giữa ảnh mặc định của bộ trọng số Torchvision [13](#ref-13). Phép biến đổi đầu vào này được sử dụng nhất quán khi huấn luyện và suy luận.

Augmentation chỉ áp dụng cho ảnh train của nhánh CNN: xoay ngẫu nhiên trong khoảng ±10°, thay đổi độ sáng và tương phản với hệ số 0,85–1,15. Nhánh landmark không augmentation trong cấu hình này. Không lật ảnh trước phân loại; phản chiếu giao diện, nếu bật, được thực hiện sau dự đoán.

### 3.3. Kiến trúc các mô hình

#### 3.3.1. Random Forest

RF sử dụng 300 cây, độ sâu tối đa 20, tối thiểu hai mẫu ở mỗi nút lá và lựa chọn số đặc trưng xem xét theo căn bậc hai tại mỗi phép chia. Mỗi lượt sử dụng một giá trị khởi tạo ngẫu nhiên cố định theo thiết kế thực nghiệm. Khi huấn luyện đầy đủ, mô hình cho phép sử dụng các luồng CPU khả dụng; khi suy luận và benchmark classifier, số luồng được giới hạn theo giao thức đo.

RF ước lượng xác suất của từng lớp bằng cách tổng hợp đầu ra của các cây quyết định. Nhóm sử dụng trực tiếp phân bố xác suất này, không áp dụng thêm hàm softmax. Sáu thành phần đầu ra tương ứng với sáu cử chỉ trong Bảng 2.

#### 3.3.2. MLP

MLP gồm hai tầng ẩn 128 và 64 đơn vị. Mỗi tầng ẩn được theo sau bởi ReLU và Dropout 0,2. Tầng tuyến tính cuối có sáu đầu ra, tương ứng sáu lớp. Kiến trúc có thể biểu diễn gọn như sau:

$$
63\rightarrow128\rightarrow64\rightarrow6.
$$

Trong huấn luyện, mạng tạo logits cho hàm mất mát cross-entropy. Khi suy luận, softmax chuyển logits thành phân bố xác suất:

$$
p_k=\frac{\exp(z_k)}{\sum_{j=0}^{5}\exp(z_j)},
\qquad
\widehat y=\arg\max_{0\leq k\leq5}p_k.
$$

$z_k$ là logit của lớp $k$, $p_k$ là xác suất đầu ra và $\widehat y$ là nhãn dự đoán. Các xác suất này chưa được coi là đã hiệu chuẩn để diễn giải thành xác suất đúng trong mọi điều kiện sử dụng.

#### 3.3.3. CNN GAP và CNN spatial

Hai CNN tự xây dựng dùng ba khối trích xuất đặc trưng. Mỗi khối gồm tích chập hai chiều với bộ lọc 3×3 và đệm một điểm ảnh, Batch Normalization, ReLU và gộp cực đại 2×2. Số kênh đầu ra của ba khối lần lượt là 32, 64 và 128.

Ở nhánh GAP, đặc trưng được gom về lưới 1×1, làm phẳng thành vector 128 chiều, qua Dropout 0,2 và tầng tuyến tính sáu lớp. Ở nhánh spatial, đặc trưng được gom về lưới 4×4 và làm phẳng thành 2.048 chiều, sau đó qua tầng 128 đơn vị, ReLU, Dropout 0,3 và tầng sáu lớp.

**Bảng 3. Đầu vào và kiến trúc phân loại chính.**

| Mô hình | Đầu vào | Phần phân loại chính | Khởi tạo |
|---|---|---|---|
| RF | 63 đặc trưng landmark | 300 cây; độ sâu tối đa 20 | Ngẫu nhiên theo seed |
| MLP | 63 đặc trưng qua scaler | 128 → 64 → 6; Dropout 0,2 sau mỗi tầng ẩn | Ngẫu nhiên theo seed |
| CNN GAP | ROI RGB 128×128 | GAP 1×1 → vector 128 chiều → 6; Dropout 0,2 | Ngẫu nhiên theo seed |
| CNN spatial | ROI RGB 128×128 | Pool 4×4 → 2.048 → 128 → 6; Dropout 0,3 | Ngẫu nhiên theo seed |
| MobileNetV3-Small | ROI RGB 224×224 | Giữ kiến trúc Torchvision, thay tầng tuyến tính cuối thành sáu lớp | Tiền huấn luyện trên ImageNet-1K |

#### 3.3.4. MobileNetV3-Small và học chuyển giao

MobileNetV3-Small được khởi tạo bằng trọng số tiền huấn luyện trên ImageNet. Tầng tuyến tính cuối được thay bằng tầng sáu lớp. Trong năm epoch đầu, nhóm giữ cố định bộ trích xuất đặc trưng và chỉ huấn luyện bộ phân loại. Ở giai đoạn sau, cả hai phần được tinh chỉnh, với tốc độ học của bộ trích xuất đặc trưng nhỏ hơn bộ phân loại.

Mô hình được lựa chọn tại epoch có kết quả xác thực tốt nhất trong toàn bộ quá trình, bao gồm cả pha đóng băng và pha tinh chỉnh. Nhóm không mặc định kết quả ở epoch cuối là tốt nhất. Việc sử dụng tiền huấn luyện và augmentation khiến nhánh này khác các nhánh landmark ở nhiều yếu tố, nên kết quả chỉ được diễn giải trong phạm vi pipeline cụ thể.

### 3.4. Nguồn dữ liệu và phép chia tập

#### 3.4.1. Nguồn và tiêu chí lựa chọn

Ảnh được chọn từ HaGRID v1 thông qua bản HaGRID Sample 120k 384p của cj-mills [8](#ref-8), [9](#ref-9). Bản dữ liệu mẫu giữ trường nhìn của ảnh nguồn ở độ phân giải đã giảm, thay vì sử dụng ảnh FullHD nguyên độ phân giải. Sáu nhãn được chọn theo Bảng 2.

Một mẫu được đưa vào tập nghiên cứu khi có ảnh nguồn, có thông tin định danh người và có đúng một hộp giới hạn hợp lệ được chú thích cho cử chỉ mục tiêu. Tiêu chí “một bàn tay” ở đây dựa trên chú thích của bộ dữ liệu; nhóm chưa kiểm tra thủ công mọi ảnh để khẳng định không còn bàn tay khác chưa được chú thích.

Sau kiểm tra điều kiện nguồn, nhóm rà soát mức độ tương tự giữa 32.622 ảnh bằng đặc trưng sai khác thị giác 64 bit và khoảng cách Hamming tối đa 3 bit. Hai ảnh trong mỗi cặp nghi ngờ tương tự giữa các tập đều được loại theo nguyên tắc thận trọng, tổng cộng 75 ảnh. Tập nguồn cuối cùng gồm 32.547 ảnh. Phương pháp này hỗ trợ phát hiện ảnh gần trùng nhưng không bảo đảm phát hiện đầy đủ và có thể loại cả những ảnh khác nhau có đặc trưng thị giác gần nhau.

#### 3.4.2. Chia tập theo người

Phép chia được thực hiện theo người tham gia, với giá trị khởi tạo ngẫu nhiên cố định là 42. Khoảng 70% số người được phân vào tập huấn luyện; phần còn lại được chia cho tập xác thực và tập kiểm tra. Tỷ lệ được áp dụng theo người nên số ảnh giữa ba tập không bắt buộc có tỷ lệ chính xác 70/15/15. Sau rà soát nguồn, mỗi tập vẫn có đủ sáu lớp.

**Bảng 4. Số ảnh và người trước, sau xử lý bàn tay.**

| Tập | Ảnh nguồn | Ảnh hợp lệ | Bị loại | Người trong nguồn | Người còn ảnh hợp lệ |
|---|---:|---:|---:|---:|---:|
| Train | 22.269 | 20.442 | 1.827 | 5.207 | 5.068 |
| Validation | 4.911 | 4.621 | 290 | 1.116 | 1.080 |
| Test | 5.367 | 4.715 | 652 | 1.115 | 1.073 |
| Tổng | 32.547 | 29.778 | 2.769 | 7.438 | 7.221 |

Sau tiền xử lý, mỗi ảnh giữ nguyên nhãn và tập phân chia theo người; nhóm không chia lại dữ liệu sau khi loại ảnh. Mọi bộ phân loại sử dụng cùng tập ảnh hợp lệ. Các trường hợp không tạo được đầu vào vẫn được tính khi đánh giá hiệu quả trên toàn bộ ảnh nguồn.

#### 3.4.3. Ví dụ nguồn và ROI

Nhóm sử dụng một mẫu train cố định cho mỗi lớp để minh họa ảnh nguồn và ROI. Các mẫu được chọn độc lập với kết quả đúng/sai của classifier trên test. Hình minh họa có mục đích giải thích đầu vào, không đại diện cho toàn bộ phân bố chất lượng ảnh hoặc độ chính xác detector.

![Hình 3a. Ảnh nguồn và ROI của các lớp 0–2.](figures_without_titles_20261029/F05a_nguon_roi.png)

![Hình 3b. Ảnh nguồn và ROI của các lớp 3–5.](figures_without_titles_20261029/F05b_nguon_roi.png)

*Hình 3a–3b. Sáu cặp ảnh train và ROI của cùng mẫu. Các lớp fist, peace và palm lần lượt được ánh xạ thành Búa, Kéo và Bao; one, three và four nằm ngoài bộ ba RPS. Khung cam là ROI từ landmark, không phải bbox annotation của nguồn.*

Trong mỗi hình, cột trái là ảnh nguồn có khung ROI màu cam, cột phải là ảnh ROI của cùng mẫu. Các hàng từ trên xuống ở Hình 3a lần lượt là fist (0, Búa), one (1, ngoài bộ RPS) và peace (2, Kéo); ở Hình 3b là three (3, ngoài bộ RPS), four (4, ngoài bộ RPS) và palm (5, Bao).

#### 3.4.4. Giới hạn độc lập của dữ liệu

Mỗi người chỉ thuộc một tập trong phép chia hiện tại, nhưng sự độc lập này chỉ áp dụng cho phép chia đang xét. Hồ sơ đối chiếu cho thấy 1.084 trong 1.115 người thuộc test hiện tại đã từng xuất hiện trong dữ liệu được dự án quan sát trước đó. Vì vậy, test không được mô tả là hoàn toàn chưa từng được quan sát trong toàn bộ quá trình phát triển. Nhóm cũng chưa xác minh đầy đủ tính độc lập theo phiên chụp hoặc nền ảnh.

### 3.5. Giao thức huấn luyện và lựa chọn mô hình

#### 3.5.1. Cấu hình huấn luyện

Thực nghiệm gồm RF, MLP, CNN GAP, CNN spatial và MobileNetV3-Small, mỗi mô hình được huấn luyện với ba giá trị khởi tạo ngẫu nhiên (seed) là 42, 43 và 44, tổng cộng 15 lượt. Ba seed sử dụng cùng phép chia dữ liệu; không thực hiện ba lần chia lại train/validation/test.

Các mạng sử dụng hàm mất mát cross-entropy và thuật toán tối ưu AdamW với hệ số suy giảm trọng số $10^{-4}$. AdamW tách suy giảm trọng số khỏi bước cập nhật theo gradient thích nghi [10](#ref-10). Bảng 5 trình bày cấu hình được xác định trước khi huấn luyện.

**Bảng 5. Cấu hình cho các lượt huấn luyện đầy đủ.**

| Thông số | MLP | CNN GAP / spatial | MobileNetV3-Small |
|---|---|---|---|
| Batch size | 256 | 64 | 64 |
| Số epoch tối đa | 60 | 60 | 40 |
| Optimizer | AdamW | AdamW | AdamW |
| Weight decay | $10^{-4}$ | $10^{-4}$ | $10^{-4}$ |
| Learning rate ban đầu | $10^{-3}$ | $3\times10^{-4}$ | Classifier $10^{-3}$ khi đóng băng backbone |
| Learning rate fine-tune | Không có pha riêng | Không có pha riêng | Backbone $10^{-5}$; classifier $10^{-4}$ |
| Patience | 8 | 12 | 8 |
| Điều chỉnh tốc độ học | Không | Giảm khi macro-F1 xác thực ngừng cải thiện | Không |
| Pha đóng băng backbone | Không | Không | 5 epoch đầu |

Hai CNN tự xây dựng sử dụng cơ chế giảm tốc độ học theo macro-F1 xác thực, với hệ số giảm 0,5, khoảng chờ ba epoch và tốc độ học tối thiểu $10^{-6}$. Mức cải thiện phải vượt ngưỡng tuyệt đối $10^{-4}$ để được ghi nhận bởi cơ chế này; tốc độ học giảm khi số epoch không cải thiện liên tiếp vượt khoảng chờ. Trong pha đầu của MobileNetV3-Small, bộ trích xuất đặc trưng được giữ cố định, kể cả các thống kê chuẩn hóa. Khi chuyển sang tinh chỉnh toàn mạng, nhóm khởi tạo lại bộ tối ưu cho hai nhóm tham số và bắt đầu lại khoảng theo dõi dừng sớm. Mô hình tốt nhất vẫn được so sánh xuyên suốt hai pha.

RF được huấn luyện trên CPU; các mạng nơ-ron được huấn luyện trên GPU hỗ trợ CUDA. Thiết bị và phiên bản thư viện sử dụng trong thực nghiệm được trình bày ở mục 4.5.

#### 3.5.2. Lựa chọn mô hình và kiến trúc CNN

Ở mỗi lượt huấn luyện mạng, nhóm chọn mô hình tại epoch có macro-F1 xác thực cao nhất; khi bằng nhau, ưu tiên hàm mất mát xác thực thấp hơn. Các thống kê chuẩn hóa đầu vào MLP chỉ được ước lượng trên tập huấn luyện. Ảnh, đặc trưng và nhãn test không tham gia cập nhật tham số hoặc phép lựa chọn bằng validation trong giao thức này.

Với kiến trúc CNN $a$ và seed $s\in\{42,43,44\}$, nhóm tổng hợp:

$$
\overline F_a=\frac{1}{3}\sum_{s\in\{42,43,44\}}F_{a,s}^{\mathrm{val}},
\qquad
\overline L_a=\frac{1}{3}\sum_{s\in\{42,43,44\}}L_{a,s}^{\mathrm{val}}.
$$

Ở đây, $F_{a,s}^{\mathrm{val}}$ và $L_{a,s}^{\mathrm{val}}$ lần lượt là macro-F1 và giá trị hàm mất mát trên tập xác thực của mô hình được chọn ở kiến trúc $a$, seed $s$; $\overline F_a$ và $\overline L_a$ là trung bình trên ba seed. Kiến trúc có $\overline F_a$ cao nhất được chọn; nếu hòa, ưu tiên $\overline L_a$ thấp hơn. Khi cả hai tiêu chí bằng nhau, nhóm áp dụng thứ tự ưu tiên cố định đã xác định trước. Cùng một kiến trúc được dùng để đánh giá CNN ở cả ba lần khởi tạo; nhóm không chọn lần có kết quả kiểm tra tốt nhất để đại diện cho mô hình.

Nhóm cố định kiến trúc, trọng số mô hình và cấu hình tiền xử lý trước khi đánh giá trên tập kiểm tra. Các lượt thực nghiệm sử dụng cùng dữ liệu, phép chia và quy tắc lựa chọn để bảo đảm kết quả có thể so sánh.

#### 3.5.3. Kiểm soát sử dụng test

Đánh giá test là bước riêng sau khi lựa chọn bằng validation được khóa. Mỗi lần mở test và mọi thay đổi cấu hình sau đó cần được ghi nhận trong hồ sơ thực nghiệm. Việc không dùng test cho gradient không tự bảo đảm test độc lập với mọi quyết định phát triển; giới hạn quan sát trước đây đã được nêu ở mục 3.4.4.

Các kết quả trong báo cáo được tổng hợp từ những lượt huấn luyện đầy đủ trên cùng bộ dữ liệu. Nhóm không sử dụng thử nghiệm trên tập rút gọn để kết luận về chất lượng phân loại.

### 3.6. Chỉ số đánh giá và bất định

#### 3.6.1. Chỉ số phân loại trên ảnh hợp lệ

Với mỗi lớp $k$, $TP_k$ là số mẫu được dự đoán đúng vào lớp đó, $FP_k$ là số mẫu lớp khác bị dự đoán thành lớp $k$, còn $FN_k$ là số mẫu thật thuộc lớp $k$ bị dự đoán thành lớp khác. Khi đánh giá classifier trên tập hợp lệ, các số đếm này chỉ xét những mẫu có đầu vào được chấp nhận.

$$
\operatorname{Precision}_k=\frac{TP_k}{TP_k+FP_k},
\qquad
\operatorname{Recall}_k=\frac{TP_k}{TP_k+FN_k},
$$

$$
F_{1,k}=\frac{2TP_k}{2TP_k+FP_k+FN_k}.
$$

Các chỉ số macro là trung bình không trọng số trên sáu lớp:

$$
\operatorname{MacroPrecision}=\frac{1}{6}\sum_{k=0}^{5}\operatorname{Precision}_k,
\qquad
\operatorname{MacroRecall}=\frac{1}{6}\sum_{k=0}^{5}\operatorname{Recall}_k,
$$

$$
\operatorname{MacroF1}=\frac{1}{6}\sum_{k=0}^{5}F_{1,k}.
$$

Macro-F1 không được tính bằng trung bình điều hòa của macro-Precision và macro-Recall. Trong các phép tính theo lớp, trường hợp mẫu số bằng 0 được quy ước nhận giá trị 0.

Với $N$ ảnh hợp lệ đang đánh giá, nhãn thật $y_n$ và nhãn dự đoán $\widehat y_n$ của ảnh thứ $n$, Accuracy được xác định bởi:

$$
\operatorname{Accuracy}=\frac{1}{N}\sum_{n=1}^{N}\mathbf{1}(\widehat y_n=y_n).
$$

Hàm chỉ thị $\mathbf{1}(E)$ nhận giá trị 1 khi điều kiện $E$ đúng và 0 khi điều kiện sai. Các chỉ số trên có miền giá trị từ 0 đến 1 và được nhân 100 khi trình bày dưới dạng phần trăm trong bảng và hình. Ma trận nhầm lẫn dùng hàng là nhãn thật, cột là nhãn dự đoán. Bản chuẩn hóa theo hàng biểu diễn phân bố dự đoán của từng lớp thật. Thứ tự lớp cố định theo Bảng 2.

#### 3.6.2. Coverage và chất lượng trên ảnh nguồn

Gọi $N_{\mathrm{source}}$ là số ảnh nguồn, $N_{\mathrm{accepted}}$ là số ảnh tạo được đầy đủ đầu vào hợp lệ và $N_{\mathrm{correct}}$ là số ảnh được classifier dự đoán đúng. Nhóm định nghĩa:

$$
C=\frac{N_{\mathrm{accepted}}}{N_{\mathrm{source}}},
\qquad
A_{\mathrm{cond}}=\frac{N_{\mathrm{correct}}}{N_{\mathrm{accepted}}},
$$

$$
S_{\mathrm{source}}=\frac{N_{\mathrm{correct}}}{N_{\mathrm{source}}}
=C\,A_{\mathrm{cond}}.
$$

$C$ là coverage, $A_{\mathrm{cond}}$ là Accuracy có điều kiện trên ảnh hợp lệ, còn $S_{\mathrm{source}}$ là tỷ lệ đúng trên toàn bộ ảnh nguồn khi mẫu bị từ chối được tính là không nhận diện đúng. Đẳng thức chỉ áp dụng khi các đại lượng dùng cùng tập nguồn. Không áp dụng phép nhân tương tự để suy macro-F1 của toàn pipeline.

Recall trên nguồn của lớp $k$ và macro-recall trên nguồn được tính:

$$
R_{k,\mathrm{source}}=\frac{N_{k,\mathrm{correct}}}{N_{k,\mathrm{source}}},
\qquad
\operatorname{MacroRecall}_{\mathrm{source}}=\frac{1}{6}\sum_{k=0}^{5}R_{k,\mathrm{source}}.
$$

Trong đó, $N_{k,\mathrm{correct}}$ là số ảnh nguồn thuộc lớp $k$ được nhận diện đúng và $N_{k,\mathrm{source}}$ là tổng số ảnh nguồn của lớp đó, bao gồm cả ảnh không tạo được đầu vào hợp lệ. Coverage ở đây đo khả năng tạo đầu vào, không đo độ chính xác hộp giới hạn hoặc sai số landmark. Các tỷ lệ trên nguồn là đánh giá ngoại tuyến theo nhãn ảnh, không phải Accuracy webcam.

#### 3.6.3. Biến thiên seed và khoảng tin cậy theo người

Ba seed huấn luyện phản ánh biến thiên do các thành phần ngẫu nhiên của quá trình học trên cùng split. Với một chỉ số $m_s$, nhóm trình bày từng seed, trung bình và độ lệch chuẩn mẫu:

$$
\overline m=\frac{1}{3}\sum_{s\in\{42,43,44\}}m_s,
\qquad
s_m=\sqrt{\frac{1}{2}\sum_{s\in\{42,43,44\}}(m_s-\overline m)^2}.
$$

Độ lệch chuẩn qua seed không được gọi là khoảng tin cậy 95%. Ba seed cũng không tạo ra ba tập ảnh test độc lập.

Để khảo sát bất định theo người, giao thức dùng 2.000 lần bootstrap ghép cặp theo người tham gia cho kết quả seed 42. Mỗi lần lấy mẫu có hoàn lại từ 1.115 người trong tập kiểm tra nguồn, giữ toàn bộ ảnh của từng người được chọn; nếu một người được chọn nhiều lần thì ảnh của người đó được tính với số lần tương ứng. Cùng một mẫu người được dùng cho mọi mô hình, nhờ đó có thể tổng hợp cả chỉ số và chênh lệch theo cặp. Khoảng phân vị 2,5%–97,5% được báo cáo riêng với biến thiên seed. Nếu một lần lấy mẫu không có ảnh hợp lệ, Accuracy có điều kiện của lần đó không xác định và được loại khỏi khoảng của chỉ số tương ứng. Các chỉ số macro vẫn dùng sáu lớp cố định với quy ước mẫu số bằng 0 như đã nêu.

### 3.7. Đo thời gian và suy luận camera

#### 3.7.1. Hai ranh giới benchmark CPU

Benchmark sử dụng cùng một mẫu gồm tối đa 200 ảnh kiểm tra nguồn lấy bằng seed 42, batch size 1 và 20 lượt làm nóng. PyTorch và các thư viện tính toán hỗ trợ kiểm soát số luồng được giới hạn một luồng; số luồng nội bộ của MediaPipe không được khẳng định là một. Nhóm tách hai ranh giới:

1. **Inference-only:** từ đầu vào đã sẵn sàng cho mô hình đến đầu ra dự đoán. Scaler MLP và biến đổi ảnh CNN được thực hiện trước khi bắt đầu tính thời gian.
2. **RGB pipeline:** ảnh RGB đã giải mã trong bộ nhớ đến phát hiện tay ở chế độ IMAGE, chuẩn bị đầu vào và dự đoán. Các trường hợp không tạo được dự đoán vẫn được giữ trong thống kê toàn nguồn; thống kê trên mẫu thành công được báo cáo riêng.

Inference-only sử dụng phần ảnh hợp lệ trong mẫu ảnh nguồn đã chọn, nên số mẫu thực tế có thể nhỏ hơn 200. Ranh giới RGB pipeline không gồm đọc hoặc giải mã tệp, camera hay hiển thị. Các số đo này không được diễn giải thành FPS webcam.

Median và p95 được xác định từ phân bố thời gian xử lý từng mẫu. Khi đo một phiên camera với $N$ khung hình và thời gian từng khung $t_n$ tính bằng giây, FPS phiên được tính:

$$
\operatorname{FPS}=\frac{N}{\sum_{n=1}^{N}t_n}.
$$

Nếu thời gian tính bằng mili giây thì tử số được nhân 1.000. Không dùng trung bình các FPS tức thời hoặc nghịch đảo median latency để thay cho FPS phiên.

#### 3.7.2. Lọc dự đoán và hai chế độ hiển thị

Ứng dụng sử dụng ngưỡng confidence 0,7, cửa sổ tối đa 7 khung hình và tối thiểu 5 phiếu cùng nhãn. Nhãn hiện tại phải đủ tin cậy và phù hợp với nhãn đạt số phiếu yêu cầu. Năm phiếu không bắt buộc liên tiếp. Khi mất tay, lịch sử phiếu được xóa để tránh giữ nhãn cũ; trường hợp hình học không hợp lệ được thông báo là chưa xác định được cử chỉ.

Trong một đoạn lịch sử dự đoán chưa bị xóa, đặt $q_t=\max_k p_{t,k}$ và $\widehat y_t$ là nhãn dự đoán ở khung $t$. Số phiếu của lớp $k$ được biểu diễn:

$$
v_{t,k}=\sum_{\tau=\max(1,t-6)}^{t}
\mathbf{1}(\widehat y_\tau=k\ \land\ q_\tau\geq0.7).
$$

Trạng thái nhận diện được xuất khi $q_t\geq0.7$ và $v_{t,\widehat y_t}\geq5$. Vì ngưỡng phiếu lớn hơn một nửa cửa sổ, lớp thỏa điều kiện cũng là lớp có số phiếu cao nhất. Người dùng có thể chuyển giữa hai chế độ hiển thị hoặc kết thúc ứng dụng bằng bàn phím; thao tác chuyển chế độ không thay bộ phân loại đã nạp.

Thời gian phản hồi từ lúc xuất hiện cử chỉ đến khi nhãn ổn định còn phụ thuộc lịch sử phiếu và confidence. Do đó, benchmark khung hình cần được phân biệt với phép đo thời gian phản hồi có mốc bắt đầu và nhãn kiểm chứng.

#### 3.7.3. Tính nhất quán giữa huấn luyện và triển khai

Khi triển khai, nhóm giữ nhất quán thứ tự lớp, cách chuẩn hóa đặc trưng và cách chuẩn bị ảnh với giai đoạn huấn luyện. Xử lý camera sử dụng chế độ theo dõi trên chuỗi khung hình, còn dữ liệu ngoại tuyến được xử lý như các ảnh tĩnh độc lập. Cùng quy tắc chuẩn hóa không bảo đảm hai chế độ luôn ước lượng tọa độ giống nhau.

Ứng dụng có cấu hình triển khai trên Python 3.14 và MediaPipe 1.1.0, khác với MediaPipe 0.10.21 dùng để chuẩn bị dữ liệu ngoại tuyến. Khác biệt môi trường có thể ảnh hưởng đến bước ước lượng bàn tay. Vì vậy, việc ứng dụng thực hiện được suy luận trong môi trường triển khai chưa chứng minh chất lượng nhận diện không đổi; kết quả Accuracy ngoại tuyến cần được phân biệt với chất lượng trên camera.

<a id="chuong-4"></a>
## 4. PHÂN TÍCH DỮ LIỆU VÀ KẾT QUẢ THỰC NGHIỆM

### 4.1. Phạm vi số liệu đã xác minh

Các thống kê trong mục 4.2–4.4 mô tả ảnh nguồn, ảnh hợp lệ và các trường hợp bị loại trong quá trình chuẩn bị dữ liệu. Các mục 4.5–4.9 trình bày kết quả của 15 lượt huấn luyện, chín mô hình cuối và phép đo thời gian xử lý trên CPU. Các chỉ số chất lượng được tính từ dự đoán trên cùng tập kiểm tra, bảo đảm thống nhất mẫu số và thứ tự lớp khi so sánh.

Phân tích dữ liệu phân biệt hai phạm vi: **32.547 ảnh nguồn của 7.438 người** dùng để mô tả đầu vào trước xử lý và **29.778 ảnh hợp lệ của 7.221 người** dùng cho huấn luyện, xác thực và kiểm tra bộ phân loại. Hai phạm vi thuộc cùng một bộ dữ liệu. Các hình phân tích khám phá dữ liệu sử dụng đúng tập ảnh và phép chia của thực nghiệm, đồng thời phân biệt số ảnh trước và sau xử lý bàn tay.

### 4.2. Phân bố lớp và phép chia

Số ảnh nguồn của sáu lớp tương đối gần nhau. Lớp có ít ảnh nhất là one với 5.248 ảnh, lớp có nhiều ảnh nhất là peace với 5.535 ảnh; tỷ lệ lớn nhất/nhỏ nhất khoảng 1,055. Sau xử lý bàn tay, số mẫu được giữ và coverage khác nhau giữa các lớp như Bảng 6.

Trong bộ hợp lệ dùng cho bộ phân loại, lớp ít ảnh nhất vẫn là one với 4.651 ảnh, còn lớp nhiều ảnh nhất là palm với 5.207 ảnh; tỷ lệ lớn nhất/nhỏ nhất khoảng 1,120. Vì vậy, nhận xét về cân bằng lớp trước detector cần được phân biệt với phân bố thực tế sau xử lý.

**Bảng 6. Phân bố lớp và coverage trên toàn bộ tập dữ liệu nghiên cứu nguồn.**

| Lớp | Ảnh nguồn | Hợp lệ | Bị loại | Coverage |
|---|---:|---:|---:|---:|
| fist | 5.509 | 4.965 | 544 | 90,13% |
| one | 5.248 | 4.651 | 597 | 88,62% |
| peace | 5.535 | 5.041 | 494 | 91,07% |
| three | 5.269 | 4.810 | 459 | 91,29% |
| four | 5.499 | 5.104 | 395 | 92,82% |
| palm | 5.487 | 5.207 | 280 | 94,90% |
| Tổng | 32.547 | 29.778 | 2.769 | 91,49% |

![Hình 4a. Phân bố ảnh theo lớp và tập.](figures_eda_verified_20261029/F03a_phan_bo_anh.png)

![Hình 4b. Coverage theo lớp và tập, cùng số người trước và sau xử lý.](figures_eda_verified_20261029/F03b_coverage_nguoi.png)

*Hình 4a–4b. Số ảnh và người của bộ dữ liệu hiện tại. Coverage là tỷ lệ tạo được đầu vào hợp lệ, không phải Accuracy. Mỗi người chỉ thuộc một trong ba tập của thực nghiệm; nhận định đó không đồng nghĩa mọi người ở test đều chưa từng được dự án quan sát.*

Hình 4a trình bày phân bố ảnh theo sáu lớp ở ô trái và theo ba tập ở ô phải. Tổng chiều cao cột và số ghi phía trên biểu diễn ảnh nguồn; phần màu xanh cùng số ghi bên trong biểu diễn ảnh hợp lệ dùng cho bộ phân loại; phần màu cam biểu diễn ảnh không phát hiện tay. Các số bên trong ba cột train, validation và test lần lượt là 20.442, 4.621 và 4.715, tổng cộng 29.778 ảnh hợp lệ. Hình 4b trình bày coverage theo lớp và tập ở ô trái (đơn vị %), cùng số người trước và sau xử lý ở ô phải. Số người trong nguồn là 7.438; sau xử lý còn 7.221 người có ít nhất một ảnh hợp lệ.

Coverage toàn nguồn là 91,49%, nhưng coverage riêng của test là 87,85%. Các giá trị tương ứng trên train và validation là 91,80% và 94,09%. Vì vậy, khi đánh giá tỷ lệ đúng trên test nguồn, phải dùng coverage của test thay cho coverage tổng hoặc validation. Phân bố sau xử lý cũng không còn hoàn toàn giống phân bố trước detector, dù mỗi tập vẫn đủ sáu lớp.

### 4.3. Lựa chọn padding trên validation

Nhóm lựa chọn padding bằng macro coverage trung bình không trọng số của sáu lớp trên toàn 4.911 ảnh validation. Bảng 7 tổng hợp số đầu vào hợp lệ và tiêu chí lựa chọn đã đo ở bước chuẩn bị dữ liệu.

**Bảng 7. So sánh padding đầu vào detector trên validation.**

| Padding mỗi phía | Ảnh hợp lệ / ảnh nguồn validation | Macro coverage |
|---|---:|---:|
| 0% | 4.621/4.911 | 94,0963% |
| 25% | 4.229/4.911 | 86,1253% |
| 50% | 3.203/4.911 | 65,2357% |

Padding 0% được chọn vì có macro coverage cao nhất trong ba mức. Giá trị macro này khác về cách tính với tỷ lệ gộp $4.621/4.911$, dù chênh lệch nhỏ. Lựa chọn được thực hiện trước huấn luyện classifier và không sử dụng test để quyết định. Kết quả chỉ áp dụng cho bộ ảnh và điều kiện probe hiện tại; chưa chứng minh padding 0% tốt hơn trong mọi kiểu ảnh crop hoặc luồng camera.

### 4.4. Đặc điểm người, khung ảnh và kích thước bàn tay

Số ảnh của mỗi người không đồng đều: trung vị là 1 ảnh, trung bình khoảng 4,38 ảnh và giá trị lớn nhất là 103 ảnh. Có 3.989 người chỉ có một ảnh trong tập dữ liệu nghiên cứu nguồn. Sự không đồng đều này cho thấy số ảnh và số người cần được báo cáo riêng; lấy mẫu bootstrap theo ảnh sẽ không thể hiện cùng cấu trúc phụ thuộc như lấy mẫu theo người.

![Hình 5a. Số ảnh trên mỗi người trong nguồn.](figures_eda_verified_20261029/F04a_anh_theo_nguoi.png)

![Hình 5b. Phân bố tỷ lệ chiều rộng và chiều cao ảnh nguồn.](figures_eda_verified_20261029/F04b_ty_le_khung.png)

![Hình 5c. Coverage theo tỷ lệ diện tích bbox annotation.](figures_eda_verified_20261029/F04c_coverage_dien_tich.png)

*Hình 5a–5c. Đặc điểm tập dữ liệu nghiên cứu nguồn. Tỷ lệ diện tích bàn tay ở hình 5c được tính từ bbox annotation nguồn, không phải ROI landmark. Quan hệ giữa diện tích và coverage là thống kê mô tả, chưa chứng minh nguyên nhân detector thất bại.*

Hình 5a và Hình 5b thống kê trên toàn bộ 32.547 ảnh nguồn trước detector, không phải chỉ 29.778 ảnh hợp lệ hoặc các ROI đã resize. Hình 5c dùng số ảnh nguồn trong từng nhóm diện tích làm mẫu số; ký hiệu $n$ trên cột là số ảnh nguồn của nhóm đó. Phân tích này nhằm mô tả điều kiện đầu vào và khả năng tạo đặc trưng, khác với phân tích độ chính xác của bộ phân loại ở các mục sau.

Trong 32.547 ảnh nguồn, có 25.135 ảnh dọc, 6.855 ảnh ngang và 557 ảnh vuông. Các ảnh không có cùng tỷ lệ khung hình trước bước cắt ROI. Điều này phù hợp với việc giữ trường nhìn nguồn thay vì coi đầu vào là toàn bộ ảnh đã crop vuông đồng nhất.

Nhóm ảnh có diện tích bbox không quá 1% diện tích ảnh gồm 6.021 mẫu và coverage khoảng 68,88%. Trong các nhóm diện tích lớn hơn, coverage quan sát được cao hơn, nhưng cỡ mẫu khác nhau rõ rệt; nhóm trên 20% chỉ có 59 ảnh. Bối cảnh, tư thế và chất lượng ảnh có thể cùng thay đổi với kích thước bàn tay, nên chưa thể quy mọi trường hợp không phát hiện tay cho khoảng cách hoặc kích thước.

### 4.5. Môi trường và diễn biến huấn luyện

Theo thiết kế ở mục 3.5, RF được huấn luyện trên CPU, còn các mạng nơ-ron sử dụng GPU. Khi so sánh chi phí, nhóm trình bày thiết bị, thời gian huấn luyện, tổng thời gian của quá trình huấn luyện và số epoch thực tế của từng lượt.

Các lượt mạng nơ-ron được thực hiện trên GPU Tesla T4; các máy chạy ghi nhận CPU Intel(R) Xeon(R) CPU @ 2.00GHz, Python 3.11.17, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, MediaPipe 0.10.21 và scikit-learn 1.6.1. RF sử dụng CPU. Bảng 8 tổng hợp thời gian của 15 lượt thực nghiệm. Với RF, thời gian huấn luyện được tính cho quá trình xây dựng rừng. Với mạng nơ-ron, đây là tổng thời gian xử lý tập huấn luyện qua các epoch, gồm nạp dữ liệu, cập nhật tham số và tổng hợp chỉ số huấn luyện, nhưng không gồm đánh giá trên tập xác thực. Tổng thời gian còn bao gồm đánh giá xác thực và các thao tác phụ trong quá trình huấn luyện; không gồm cài đặt môi trường hoặc chuẩn bị dữ liệu.

**Bảng 8. Thời gian huấn luyện và epoch được chọn của 15 lượt thực nghiệm.**

| Seed | Mô hình | Epoch thực chạy | Epoch tốt nhất | Huấn luyện (phút) | Tổng thời gian (phút) |
| --- | --- | --- | --- | --- | --- |
| 42 | RF | — | — | 0,32 | 0,33 |
| 42 | MLP | 59 | 51 | 0,32 | 0,38 |
| 42 | CNN GAP | 60 | 59 | 82,24 | 93,23 |
| 42 | CNN spatial | 58 | 46 | 79,13 | 89,73 |
| 42 | MobileNetV3-Small | 40 | 35 | 100,30 | 111,62 |
| 43 | RF | — | — | 0,36 | 0,37 |
| 43 | MLP | 51 | 43 | 0,32 | 0,37 |
| 43 | CNN GAP | 60 | 51 | 87,60 | 99,40 |
| 43 | CNN spatial | 54 | 42 | 74,47 | 84,47 |
| 43 | MobileNetV3-Small | 40 | 38 | 100,28 | 111,53 |
| 44 | RF | — | — | 0,33 | 0,34 |
| 44 | MLP | 31 | 23 | 0,17 | 0,20 |
| 44 | CNN GAP | 60 | 55 | 59,87 | 66,85 |
| 44 | CNN spatial | 46 | 34 | 46,26 | 51,64 |
| 44 | MobileNetV3-Small | 40 | 38 | 78,85 | 86,81 |

Các lượt huấn luyện sử dụng cùng giao thức nhưng điều kiện truy xuất dữ liệu giữa các phiên không hoàn toàn giống nhau. Vì thời gian huấn luyện còn chịu ảnh hưởng của việc nạp ảnh, chênh lệch thời gian giữa các lượt chưa thể được quy hoàn toàn cho kiến trúc mô hình.

Hình 6 trình bày đồng thời hàm mất mát và macro-F1 của MLP và MobileNetV3-Small ở seed 42. MLP được chọn tại epoch 51 trong 59 epoch đã chạy; MobileNetV3-Small được chọn tại epoch 35 trong 40 epoch, với năm epoch đầu giữ cố định bộ trích xuất đặc trưng. Chỉ số trên tập huấn luyện được ghi khi có Dropout và tăng cường ảnh tương ứng, còn chỉ số xác thực được tính ở chế độ đánh giá. Vì vậy, cần xét điều kiện tính trước khi diễn giải chênh lệch giữa hai đường.

![Hình 6. Loss và macro-F1 của MLP và MobileNetV3-Small ở seed 42; đường đứt chỉ epoch được chọn bằng validation. Đường chấm phân tách giai đoạn đóng băng và fine-tune.](figures_without_titles_20261029/F10_dien_bien_huan_luyen.png)

*Hình 6. Loss và macro-F1 của MLP và MobileNetV3-Small ở seed 42; đường đứt chỉ epoch được chọn bằng validation. Đường chấm phân tách giai đoạn đóng băng và fine-tune.*

Các hàng từ trên xuống lần lượt tương ứng với MLP và MobileNetV3-Small; cột trái biểu diễn loss, cột phải biểu diễn macro-F1. Cả hai mô hình sử dụng seed 42; đường train và validation được phân biệt bằng chú giải trong từng ô.

### 4.6. Lựa chọn CNN và chất lượng phân loại

Kết quả lựa chọn CNN được tổ chức theo macro-F1 validation và validation loss của GAP, spatial và MobileNetV3-Small ở từng seed, cùng giá trị trung bình. Nhánh CNN cuối được xác định từ ma trận đầy đủ ba kiến trúc × ba seed. Thứ tự ưu tiên macro-F1 trước, loss sau là căn cứ thống nhất để diễn giải lựa chọn.

**Bảng 9. Lựa chọn kiến trúc CNN bằng validation trên ba seed.**

| Ứng viên | Macro-F1 seed 42 | Macro-F1 seed 43 | Macro-F1 seed 44 | Macro-F1 trung bình | Loss trung bình |
| --- | --- | --- | --- | --- | --- |
| CNN GAP | 68,37% | 68,37% | 65,47% | 67,40% | 0,9331 |
| CNN spatial | 97,82% | 97,41% | 97,45% | 97,56% | 0,0806 |
| MobileNetV3-Small | 98,34% | 98,50% | 98,54% | 98,46% | 0,0510 |

Kiến trúc được chọn là **MobileNetV3-Small**, dựa trên macro-F1 xác thực trung bình của ba lần khởi tạo và quy tắc ưu tiên khi bằng điểm. Nhóm cố định lựa chọn này trước khi đánh giá trên tập kiểm tra.

MobileNetV3-Small đạt macro-F1 xác thực trung bình 98,46%, cao hơn CNN spatial 0,90 điểm phần trăm và CNN GAP 31,06 điểm phần trăm. Kết quả cho thấy cấu hình CNN GAP được khảo sát có chất lượng thấp hơn rõ rệt trên tập xác thực. Tuy nhiên, do các ứng viên còn khác nhau ở phần phân loại và tiền huấn luyện, chênh lệch này chưa thể quy riêng cho phương pháp gộp đặc trưng.

Ba phương án RF, MLP và CNN được đánh giá trên cùng 4.715 ảnh kiểm tra hợp lệ; CNN trong các bảng kết quả sau đây là MobileNetV3-Small đã được chọn. Các chỉ số được báo cáo gồm Accuracy, macro-Precision (Macro-P), macro-Recall (Macro-R) và macro-F1 của từng seed, cùng trung bình và độ lệch chuẩn mẫu. Các khoảng bootstrap theo người của seed 42 được trình bày riêng; không dùng một khoảng của seed 42 để gắn cho trung bình ba seed.

**Bảng 10. Chất lượng phân loại trên cùng 4.715 ảnh test hợp lệ.**

| Seed | Mô hình | Accuracy | Macro-P | Macro-R | Macro-F1 | Số ảnh đúng |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | RF | 97,62% | 97,59% | 97,54% | 97,56% | 4603 |
| 42 | MLP | 98,28% | 98,24% | 98,24% | 98,24% | 4634 |
| 42 | CNN | 98,01% | 97,97% | 97,97% | 97,97% | 4621 |
| 43 | RF | 97,54% | 97,51% | 97,45% | 97,47% | 4599 |
| 43 | MLP | 98,20% | 98,16% | 98,15% | 98,15% | 4630 |
| 43 | CNN | 98,15% | 98,12% | 98,11% | 98,11% | 4628 |
| 44 | RF | 97,69% | 97,65% | 97,60% | 97,62% | 4606 |
| 44 | MLP | 98,15% | 98,14% | 98,10% | 98,12% | 4628 |
| 44 | CNN | 98,30% | 98,27% | 98,27% | 98,27% | 4635 |

**Bảng 11. Trung bình ± độ lệch chuẩn mẫu trên ba seed.**

| Mô hình | Accuracy | Macro-P | Macro-R | Macro-F1 |
| --- | --- | --- | --- | --- |
| RF | 97,62% ± 0,07 điểm % | 97,58% ± 0,07 điểm % | 97,53% ± 0,08 điểm % | 97,55% ± 0,08 điểm % |
| MLP | 98,21% ± 0,06 điểm % | 98,18% ± 0,06 điểm % | 98,17% ± 0,07 điểm % | 98,17% ± 0,07 điểm % |
| CNN | 98,15% ± 0,15 điểm % | 98,12% ± 0,15 điểm % | 98,12% ± 0,15 điểm % | 98,12% ± 0,15 điểm % |

**Bảng 12. Khoảng bootstrap 95% theo người, chỉ áp dụng cho mô hình được huấn luyện với seed 42.**

| Mô hình | CI Accuracy | CI macro-F1 |
| --- | --- | --- |
| RF | [97,08%; 98,14%] | [96,97%; 98,08%] |
| MLP | [97,83%; 98,73%] | [97,77%; 98,70%] |
| CNN | [97,55%; 98,41%] | [97,50%; 98,38%] |

Chênh lệch macro-F1 trung bình giữa MLP và CNN là 0,05 điểm phần trăm. Ở seed 42, CI bootstrap 95% theo người của chênh lệch MLP − CNN là [-0,22; 0,76] điểm phần trăm. Khoảng này bao gồm 0; nhóm chỉ mô tả thứ hạng điểm và không khẳng định ưu thế thống kê rõ ràng của MLP so với CNN ở seed 42. CI của cặp mô hình được huấn luyện với seed 42 không được diễn giải thành CI của chênh lệch trung bình ba seed.

Đối chiếu mốc Accuracy 92% trên test hợp lệ: RF đạt ở 3/3 lượt seed; MLP đạt ở 3/3 lượt seed; CNN đạt ở 3/3 lượt seed. Đây là đối chiếu trên tập dữ liệu nghiên cứu hiện tại, không thay thế đánh giá camera hoặc cam kết chất lượng trên phân bố khác.

![Hình 7. Chất lượng trên ba seed và khoảng tin cậy theo người của seed 42; CI không đại diện trung bình ba seed.](figures_without_titles_20261029/F09_chat_luong_mo_hinh.png)

*Hình 7. Chất lượng trên ba seed và khoảng tin cậy theo người của seed 42; CI không đại diện trung bình ba seed.*

Theo thứ tự từ trái sang phải, từ trên xuống dưới, bốn ô lần lượt trình bày Accuracy trên ảnh hợp lệ, macro-F1 trên ảnh hợp lệ, tỷ lệ đúng trên toàn nguồn của ba seed và tỷ lệ đúng trên toàn nguồn của seed 42 kèm CI 95% bootstrap theo người. Các giá trị đều biểu diễn theo phần trăm; CI ở ô cuối chỉ áp dụng cho seed 42.

Kết luận so sánh được giới hạn trong giao thức đã đo. Chênh lệch giữa các pipeline chưa thể được diễn giải thành tác động riêng của RGB, pooling hoặc ImageNet khi các yếu tố này chưa được tách bằng thí nghiệm đối chứng.

### 4.7. Kết quả theo lớp và phân tích lỗi

Số mẫu test hợp lệ theo lớp không bằng nhau, một phần do số ảnh nguồn và tỷ lệ được chấp nhận khác nhau. Bảng 13 xác định các mẫu số dùng để tính chất lượng classifier và hiệu quả trên nguồn.

**Bảng 13. Mẫu số đánh giá theo lớp trên test hiện tại.**

| Lớp | Test nguồn | Test hợp lệ | Không tạo được đầu vào | Coverage test |
|---|---:|---:|---:|---:|
| fist | 920 | 805 | 115 | 87,50% |
| one | 877 | 749 | 128 | 85,40% |
| peace | 911 | 787 | 124 | 86,39% |
| three | 848 | 731 | 117 | 86,20% |
| four | 871 | 776 | 95 | 89,09% |
| palm | 940 | 867 | 73 | 92,23% |
| Tổng | 5.367 | 4.715 | 652 | 87,85% |

Bảng 14 trình bày kết quả của các mô hình được huấn luyện với seed 42 đã chọn trước. Cột “Số ảnh hợp lệ” cho biết số ảnh có nhãn thật tương ứng, dùng làm mẫu số khi tính recall trên ảnh hợp lệ.

**Bảng 14. Chất lượng từng lớp trên ảnh hợp lệ và recall trên nguồn, seed 42.**

| Mô hình | Lớp | Precision | Recall | F1 | Số ảnh hợp lệ | Recall nguồn |
| --- | --- | --- | --- | --- | --- | --- |
| RF | fist | 98,52% | 99,25% | 98,89% | 805 | 86,85% |
| RF | one | 98,39% | 98,13% | 98,26% | 749 | 83,81% |
| RF | peace | 97,22% | 97,71% | 97,47% | 787 | 84,41% |
| RF | three | 96,88% | 93,30% | 95,05% | 731 | 80,42% |
| RF | four | 95,45% | 97,29% | 96,36% | 776 | 86,68% |
| RF | palm | 99,08% | 99,54% | 99,31% | 867 | 91,81% |
| MLP | fist | 98,64% | 98,88% | 98,76% | 805 | 86,52% |
| MLP | one | 98,01% | 98,80% | 98,40% | 749 | 84,38% |
| MLP | peace | 98,34% | 97,97% | 98,15% | 787 | 84,63% |
| MLP | three | 96,85% | 96,85% | 96,85% | 731 | 83,49% |
| MLP | four | 98,31% | 97,42% | 97,86% | 776 | 86,80% |
| MLP | palm | 99,31% | 99,54% | 99,42% | 867 | 91,81% |
| CNN | fist | 97,92% | 99,50% | 98,71% | 805 | 87,07% |
| CNN | one | 98,40% | 98,26% | 98,33% | 749 | 83,92% |
| CNN | peace | 97,34% | 97,71% | 97,53% | 787 | 84,41% |
| CNN | three | 96,58% | 96,72% | 96,65% | 731 | 83,37% |
| CNN | four | 98,17% | 96,65% | 97,40% | 776 | 86,11% |
| CNN | palm | 99,42% | 98,96% | 99,19% | 867 | 91,28% |

Ma trận nhầm lẫn của ba mô hình sử dụng cùng thứ tự lớp và seed 42, gồm bản số đếm và bản chuẩn hóa theo nhãn thật. Khi so sánh giữa các lớp, cần xem cả số lượng và tỷ lệ để tránh coi một cặp nhầm có nhiều ảnh là cặp có rủi ro cao nhất mà không xét số ảnh của lớp.

![Hình 8a. Ma trận nhầm lẫn số đếm của RF, MLP và CNN, seed 42, cùng 4.715 ảnh test hợp lệ.](figures_without_titles_20261029/F11a_so_dem.png)

*Hình 8a. Ma trận nhầm lẫn số đếm của RF, MLP và CNN, seed 42, cùng 4.715 ảnh test hợp lệ.*

Ba ma trận từ trên xuống lần lượt tương ứng với RF, MLP và CNN (MobileNetV3-Small). Mỗi ô ghi số ảnh; hàng biểu diễn nhãn thật và cột biểu diễn nhãn dự đoán. Cả ba ma trận sử dụng cùng thứ tự sáu lớp.

![Hình 8b. Ma trận nhầm lẫn chuẩn hóa theo nhãn thật (%), cùng thứ tự lớp và các mô hình như Hình 8a.](figures_without_titles_20261029/F11b_chuan_hoa.png)

*Hình 8b. Ma trận nhầm lẫn chuẩn hóa theo nhãn thật (%), cùng thứ tự lớp và các mô hình như Hình 8a.*

Thứ tự mô hình từ trên xuống vẫn là RF, MLP và CNN (MobileNetV3-Small). Giá trị mỗi ô là phần trăm trên tổng số ảnh có cùng nhãn thật; tổng mỗi hàng xấp xỉ 100% sau làm tròn.

Ở seed 42, các cặp nhầm có số ảnh lớn nhất là: RF: three → four: 31 ảnh, three → peace: 15 ảnh, four → three: 11 ảnh; MLP: three → four: 13 ảnh, four → three: 11 ảnh, three → peace: 7 ảnh; CNN: three → peace: 15 ảnh, four → three: 15 ảnh, one → fist: 9 ảnh. Đây là thống kê số đếm; mức độ rủi ro theo lớp cần được xem cùng recall và số ảnh của lớp. Các dự đoán sai chưa được gán nguyên nhân bằng một quy trình đánh giá thủ công, nên nhóm không quy lỗi cho ánh sáng, tư thế hoặc chất lượng ROI chỉ từ ma trận nhầm lẫn.

### 4.8. Đánh giá trên toàn bộ test nguồn

Test nguồn có 5.367 ảnh, trong đó 4.715 ảnh tạo được đầu vào hợp lệ và 652 ảnh không phát hiện được bàn tay. Việc chỉ đánh giá trên phần được giữ có thể che khuất những trường hợp pipeline chưa xử lý được. Do đó, nhóm đặt cạnh kết quả classifier các chỉ số tỷ lệ đúng nguồn và macro-recall nguồn.

Với mỗi mô hình, tử số đúng phải lấy từ dự đoán của chính mô hình đó; mẫu số nguồn giữ nguyên 5.367. Trong khi đó, Accuracy có điều kiện dùng mẫu số 4.715. Không thể xác định tỷ lệ đúng nguồn chỉ từ số ảnh hợp lệ nếu chưa có nhãn dự đoán.

**Bảng 15. Hiệu quả trên toàn bộ test nguồn, giữ cả ảnh không tạo được đầu vào.**

| Seed | Mô hình | Số ảnh đúng | Tỷ lệ đúng nguồn | Macro-recall nguồn |
| --- | --- | --- | --- | --- |
| 42 | RF | 4603 | 85,76% | 85,66% |
| 42 | MLP | 4634 | 86,34% | 86,27% |
| 42 | CNN | 4621 | 86,10% | 86,03% |
| 43 | RF | 4599 | 85,69% | 85,59% |
| 43 | MLP | 4630 | 86,27% | 86,19% |
| 43 | CNN | 4628 | 86,23% | 86,15% |
| 44 | RF | 4606 | 85,82% | 85,72% |
| 44 | MLP | 4628 | 86,23% | 86,15% |
| 44 | CNN | 4635 | 86,36% | 86,29% |

**Bảng 16. Khoảng bootstrap 95% theo người cho hiệu quả nguồn, sử dụng các mô hình được huấn luyện với seed 42.**

| Mô hình | CI tỷ lệ đúng nguồn | CI macro-recall nguồn |
| --- | --- | --- |
| RF | [82,43%; 88,94%] | [82,30%; 88,84%] |
| MLP | [83,04%; 89,52%] | [82,92%; 89,46%] |
| CNN | [82,82%; 89,12%] | [82,78%; 89,09%] |

Với MLP, Accuracy có điều kiện trung bình là 98,21%, còn tỷ lệ đúng trên nguồn trung bình là 86,28%. Chênh lệch phản ánh việc 652 ảnh nguồn không tạo được đầu vào, bên cạnh các ảnh bị classifier dự đoán sai. Với cách xử lý hiện tại, ngay cả classifier dự đoán đúng mọi ảnh hợp lệ thì tỷ lệ đúng nguồn cũng không vượt coverage test 87,85%.

### 4.9. Độ trễ CPU và giới hạn suy luận hiệu năng

Phạm vi báo cáo benchmark tách inference-only và RGB pipeline theo mục 3.7.1, gồm median/p95, số mẫu thực đo và tỷ lệ tạo được dự đoán. Điều kiện so sánh được xác định bởi cấu hình CPU, số luồng, batch size, warm-up và tập ảnh được chọn cho phép đo.

Benchmark sử dụng CPU 12th Gen Intel(R) Core(TM) i7-1255U, Python 3.11.17, PyTorch 2.11.0+cpu và MediaPipe 0.10.21; PyTorch và các thư viện tính toán hỗ trợ kiểm soát số luồng được giới hạn một luồng; số luồng nội bộ của MediaPipe không được khẳng định là một. Batch size là 1, warm-up 20 lượt. Danh sách 200 ảnh nguồn được chọn cố định bằng seed 42; inference-only dùng phần ảnh hợp lệ trong danh sách này.

**Bảng 17. Benchmark CPU theo phạm vi xử lý, sử dụng các mô hình được huấn luyện với seed 42.**

| Mô hình | Phạm vi | Số mẫu | Median (ms) | p95 (ms) |
| --- | --- | --- | --- | --- |
| RF | Inference-only | 170 | 7,58 | 8,11 |
| RF | RGB — toàn nguồn | 200 | 35,65 | 50,95 |
| RF | RGB — thành công | 170 | 37,40 | 51,11 |
| MLP | Inference-only | 170 | 0,03 | 0,03 |
| MLP | RGB — toàn nguồn | 200 | 24,49 | 35,01 |
| MLP | RGB — thành công | 170 | 24,91 | 35,10 |
| CNN | Inference-only | 170 | 3,94 | 4,73 |
| CNN | RGB — toàn nguồn | 200 | 28,62 | 40,36 |
| CNN | RGB — thành công | 170 | 30,06 | 40,83 |

Số ảnh tạo được dự đoán trong phép đo RGB: RF: 170/200; MLP: 170/200; CNN: 170/200. Đây là tỷ lệ xử lý thành công trên tập benchmark, không phải Accuracy.

Trên cấu hình đã đo, MLP có median inference-only thấp nhất, 0,03 ms. Trong phạm vi RGB pipeline toàn nguồn, MLP cũng có median thấp nhất, 24,49 ms, với p95 35,01 ms. Chênh lệch giữa hai ranh giới đo thời gian cho thấy inference-only không đại diện thời gian từ ảnh RGB đến nhãn; kết quả này chưa gồm lọc dự đoán theo thời gian và hiển thị camera.

![Hình 9. Chi phí xử lý CPU của các mô hình được huấn luyện với seed 42; ô inference-only dùng thang log. RGB pipeline loại trừ giải mã ảnh, camera và hiển thị; không quy đổi thành FPS webcam.](figures_without_titles_20261029/F12_chi_phi_xu_ly.png)

*Hình 9. Chi phí xử lý CPU của các mô hình được huấn luyện với seed 42; ô inference-only dùng thang log. RGB pipeline loại trừ giải mã ảnh, camera và hiển thị; không quy đổi thành FPS webcam.*

Ba ô từ trên xuống lần lượt biểu diễn inference-only (trục độ trễ dùng thang log), RGB pipeline trên toàn bộ mẫu nguồn đã chọn và RGB pipeline trên các mẫu xử lý thành công. Trong mỗi ô, các cột Median và p95 biểu diễn độ trễ theo mili giây của RF, MLP và CNN.

Độ trễ RGB pipeline chưa gồm camera hoặc hiển thị, nên không được dùng để tuyên bố FPS camera. Việc một mô hình có thời gian inference-only thấp nhất cũng chưa đủ để kết luận nó có trải nghiệm camera tốt nhất khi detector, chuẩn bị đầu vào và hiển thị chiếm thời gian đáng kể.

### 4.10. Minh họa giao diện ứng dụng camera

Ứng dụng nhận ảnh từ camera, xác định vùng bàn tay, biểu diễn các điểm mốc và hiển thị kết quả nhận diện trên khung hình. Người dùng có thể chuyển giữa chế độ nhận diện số 0–5 và chế độ kéo–búa–bao. Hai chế độ sử dụng cùng bộ phân loại sáu lớp, với cách diễn giải kết quả phù hợp từng mục đích.

![Hình 10. Minh họa giao diện nhận diện số 0–5.](figures_camera_clean_20261029/F06_so_dem.png)

*Hình 10. Minh họa giao diện nhận diện số 0–5.*

Hình 10 trình bày sáu ví dụ nhận diện số, sắp xếp từ trái sang phải, từ trên xuống dưới theo thứ tự 0, 1, 2, 3, 4, 5. Trên mỗi khung hình, giao diện hiển thị tên chế độ, số tương ứng với cử chỉ, độ tin cậy của dự đoán và tốc độ xử lý tức thời. Khung bao, các điểm mốc và ảnh vùng bàn tay giúp người dùng quan sát phần đầu vào đang được hệ thống xử lý.

![Hình 11. Minh họa giao diện kéo–búa–bao và trường hợp ngoài bộ ba RPS.](figures_camera_clean_20261029/F07_keo_bua_bao.png)

*Hình 11. Minh họa giao diện kéo–búa–bao và trường hợp ngoài bộ ba RPS.*

Hình 11 trình bày các ô theo thứ tự Kéo, Búa, Bao và “Ngoài bộ cử chỉ”, đọc từ trái sang phải, từ trên xuống dưới. Tư thế hai ngón được hiển thị là Kéo, nắm tay là Búa và bàn tay mở là Bao. Ở ô cuối, tư thế ba ngón được hiển thị là “Ngoài bộ cử chỉ” do thuộc nhóm số đếm nhưng nằm ngoài ba cử chỉ của chế độ kéo–búa–bao.

Các ảnh minh họa được ghép từ những khung hình đã lưu ngày 20/10/2026, giữ nguyên thông tin hiển thị của ứng dụng. Bộ hình thể hiện cách tổ chức giao diện và cách ánh xạ cùng một kết quả phân loại sang hai chế độ sử dụng.

<a id="chuong-5"></a>
## 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kết luận về phần đã thực hiện

Nhóm đã xây dựng quy trình nhận diện cử chỉ phục vụ hai chế độ số 0–5 và kéo–búa–bao trên cùng bộ phân loại sáu lớp. Quy trình sử dụng MediaPipe để tạo đồng thời landmark và ROI, sau đó phân loại bằng RF, MLP hoặc CNN. Nhóm đã xác định thống nhất quy tắc chuẩn hóa, cấu hình mô hình, lựa chọn bằng tập xác thực, đánh giá trên ảnh nguồn và phạm vi đo thời gian xử lý.

Bộ dữ liệu hiện tại có 32.547 ảnh nguồn của 7.438 người, được chia không giao định danh người giữa ba tập. Sau xử lý, 29.778 ảnh tạo được đầy đủ đầu vào, tương ứng coverage 91,49%; 2.769 ảnh được ghi nhận không phát hiện tay. Kết quả chuẩn bị cho thấy coverage khác nhau theo lớp, tập và nhóm kích thước bàn tay, nên cần báo cáo đồng thời chất lượng classifier và hiệu quả trên nguồn.

Thực nghiệm đầy đủ gồm 15 lượt huấn luyện trên ba seed. MobileNetV3-Small được chọn làm nhánh CNN bằng validation. Trong ba phương án cuối, MLP có macro-F1 test trung bình cao nhất, đạt 98,17%. Thứ hạng này mô tả tập dữ liệu nghiên cứu và giao thức hiện tại, không chứng minh ưu thế trên mọi phân bố dữ liệu. Benchmark CPU đã phân biệt inference-only và RGB pipeline; ảnh giao diện chỉ hỗ trợ đánh giá định tính hai chế độ hiển thị. Chưa có phép đo định lượng để kết luận hệ thống đạt mục tiêu FPS camera.

### 5.2. Hạn chế nghiên cứu

Giới hạn thứ nhất là tính độc lập của dữ liệu. Trong phép chia hiện tại, mỗi người chỉ thuộc một tập, nhưng phần lớn người thuộc test đã từng xuất hiện trong dữ liệu được dự án quan sát. Rà soát mức độ tương tự thị giác giúp phát hiện một nhóm ảnh nghi gần trùng, song không bảo đảm loại hết ảnh gần trùng, phụ thuộc phiên hoặc nền. Vì vậy, kết quả sau này vẫn cần được diễn giải trong phạm vi tập dữ liệu nghiên cứu và lịch sử phát triển đã ghi nhận.

Giới hạn thứ hai là sự phụ thuộc vào bước xử lý bàn tay. Các classifier chỉ hoạt động khi tạo được landmark và ROI hợp lệ; mẫu bị từ chối không thể được bỏ qua khi kết luận về toàn pipeline. Coverage cũng không đo trực tiếp độ chính xác vị trí của landmark hoặc bbox.

Giới hạn thứ ba nằm ở thiết kế so sánh. Các nhánh khác nhau đồng thời về biểu diễn, kiến trúc, augmentation và tiền huấn luyện. Hai CNN tự xây dựng cũng khác phần phân loại cuối mạng và Dropout, nên chưa thể tách tác động riêng của pooling. Các lượt theo seed dùng cùng test, không phải các phép đánh giá độc lập trên ba bộ dữ liệu.

Giới hạn cuối cùng là khác biệt giữa xử lý ảnh ngoại tuyến và camera. MediaPipe xử lý ảnh tĩnh và theo dõi video theo các cơ chế khác nhau, trong khi ảnh nguồn và cảnh camera có thể khác phân bố. Ngưỡng độ tin cậy chưa được chứng minh là cơ chế phát hiện cử chỉ lạ. Ảnh giao diện sẵn có chưa thể thay thế phép đánh giá mô hình trên luồng camera có nhãn kiểm chứng.

### 5.3. Hướng phát triển

Ưu tiên tiếp theo là đánh giá trên một tập người và phiên chụp độc lập hơn, đồng thời mở rộng phép đo từ ảnh offline sang luồng camera có nhãn. Các thí nghiệm tiếp nối cần giữ rõ ranh giới đo thời gian, mẫu số đánh giá và quy trình lựa chọn mô hình bằng validation.

Về dữ liệu, nhóm cần một tập đánh giá độc lập hơn với lịch sử phát triển, có thông tin người và phiên chụp đủ để khảo sát khả năng tổng quát hóa. Các trường hợp detector từ chối nên được phân tích bằng ảnh nguồn và quy trình gán nguyên nhân rõ ràng trước khi đề xuất thay đổi tiền xử lý.

Về mô hình, các thí nghiệm đối chứng có thể tách ảnh hưởng của kiến trúc, augmentation, tiền huấn luyện và pooling. Với ứng dụng, hướng phát triển gồm đánh giá hai chế độ bằng đầu vào có nhãn, đo thời gian xuất nhãn ổn định, kiểm tra cử chỉ ngoài tập và tối ưu trên thiết bị đích. Mỗi thay đổi cần được kiểm chứng bằng giao thức phù hợp, không chỉ bằng một số ảnh minh họa được chọn.

<a id="tai-lieu-tham-khao"></a>
## TÀI LIỆU THAM KHẢO

<a id="ref-1"></a>
**[1]** Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., và Grundmann, M. (2020). *MediaPipe Hands: On-device real-time hand tracking*. arXiv:2006.10214. [Bản công bố](https://arxiv.org/abs/2006.10214).

<a id="ref-2"></a>
**[2]** Google AI Edge. *Hand landmarks detection guide for Python*. [Hướng dẫn chính thức](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python).

<a id="ref-3"></a>
**[3]** Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. [DOI: 10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).

<a id="ref-4"></a>
**[4]** Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., và Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958. [Bài báo](https://jmlr.org/papers/v15/srivastava14a.html).

<a id="ref-5"></a>
**[5]** Ioffe, S., và Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of Machine Learning Research, 37*, 448–456. [Bài báo](https://proceedings.mlr.press/v37/ioffe15.html).

<a id="ref-6"></a>
**[6]** Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., và Adam, H. (2019). Searching for MobileNetV3. *IEEE/CVF International Conference on Computer Vision*, 1314–1324. [DOI: 10.1109/ICCV.2019.00140](https://doi.org/10.1109/ICCV.2019.00140); [bản arXiv](https://arxiv.org/abs/1905.02244).

<a id="ref-7"></a>
**[7]** Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., và Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *IEEE Conference on Computer Vision and Pattern Recognition*, 248–255. [DOI: 10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848); [bản từ website ImageNet](https://image-net.org/static_files/papers/imagenet_cvpr09.pdf).

<a id="ref-8"></a>
**[8]** Kapitanov, A., Kvanchiani, K., Nagaev, A., Kraynov, R., và Makhliarchuk, A. (2024). HaGRID — HAnd Gesture Recognition Image Dataset. *IEEE/CVF Winter Conference on Applications of Computer Vision*, 4572–4581. [Trang công bố](https://openaccess.thecvf.com/content/WACV2024/html/Kapitanov_HaGRID_--_HAnd_Gesture_Recognition_Image_Dataset_WACV_2024_paper.html).

<a id="ref-9"></a>
**[9]** cj-mills. *HaGRID Sample 120k 384p*. Bản phân phối dữ liệu trên Hugging Face. [Dataset](https://huggingface.co/datasets/cj-mills/hagrid-sample-120k-384p).

<a id="ref-10"></a>
**[10]** Loshchilov, I., và Hutter, F. (2019). *Decoupled weight decay regularization*. International Conference on Learning Representations. [Bản công bố arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

<a id="ref-11"></a>
**[11]** Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., và cộng sự. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems, 32*. [Trang proceedings](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html).

<a id="ref-12"></a>
**[12]** Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., và cộng sự. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*(85), 2825–2830. [Bài báo](https://jmlr.org/papers/v12/pedregosa11a.html).

<a id="ref-13"></a>
**[13]** PyTorch. *MobileNetV3-Small*. [Mô hình và trọng số](https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.mobilenet_v3_small.html).
