# Thiết kế và kế hoạch: CNN nhận biết công nhân không đội mũ bảo hộ

Ngày 22/12/2026 · đã được người làm đề tài duyệt trong trò chuyện.

## Mục đích
Bộ tiểu luận INAI417: notebook chạy được, mô hình đã huấn luyện, báo cáo Word theo "Báo cáo mẫu 1".

## Các cách đã xét
- **A (chọn). Cắt vùng đầu từng người, CNN phân hai lớp.** Đúng 7 bước của Thực hành 1, biết từng người. Đổi lại: ảnh mới phải có sẵn vị trí đầu.
- B. Đưa cả ảnh công trường vào CNN: dễ dùng nhưng đầu người còn quá nhỏ.
- C. Phát hiện vật thể (YOLO): lệch tài liệu môn học.

## Quyết định
- Dữ liệu: Kaggle `andrewmvd/hard-hat-detection`, 5 000 ảnh, CC0. Dùng khung `helmet` và `head`, bỏ `person`.
- Nhãn: 0 = có mũ, 1 = KHÔNG mũ (lớp cần bắt).
- Chia 70/15/15 **theo ảnh gốc** (các ảnh trùng nhau về cùng một tập), seed 42.
- Keras 3, CNN tự xây; không dùng mạng học sẵn. Nền tính toán: PyTorch trên card đồ họa nếu có, không thì JAX trên CPU (cùng một code Keras).
- Siêu tham số chọn trên tập kiểm tra, mỗi cấu hình 3 seed. Tập kiểm thử chỉ dùng một lần, ở cuối.
- Mục tiêu đặt trước khi học: recall lớp "không mũ" ≥ 90% trên tập kiểm thử. Không đạt thì ghi đúng số thật.
- Mô hình so sánh: luôn đoán "có mũ"; hồi quy logistic trên điểm ảnh.
- Mọi con số trong báo cáo lấy từ file kết quả do code ghi ra, không gõ tay.
- Phụ lục C ghi rõ có dùng công cụ AI (Claude).

## Không làm
Webcam, tự tìm vị trí đầu trong ảnh mới, nhận diện danh tính.

## Sản phẩm
| File | Việc |
|---|---|
| `CNN_mu_bao_ho.ipynb` / `.py` | toàn bộ 7 bước, cùng nội dung |
| `data/` | file nén gốc, ảnh đầu đã cắt, bảng nhãn |
| `hinh/` | hình cho báo cáo |
| `ket_qua/` | số liệu (json, csv) |
| `cnn_mu_bao_ho.keras` | mô hình cuối |
| `Bao cao - CNN nhan biet cong nhan khong doi mu bao ho.docx` | báo cáo |

## Các bước và cách kiểm
1. Cắt ảnh, bảng nhãn → không ảnh gốc nào nằm ở hai tập; không ảnh trùng nội dung giữa các tập; xem mắt một lưới ảnh mỗi lớp.
2. Huấn luyện, so sánh siêu tham số → kết quả ghi ra csv sau mỗi lần chạy, dừng giữa chừng chạy tiếp được.
3. Đánh giá → bốn ô ma trận cộng lại bằng số ảnh kiểm thử; chỉ số tính tay khớp scikit-learn.
4. Tính tay một ảnh qua mạng bằng NumPy → khớp `predict`.
5. Notebook chạy lại từ đầu tới cuối không lỗi.
6. Báo cáo → từng con số đối chiếu với `ket_qua/`; xuất PDF và xem từng trang.

## Dễ sai nhất
- Người trong cùng ảnh lọt sang hai tập → chia theo ảnh gốc.
- Khung sát mép hoặc vượt ảnh → cắt trong biên.
- Đầu quá nhỏ → thống kê kích thước, báo recall theo cỡ đầu.
- Nhãn gốc sai → xem mắt các ảnh sai nhiều nhất.
- Ảnh có kênh trong suốt hoặc xám → luôn đổi về RGB.

## Thay đổi so với bản đã duyệt (22/12/2026)
- **Nền tính toán**: bản duyệt ghi JAX. JAX trên Windows chỉ chạy CPU, mất khoảng 13 giây mỗi lượt học, quá lâu cho 57 lần so sánh, nên đổi sang PyTorch trên card RTX 3050. Notebook tự quay về JAX khi máy không có card.
- **Bỏ khung trong dải soi gương**: ảnh gốc bị ghép thêm dải lật gương và người trong gương cũng có nhãn. Không bỏ thì một người bị đếm hai lần.
- **Chia theo cảnh** thay vì chỉ theo ảnh: một số ảnh gần như trùng nhau, phải ở cùng một tập.
- **Cỡ lô gốc 128** thay cho 32 của bài thực hành, vì tập dữ liệu lớn hơn nhiều; 64 và 256 có trong bảng so sánh.
- **Thêm trang web** (người làm đề tài yêu cầu thêm cùng ngày): tải ảnh lên hoặc dùng camera. Phần "Không làm: webcam, tự tìm vị trí đầu" ở trên vì vậy không còn đúng. Đầu người do một mạng nhỏ thứ hai tìm (`tim_dau.py`), học từ chính các khung của bộ dữ liệu, chỉ trên tập huấn luyện; không tải thêm mô hình có sẵn. CNN chính không đổi.
- **Lớp dịch ảnh tự viết** (`DichAnh`): lớp `RandomTranslation` có sẵn của Keras chạy trên PyTorch mất 330 ms mỗi lô, lớp tự viết mất 1,6 ms. Cùng ý nghĩa (dịch ngẫu nhiên tối đa 8%, mép soi gương), chỉ khác là dịch theo số điểm ảnh nguyên. Mọi cấu hình có tăng cường ảnh đều học bằng lớp này.
- **Chấm điểm tính đủ 32 bit**: card đồ họa mặc định tính nhanh ở độ chính xác thấp hơn (TF32), làm xác suất lệch nhẹ tùy cỡ lô. Khi chấm điểm và trong trang web, chế độ này được tắt; kết quả trên PyTorch và JAX khi đó lệch nhau không quá 0,000001.
- **Mạng tìm đầu người** học 24 lượt, lô 16 (36 phút). Cả hệ thống bắt được 605 / 731 người không đội mũ (82,8%), thấp hơn 94,4% của riêng CNN vì 106 người không được tìm thấy đầu. Mục tiêu 90% là của CNN; cả hệ thống chưa đạt mức đó.
- **Camera** đã thử bằng luồng hình giả lập, chưa thử với camera thật.
- **Trang bìa** của báo cáo tự làm vì file mẫu không có bìa; các chỗ trong [ngoặc vuông] cần điền.
