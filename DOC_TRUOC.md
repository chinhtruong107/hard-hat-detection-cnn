# CNN nhận biết công nhân không đội mũ bảo hộ

Tiểu luận Trí tuệ nhân tạo công nghiệp (INAI417).

## Mở trang web

Bấm đúp **`Mo_web.bat`**, đợi khoảng nửa phút, trình duyệt tự mở http://127.0.0.1:8000. Kéo ảnh vào, dán ảnh, hoặc chọn "Camera trực tiếp". Đóng cửa sổ đen để tắt. Ảnh chỉ xử lý trên máy này.

| Khung | Nghĩa |
|---|---|
| đỏ, "không mũ 0,95" | xác suất không đội mũ từ ngưỡng 0,69 trở lên: cảnh báo |
| cam, "xem lại 0,62" | từ 0,5 đến dưới ngưỡng: mô hình chưa chắc, cần nhìn bằng mắt |
| xanh, "có mũ" | dưới 0,5 |

Kéo thanh "Ngưỡng cảnh báo" sang trái thì ít bỏ sót hơn nhưng báo nhầm nhiều hơn.

## Trong thư mục có gì

| Mở file nào | Để làm gì |
|---|---|
| `Bao cao - CNN nhan biet cong nhan khong doi mu bao ho.docx` | báo cáo (điền các chỗ trong [ngoặc vuông] ở trang bìa) |
| `CNN_mu_bao_ho.ipynb` | notebook đã chạy sẵn, có đủ hình và số |
| `CNN_mu_bao_ho.py` | cùng nội dung, chia ô `# %%` để chạy trong Spyder hoặc VS Code |
| `tien_xu_ly.py` | dò dải soi gương, cắt vùng đầu (notebook gọi file này) |
| `cnn_mu_bao_ho.keras` | mô hình của notebook, dùng cho kết quả ở Chương 3 và 4 của báo cáo |
| `hoc_cnn_web.py`, `cnn_web.keras` | bản học thêm nhiều kiểu ánh sáng, dùng cho trang web (mục 5.2 của báo cáo) |
| `web.py`, `web/` | trang web: máy chủ, giao diện, ảnh thử |
| `tim_dau.py`, `hoc_tim_dau.py`, `tim_dau.keras` | mạng tự tìm đầu người trong ảnh (trang web cần) |
| `ket_qua/` | mọi con số dùng trong báo cáo (json, csv) |
| `hinh/` | hình dùng trong báo cáo; hai sơ đồ do `ve_so_do.py` vẽ, ảnh trang web chụp màn hình |
| `ghi_chu/` | bản thiết kế đã duyệt và các chỗ thay đổi |

## Chạy lại

Thư viện đã cài sẵn trong `.venv`, không ảnh hưởng Python khác trên máy. Mở PowerShell:

```powershell
cd D:\CNN_mu_bao_ho; .\.venv\Scripts\jupyter.exe lab CNN_mu_bao_ho.ipynb
```

- Bảng so sánh siêu tham số đọc lại kết quả đã lưu nên chạy nhanh. Muốn học lại cả 57 lần: xóa `ket_qua/so_sanh_tung_lan.csv` rồi chạy, mất khoảng 40 phút đến 1 giờ trên máy có card đồ họa.
- Học lại CNN cho trang web: `.\.venv\Scripts\python.exe hoc_cnn_web.py` (khoảng 6 phút, cần card NVIDIA; chạy notebook trước). Sau đó chạy `hoc_tim_dau.py do` để chấm lại cả hệ thống.
- Học lại mạng tìm đầu người: `.\.venv\Scripts\python.exe hoc_tim_dau.py` (chạy notebook trước, vì cần bảng chia tập).
- Dữ liệu gốc: https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection (giấy phép CC0), đã để sẵn trong `data/`.

## Chạy trên Google Colab

Mở https://colab.research.google.com/github/chinhtruong107/hard-hat-detection-cnn/blob/main/CNN_mu_bao_ho.ipynb, chọn **Thời gian chạy → Thay đổi loại thời gian chạy → GPU T4**, rồi **Chạy tất cả**. Ô đầu tiên tự tải code và dữ liệu. Card đồ họa và phiên bản thư viện khác máy này nên mô hình học lại cho số hơi khác báo cáo. Máy ảo bị xóa khi hết phiên, cần giữ gì thì tải về.

## Khi nộp bài

Không cần nộp `.venv` (rất nặng) và `data/hard-hat-detection.zip` (1,3 GB). Người chấm tải dữ liệu theo link ở trên và cài thư viện theo Phụ lục A của báo cáo.
