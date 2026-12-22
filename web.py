"""Trang web nhận biết người không đội mũ bảo hộ: tải ảnh lên hoặc dùng camera trực tiếp.

    python web.py            mở http://127.0.0.1:8000
    python web.py 8080       dùng cổng khác

Mọi thứ chạy trên máy này; ảnh không được lưu lại và không gửi đi đâu.
Đường đi của một ảnh: tìm đầu người (tim_dau.keras) -> cắt ô vuông 64 × 64 như lúc học
-> CNN (cnn_mu_bao_ho.keras) cho xác suất KHÔNG đội mũ.
"""
import importlib.util
import io
import json
import os
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "KERAS_BACKEND" not in os.environ:
    co_card = False
    if importlib.util.find_spec("torch"):
        import torch
        co_card = torch.cuda.is_available()
        torch.backends.cudnn.allow_tf32 = False         # tính đủ 32 bit, cho kết quả giống hệt lúc chấm điểm
    os.environ["KERAS_BACKEND"] = "torch" if co_card else "jax"

import keras
import numpy as np
from PIL import Image, ImageOps

import tien_xu_ly as txl
import tim_dau as td

GOC = txl.GOC
TRANG = os.path.join(GOC, "web", "index.html")
THU_MUC_MAU = os.path.join(GOC, "web", "anh_mau")
NANG_NHAT = 30 * 1024 * 1024                           # ảnh tải lên không quá 30 MB
Image.MAX_IMAGE_PIXELS = 80_000_000


class HeThong:
    def __init__(self):
        with open(os.path.join(GOC, "ket_qua", "ket_qua.json"), encoding="utf-8") as f:
            kq = json.load(f)
        with open(os.path.join(GOC, "ket_qua", "tim_dau.json"), encoding="utf-8") as f:
            tim = json.load(f)
        self.nguong = kq["nguong"]
        self.co, self.xam = kq["chon"]["co"], kq["chon"]["xam"]
        self.phan_loai = keras.models.load_model(os.path.join(GOC, "cnn_mu_bao_ho.keras"), compile=False)
        self.tim = td.TimDau(tim["nguong_tim"])
        self.khoa = threading.Lock()                   # mỗi lúc một ảnh đi qua mạng
        self.nhan_dien(Image.new("RGB", (640, 480), td.NEN), False)   # chạy nháp một lần cho nóng máy

    def nhan_dien(self, anh, ky):
        """ky=True: ảnh tĩnh, tìm thêm ở cỡ lớn để bắt đầu nhỏ. ky=False: camera, ưu tiên nhanh."""
        t = time.perf_counter()
        cac_co = (td.CO_VAO, 2 * td.CO_VAO) if ky and max(anh.size) > 1.3 * td.CO_VAO else (td.CO_VAO,)
        with self.khoa:
            k = self.tim(anh, cac_co)
            p = np.zeros(0)
            if len(k):
                vung = (0, 0, *anh.size)
                dau = [anh.crop(txl.o_vuong(*v[:4], vung)).resize((txl.CO_LUU, txl.CO_LUU), Image.BILINEAR) for v in k]
                if self.xam:
                    dau = [d.convert("L") for d in dau]
                x = np.stack([np.asarray(d.resize((self.co, self.co), Image.BILINEAR)) for d in dau])
                x = x[..., None] if self.xam else x
                them = -len(x) % 8                     # đủ bội số của 8 để nền JAX không phải biên dịch lại
                x = np.concatenate([x, np.zeros((them, *x.shape[1:]), "uint8")])
                p = np.asarray(self.phan_loai.predict_on_batch(x)).ravel()[:len(k)]
        return dict(rong=anh.width, cao=anh.height, ms=round((time.perf_counter() - t) * 1000),
                    dau=[dict(x0=round(a[0], 1), y0=round(a[1], 1), x1=round(a[2], 1), y1=round(a[3], 1),
                              tim=round(float(a[4]), 3), p=round(float(v), 4), nho=bool(max(a[2] - a[0], a[3] - a[1]) < txl.CANH_NHO_NHAT))
                         for a, v in zip(k, p)])


class XuLy(BaseHTTPRequestHandler):
    he_thong = None
    protocol_version = "HTTP/1.1"

    def tra(self, ma, than, loai="application/json; charset=utf-8"):
        than = json.dumps(than, ensure_ascii=False).encode() if isinstance(than, (dict, list)) else than
        self.send_response(ma)
        self.send_header("Content-Type", loai)
        self.send_header("Content-Length", str(len(than)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(than)

    def do_GET(self):
        duong = self.path.split("?")[0]
        mau = sorted(os.listdir(THU_MUC_MAU)) if os.path.isdir(THU_MUC_MAU) else []
        if duong == "/":
            with open(TRANG, "rb") as f:
                self.tra(200, f.read(), "text/html; charset=utf-8")
        elif duong == "/api/thong-tin":
            self.tra(200, dict(nguong=self.he_thong.nguong, nen=keras.backend.backend(), mau=mau))
        elif duong.startswith("/mau/") and duong[5:] in mau:    # chỉ những tên có sẵn trong thư mục
            with open(os.path.join(THU_MUC_MAU, duong[5:]), "rb") as f:
                self.tra(200, f.read(), "image/jpeg")
        else:
            self.tra(404, dict(loi="Không có trang này"))

    def do_POST(self):
        dai = int(self.headers.get("Content-Length") or 0)
        if dai > NANG_NHAT:
            self.close_connection = True
            return self.tra(413, dict(loi="Ảnh nặng quá 30 MB"))
        than = self.rfile.read(dai)
        if self.path not in ("/api/anh", "/api/camera"):
            return self.tra(404, dict(loi="Không có trang này"))
        try:
            anh = ImageOps.exif_transpose(Image.open(io.BytesIO(than))).convert("RGB")
        except Exception:
            return self.tra(400, dict(loi="Không đọc được file này. Hãy dùng ảnh JPG, PNG hoặc WebP."))
        try:
            self.tra(200, self.he_thong.nhan_dien(anh, self.path == "/api/anh"))
        except Exception as e:
            print("Lỗi khi nhận diện:", repr(e), flush=True)
            self.tra(500, dict(loi="Mô hình gặp lỗi khi xử lý ảnh này"))

    def log_message(self, *a):
        pass


class MayChu(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):      # người dùng đóng trang giữa chừng: không phải lỗi
            super().handle_error(request, client_address)

    allow_reuse_address = False                        # Windows: không cho hai cửa sổ cùng giữ một cổng


def dang_chay(dia_chi):
    """Cổng này có phải đang chạy chính trang web này không."""
    try:
        with urllib.request.urlopen(dia_chi + "/api/thong-tin", timeout=3) as r:
            return "nguong" in json.load(r)
    except (OSError, ValueError):
        return False


def chay(cong=8000, mo=True):
    for cong in range(cong, cong + 10):
        dia_chi = f"http://127.0.0.1:{cong}"
        try:
            may = MayChu(("127.0.0.1", cong), XuLy)    # chỉ máy này truy cập được
            break
        except OSError:                                # cổng bận: do trang này đang mở sẵn, hoặc chương trình khác
            if dang_chay(dia_chi):
                print("Trang web đang mở sẵn ở cửa sổ khác:", dia_chi)
                return webbrowser.open(dia_chi) if mo else None
    else:
        return print("Không tìm được cổng trống. Thử: python web.py 9000")
    print("Đang nạp mô hình, khoảng 20 - 60 giây...", flush=True)
    XuLy.he_thong = HeThong()
    print(f"Sẵn sàng: {dia_chi}   (đóng cửa sổ này hoặc bấm Ctrl+C để tắt)", flush=True)
    if mo:
        webbrowser.open(dia_chi)
    try:
        may.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    so = [int(a) for a in sys.argv[1:] if a.isdigit()]
    chay(so[0] if so else 8000, "--khong-mo" not in sys.argv)
