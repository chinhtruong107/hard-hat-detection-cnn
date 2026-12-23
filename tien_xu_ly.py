"""Bước 1 - 2: từ bộ ảnh công trường của Kaggle tạo ra thư mục ảnh đầu người.

    data/hard-hat-detection.zip  ->  data/dau_nguoi/co_mu/*.png
                                     data/dau_nguoi/khong_mu/*.png
                                     data/bang_nhan.csv

Tách riêng khỏi notebook vì phần này chạy nhiều tiến trình cùng lúc cho nhanh.
Chạy độc lập:  python tien_xu_ly.py
"""
import hashlib
import io
import os
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

GOC = os.path.dirname(os.path.abspath(__file__))
FILE_NEN = os.path.join(GOC, "data", "hard-hat-detection.zip")
THU_MUC = os.path.join(GOC, "data", "dau_nguoi")
BANG_KHUNG = os.path.join(GOC, "data", "khung_goc.csv")
BANG_NHAN = os.path.join(GOC, "data", "bang_nhan.csv")

NHAN = {"helmet": ("co_mu", 0), "head": ("khong_mu", 1)}   # 1 = KHÔNG đội mũ: lớp cần bắt
CO_LUU = 64          # cỡ ảnh đầu người lưu ra đĩa
NOI_RONG = 1.2       # ô vuông cắt rộng hơn khung nhãn 20%
CANH_NHO_NHAT = 16   # khung có cạnh dài dưới 16 điểm ảnh: mắt người cũng khó phân biệt
CACH_TRUNG = 6       # hai ảnh khác nhau không quá 6/64 bit dấu vân tay: coi là cùng cảnh

_zip = {}            # mã tiến trình -> file nén đang mở


def _mo_zip():
    """Mỗi tiến trình mở file nén riêng. Trên Linux (Google Colab) tiến trình con nhận luôn file đang mở của
    tiến trình mẹ; đọc chung thì vị trí đọc của tiến trình này bị tiến trình kia dời đi, ảnh đọc ra bị hỏng."""
    ma = os.getpid()
    if ma not in _zip:
        _zip[ma] = zipfile.ZipFile(FILE_NEN)
    return _zip[ma]


def doc_anh_goc(ten):
    """Đọc một ảnh công trường trong file nén, luôn trả về RGB."""
    return Image.open(io.BytesIO(_mo_zip().read("images/" + ten))).convert("RGB")


def doc_khung():
    """Đọc 5 000 file XML, mỗi khung một dòng."""
    z = _mo_zip()
    dong = []
    for ten in sorted(n for n in z.namelist() if n.endswith(".xml")):
        goc = ET.fromstring(z.read(ten))
        anh = os.path.basename(ten)[:-4] + ".png"
        for vat in goc.iter("object"):
            k = vat.find("bndbox")
            dong.append((anh, vat.findtext("name"),
                         *[int(float(k.findtext(t))) for t in ("xmin", "ymin", "xmax", "ymax")]))
    return pd.DataFrame(dong, columns=["anh", "lop", "x0", "y0", "x1", "y1"])


def tim_mep_guong(g):
    """Tìm vị trí t sao cho t hàng đầu là bản soi gương của t hàng kế tiếp.

    Sai lệch tại đúng mép gương nhỏ hơn hẳn các vị trí bên cạnh, nên lấy tỉ số
    (sai lệch tại t) / (sai lệch trung bình quanh t); càng gần 0 càng chắc.
    """
    g = np.ascontiguousarray(g)
    T = np.arange(4, g.shape[0] // 2)
    e = np.array([np.abs(g[:t] - g[t:2 * t][::-1]).mean() for t in T])
    c = np.cumsum(np.r_[0, e])
    k = np.arange(8, len(T) - 9)
    quanh = ((c[k - 2] - c[k - 8]) + (c[k + 9] - c[k + 3])) / 12
    ti_so = (e[k] + 0.3) / (quanh + 0.3)
    j = int(ti_so.argmin())
    return float(ti_so[j]), int(T[k[j]])


def vung_that(anh):
    """Phần ảnh chụp thật (x0, y0, x1, y1), đã bỏ hai dải soi gương ghép thêm."""
    g = np.asarray(anh.convert("L"), dtype=np.float32)
    H, W = g.shape
    a, b = g[:, ::8], g.T[:, ::8]
    (r1, tren), (r2, duoi) = tim_mep_guong(a), tim_mep_guong(a[::-1])
    (r3, trai), (r4, phai) = tim_mep_guong(b), tim_mep_guong(b[::-1])
    doc = max(r1, r2) < 0.5 and abs(tren - duoi) <= 3      # hai dải phải đối xứng
    ngang = max(r3, r4) < 0.5 and abs(trai - phai) <= 3
    return (trai if ngang else 0, tren if doc else 0,
            W - phai if ngang else W, H - duoi if doc else H)


def dau_van_tay(anh):
    """dHash 64 bit: hai ảnh gần giống nhau có dấu vân tay gần giống nhau."""
    t = np.asarray(anh.convert("L").resize((9, 8), Image.BILINEAR), dtype=int)
    return (t[:, 1:] > t[:, :-1]).ravel()


def o_vuong(x0, y0, x1, y1, vung):
    """Ô vuông quanh khung nhãn, dời vào trong để không vượt khỏi vùng ảnh thật."""
    vx0, vy0, vx1, vy1 = vung
    c = min(max(x1 - x0, y1 - y0) * NOI_RONG, vx1 - vx0, vy1 - vy0)
    x = min(max((x0 + x1) / 2 - c / 2, vx0), vx1 - c)
    y = min(max((y0 + y1) / 2 - c / 2, vy0), vy1 - c)
    return tuple(int(round(v)) for v in (x, y, x + c, y + c))


def xu_ly_mot_anh(viec):
    """Một ảnh công trường -> vùng thật, dấu vân tay, danh sách khung và ảnh đầu người."""
    ten, khung = viec
    anh = doc_anh_goc(ten)
    vung = vung_that(anh)
    ket_qua = []
    for i, (lop, x0, y0, x1, y1) in enumerate(khung):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        canh = max(x1 - x0, y1 - y0)
        if not (vung[0] <= cx <= vung[2] and vung[1] <= cy <= vung[3]):
            ly_do = "soi guong"
        elif lop not in NHAN:
            ly_do = "nhan person"
        elif canh < CANH_NHO_NHAT:
            ly_do = "qua nho"
        else:
            ly_do = ""
        tep = ma = ""
        if not ly_do:
            thu_muc, _ = NHAN[lop]
            o = o_vuong(x0, y0, x1, y1, vung)
            dau = anh.crop(o).resize((CO_LUU, CO_LUU), Image.BILINEAR)
            tep = f"{thu_muc}/{ten[:-4].replace('hard_hat_workers', 'anh')}_{i:02d}.png"
            dau.save(os.path.join(THU_MUC, tep))
            ma = hashlib.md5(dau.tobytes()).hexdigest()
        ket_qua.append((ten, i, lop, x0, y0, x1, y1, canh, ly_do, tep, ma))
    return ten, vung, dau_van_tay(anh.crop(vung)), ket_qua


def gom_canh(van_tay):
    """Đánh số cảnh: các ảnh gần trùng nhau (kể cả qua ảnh trung gian) chung một số."""
    b = np.array(van_tay, dtype=np.int16)
    cach = b @ (1 - b.T) + (1 - b) @ b.T
    cha = list(range(len(b)))

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i

    for i, j in zip(*np.where(np.triu(cach <= CACH_TRUNG, 1))):
        cha[goc(int(i))] = goc(int(j))
    return [goc(i) for i in range(len(b))]


def tao_bo_anh(so_tien_trinh=6):
    """Làm toàn bộ bước 1 - 2, trả về (bảng mọi khung gốc, bảng nhãn)."""
    for thu_muc, _ in NHAN.values():
        os.makedirs(os.path.join(THU_MUC, thu_muc), exist_ok=True)
    khung = doc_khung()
    viec = [(ten, list(g[["lop", "x0", "y0", "x1", "y1"]].itertuples(index=False, name=None)))
            for ten, g in khung.groupby("anh", sort=True)]
    with ProcessPoolExecutor(so_tien_trinh) as nhom:
        kq = list(nhom.map(xu_ly_mot_anh, viec, chunksize=20))

    canh = dict(zip([k[0] for k in kq], gom_canh([k[2] for k in kq])))
    vung = {k[0]: k[1] for k in kq}
    bang = pd.DataFrame([d for k in kq for d in k[3]],
                        columns=["anh", "so", "lop", "x0", "y0", "x1", "y1", "canh_px", "ly_do_bo", "tep", "ma"])
    bang["canh_nhom"] = bang.anh.map(canh)
    for i, t in enumerate(["vx0", "vy0", "vx1", "vy1"]):
        bang[t] = bang.anh.map(lambda a: vung[a][i])
    bang.to_csv(BANG_KHUNG, index=False)

    nhan = bang[bang.ly_do_bo == ""].drop(columns="ly_do_bo").copy()
    nhan["nhan"] = nhan.lop.map(lambda l: NHAN[l][1])
    nhan = nhan.sort_values(["nhan", "tep"]).reset_index(drop=True)
    nhan.to_csv(BANG_NHAN, index=False)
    return bang, nhan


if __name__ == "__main__":
    bang, nhan = tao_bo_anh()
    print(pd.crosstab(bang.lop, bang.ly_do_bo.replace("", "GIU LAI")))
    print("Ảnh đầu người:", nhan.nhan.value_counts().sort_index().to_dict(),
          "· số ảnh công trường:", nhan.anh.nunique(), "· số cảnh:", nhan.canh_nhom.nunique())
    print("Cảnh lớn nhất gồm", nhan.groupby("canh_nhom").anh.nunique().max(), "ảnh")
    print("Ảnh đầu trùng nội dung:", nhan.ma.duplicated().sum())
