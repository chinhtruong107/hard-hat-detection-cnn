"""Học mạng tìm đầu người (tim_dau.keras), rồi đo cả hệ thống: tìm đầu + phân loại mũ.

Dùng đúng ba tập của notebook (data/bang_nhan_chia_tap.csv): học trên tập huấn luyện, chọn ngưỡng
trên tập kiểm tra, chấm một lần trên tập kiểm thử. Chạy notebook trước, rồi:

    python hoc_tim_dau.py          học rồi đo
    python hoc_tim_dau.py do       chỉ đo lại
"""
import importlib.util
import io
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

if "KERAS_BACKEND" not in os.environ:
    co_card = False
    if importlib.util.find_spec("torch"):
        import torch
        co_card = torch.cuda.is_available()
    os.environ["KERAS_BACKEND"] = "torch" if co_card else "jax"

import keras
import numpy as np
import pandas as pd
from keras import ops
from PIL import Image, ImageEnhance

import tien_xu_ly as txl
import tim_dau as td

GOC = txl.GOC
CO, BUOC = td.CO_VAO, td.BUOC
SEED = 42


# ---------------------------------------------------------------- dữ liệu
def doc_du_lieu(tap, so_anh=None):
    """Danh sách (tên ảnh, ảnh JPEG trong bộ nhớ, khung đầu người, khung bỏ qua) của một tập."""
    khung = pd.read_csv(txl.BANG_KHUNG, keep_default_na=False)
    chia = pd.read_csv(os.path.join(GOC, "data", "bang_nhan_chia_tap.csv")).groupby("anh").tap.first()
    khung = khung[khung.anh.isin(chia.index[chia == tap])]
    nhom = list(khung.groupby("anh"))[:so_anh]

    def mot(viec):
        ten, g = viec
        v = g[["vx0", "vy0", "vx1", "vy1"]].iloc[0].tolist()
        with zipfile_khoa:
            du_lieu = kho.read("images/" + ten)
        bo = io.BytesIO()
        Image.open(io.BytesIO(du_lieu)).convert("RGB").crop(v).save(bo, "JPEG", quality=95)      # bỏ dải soi gương
        o = g[["x0", "y0", "x1", "y1"]].values.astype("float32") - np.array([v[0], v[1], v[0], v[1]], "float32")
        dung = (g.ly_do_bo == "").values
        bo_qua = (g.ly_do_bo == "qua nho").values
        return ten, bo.getvalue(), o[dung], o[bo_qua], (g.lop.values[dung] == "head").astype(int)

    import threading
    import zipfile
    zipfile_khoa, kho = threading.Lock(), zipfile.ZipFile(txl.FILE_NEN)
    with ThreadPoolExecutor(4) as nhom_doc:
        return list(nhom_doc.map(mot, nhom))


def nhan_dich(o, bo_qua):
    """Khung (điểm ảnh, trong ô CO × CO) -> bảng đích (h, w, 7): đỉnh, có tâm, lệch x, lệch y, log rộng, log cao, trọng số."""
    n = CO // BUOC
    d = np.zeros((n, n, 7), "float32")
    d[..., 6] = 1
    for x0, y0, x1, y1 in bo_qua / BUOC:
        d[max(0, int(y0)):max(0, math.ceil(y1)), max(0, int(x0)):max(0, math.ceil(x1)), 6] = 0
    luoi = np.arange(n) + 0.5
    for x0, y0, x1, y1 in o / BUOC:
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        i, j = int(cy), int(cx)
        if not (0 <= i < n and 0 <= j < n):
            continue
        sx, sy = max(w * 0.12, 0.6), max(h * 0.12, 0.6)
        g = np.exp(-((luoi - (j + 0.5)) ** 2) / (2 * sx ** 2))[None] * np.exp(-((luoi - (i + 0.5)) ** 2) / (2 * sy ** 2))[:, None]
        d[..., 0] = np.maximum(d[..., 0], g)
        d[i, j, :] = [1, 1, cx - j - 0.5, cy - i - 0.5, math.log(max(w, 0.5)), math.log(max(h, 0.5)), 1]
    return d


def mau_ngau_nhien(viec, bo):
    """Một ảnh học: phóng to thu nhỏ, cắt, lật ngang, đổi sáng. Không lật dọc."""
    _, jpg, o, bo_qua, _ = viec
    anh = Image.open(io.BytesIO(jpg)).convert("RGB")
    W, H = anh.size
    if len(o) and bo.random() < 0.65:                  # chọn một đầu và cỡ muốn thấy: từ rất nhỏ tới gần kín ảnh
        k = o[bo.integers(len(o))]
        canh = max(k[2] - k[0], k[3] - k[1])
        s = float(np.clip(math.exp(bo.uniform(math.log(14), math.log(270))) / canh, 0.45, 7))
        tam = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2
    else:
        s = CO / max(W, H) * math.exp(bo.uniform(math.log(0.6), math.log(1.5)))
        tam = bo.uniform(0, W), bo.uniform(0, H)
    c = CO / s                                         # cạnh ô cắt trong ảnh gốc
    x = tam[0] - bo.uniform(0.15, 0.85) * c
    y = tam[1] - bo.uniform(0.15, 0.85) * c
    x = min(max(x, min(0, W - c)), max(0, W - c))      # hạn chế phần nền xám
    y = min(max(y, min(0, H - c)), max(0, H - c))
    anh = anh.transform((CO, CO), Image.EXTENT, (x, y, x + c, y + c), Image.BILINEAR, fillcolor=td.NEN)
    doi = lambda k: (k - np.array([x, y, x, y], "float32")) * s
    o, bo_qua = doi(o), doi(bo_qua)
    if bo.random() < 0.5:
        anh = anh.transpose(Image.FLIP_LEFT_RIGHT)
        o, bo_qua = [np.stack([CO - k[:, 2], k[:, 1], CO - k[:, 0], k[:, 3]], axis=1) for k in (o, bo_qua)]
    for phep, muc in ((ImageEnhance.Brightness, 0.35), (ImageEnhance.Contrast, 0.3), (ImageEnhance.Color, 0.4)):
        if bo.random() < 0.6:
            anh = phep(anh).enhance(bo.uniform(1 - muc, 1 + muc))
    # đầu quá nhỏ sau khi thu, hoặc bị cắt mất hơn nửa: không bắt mạng học, cũng không phạt
    canh = np.maximum(o[:, 2] - o[:, 0], o[:, 3] - o[:, 1])
    tx, ty = (o[:, 0] + o[:, 2]) / 2, (o[:, 1] + o[:, 3]) / 2
    trong = (tx > 0) & (tx < CO) & (ty > 0) & (ty < CO)
    tot = trong & (canh >= 9)
    return np.asarray(anh), nhan_dich(o[tot], np.concatenate([bo_qua, o[~tot]]))


class BoHoc(keras.utils.PyDataset):
    def __init__(self, ds, lo, **kw):
        super().__init__(workers=4, use_multiprocessing=False, max_queue_size=12, **kw)
        self.ds, self.lo, self.luot = ds, lo, 0
        self.thu_tu = np.random.default_rng(SEED).permutation(len(ds))

    def __len__(self):
        return len(self.ds) // self.lo

    def __getitem__(self, i):
        bo = np.random.default_rng([SEED, self.luot, i])
        x, y = zip(*[mau_ngau_nhien(self.ds[j], bo) for j in self.thu_tu[i * self.lo:(i + 1) * self.lo]])
        return np.stack(x), np.stack(y)

    def on_epoch_end(self):
        self.luot += 1
        self.thu_tu = np.random.default_rng([SEED, self.luot]).permutation(len(self.ds))


def mat_mat(dich, ra):
    """Mất mát tiêu điểm cho bản đồ tâm + sai số tuyệt đối cho vị trí và kích thước (chỉ tính ở ô có tâm)."""
    p = ops.clip(ops.sigmoid(ra[..., 0]), 1e-5, 1 - 1e-5)
    g, co, w = dich[..., 0], dich[..., 1], dich[..., 6]
    so = ops.maximum(ops.sum(co), 1.0)
    duong = -co * (1 - p) ** 2 * ops.log(p)
    am = -(1 - co) * w * (1 - g) ** 4 * p ** 2 * ops.log(1 - p)
    lech = ops.sum(ops.abs(ra[..., 1:] - dich[..., 2:6]), axis=-1) * co
    return (ops.sum(duong + am) + ops.sum(lech)) / so


# ---------------------------------------------------------------- đo
def ghep(khung, that, nguong=0.5):
    """Ghép khung tìm được với khung thật, mỗi khung thật một lần. Trả về chỉ số khung thật (-1: không khớp)."""
    kq = np.full(len(khung), -1)
    if len(khung) and len(that):
        c = td.do_chong(khung[:, :4], that)
        for i in np.argsort(-khung[:, 4]):
            j = int(c[i].argmax())
            if c[i, j] >= nguong:
                kq[i] = j
                c[:, j] = 0
    return kq


def tim_het(mang, ds, nguong=0.05):
    kq = []
    for ten, jpg, *_ in ds:
        anh = Image.open(io.BytesIO(jpg)).convert("RGB")
        x, s = td.dat_vao_khung(anh, CO)
        k = td.giai_ma(np.asarray(mang.predict_on_batch(x[None]))[0], nguong)
        k[:, :4] /= s
        kq.append(td.bo_trung(k))
    return kq


def cham(ds, tim, ng):
    """Đếm: tìm đúng, tìm thừa, sót (không tính các đầu dưới 16 điểm ảnh)."""
    dung = thua = that = 0
    for (_, _, o, bo_qua, _), k in zip(ds, tim):
        k = k[k[:, 4] >= ng]
        g = ghep(k, o)
        le = k[g < 0]
        if len(le) and len(bo_qua):                    # trúng đầu quá nhỏ đã loại khỏi nhãn: không coi là sai
            le = le[td.do_chong(le[:, :4], bo_qua).max(axis=1) < 0.3]
        dung, thua, that = dung + int((g >= 0).sum()), thua + len(le), that + len(o)
    P, R = dung / max(dung + thua, 1), dung / max(that, 1)
    return dict(dung=dung, thua=thua, sot=that - dung, precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9))


def do_he_thong():
    KQ = json.load(open(os.path.join(GOC, "ket_qua", "ket_qua.json"), encoding="utf-8"))
    if keras.backend.backend() == "torch":
        import torch
        torch.backends.cudnn.allow_tf32 = False        # chấm điểm thì tính đủ 32 bit, giống notebook
    ng_mu, co_anh = KQ["nguong"], KQ["chon"]["co"]
    assert not KQ["chon"]["xam"]
    mang = keras.models.load_model(td.FILE_TIM, compile=False)
    phan_loai = keras.models.load_model(os.path.join(GOC, "cnn_mu_bao_ho.keras"), compile=False)

    ktra = doc_du_lieu("kiem_tra")
    tim = tim_het(mang, ktra)
    thu = {round(float(n), 2): cham(ktra, tim, n) for n in np.arange(0.15, 0.71, 0.05)}
    ng = max(thu, key=lambda n: thu[n]["f1"])          # ngưỡng tìm đầu: F1 cao nhất trên tập kiểm tra
    print("Ngưỡng tìm đầu:", ng, thu[ng])

    kthu = doc_du_lieu("kiem_thu")
    tim = [k[k[:, 4] >= ng] for k in tim_het(mang, kthu)]
    kq = dict(nguong_tim=ng, kiem_tra=thu[ng], kiem_thu=cham(kthu, tim, ng), so_anh=len(kthu))
    dem = dict(khong_mu=0, tim_thay=0, bat=0, co_mu=0, co_mu_tim_thay=0, bao_nham=0, bao_thua=0, anh_bao_nham=0)
    theo_co = {t: [0, 0] for t in ("16 – 23", "24 – 39", "từ 40")}
    for (_, jpg, o, bo_qua, nhan), k in zip(kthu, tim):
        anh = Image.open(io.BytesIO(jpg)).convert("RGB")
        vung = (0, 0, *anh.size)
        p = np.zeros(0)
        if len(k):
            dau = [np.asarray(anh.crop(txl.o_vuong(*v[:4], vung)).resize((txl.CO_LUU, txl.CO_LUU), Image.BILINEAR)
                              .resize((co_anh, co_anh), Image.BILINEAR)) for v in k]
            p = np.asarray(phan_loai.predict_on_batch(np.stack(dau))).ravel()
        g = ghep(k, o)
        bao = p >= ng_mu
        dem["khong_mu"] += int((nhan == 1).sum())
        dem["co_mu"] += int((nhan == 0).sum())
        nham = 0
        for i, j in enumerate(g):
            if j < 0:
                quen = len(bo_qua) and td.do_chong(k[i:i + 1, :4], bo_qua).max() >= 0.3
                nham += int(bao[i] and not quen)
                dem["bao_thua"] += int(bao[i] and not quen)
            elif nhan[j] == 1:
                dem["tim_thay"] += 1
                dem["bat"] += int(bao[i])
            else:
                dem["co_mu_tim_thay"] += 1
                dem["bao_nham"] += int(bao[i])
                nham += int(bao[i])
        dem["anh_bao_nham"] += int(nham > 0)
        canh = np.maximum(o[:, 2] - o[:, 0], o[:, 3] - o[:, 1])
        bat_duoc = {j for i, j in enumerate(g) if j >= 0 and bao[i]}
        for j in np.where(nhan == 1)[0]:
            t = "16 – 23" if canh[j] < 24 else "24 – 39" if canh[j] < 40 else "từ 40"
            theo_co[t][0] += 1
            theo_co[t][1] += int(j in bat_duoc)
    kq["he_thong"] = {**dem, "recall": dem["bat"] / dem["khong_mu"],
                      "precision": dem["bat"] / max(dem["bat"] + dem["bao_nham"] + dem["bao_thua"], 1)}
    kq["he_thong_theo_co"] = {t: dict(khong_mu=a, bat=b, recall=b / max(a, 1)) for t, (a, b) in theo_co.items()}
    kq["tham_so"] = int(mang.count_params())
    cu = os.path.join(GOC, "ket_qua", "tim_dau.json")
    if os.path.exists(cu):
        kq["hoc"] = json.load(open(cu, encoding="utf-8")).get("hoc")
    json.dump(kq, open(cu, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(kq, ensure_ascii=False, indent=1))


def hoc(luot=24, lo=16, so_anh=None):
    keras.utils.set_random_seed(SEED)
    ds = doc_du_lieu("huan_luyen", so_anh)
    ktra = doc_du_lieu("kiem_tra", so_anh)[:200]
    print("Ảnh huấn luyện:", len(ds), "· đầu người:", sum(len(v[2]) for v in ds), flush=True)
    mang = td.tao_mang()
    bo = BoHoc(ds, lo)
    buoc = len(bo) * luot
    toc_do = keras.optimizers.schedules.CosineDecay(1e-4, buoc - 300 if buoc > 600 else buoc, alpha=0.01, warmup_target=2e-3, warmup_steps=min(300, buoc // 4))
    mang.compile(keras.optimizers.AdamW(toc_do, weight_decay=1e-4, global_clipnorm=10.0), loss=mat_mat)
    t = time.time()

    class Bao(keras.callbacks.Callback):
        def on_epoch_end(self, i, logs=None):
            them = ""
            if i % 4 == 3 or i == luot - 1:
                tim = tim_het(mang, ktra)
                them = " · kiểm tra " + str({n: tuple(round(cham(ktra, tim, n)[k], 3) for k in ("precision", "recall")) for n in (0.3, 0.4)})
                mang.save(td.FILE_TIM)
            print(f"lượt {i + 1}/{luot}: mất mát {logs['loss']:.3f} · {time.time() - t:.0f} giây{them}", flush=True)

    mang.fit(bo, epochs=luot, verbose=0, callbacks=[Bao(), keras.callbacks.TerminateOnNaN()])
    mang.save(td.FILE_TIM)
    keras.models.load_model(td.FILE_TIM, compile=False).save(td.FILE_TIM)      # bỏ trạng thái của thuật toán tối ưu: file nhẹ đi 3 lần
    json.dump({"hoc": dict(luot=luot, lo=lo, giay=time.time() - t, so_anh=len(ds), so_dau=int(sum(len(v[2]) for v in ds)))},
              open(os.path.join(GOC, "ket_qua", "tim_dau.json"), "w", encoding="utf-8"))


if __name__ == "__main__":
    if "do" not in sys.argv[1:]:
        hoc()
    do_he_thong()
