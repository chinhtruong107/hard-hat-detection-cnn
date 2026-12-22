"""Học bản CNN dùng cho trang web (cnn_web.keras): cùng cấu trúc, cùng ba tập với CNN trong notebook,
chỉ thêm biến đổi ánh sáng khi học.

Vì sao cần: CNN của notebook chỉ học từ ảnh công trường. Thử với webcam trong nhà, mặt bị ánh màn
hình hắt xanh thì nó báo "có mũ" cho người đầu trần. Bản này học thêm ảnh sáng gắt, tối, ngả xanh, ngả vàng.
Ba mạng học với ba seed rồi lấy trung bình, để kết quả không phụ thuộc may rủi của một lần học.

Chạy notebook trước, rồi (cần PyTorch và card NVIDIA):

    python hoc_cnn_web.py          học rồi chấm, khoảng 6 phút
    python hoc_cnn_web.py do       chỉ chấm lại
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from keras import layers as L
from PIL import Image
from sklearn.metrics import average_precision_score

import tien_xu_ly as txl

GOC = txl.GOC
FILE_WEB = os.path.join(GOC, "cnn_web.keras")
FILE_KQ = os.path.join(GOC, "ket_qua", "cnn_web.json")
D = "cuda" if torch.cuda.is_available() else "cpu"
LUOT, LO, SEED = 40, 128, (0, 1, 2)
RECALL_CAN = 0.95                                      # cùng quy tắc chọn ngưỡng với notebook

# hệ số nhân (đỏ, lục, lam) để thử mạng dưới các kiểu ánh sáng
ANH_SANG = {"thường": (1, 1, 1), "sáng gắt": (1.6, 1.6, 1.6), "tối": (0.6, 0.6, 0.6),
            "ngả xanh": (0.85, 1, 1.25), "ngả xanh mạnh": (0.75, 1, 1.4), "ngả vàng": (1.18, 1, 0.8)}


def doc(tap):
    b = pd.read_csv(os.path.join(GOC, "data", "bang_nhan_chia_tap.csv"))
    b = b[b.tap == tap]
    with ThreadPoolExecutor(8) as nhom:
        x = list(nhom.map(lambda t: np.asarray(Image.open(os.path.join(txl.THU_MUC, t))), b.tep))
    return torch.tensor(np.stack(x), device=D), b.nhan.values


def tao_mang(ten):
    lop = [keras.Input((64, 64, 3)), L.Rescaling(1 / 255, name="chia_255")]
    for k, so_loc in enumerate((32, 64, 128), start=1):
        lop += [L.Conv2D(so_loc, 3, name=f"tich_chap_{k}"), L.ReLU(name=f"relu_{k}"), L.MaxPooling2D(2, name=f"tong_hop_{k}")]
    lop += [L.Flatten(name="lam_phang"), L.Dropout(0.3, name="bo_ngau_nhien"),
            L.Dense(64, activation="relu", name="lop_an"), L.Dense(1, activation="sigmoid", name="lop_ra")]
    return keras.Sequential(lop, name=ten)


def bien_doi(x):
    """Ảnh 0 – 255, (n, 64, 64, 3): lật ngang, dịch, rồi đổi ánh sáng ngẫu nhiên."""
    n = len(x)

    def ngau(a, b, *co):
        return torch.rand((n, *co), device=D) * (b - a) + a

    x = torch.where(ngau(0, 1, 1, 1, 1) < 0.5, x.flip(2), x)
    d, i = 5, torch.arange(64, device=D)[None]         # dịch tối đa 8%, mép soi gương
    x = F.pad(x.permute(0, 3, 1, 2), (d,) * 4, mode="reflect").permute(0, 2, 3, 1)
    hang, cot = [i + torch.randint(0, 2 * d + 1, (n, 1), device=D) for _ in range(2)]
    x = x[torch.arange(n, device=D)[:, None, None], hang[:, :, None], cot[:, None, :]] / 255

    # sáng tối, tương phản, một phía sáng hơn phía kia
    g = torch.linspace(-1, 1, 64, device=D)
    he_so = torch.exp(ngau(-0.6, 0.65, 1, 1, 1)) * (1 + ngau(-0.35, 0.35, 1, 1, 1) * g[None, None, :, None]
                                                    + ngau(-0.35, 0.35, 1, 1, 1) * g[None, :, None, None])
    y = x.clip(1e-4) ** torch.exp(ngau(-0.4, 0.4, 1, 1, 1))
    tb = y.mean((1, 2, 3), keepdim=True)
    y = (((y - tb) * ngau(0.7, 1.25, 1, 1, 1) + tb) * he_so).clip(0, 1)
    x = torch.where(ngau(0, 1, 1, 1, 1) < 0.8, y, x)

    # nhiệt màu: đỏ và lam lệch ngược chiều (đèn vàng, ánh màn hình), thêm chút lục
    r, luc = ngau(-0.28, 0.28, 1, 1), ngau(-0.07, 0.07, 1, 1)
    mau = torch.exp(torch.stack([r, luc, -r], 3))
    return torch.where(ngau(0, 1, 1, 1, 1) < 0.6, x * mau, x).clip(0, 1) * 255


@torch.no_grad()
def du_doan(mang, x, mau=(1, 1, 1)):
    he_so = torch.tensor(mau, device=D, dtype=torch.float32)
    return torch.cat([mang((x[i:i + 512].float() * he_so).clip(0, 255).byte().float(), training=False)[:, 0]
                      for i in range(0, len(x), 512)]).cpu().numpy()


def hoc(seed, x, y, xk, yk):
    keras.utils.set_random_seed(seed)
    mang = tao_mang(f"mang_{seed}").to(D)
    yt = torch.tensor(y, device=D, dtype=torch.float32)
    w = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], device=D, dtype=torch.float32)[yt.long()]
    toi_uu = torch.optim.Adam([p for p in mang.parameters() if p.requires_grad], 1e-3, eps=1e-7)
    giam = torch.optim.lr_scheduler.CosineAnnealingLR(toi_uu, LUOT * (len(x) // LO), 1e-5)
    tot, t = (np.inf, None, 0), time.time()
    for luot in range(1, LUOT + 1):
        thu_tu = torch.randperm(len(x), device=D)
        for i in range(0, len(x) - LO + 1, LO):
            j = thu_tu[i:i + LO]
            p = mang(bien_doi(x[j].float()), training=True)[:, 0].clip(1e-7, 1 - 1e-7)
            mat = (F.binary_cross_entropy(p, yt[j], reduction="none") * w[j]).mean()
            toi_uu.zero_grad()
            mat.backward()
            toi_uu.step()
            giam.step()
        # chọn lượt tốt nhất theo mất mát kiểm tra, trung bình trên mọi kiểu ánh sáng
        mk = 0
        for mau in ANH_SANG.values():
            p = np.clip(du_doan(mang, xk, mau), 1e-7, 1 - 1e-7)
            mk -= np.where(yk == 1, np.log(p), np.log(1 - p)).mean() / len(ANH_SANG)
        if mk < tot[0]:
            tot = (mk, [v.detach().clone() for v in mang.state_dict().values()], luot)
    with torch.no_grad():
        for v, u in zip(mang.state_dict().values(), tot[1]):
            v.copy_(u)
    print(f"seed {seed}: lượt tốt nhất {tot[2]}, mất mát kiểm tra {tot[0]:.4f}, {time.time() - t:.0f} giây", flush=True)
    return mang


def cham(mang, x, y, nguong):
    kq = {}
    for ten, mau in ANH_SANG.items():
        p = du_doan(mang, x, mau)
        bao, that = p >= nguong, y == 1
        TP, FP = int((bao & that).sum()), int((bao & ~that).sum())
        kq[ten] = dict(TP=TP, FN=int(that.sum()) - TP, FP=FP, TN=int((~that).sum()) - FP, recall=TP / int(that.sum()),
                       precision=TP / max(TP + FP, 1), bao_nham=FP / int((~that).sum()), AP=float(average_precision_score(y, p)))
    return kq


def hoc_ca_ba():
    bat_dau = time.time()
    (x, y), (xk, yk) = doc("huan_luyen"), doc("kiem_tra")
    print("Học:", len(x), "· kiểm tra:", len(xk), flush=True)
    cac_mang = [hoc(s, x, y, xk, yk) for s in SEED]
    vao = keras.Input((64, 64, 3))
    mang = keras.Model(vao, L.Average(name="trung_binh")([m(vao) for m in cac_mang]), name="cnn_web").to(D)
    mang.save(FILE_WEB)
    # ngưỡng lớn nhất mà recall trên tập kiểm tra, gộp mọi kiểu ánh sáng, vẫn đạt RECALL_CAN
    duong = np.sort(np.concatenate([du_doan(mang, xk, m)[yk == 1] for m in ANH_SANG.values()]))
    nguong = round(int(float(duong[int((1 - RECALL_CAN) * len(duong))]) * 100) / 100, 2)
    ghi(dict(nguong=nguong, seed=list(SEED), luot=LUOT, giay=time.time() - bat_dau))


def ghi(kq):
    with open(FILE_KQ, "w", encoding="utf-8") as f:
        json.dump(kq, f, ensure_ascii=False, indent=1)


def cham_het():
    """Chấm bản đã lưu, sau khi đã chốt mạng và ngưỡng. CNN của notebook chấm cùng cách để so."""
    with open(FILE_KQ, encoding="utf-8") as f:
        kq = json.load(f)
    with open(os.path.join(GOC, "ket_qua", "ket_qua.json"), encoding="utf-8") as f:
        nguong_cu = json.load(f)["nguong"]
    mang = keras.models.load_model(FILE_WEB, compile=False).to(D)
    cu = keras.models.load_model(os.path.join(GOC, "cnn_mu_bao_ho.keras"), compile=False).to(D)
    kq["tham_so"] = int(mang.count_params())
    kq["kiem_tra"] = cham(mang, *doc("kiem_tra"), kq["nguong"])
    x, y = doc("kiem_thu")
    kq["kiem_thu"], kq["kiem_thu_cnn_notebook"] = cham(mang, x, y, kq["nguong"]), cham(cu, x, y, nguong_cu)
    p = du_doan(mang, x)
    giua = (p >= 0.5) & (p < kq["nguong"])             # khoảng "xem lại" trên trang web
    kq["xem_lai"] = dict(tong=int(giua.sum()), khong_mu=int((giua & (y == 1)).sum()))
    ghi(kq)
    print(f"Ngưỡng {kq['nguong']} · xem lại {kq['xem_lai']}")
    for ten in ANH_SANG:
        a, b = kq["kiem_thu_cnn_notebook"][ten], kq["kiem_thu"][ten]
        print(f"{ten:14} bắt được {a['recall']:.1%} -> {b['recall']:.1%} · báo nhầm {a['bao_nham']:.1%} -> {b['bao_nham']:.1%} · AP {a['AP']:.3f} -> {b['AP']:.3f}")


if __name__ == "__main__":
    if D == "cuda":
        torch.backends.cudnn.allow_tf32 = False        # tính đủ 32 bit, giống notebook và trang web
    if "do" not in sys.argv[1:]:
        hoc_ca_ba()
    cham_het()
