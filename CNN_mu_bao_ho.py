# %% [markdown]
# # CNN nhận biết công nhân không đội mũ bảo hộ
#
# Tiểu luận Trí tuệ nhân tạo công nghiệp · INAI417
#
# Notebook đi đúng bảy bước của bài thực hành: lấy dữ liệu → gắn nhãn → xử lý → chia ba tập → xây mô hình → huấn luyện → đánh giá, dùng mô hình.
# Chạy lần lượt từ trên xuống.

# %% [markdown]
# ## Chỉ dành cho Google Colab
# Chọn **Thời gian chạy → Thay đổi loại thời gian chạy → GPU T4**, rồi chạy ô dưới. Ô này tải code của dự án và bộ dữ liệu (1,3 GB, không cần tài khoản Kaggle) về máy ảo của Colab. Trên máy mình thì ô này không làm gì.

# %%
import os
import subprocess
import sys
import urllib.request

if "google.colab" in sys.modules:
    if not os.path.exists("tien_xu_ly.py"):
        if not os.path.exists("hard-hat-detection-cnn"):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/chinhtruong107/hard-hat-detection-cnn.git"], check=True)
        os.chdir("hard-hat-detection-cnn")
        sys.path.insert(0, os.getcwd())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "keras==3.16.0"], check=True)      # cùng bản đã lưu các file .keras
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/hard-hat-detection.zip"):
        print("Đang tải bộ dữ liệu 1,3 GB...")
        urllib.request.urlretrieve("https://www.kaggle.com/api/v1/datasets/download/andrewmvd/hard-hat-detection", "data/tam.zip")
        os.rename("data/tam.zip", "data/hard-hat-detection.zip")      # đổi tên sau khi tải đủ, để lần sau không dùng nhầm file dở
    print("Xong. Thư mục làm việc:", os.getcwd())

# %% [markdown]
# ## Bước 0 · Chuẩn bị
# Keras 3 chạy được trên nhiều nền tính toán. Máy có card đồ họa NVIDIA và PyTorch thì dùng nền `torch` cho nhanh; không có thì dùng nền `jax` như bài thực hành. Phần code còn lại không đổi.

# %%
import importlib.util
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

if "KERAS_BACKEND" not in os.environ:
    co_card = False
    if importlib.util.find_spec("torch"):
        import torch
        co_card = torch.cuda.is_available()
    os.environ["KERAS_BACKEND"] = "torch" if co_card else "jax"

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

import tien_xu_ly as txl

SEED = 42
keras.utils.set_random_seed(SEED)
if keras.backend.backend() == "torch":
    import torch
    torch.backends.cudnn.deterministic = True          # chạy lại ra cùng kết quả
    torch.backends.cudnn.benchmark = False
os.makedirs("hinh", exist_ok=True)
os.makedirs("ket_qua", exist_ok=True)

XANH, CAM, XAM = "#257de0", "#f47230", "#666666"      # xanh: có mũ / huấn luyện; cam: không mũ / kiểm tra
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.labelcolor": XAM, "xtick.color": XAM, "ytick.color": XAM, "lines.linewidth": 1.8})
KQ = {}                                                # mọi con số đưa vào báo cáo được gom ở đây


def luu_hinh(ten):
    plt.savefig(f"hinh/{ten}.png", bbox_inches="tight", facecolor="white")
    plt.show()


print(f"Keras {keras.__version__} · nền {keras.backend.backend()}")

# %% [markdown]
# ## Bước 1 · Lấy dữ liệu
# Bộ "Safety Helmet Detection" (Kaggle, `andrewmvd/hard-hat-detection`, giấy phép CC0): 5 000 ảnh công trường, mỗi ảnh một file XML ghi khung quanh từng đầu người.
#
# Đặt file nén tải về vào `data/hard-hat-detection.zip`. Không cần giải nén: code đọc thẳng trong file nén.

# %%
if not os.path.exists(txl.BANG_NHAN):
    if __name__ == "__main__":
        txl.tao_bo_anh()                               # khoảng 40 giây, chạy 6 tiến trình

khung = pd.read_csv(txl.BANG_KHUNG, keep_default_na=False)
print("Số ảnh công trường:", khung.anh.nunique(), "· số khung:", len(khung))
print(khung.lop.value_counts().to_dict())
KQ["so_anh_goc"] = int(khung.anh.nunique())
KQ["so_khung_goc"] = khung.lop.value_counts().to_dict()

# %% [markdown]
# ### Nhìn ảnh trước: hai dải soi gương
# Ảnh trong bộ này đã được ghép thêm hai dải soi gương ở trên và dưới (hoặc trái và phải) cho thành hình vuông, và người trong gương **cũng bị gắn khung**. Giữ lại thì một người bị đếm hai lần. `tien_xu_ly.vung_that` dò mép gương; khung có tâm nằm ngoài vùng ảnh thật bị bỏ.

# %%
def ve_vung_that(ten, ax):
    anh = txl.doc_anh_goc(ten)
    but = ImageDraw.Draw(anh)
    for k in khung[khung.anh == ten].itertuples():
        if k.lop == "person":
            continue
        but.rectangle((k.x0, k.y0, k.x1, k.y1), outline="#dc3c3d" if k.ly_do_bo == "soi guong" else "#0aac23", width=4)
    but.rectangle((k.vx0, k.vy0, k.vx1 - 1, k.vy1 - 1), outline="#ff00ff", width=3)
    ax.imshow(anh)
    ax.axis("off")


co_guong = khung[(khung.ly_do_bo == "soi guong")].groupby("anh").size()
vi_du = list(co_guong[co_guong.between(2, 4)].sample(4, random_state=5).index)
fig, truc = plt.subplots(1, 4, figsize=(12, 3.2))
for ten, ax in zip(vi_du, truc):
    ve_vung_that(ten, ax)
plt.tight_layout()
luu_hinh("h2_1_soi_guong")

# %% [markdown]
# ## Bước 2 · Gắn nhãn và kiểm tra nhãn
# Mỗi đầu người là một ảnh, nằm trong thư mục mang tên lớp: `co_mu` = 0, `khong_mu` = 1. Lớp 1 là lớp cần bắt.

# %%
print(pd.crosstab(khung.lop, khung.ly_do_bo.replace("", "giữ lại")))
KQ["ly_do_bo"] = {l: khung[khung.lop == l].ly_do_bo.replace("", "giu lai").value_counts().to_dict()
                  for l in ["helmet", "head", "person"]}

bang = pd.read_csv(txl.BANG_NHAN)
KQ["so_trung_md5"] = int(bang.ma.duplicated().sum())
print("Ảnh đầu người trùng hoàn toàn nội dung:", KQ["so_trung_md5"])
bang = bang[~bang.ma.duplicated()].reset_index(drop=True)      # bỏ bản lặp


def doc_tep(tep):
    return np.asarray(Image.open(os.path.join(txl.THU_MUC, tep)))


with ThreadPoolExecutor(8) as nhom_doc:                        # đọc 8 file cùng lúc cho nhanh
    X_goc = np.stack(list(nhom_doc.map(doc_tep, bang.tep)))    # (N, 64, 64, 3), số nguyên 0 - 255
y = bang.nhan.values.astype("float32")
print("Kích thước ảnh:", X_goc.shape, X_goc.dtype)
print("Số ảnh mỗi nhãn:", bang.nhan.value_counts().sort_index().to_dict(), f"· tỉ lệ không mũ: {y.mean():.1%}")
print("Số ảnh công trường:", bang.anh.nunique(), "· số cảnh sau khi gộp ảnh gần trùng:", bang.canh_nhom.nunique())
KQ.update(so_anh_dau=len(bang), so_co_mu=int((y == 0).sum()), so_khong_mu=int(y.sum()),
          so_anh_con=int(bang.anh.nunique()), so_canh=int(bang.canh_nhom.nunique()))

# %%
bo = np.random.default_rng(3)
fig, truc = plt.subplots(4, 12, figsize=(12, 4.3))
for h in range(4):
    lop = 0 if h < 2 else 1
    for ax, i in zip(truc[h], bo.choice(np.where(y == lop)[0], 12, replace=False)):
        ax.imshow(X_goc[i])
        ax.set_xticks([]), ax.set_yticks([])
        for canh in ax.spines.values():
            canh.set(visible=True, color=CAM if lop else XANH, linewidth=2)
truc[0, 0].set_title("CÓ MŨ (nhãn 0)", loc="left", fontsize=10)
truc[2, 0].set_title("KHÔNG MŨ (nhãn 1)", loc="left", fontsize=10)
plt.tight_layout()
luu_hinh("h2_2_anh_mau")

# %%
fig, truc = plt.subplots(1, 2, figsize=(10, 3.4))
truc[0].bar(["có mũ", "không mũ"], [(y == 0).sum(), (y == 1).sum()], color=[XANH, CAM], width=0.55)
for i, v in enumerate([(y == 0).sum(), (y == 1).sum()]):
    truc[0].text(i, v, f"{v:,}".replace(",", " "), ha="center", va="bottom")
truc[0].set(ylabel="số ảnh đầu người")
truc[0].grid(axis="x", visible=False)
moc = np.arange(16, 164, 6)
for lop, mau, ten in [(0, XANH, "có mũ"), (1, CAM, "không mũ")]:
    truc[1].hist(np.clip(bang.canh_px[y == lop], 16, 159), moc, density=True, histtype="step", linewidth=1.8, color=mau, label=ten)
truc[1].set(xlabel="cạnh dài của khung (điểm ảnh; cột cuối gồm cả khung lớn hơn)", ylabel="mật độ")
truc[1].legend(frameon=False)
plt.tight_layout()
luu_hinh("h2_3_phan_bo")
KQ["canh_trung_vi"] = {"co_mu": float(bang.canh_px[y == 0].median()), "khong_mu": float(bang.canh_px[y == 1].median())}

# %% [markdown]
# ## Bước 3 · Xử lý ảnh
# Hàm `xu_ly` đưa ảnh về đúng cỡ, đúng số kênh (màu hoặc xám) để so sánh ở Bước 6. Phép chia 255 đặt ở lớp đầu tiên của mạng (`chia_255`): ảnh giữ dạng số nguyên nên tốn ít bộ nhớ hơn 4 lần, và khi dùng mô hình không thể quên bước này.

# %%
CO = 64


def xu_ly(X, co=CO, xam=False):
    """(N, 64, 64, 3) -> (N, co, co, kênh), vẫn là số nguyên 0 - 255."""
    if co != X.shape[1] or xam:
        ds = [Image.fromarray(a) for a in X]
        ds = [a.convert("L") if xam else a for a in ds]
        X = np.stack([np.asarray(a.resize((co, co), Image.BILINEAR)) for a in ds])
        if xam:
            X = X[..., None]
    return X


i, (h, cot, k) = 0, (32, 32, 0)
print("Ảnh vào mạng:", xu_ly(X_goc[:1]).shape, "· bản xám 48 × 48:", xu_ly(X_goc[:1], 48, True).shape)
print(f"Một điểm ảnh: {X_goc[i, h, cot, k]} → lớp chia_255 → {X_goc[i, h, cot, k] / 255:.4f}")

# %% [markdown]
# ## Bước 4 · Chia ba tập 70 / 15 / 15 theo cảnh
# Nhiều người trong cùng một ảnh có chung nền, ánh sáng, đồng phục. Nếu chia theo từng đầu người, ảnh của tập kiểm thử có "anh em" trong tập huấn luyện, điểm sẽ đẹp giả. Vì vậy chia theo **cảnh**: mọi đầu người trong một cảnh về cùng một tập. Phân tầng theo ba kiểu cảnh: chỉ có mũ, chỉ không mũ, lẫn cả hai.

# %%
canh = bang.groupby("canh_nhom").nhan.agg(["min", "max"])
canh["kieu"] = np.where(canh["min"] != canh["max"], "lẫn", np.where(canh["max"] == 1, "chỉ không mũ", "chỉ có mũ"))
c_hl, c_con = train_test_split(canh.index.values, test_size=0.3, stratify=canh.kieu, random_state=SEED)
c_ktra, c_kthu = train_test_split(c_con, test_size=0.5, stratify=canh.kieu[c_con], random_state=SEED)
bang["kieu_canh"] = bang.canh_nhom.map(canh.kieu)
bang["tap"] = np.select([bang.canh_nhom.isin(c_hl), bang.canh_nhom.isin(c_ktra)], ["huan_luyen", "kiem_tra"], "kiem_thu")
bang.to_csv("data/bang_nhan_chia_tap.csv", index=False)

i_hl, i_ktra, i_kthu = [np.where(bang.tap == t)[0] for t in ("huan_luyen", "kiem_tra", "kiem_thu")]
y_hl, y_ktra, y_kthu = y[i_hl], y[i_ktra], y[i_kthu]
KQ["chia_tap"] = {}
for t, i in [("huan_luyen", i_hl), ("kiem_tra", i_ktra), ("kiem_thu", i_kthu)]:
    KQ["chia_tap"][t] = dict(canh=int(bang.canh_nhom[i].nunique()), dau=len(i), khong_mu=int(y[i].sum()), ti_le=float(y[i].mean()))
    print(f"{t:10s}: {bang.canh_nhom[i].nunique():4d} cảnh, {len(i):5d} đầu người, {int(y[i].sum()):4d} không mũ ({y[i].mean():.1%})")

# không cảnh nào, không ảnh nào nằm ở hai tập
assert bang.groupby("canh_nhom").tap.nunique().max() == 1 and bang.groupby("anh").tap.nunique().max() == 1

n, n1 = len(y_hl), int(y_hl.sum())
trong_so = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}
KQ["trong_so_lop"] = [trong_so[0], trong_so[1]]
print("Trọng số lớp:", {k: round(v, 3) for k, v in trong_so.items()})

# %% [markdown]
# ## Bước 5 · Xây mạng CNN
# Ba khối tích chập + ReLU + tổng hợp, làm phẳng, Dropout, một lớp ẩn, lớp ra sigmoid cho xác suất **không đội mũ**. Các siêu tham số là đối số của hàm, nhờ đó một đoạn code dùng cho mọi cấu hình.

# %%
L = keras.layers


class DichAnh(L.Layer):
    """Dịch mỗi ảnh ngẫu nhiên tối đa `muc` chiều cao và chiều rộng, mép ảnh soi gương. Chỉ hoạt động khi học.
    Tự viết vì lớp RandomTranslation có sẵn chạy trên PyTorch chậm hơn khoảng 200 lần."""

    def __init__(self, muc, **kw):
        super().__init__(**kw)
        self.muc = muc
        self.hat = keras.random.SeedGenerator()

    def call(self, x, training=False):
        if not training:
            return x
        n, h = keras.ops.shape(x)[0], x.shape[1]
        d = round(self.muc * h)                        # số điểm ảnh dịch tối đa
        x = keras.ops.pad(x, [[0, 0], [d, d], [d, d], [0, 0]], mode="reflect")
        hang = keras.ops.arange(h)[None] + keras.random.randint((n, 1), 0, 2 * d + 1, seed=self.hat)
        cot = keras.ops.arange(h)[None] + keras.random.randint((n, 1), 0, 2 * d + 1, seed=self.hat)
        x = keras.ops.take_along_axis(x, hang[:, :, None, None], axis=1)
        return keras.ops.take_along_axis(x, cot[:, None, :, None], axis=2)


def tao_mo_hinh(co=CO, kenh=3, bo_loc=(16, 32, 64), an=64, dropout=0.3,
                toi_uu="adam", lr=1e-3, tang_cuong=False):
    mh = keras.Sequential([keras.Input(shape=(co, co, kenh)), L.Rescaling(1 / 255, name="chia_255")])
    if tang_cuong:                                     # chỉ hoạt động khi học, tự tắt khi dự báo
        mh.add(L.RandomFlip("horizontal", name="lat_ngang"))
        mh.add(DichAnh(0.08, name="dich"))
        mh.add(L.RandomBrightness(0.15, value_range=(0, 1), name="do_sang"))
    for k, so_loc in enumerate(bo_loc, start=1):
        mh.add(L.Conv2D(so_loc, 3, name=f"tich_chap_{k}"))
        mh.add(L.ReLU(name=f"relu_{k}"))
        mh.add(L.MaxPooling2D(2, name=f"tong_hop_{k}"))
    mh.add(L.Flatten(name="lam_phang"))
    if dropout > 0:
        mh.add(L.Dropout(dropout, name="bo_ngau_nhien"))
    mh.add(L.Dense(an, activation="relu", name="lop_an"))
    mh.add(L.Dense(1, activation="sigmoid", name="lop_ra"))
    opt = {"adam": lambda: keras.optimizers.Adam(lr),
           "rmsprop": lambda: keras.optimizers.RMSprop(lr),
           "sgd": lambda: keras.optimizers.SGD(lr),
           "sgd_qt": lambda: keras.optimizers.SGD(lr, momentum=0.9)}[toi_uu]()
    mh.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return mh


mo_hinh_goc = tao_mo_hinh()
mo_hinh_goc.summary()
KQ["tham_so_goc"] = int(mo_hinh_goc.count_params())

# %% [markdown]
# ## Bước 6 · Huấn luyện
# Ba hàm gọi lại: dừng sớm, giảm tốc độ học, lưu mô hình tốt nhất; đều theo dõi mất mát trên tập kiểm tra.

# %%
def huan_luyen(mh, Xh, yh, Xk, yk, lo=128, luot=30, dung_som=True, trong_so=None, ten_file=None):
    goi_lai = [keras.callbacks.TerminateOnNaN()]
    if dung_som:
        goi_lai += [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
                    keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
    if ten_file:
        goi_lai.append(keras.callbacks.ModelCheckpoint(ten_file, monitor="val_loss", save_best_only=True))
    ls = mh.fit(Xh, yh, validation_data=(Xk, yk), epochs=luot, batch_size=lo, validation_batch_size=512,
                class_weight=trong_so, callbacks=goi_lai, verbose=0)
    return ls.history


def du_doan(mh, X):
    return mh.predict(X, batch_size=512, verbose=0).ravel()


def chi_so(y, p, nguong=0.5):
    d = (p >= nguong).astype(int)
    TP, FP = int(((y == 1) & (d == 1)).sum()), int(((y == 0) & (d == 1)).sum())
    FN, TN = int(((y == 1) & (d == 0)).sum()), int(((y == 0) & (d == 0)).sum())
    P, R = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    return dict(TP=TP, FP=FP, FN=FN, TN=TN, dung=(TP + TN) / len(y), recall=R, precision=P, f1=2 * P * R / max(P + R, 1e-9))


# %% [markdown]
# ### So sánh siêu tham số
# Giữ cấu hình gốc, mỗi lần chỉ đổi **một** siêu tham số. Mỗi cấu hình chạy 3 lần (seed 0, 1, 2). Mọi so sánh đo trên tập **kiểm tra**; tập kiểm thử chưa được đụng tới.
#
# Thước đo chính là AP (diện tích dưới đường precision – recall của lớp "không mũ"): không phụ thuộc ngưỡng, hợp với dữ liệu lệch lớp.
#
# Kết quả từng lần chạy được ghi vào `ket_qua/so_sanh_tung_lan.csv`; có rồi thì không chạy lại. Muốn chạy lại từ đầu: xóa file đó.

# %%
GOC = dict(co=64, xam=False, bo_loc=(16, 32, 64), dropout=0.3, toi_uu="adam", lr=1e-3, tang_cuong=False, lo=128, can_bang=True)
NHOM = [
    ("Thuật toán tối ưu", [("SGD, η = 0,01", dict(toi_uu="sgd", lr=1e-2)), ("SGD có quán tính, η = 0,01", dict(toi_uu="sgd_qt", lr=1e-2)),
                           ("RMSprop, η = 0,001", dict(toi_uu="rmsprop")), ("Adam, η = 0,001", {})]),
    ("Tốc độ học của Adam", [("η = 0,0001", dict(lr=1e-4)), ("η = 0,001", {}), ("η = 0,01", dict(lr=1e-2))]),
    ("Số bộ lọc ba khối", [("8 – 16 – 32", dict(bo_loc=(8, 16, 32))), ("16 – 32 – 64", {}), ("32 – 64 – 128", dict(bo_loc=(32, 64, 128)))]),
    ("Tỉ lệ Dropout", [("0", dict(dropout=0.0)), ("0,3", {}), ("0,5", dict(dropout=0.5))]),
    ("Cỡ lô (batch)", [("64", dict(lo=64)), ("128", {}), ("256", dict(lo=256))]),
    ("Cỡ ảnh vào", [("32 × 32", dict(co=32)), ("48 × 48", dict(co=48)), ("64 × 64", {})]),
    ("Màu ảnh", [("Ảnh xám", dict(xam=True)), ("Ảnh màu", {})]),
    ("Tăng cường ảnh", [("Không", {}), ("Lật, dịch, đổi độ sáng", dict(tang_cuong=True))]),
    ("Trọng số lớp", [("Không", dict(can_bang=False)), ("Có", {})]),
    ("Kết hợp lựa chọn tốt", [("Tăng cường + 32 – 64 – 128", dict(tang_cuong=True, bo_loc=(32, 64, 128))),
                              ("Tăng cường + 32 – 64 – 128 + Dropout 0,5", dict(tang_cuong=True, bo_loc=(32, 64, 128), dropout=0.5))]),
]
SO_LAN = 3
FILE_LAN = "ket_qua/so_sanh_tung_lan.csv"
_kho = {}


def len_card(A):
    """Đặt sẵn dữ liệu lên card đồ họa (nếu có) để khỏi chép lại từng lô."""
    if keras.backend.backend() == "torch":
        return torch.as_tensor(A, device="cuda" if torch.cuda.is_available() else "cpu")
    return A


def lay_X(co, xam):
    """Ảnh của tập huấn luyện và tập kiểm tra; chỉ giữ một kiểu xử lý trong bộ nhớ."""
    if (co, xam) not in _kho:
        _kho.clear()
        _kho[co, xam] = (len_card(xu_ly(X_goc[i_hl], co, xam)), len_card(xu_ly(X_goc[i_ktra], co, xam)))
    return _kho[co, xam]


def hoc_cau_hinh(ch, seed, ten_file=None, luot=30):
    """Học một cấu hình, trả về (mô hình, lịch sử, số giây)."""
    keras.utils.set_random_seed(seed)
    Xh, Xk = lay_X(ch["co"], ch["xam"])
    mh = tao_mo_hinh(ch["co"], Xh.shape[-1], ch["bo_loc"], 64, ch["dropout"], ch["toi_uu"], ch["lr"], ch["tang_cuong"])
    t = time.time()
    ls = huan_luyen(mh, Xh, len_card(y_hl), Xk, len_card(y_ktra), ch["lo"], luot, trong_so=trong_so if ch["can_bang"] else None, ten_file=ten_file)
    return mh, ls, time.time() - t


def khoa(ch, seed):
    return json.dumps(ch, sort_keys=True) + f"|{seed}"


da_co = pd.read_csv(FILE_LAN) if os.path.exists(FILE_LAN) else pd.DataFrame(columns=["khoa"])
dong = da_co.to_dict("records")
xong = set(da_co.khoa)
for ten_nhom, ds in NHOM:
    for ten_ch, doi in ds:
        ch = {**GOC, **doi}
        for seed in range(SO_LAN):
            if khoa(ch, seed) in xong:
                continue
            mh, ls, giay = hoc_cau_hinh(ch, seed)
            p = du_doan(mh, lay_X(ch["co"], ch["xam"])[1])
            c = chi_so(y_ktra, p)
            dong.append(dict(khoa=khoa(ch, seed), seed=seed, ap=average_precision_score(y_ktra, p), dung=c["dung"], recall=c["recall"],
                             precision=c["precision"], f1=c["f1"], luot=len(ls["loss"]), giay=giay, tham_so=mh.count_params()))
            xong.add(khoa(ch, seed))
            pd.DataFrame(dong).to_csv(FILE_LAN, index=False)
            print(f"{ten_nhom} | {ten_ch} | seed {seed}: AP {dong[-1]['ap']:.4f}, F1 {c['f1']:.3f}, {len(ls['loss'])} lượt, {giay:.0f} giây", flush=True)

# %%
lan = pd.read_csv(FILE_LAN)
hang = []
for ten_nhom, ds in NHOM:
    for ten_ch, doi in ds:
        ch = {**GOC, **doi}
        g = lan[lan.khoa.isin([khoa(ch, s) for s in range(SO_LAN)])]
        hang.append(dict(nhom=ten_nhom, cau_hinh=ten_ch, doi=json.dumps(doi), la_goc=(doi == {}), ap=g.ap.mean(), ap_sd=g.ap.std(), f1=g.f1.mean(), f1_sd=g.f1.std(),
                         recall=g.recall.mean(), precision=g.precision.mean(), dung=g.dung.mean(), luot=g.luot.mean(), giay=g.giay.mean(), tham_so=int(g.tham_so.iloc[0])))
so_sanh = pd.DataFrame(hang)
tot = so_sanh.ap.idxmax()                              # quy tắc đặt trước: AP trung bình lớn nhất trong toàn bảng
so_sanh["chon"] = so_sanh.index == tot
so_sanh.to_csv("ket_qua/so_sanh.csv", index=False)
CHON = {**GOC, **json.loads(so_sanh.doi[tot])}
CHON["bo_loc"] = tuple(CHON["bo_loc"])
print(so_sanh.drop(columns=["doi", "la_goc"]).round(4).to_string())
print("\nCấu hình được chọn:", so_sanh.nhom[tot], "·", so_sanh.cau_hinh[tot], CHON)
KQ["chon"] = dict(nhom=so_sanh.nhom[tot], cau_hinh=so_sanh.cau_hinh[tot], ap=float(so_sanh.ap[tot]), ap_sd=float(so_sanh.ap_sd[tot]), **CHON)
KQ["so_lan_hoc"] = int(len(lan))
KQ["tong_giay"] = float(lan.giay.sum())
KQ["so_cau_hinh"] = int(lan.khoa.str.split("|").str[0].nunique())

# %%
fig, truc = plt.subplots(5, 2, figsize=(11, 12.5))
goc_ap = so_sanh[so_sanh.la_goc].ap.iloc[0]
for ax, (ten_nhom, g) in zip(truc.ravel(), so_sanh.groupby("nhom", sort=False)):
    v = np.arange(len(g))[::-1]
    ax.errorbar(g.ap, v, xerr=g.ap_sd, fmt="o", color=XANH, markersize=8, capsize=3, linewidth=1.8)
    ax.axvline(goc_ap, color=XAM, linewidth=0.9, linestyle="--")
    for t, a in zip(v, g.ap):
        ax.annotate(f"{a:.3f}".replace(".", ","), (a, t), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_yticks(v, g.cau_hinh)
    ax.set_ylim(-0.6, len(g) - 0.3)
    ax.set_title(ten_nhom, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(so_sanh.ap.min() - 0.012, min(1, so_sanh.ap.max() + 0.012))
for ax in truc[-1]:
    ax.set_xlabel("AP trên tập kiểm tra")
plt.tight_layout()
luu_hinh("h3_4_so_sanh")

# %% [markdown]
# ### Quá khớp trông như thế nào
# Bỏ hết các biện pháp chống quá khớp (Dropout, tăng cường ảnh, dừng sớm) và cho học đủ 30 lượt.

# %%
keras.utils.set_random_seed(SEED)
mh_qk = tao_mo_hinh(dropout=0.0)
ls_qk = huan_luyen(mh_qk, lay_X(CO, False)[0], len_card(y_hl), lay_X(CO, False)[1], len_card(y_ktra), luot=30, dung_som=False, trong_so=trong_so)
KQ["qua_khop"] = dict(vl_min=float(min(ls_qk["val_loss"])), luot_min=int(np.argmin(ls_qk["val_loss"]) + 1),
                      vl_cuoi=float(ls_qk["val_loss"][-1]), hl_cuoi=float(ls_qk["loss"][-1]), luot=len(ls_qk["loss"]))
print(KQ["qua_khop"])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
t = np.arange(1, len(ls_qk["loss"]) + 1)
ax.plot(t, ls_qk["loss"], color=XANH, label="huấn luyện")
ax.plot(t, ls_qk["val_loss"], color=CAM, label="kiểm tra")
ax.axvline(KQ["qua_khop"]["luot_min"], color=XAM, linestyle="--", linewidth=0.9)
ax.set(xlabel="lượt (epoch)", ylabel="mất mát (entropy chéo)", ylim=(0, None))
ax.legend(frameon=False)
plt.tight_layout()
luu_hinh("h3_3_qua_khop")

# %% [markdown]
# ### Học mô hình cuối cùng
# Cấu hình được chọn, seed 42, lưu ra file `cnn_mu_bao_ho.keras`.

# %%
FILE_MH = "cnn_mu_bao_ho.keras"
mo_hinh, ls, giay = hoc_cau_hinh(CHON, SEED, ten_file=FILE_MH)
luot_tot = int(np.argmin(ls["val_loss"]) + 1)
if CHON["tang_cuong"]:                                 # khi dự báo ba lớp tăng cường ảnh không làm gì: bỏ khỏi file cho gọn
    day_du = mo_hinh
    mo_hinh = tao_mo_hinh(CHON["co"], 1 if CHON["xam"] else 3, CHON["bo_loc"], 64, CHON["dropout"], CHON["toi_uu"], CHON["lr"])
    mo_hinh.set_weights(day_du.get_weights())
    mo_hinh.save(FILE_MH)
KQ["cuoi"] = dict(luot=len(ls["loss"]), luot_tot=luot_tot, giay=giay, tham_so=int(mo_hinh.count_params()), vl=float(min(ls["val_loss"])),
                  hl=float(ls["loss"][luot_tot - 1]), dung_ktra=float(ls["val_accuracy"][luot_tot - 1]))
print(KQ["cuoi"])
mo_hinh.summary()

fig, truc = plt.subplots(1, 3, figsize=(12, 3.3))
t = np.arange(1, len(ls["loss"]) + 1)
for ax, a, b, ten in [(truc[0], "loss", "val_loss", "mất mát (entropy chéo)"), (truc[1], "accuracy", "val_accuracy", "tỉ lệ đúng")]:
    ax.plot(t, ls[a], color=XANH, label="huấn luyện")
    ax.plot(t, ls[b], color=CAM, label="kiểm tra")
    ax.axvline(luot_tot, color=XAM, linestyle="--", linewidth=0.9)
    ax.set(xlabel="lượt (epoch)", ylabel=ten)
    ax.legend(frameon=False)
truc[2].step(t, ls["learning_rate"], where="mid", color=XANH)
truc[2].set(xlabel="lượt (epoch)", ylabel="tốc độ học η", yscale="log")
plt.tight_layout()
luu_hinh("h3_2_qua_trinh_hoc")

# %% [markdown]
# ### Chọn ngưỡng trên tập kiểm tra
# Bỏ sót người không đội mũ nguy hiểm hơn báo nhầm. Quy tắc đặt trước khi xem tập kiểm thử: lấy ngưỡng **lớn nhất** mà recall trên tập kiểm tra vẫn ≥ 95% (mục tiêu 90% cộng 5 điểm dự phòng).

# %%
if keras.backend.backend() == "torch":
    torch.backends.cudnn.allow_tf32 = False            # khi chấm điểm: tính đủ 32 bit, để xác suất không đổi theo cỡ lô và khớp với máy không có card
p_ktra = du_doan(mo_hinh, lay_X(CHON["co"], CHON["xam"])[1])
ung_vien = np.round(np.arange(0.01, 1.0, 0.01), 2)
NGUONG = float(max(ng for ng in ung_vien if chi_so(y_ktra, p_ktra, ng)["recall"] >= 0.95))
KQ["nguong"] = NGUONG
KQ["ktra_tai_nguong"] = chi_so(y_ktra, p_ktra, NGUONG)
KQ["ktra_ap"] = float(average_precision_score(y_ktra, p_ktra))
print("Ngưỡng được chọn:", NGUONG, KQ["ktra_tai_nguong"])

# %% [markdown]
# ## Bước 7 · Đánh giá trên tập kiểm thử
# Từ đây mới dùng tập kiểm thử, và chỉ dùng một lần.

# %%
def lam_dau_vao(chi_so_anh):
    return xu_ly(X_goc[chi_so_anh], CHON["co"], CHON["xam"])


X_kthu = lam_dau_vao(i_kthu)
p_kthu = du_doan(mo_hinh, X_kthu)
kq_cnn = chi_so(y_kthu, p_kthu, NGUONG)
KQ["kthu"] = {**kq_cnn, "ap": float(average_precision_score(y_kthu, p_kthu)), "auc": float(roc_auc_score(y_kthu, p_kthu))}
KQ["kthu_nguong"] = {f"{ng:g}": chi_so(y_kthu, p_kthu, ng) for ng in sorted({0.1, 0.3, 0.5, 0.7, 0.9, NGUONG})}

# hai mô hình so sánh: luôn đoán "có mũ", và hồi quy logistic trên điểm ảnh 32 x 32
phang = lambda i: xu_ly(X_goc[i], 32).reshape(len(i), -1).astype("float32") / 255
F_hl, F_ktra, F_kthu = phang(i_hl), phang(i_ktra), phang(i_kthu)
tot_c = None
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
for C in (0.003, 0.03, 0.3):
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=400).fit(F_hl, y_hl)
    ap = average_precision_score(y_ktra, lr.predict_proba(F_ktra)[:, 1])
    if tot_c is None or ap > tot_c[0]:
        tot_c = (ap, C, lr)
q_ktra, q_kthu = [tot_c[2].predict_proba(F)[:, 1] for F in (F_ktra, F_kthu)]
ng_lr = float(max(ng for ng in ung_vien if chi_so(y_ktra, q_ktra, ng)["recall"] >= 0.95))
KQ["so_sanh_kthu"] = {"luon_co_mu": chi_so(y_kthu, np.zeros_like(p_kthu), 0.5),
                      "logistic": {**chi_so(y_kthu, q_kthu, ng_lr), "ap": float(average_precision_score(y_kthu, q_kthu)), "nguong": ng_lr, "C": tot_c[1]}}
for ten, v in [("Luôn đoán có mũ", KQ["so_sanh_kthu"]["luon_co_mu"]), ("Hồi quy logistic", KQ["so_sanh_kthu"]["logistic"]), ("CNN", KQ["kthu"])]:
    print(f"{ten:18s}", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})

# khoảng tin cậy 95%: lấy mẫu lại theo cảnh (người trong một cảnh không độc lập với nhau)
b = bang.iloc[i_kthu].reset_index(drop=True)
b["p"] = p_kthu
b["d"] = (p_kthu >= NGUONG).astype(int)
dem = pd.DataFrame({"c": b.canh_nhom, "TP": (b.nhan == 1) & (b.d == 1), "FN": (b.nhan == 1) & (b.d == 0),
                    "FP": (b.nhan == 0) & (b.d == 1), "TN": (b.nhan == 0) & (b.d == 0)}).groupby("c").sum().values.astype(float)
r = np.random.default_rng(SEED)
lap = np.array([dem[r.integers(0, len(dem), len(dem))].sum(axis=0) for _ in range(2000)])
kt = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
KQ["tin_cay"] = dict(recall=kt(lap[:, 0] / (lap[:, 0] + lap[:, 1])), precision=kt(lap[:, 0] / (lap[:, 0] + lap[:, 2])),
                     dung=kt((lap[:, 0] + lap[:, 3]) / lap.sum(axis=1)))
print("Khoảng tin cậy 95%:", KQ["tin_cay"])

# %%
fig, truc = plt.subplots(1, 2, figsize=(10.5, 4))
M = np.array([[kq_cnn["TN"], kq_cnn["FP"]], [kq_cnn["FN"], kq_cnn["TP"]]])
ax = truc[0]
ax.imshow(M / M.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.25)
for i in range(2):
    for j in range(2):
        ti = M[i, j] / M[i].sum()
        ax.text(j, i, f"{M[i, j]:,}".replace(",", " ") + f"\n({ti * 100:.1f}%)".replace(".", ","), ha="center", va="center", fontsize=13, color="white" if ti > 0.6 else "#191919")
ax.set_xticks([0, 1], ["đoán CÓ MŨ", "đoán KHÔNG MŨ"])
ax.set_yticks([0, 1], ["thật CÓ MŨ", "thật KHÔNG MŨ"])
ax.grid(False)
ax.spines[:].set_visible(False)
P, R, ng = precision_recall_curve(y_kthu, p_kthu)
truc[1].plot(R, P, color=XANH, label="CNN")
P2, R2, _ = precision_recall_curve(y_kthu, q_kthu)
truc[1].plot(R2, P2, color=CAM, label="hồi quy logistic")
truc[1].plot(kq_cnn["recall"], kq_cnn["precision"], "o", color=XANH, markersize=9, markeredgecolor="white", markeredgewidth=2)
truc[1].annotate(f"ngưỡng {NGUONG:g}".replace(".", ","), (kq_cnn["recall"], kq_cnn["precision"]), textcoords="offset points", xytext=(4, 14), ha="right")
truc[1].axvline(0.9, ymax=1 / 1.1, color=XAM, linestyle="--", linewidth=0.9)
truc[1].text(0.89, 0.05, "mục tiêu\nrecall 90%", ha="right", color=XAM, fontsize=9)
truc[1].set(xlabel="recall (lớp không mũ)", ylabel="precision (lớp không mũ)", xlim=(0, 1.01), ylim=(0, 1.1), yticks=np.arange(0, 1.01, 0.2))
truc[1].legend(frameon=False, loc="lower left")
plt.tight_layout()
luu_hinh("h4_1_ma_tran_pr")

# %% [markdown]
# ### Ma trận nhầm lẫn (Confusion Matrix)
# Hàng là nhãn thật, cột là nhãn mạng đoán, nên các ô trên đường chéo là đoán đúng. Bài toán có 2 lớp nên ma trận có 2 × 2 ô. Màu tô theo tỉ lệ trong từng hàng, vì số người có mũ nhiều gấp 2,5 lần số người không mũ.

# %%
M = np.array([[kq_cnn["TN"], kq_cnn["FP"]], [kq_cnn["FN"], kq_cnn["TP"]]])
ti = M / M.sum(axis=1, keepdims=True) * 100
y_nghia = [["đúng: có mũ", "BÁO NHẦM"], ["BỎ SÓT", "đúng: không mũ"]]
fig, ax = plt.subplots(figsize=(7.4, 6))
mau = ax.imshow(ti, cmap="Blues", vmin=0, vmax=100)
for i in range(2):
    for j in range(2):
        chu = "white" if ti[i, j] > 50 else "#191919"
        ax.text(j, i - 0.08, str(M[i, j]), ha="center", va="center", fontsize=26, fontweight="bold", color=chu)
        ax.text(j, i + 0.13, f"{ti[i, j]:.1f}%".replace(".", ","), ha="center", va="center", fontsize=13, color=chu)
        ax.text(j, i + 0.29, y_nghia[i][j], ha="center", va="center", fontsize=10.5, color=chu)
ax.set_xticks([0, 1], ["CÓ MŨ", "KHÔNG MŨ"], fontsize=11)
ax.set_yticks([0, 1], ["CÓ MŨ", "KHÔNG MŨ"], fontsize=11)
ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11, labelpad=10)
ax.set_ylabel("Nhãn thật (True Label)", fontsize=11, labelpad=10)
ax.set_title("Ma trận nhầm lẫn (Confusion Matrix) trên tập Test", fontsize=13, fontweight="bold", pad=14)
ax.tick_params(length=0)
ax.grid(False)
ax.spines[:].set_visible(False)
thang = fig.colorbar(mau, ax=ax, fraction=0.046, pad=0.04)
thang.set_label("% trong hàng (theo nhãn thật)")
thang.outline.set_visible(False)
plt.tight_layout()
luu_hinh("h4_5_ma_tran_nham_lan")
print(f"Đoán đúng {M[0, 0] + M[1, 1]}/{M.sum()} ảnh · bỏ sót {M[1, 0]} người không mũ · báo nhầm {M[0, 1]} người có mũ")

# %% [markdown]
# ### Kết quả theo cỡ đầu người và theo kiểu cảnh
# Cảnh "lẫn" (vừa có người đội mũ vừa có người không) khó gian lận nhất: hai lớp chung nền, chung ánh sáng, nên mạng buộc phải nhìn vào đầu người.

# %%
def tom_tat(g):
    a, b_ = g[g.nhan == 1], g[g.nhan == 0]
    return dict(khong_mu=len(a), bat=int(a.d.sum()), recall=float(a.d.mean()) if len(a) else None,
                co_mu=len(b_), bao_nham=int(b_.d.sum()), ti_le_nham=float(b_.d.mean()) if len(b_) else None)


b["co_dau"] = pd.cut(b.canh_px, [0, 24, 40, 1000], right=False, labels=["16 – 23", "24 – 39", "từ 40"])
KQ["theo_co"] = {str(k): tom_tat(g) for k, g in b.groupby("co_dau", observed=True)}
KQ["theo_canh"] = {k: tom_tat(g) for k, g in b.groupby("kieu_canh")}
print(pd.DataFrame(KQ["theo_co"]).T.to_string())
print(pd.DataFrame(KQ["theo_canh"]).T.to_string())

# %% [markdown]
# ### Phân tích lỗi: những ảnh sai nặng nhất

# %%
lot = b[(b.nhan == 1) & (b.d == 0)].sort_values("p")
nham = b[(b.nhan == 0) & (b.d == 1)].sort_values("p", ascending=False)
b.drop(columns=["ma"]).to_csv("ket_qua/du_doan_kiem_thu.csv", index=False)
fig, truc = plt.subplots(4, 10, figsize=(12, 5.7))
for ax in truc.ravel():
    ax.axis("off")
for h, ds in [(0, lot), (2, nham)]:
    for ax, d in zip(truc[h:h + 2].ravel(), ds.itertuples()):
        ax.imshow(doc_tep(d.tep))
        ax.set_title(f"p = {d.p:.3f}".replace(".", ","), fontsize=8, pad=2)
truc[0, 0].text(0, 1.22, "BỎ SÓT: thật không mũ, mạng đoán có mũ", transform=truc[0, 0].transAxes, fontsize=10, fontweight="bold")
truc[2, 0].text(0, 1.22, "BÁO NHẦM: thật có mũ, mạng đoán không mũ", transform=truc[2, 0].transAxes, fontsize=10, fontweight="bold")
luu_hinh("h4_2_anh_sai")
KQ["sai_nang_nhat"] = {"bo_sot": lot.head(20)[["tep", "p", "canh_px"]].to_dict("records"), "bao_nham": nham.head(20)[["tep", "p", "canh_px"]].to_dict("records")}

# %% [markdown]
# ## Nhìn vào bên trong mạng
# Bộ lọc của lớp tích chập đầu tiên và các bản đồ đặc trưng của hai ảnh: một có mũ, một không mũ.

# %%
W1, b1 = mo_hinh.get_layer("tich_chap_1").get_weights()
print("Trọng số lớp tích chập 1:", W1.shape, "· độ lệch:", b1.shape)
i_mu = b[(b.nhan == 0) & (b.p < 0.05) & (b.canh_px > 60)].index[0]
i_khong = b[(b.nhan == 1) & (b.p > 0.95) & (b.canh_px > 60)].index[0]
TEN = ["tich_chap_1", "relu_1", "tong_hop_1", "tong_hop_2", "tong_hop_3"]
mang_xem = keras.Model(inputs=mo_hinh.inputs, outputs=[mo_hinh.get_layer(t).output for t in TEN])
ban_do = [np.asarray(a) for a in mang_xem.predict(X_kthu[[i_mu, i_khong]], verbose=0)]
fig, truc = plt.subplots(4, 9, figsize=(12, 5.6))
for cot, k in enumerate([0, 1]):
    for h, (lop, ten_lop) in enumerate([(1, "ReLU 1"), (4, "tổng hợp 3")]):
        a = ban_do[lop][k]
        hang_ve = truc[cot * 2 + h]
        manh = np.argsort(-a.mean(axis=(0, 1)))[:8]       # tám kênh sáng nhất
        hang_ve[0].imshow(X_kthu[[i_mu, i_khong][k]].squeeze(), cmap="gray")
        hang_ve[0].set_ylabel(ten_lop, fontsize=9)
        for ax, c in zip(hang_ve[1:], manh):
            ax.imshow(a[..., c], cmap="Blues")
            ax.set_title(f"kênh {c}", fontsize=8, pad=2)
        for ax in hang_ve:
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
plt.tight_layout()
luu_hinh("h4_3_ban_do")

# %% [markdown]
# ### Mạng dựa vào vùng nào của ảnh?
# Che lần lượt từng ô 16 × 16 bằng màu xám rồi xem xác suất đổi bao nhiêu: đổi nhiều nghĩa là vùng đó quan trọng.

# %%
def ban_do_che(x, o=16, buoc=4):
    c = x.shape[0]
    vt = [(i, j) for i in range(0, c - o + 1, buoc) for j in range(0, c - o + 1, buoc)]
    lo_anh = np.repeat(x[None], len(vt), axis=0)
    for k, (i, j) in enumerate(vt):
        lo_anh[k, i:i + o, j:j + o] = 128
    goc_p = du_doan(mo_hinh, x[None])[0]
    doi = np.abs(du_doan(mo_hinh, lo_anh) - goc_p)
    tong, dem_ = np.zeros((c, c)), np.zeros((c, c))
    for (i, j), v in zip(vt, doi):
        tong[i:i + o, j:j + o] += v
        dem_[i:i + o, j:j + o] += 1
    return tong / dem_


mau_mu = b[(b.nhan == 0) & (b.d == 0) & (b.canh_px > 50)].sample(4, random_state=1).index
mau_khong = b[(b.nhan == 1) & (b.d == 1) & (b.canh_px > 50)].sample(4, random_state=1).index
fig, truc = plt.subplots(2, 8, figsize=(12, 3.4))
for cot, i in enumerate(list(mau_mu) + list(mau_khong)):
    m = ban_do_che(X_kthu[i])
    truc[0, cot].imshow(X_kthu[i].squeeze(), cmap="gray")
    truc[0, cot].set_title("có mũ" if cot < 4 else "không mũ", fontsize=9)
    truc[1, cot].imshow(m, cmap="Blues")
for ax in truc.ravel():
    ax.axis("off")
plt.tight_layout()
luu_hinh("h4_4_vung_quan_trong")

# trung bình trên 300 ảnh kiểm thử đoán đúng: nửa trên hay nửa dưới của ảnh quan trọng hơn?
chon300 = b[(b.d == b.nhan)].sample(300, random_state=0).index
tb = np.mean([ban_do_che(X_kthu[i], buoc=8) for i in chon300], axis=0)
KQ["che"] = dict(nua_tren=float(tb[:len(tb) // 2].mean()), nua_duoi=float(tb[len(tb) // 2:].mean()))
print("Thay đổi xác suất trung bình khi che: nửa trên", round(KQ["che"]["nua_tren"], 4), "· nửa dưới", round(KQ["che"]["nua_duoi"], 4))

# %% [markdown]
# ## Tính tay một ảnh qua CNN, khớp với Keras
# Dùng NumPy nhân, cộng đúng công thức cho ảnh đầu tiên của tập kiểm thử.

# %%
def tich_chap(a, W, b_):                               # bước sải 1, không đệm
    f = W.shape[0]
    cua_so = np.lib.stride_tricks.sliding_window_view(a, (f, f), axis=(0, 1))   # (m, m, kênh, f, f)
    return np.einsum("mnkij,ijkc->mnc", cua_so, W) + b_


def tong_hop(a):                                       # lớn nhất 2 x 2
    m, n_ = a.shape[0] // 2, a.shape[1] // 2
    return a[:2 * m, :2 * n_].reshape(m, 2, n_, 2, -1).max(axis=(1, 3))


a = X_kthu[0].astype("float64") / 255
co_ra = []
for k in (1, 2, 3):
    W, d_ = mo_hinh.get_layer(f"tich_chap_{k}").get_weights()
    z = tich_chap(a, W.astype("float64"), d_)
    if k == 1:
        o_dau = dict(kenh=[float((a[:3, :3, c] * W[:, :, c, 0]).sum()) for c in range(a.shape[-1])], b=float(d_[0]), z=float(z[0, 0, 0]))
    a = tong_hop(np.maximum(0, z))
    co_ra.append((z.shape, a.shape))
v = a.reshape(-1)
Wa, ba = mo_hinh.get_layer("lop_an").get_weights()
Wr, br = mo_hinh.get_layer("lop_ra").get_weights()
h = np.maximum(0, v @ Wa + ba)
z_ra = float((h @ Wr + br)[0])
p_tay = 1 / (1 + np.exp(-z_ra))
KQ["tinh_tay"] = dict(tep=b.tep[0], nhan=int(b.nhan[0]), kich_thuoc=[[list(s), list(t)] for s, t in co_ra], phang=len(v), z=z_ra, p_tay=float(p_tay), p_keras=float(p_kthu[0]),
                      o_dau=o_dau, tham_so={l.name: int(l.count_params()) for l in mo_hinh.layers if l.count_params()})
print(KQ["tinh_tay"])
assert abs(p_tay - p_kthu[0]) < 1e-4

# %% [markdown]
# ## Dùng mô hình cho ảnh mới
# Lưu, nạp lại rồi đoán. Ảnh mới phải xử lý đúng như lúc học: cắt ô vuông quanh đầu, đưa về 64 × 64 (mạng tự chia 255).

# %%
mo_hinh_moi = keras.models.load_model(FILE_MH, compile=False)
assert np.allclose(du_doan(mo_hinh_moi, X_kthu[:200]), p_kthu[:200], atol=1e-4)


def du_doan_dau_nguoi(anh, khung_dau, vung=None):
    """anh: ảnh PIL; khung_dau: danh sách (x0, y0, x1, y1) quanh từng đầu người."""
    anh = anh.convert("RGB")
    vung = vung or (0, 0, *anh.size)
    co = (txl.CO_LUU, txl.CO_LUU)                      # 64 × 64
    o = [np.asarray(anh.crop(txl.o_vuong(*k, vung)).resize(co, Image.BILINEAR))
         for k in khung_dau]
    p = du_doan(mo_hinh_moi, xu_ly(np.stack(o), CHON["co"], CHON["xam"]))
    return [("KHÔNG MŨ" if v >= NGUONG else "có mũ", float(v)) for v in p]


kho = b[b.kieu_canh == "lẫn"].groupby("anh").agg(so=("nhan", "size"), khong=("nhan", "sum"), nho=("canh_px", "min"))
canh_ve = kho[(kho.so.between(3, 8)) & (kho.nho >= 22)].sample(3, random_state=4).index
fig, truc = plt.subplots(1, 3, figsize=(12, 3.6))
for ten, ax in zip(canh_ve, truc):
    anh = txl.doc_anh_goc(ten)
    g = b[b.anh == ten]
    vung = tuple(int(v) for v in g[["vx0", "vy0", "vx1", "vy1"]].iloc[0])
    kq = du_doan_dau_nguoi(anh, g[["x0", "y0", "x1", "y1"]].values.tolist(), vung)
    ax.imshow(anh)
    for k, (nh, v) in zip(g.itertuples(), kq):
        mau = "#dc3c3d" if nh == "KHÔNG MŨ" else "#0aac23"
        ax.add_patch(plt.Rectangle((k.x0, k.y0), k.x1 - k.x0, k.y1 - k.y0, fill=False, edgecolor=mau, linewidth=2))
        ax.text(k.x0, k.y0 - 4, f"{v:.2f}".replace(".", ","), color="white", fontsize=8, bbox=dict(facecolor=mau, edgecolor="none", pad=1))
    ax.set(xlim=(vung[0], vung[2]), ylim=(vung[3], vung[1]))
    ax.axis("off")
    print(ten, "thật:", ["KHÔNG MŨ" if v else "có mũ" for v in g.nhan], "· đoán:", kq)
plt.tight_layout()
luu_hinh("h5_1_canh_that")

# %%
du_doan(mo_hinh_moi, X_kthu[:1])                       # lần đầu chậm vì phải khởi động
t = time.perf_counter()
for i in range(50):
    mo_hinh_moi.predict_on_batch(X_kthu[i:i + 1])
mot = (time.perf_counter() - t) / 50 * 1000
t = time.perf_counter()
du_doan(mo_hinh_moi, X_kthu)
KQ["toc_do"] = dict(mot_anh_ms=mot, ca_tap_giay=time.perf_counter() - t, so_anh=len(X_kthu), file_mb=os.path.getsize(FILE_MH) / 1e6)
KQ["phien_ban"] = dict(python=".".join(map(str, __import__("sys").version_info[:3])), keras=keras.__version__, nen=keras.backend.backend(), sklearn=sklearn.__version__,
                       numpy=np.__version__, pandas=pd.__version__, matplotlib=plt.matplotlib.__version__, pillow=Image.__version__)
with open("ket_qua/ket_qua.json", "w", encoding="utf-8") as f:
    json.dump(KQ, f, ensure_ascii=False, indent=1, default=float)
print("Tốc độ:", KQ["toc_do"])
print(f"Kiểm thử ở ngưỡng {NGUONG:g}: đúng {kq_cnn['dung']:.1%} · recall {kq_cnn['recall']:.1%} · precision {kq_cnn['precision']:.1%} · bắt {kq_cnn['TP']}/{kq_cnn['TP'] + kq_cnn['FN']} người không đội mũ")
