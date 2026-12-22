"""Tìm vị trí đầu người trong một ảnh bất kỳ (có mũ hay không đều tính).

CNN chính chỉ phân loại vùng đầu đã cắt. Muốn đưa cả ảnh vào thì phải biết đầu ở đâu:
mạng nhỏ trong file này làm việc đó. Mạng toàn tích chập, nhìn ảnh 416 × 416 và với mỗi
ô 4 × 4 điểm ảnh trả lời: "tâm một cái đầu có nằm ở đây không, đầu rộng cao bao nhiêu".

Học bằng:  python hoc_tim_dau.py
"""
import os

import numpy as np
from PIL import Image

GOC = os.path.dirname(os.path.abspath(__file__))
FILE_TIM = os.path.join(GOC, "tim_dau.keras")
CO_VAO = 416        # cỡ ảnh vào khi học
BUOC = 4            # mỗi ô đầu ra ứng với 4 × 4 điểm ảnh
NEN = (114, 114, 114)


def tao_mang():
    """Mạng hình chữ U: xuống 5 nấc để thấy đầu to, rồi lên lại 3 nấc để giữ được đầu nhỏ."""
    import keras
    L = keras.layers

    def tc(x, f, s=1, k=3):
        x = L.Conv2D(f, k, strides=s, padding="same", use_bias=False)(x)
        return L.ReLU()(L.BatchNormalization(momentum=0.97)(x))

    def khoi(x, f):                                    # khối có đường tắt
        y = L.Conv2D(f, 3, padding="same", use_bias=False)(tc(x, f))
        return L.ReLU()(L.Add()([x, L.BatchNormalization(momentum=0.97)(y)]))

    vao = keras.Input((None, None, 3))
    x = L.Rescaling(1 / 127.5, offset=-1)(vao)
    x = tc(tc(x, 16, 2), 24)
    n4 = khoi(tc(x, 48, 2), 48)                        # 1/4
    n8 = khoi(khoi(tc(n4, 96, 2), 96), 96)             # 1/8
    n16 = khoi(khoi(tc(n8, 144, 2), 144), 144)         # 1/16
    n32 = khoi(khoi(tc(n16, 192, 2), 192), 192)        # 1/32
    x = tc(n32, 96, k=1)
    for tat, f in [(n16, 96), (n8, 64), (n4, 64)]:
        x = L.UpSampling2D(2)(tc(x, f, k=1))
        x = tc(L.Add()([x, tc(tat, f, k=1)]), f)
    tam = L.Conv2D(1, 1, bias_initializer=keras.initializers.Constant(-4.0), name="tam")(tc(x, 48))
    khung = L.Conv2D(4, 1, name="khung")(tc(x, 48))    # lệch x, lệch y, log rộng, log cao
    return keras.Model(vao, L.Concatenate(name="ra")([tam, khung]), name="tim_dau")


# ---------------------------------------------------------------- đọc kết quả của mạng
def giai_ma(ra, nguong, toi_da=300):
    """Đầu ra (h, w, 5) -> mảng (n, 5): x0, y0, x1, y1, điểm; đơn vị điểm ảnh của ảnh vào mạng."""
    p = 1 / (1 + np.exp(-np.clip(ra[..., 0], -30, 30)))
    h, w = p.shape
    vien = np.pad(p, 1)
    dinh = np.max([vien[1 + i:1 + i + h, 1 + j:1 + j + w] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    y, x = np.where((p >= nguong) & (p == dinh))       # chỉ giữ ô cao nhất trong 3 × 3
    thu_tu = np.argsort(-p[y, x])[:toi_da]
    y, x = y[thu_tu], x[thu_tu]
    d = ra[y, x, 1:]
    cx, cy = (x + 0.5 + d[:, 0]) * BUOC, (y + 0.5 + d[:, 1]) * BUOC
    rong, cao = np.exp(np.clip(d[:, 2], -4, 6)) * BUOC, np.exp(np.clip(d[:, 3], -4, 6)) * BUOC
    return np.stack([cx - rong / 2, cy - cao / 2, cx + rong / 2, cy + cao / 2, p[y, x]], axis=1).astype("float64")


def do_chong(a, b):
    """Độ chồng (IoU) giữa mọi cặp khung của a và b."""
    a, b = np.asarray(a, float).reshape(-1, a.shape[-1]), np.asarray(b, float).reshape(-1, b.shape[-1])
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    giao = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    dt = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    return giao / np.maximum(dt(a)[:, None] + dt(b)[None] - giao, 1e-9)


def bo_trung(k, nguong=0.45):
    """Hai khung chồng nhau nhiều là cùng một đầu: giữ khung điểm cao hơn."""
    k = k[np.argsort(-k[:, 4])]
    giu = []
    while len(k):
        giu.append(k[0])
        k = k[1:][do_chong(k[:1], k[1:])[0] < nguong] if len(k) > 1 else k[1:]
    return np.array(giu).reshape(-1, 5)


def dat_vao_khung(anh, co):
    """Thu phóng giữ tỉ lệ, đặt vào góc trên trái ô vuông co × co. Trả về (mảng ảnh, tỉ lệ)."""
    s = co / max(anh.size)
    nho = anh.resize((max(1, round(anh.width * s)), max(1, round(anh.height * s))), Image.BILINEAR)
    nen = Image.new("RGB", (co, co), NEN)
    nen.paste(nho, (0, 0))
    return np.asarray(nen), s


class TimDau:
    """Dùng mạng đã học:  TimDau()(anh_PIL) -> mảng (n, 5) theo tọa độ của ảnh gốc."""

    def __init__(self, nguong, tep=FILE_TIM):
        import keras
        self.mang = keras.models.load_model(tep, compile=False)
        self.nguong = nguong

    def __call__(self, anh, cac_co=(CO_VAO,)):
        tat_ca = []
        for co in cac_co:                              # cỡ lớn hơn bắt được đầu nhỏ trong ảnh to
            x, s = dat_vao_khung(anh, co)
            k = giai_ma(np.asarray(self.mang.predict_on_batch(x[None]))[0], self.nguong)
            k[:, :4] /= s
            tat_ca.append(k)
        k = bo_trung(np.concatenate(tat_ca))
        k[:, [0, 2]] = k[:, [0, 2]].clip(0, anh.width)
        k[:, [1, 3]] = k[:, [1, 3]].clip(0, anh.height)
        return k[(k[:, 2] - k[:, 0] >= 4) & (k[:, 3] - k[:, 1] >= 4)]
