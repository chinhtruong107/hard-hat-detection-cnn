"""Vẽ hai sơ đồ của báo cáo: quy trình giám sát (Hình 1.1) và cấu trúc mạng (Hình 3.1)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

MUC, XAM = "#191919", "#666666"


def hop(ax, x, y, w, h, chu, nen="#dbe9fb", vien="#257de0", dam=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", facecolor=nen, edgecolor=vien, linewidth=1.3))
    ax.text(x + w / 2, y + h / 2, chu, ha="center", va="center", fontsize=9, color=MUC, fontweight="bold" if dam else None, linespacing=1.35)


def mui_ten(ax, a, b, mau=XAM, kieu="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=mau, linewidth=1.3, linestyle=kieu, shrinkA=0, shrinkB=0))


def quy_trinh():
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ten = ["Camera ở cổng,\nkhu vực thi công", "Tìm vị trí đầu\ntừng người", "Cắt vùng đầu,\nđưa về 64 × 64", "CNN: xác suất\nkhông đội mũ", "So với ngưỡng"]
    for i, t in enumerate(ten):
        hop(ax, i * 2.2, 1.9, 1.75, 0.95, t, *(("#fde3d5", "#f47230", True) if i == 3 else ()))
        if i:
            mui_ten(ax, (i * 2.2 - 0.45, 2.37), (i * 2.2, 2.37))
    hop(ax, 8.8, 0.25, 1.75, 0.95, "Dưới ngưỡng:\ncho qua", "#e3f4e5", "#0aac23")
    hop(ax, 6.05, 0.25, 2.3, 0.95, "Từ ngưỡng trở lên:\ncảnh báo tại chỗ", "#fbe0e0", "#dc3c3d")
    hop(ax, 2.9, 0.25, 2.7, 0.95, "Cán bộ an toàn xem lại,\nnhắc nhở, ghi sổ")
    mui_ten(ax, (9.67, 1.9), (9.67, 1.2))
    mui_ten(ax, (9.2, 1.9), (7.9, 1.2))
    mui_ten(ax, (6.05, 0.72), (5.6, 0.72))
    mui_ten(ax, (2.9, 0.72), (0.87, 1.9), kieu="--")
    ax.text(0.0, 0.72, "ảnh đã xem lại trở thành\ndữ liệu học tiếp", fontsize=8.5, color=XAM, style="italic", va="center")
    ax.set(xlim=(-0.1, 10.7), ylim=(0.1, 3.0))
    ax.axis("off")
    plt.savefig("hinh/h1_1_quy_trinh.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def khoi(ax, x, canh, day, mau, tren, duoi):
    """Một chồng bản đồ đặc trưng, vẽ như khối hộp."""
    y, l = -canh / 2, canh * 0.28
    ax.add_patch(Polygon([(x, y + canh), (x + l, y + canh + l), (x + l + day, y + canh + l), (x + day, y + canh)], facecolor=mau, edgecolor=MUC, linewidth=0.8, alpha=0.55))
    ax.add_patch(Polygon([(x + day, y), (x + day + l, y + l), (x + day + l, y + canh + l), (x + day, y + canh)], facecolor=mau, edgecolor=MUC, linewidth=0.8, alpha=0.75))
    ax.add_patch(Rectangle((x, y), day, canh, facecolor=mau, edgecolor=MUC, linewidth=0.8))
    ax.text(x + day / 2 + l / 2, y + canh + l + 0.12, tren, ha="center", va="bottom", fontsize=8.5, color=MUC, linespacing=1.3)
    ax.text(x + day / 2, y - 0.14, duoi, ha="center", va="top", fontsize=8.5, color=XAM, linespacing=1.3)
    return x + day + l


def cau_truc(bo_loc, co=64, an=64, dropout=0.3):
    fig, ax = plt.subplots(figsize=(12, 3.7))
    X, C = "#cce3fd", "#fbd3bd"
    x = khoi(ax, 0, 2.6, 0.12, "#e7e7e7", "ảnh vào", f"{co} × {co} × 3")
    c = co
    for k, f in enumerate(bo_loc):
        c -= 2
        canh = 2.6 * (c / co) ** 0.6
        x = khoi(ax, x + 0.72, canh, 0.16 + 0.14 * k, X, f"tích chập {k + 1}\n3 × 3, ReLU", f"{c} × {c}\n× {f}")
        c //= 2
        canh = 2.6 * (c / co) ** 0.6
        x = khoi(ax, x + 0.72, canh, 0.16 + 0.14 * k, C, "tổng hợp\n2 × 2", f"{c} × {c}\n× {f}")
    phang = c * c * bo_loc[-1]
    x += 0.55
    for cao, tren, duoi, nen in [(2.9, "làm phẳng" + (f"\nDropout {dropout:g}".replace(".", ",") if dropout else ""), f"{phang:,}".replace(",", " ") + "\nsố", "#e7e7e7"), (1.7, "lớp ẩn\nReLU", f"{an}\nnơ-ron", X), (0.42, "lớp ra\nsigmoid", "P(không mũ)", "#f47230")]:
        ax.add_patch(FancyBboxPatch((x, -cao / 2), 0.2, cao, boxstyle="round,pad=0,rounding_size=0.06", facecolor=nen, edgecolor=MUC, linewidth=0.8))
        ax.text(x + 0.1, cao / 2 + 0.12, tren, ha="center", va="bottom", fontsize=8.5, color=MUC, linespacing=1.3)
        ax.text(x + 0.1, -cao / 2 - 0.14, duoi, ha="center", va="top", fontsize=8.5, color=XAM, linespacing=1.3)
        if nen != "#f47230":
            mui_ten(ax, (x + 0.3, 0), (x + 1.0, 0))
        x += 1.1
    ax.set(xlim=(-0.4, x - 0.3), ylim=(-2.3, 2.75))
    ax.set_aspect("equal")
    ax.axis("off")
    plt.savefig("hinh/h3_1_cau_truc.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


if __name__ == "__main__":
    import json
    import os
    quy_trinh()
    ch = json.load(open("ket_qua/ket_qua.json", encoding="utf-8"))["chon"] if os.path.exists("ket_qua/ket_qua.json") else dict(bo_loc=(32, 64, 128), co=64, dropout=0.3)
    cau_truc(ch["bo_loc"], ch["co"], 64, ch["dropout"])
