"""Bước 7: cộng dồn 10 phút và vẽ heatmap cho từng vận động viên.

python b7_heatmap.py --ten-xa "Người A" --ten-gan "Người B" --doi-san 18:40

--doi-san: các thời điểm hai người đổi sân, để tọa độ luôn được cộng đúng người.
"""
import argparse
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb, to_rgba

from chung import DAI, DU_LIEU, LUOI, RONG, cac_vach_san, doc_csv, giay

ap = argparse.ArgumentParser()
ap.add_argument("--phut", type=float, default=10)
ap.add_argument("--ten-xa", default="VDV ban đầu ở nửa sân xa")
ap.add_argument("--ten-gan", default="VDV ban đầu ở nửa sân gần")
ap.add_argument("--doi-san", nargs="*", default=[])
ap.add_argument("--sigma", type=float, default=0.3, help="độ làm mượt, mét")
a = ap.parse_args()

# Chỉ tính thời gian ở góc toàn sân; đoạn cắt cảnh không được cộng
T = np.array([float(r["t"]) for r in doc_csv("khung.csv")])
dt = float(np.median(np.diff(T)))
co = len(T) * dt / 60
T = T[:round(a.phut * 60 / dt)]
if co < a.phut:
    print(f"CẢNH BÁO: chỉ có {co:.1f} phút hợp lệ, chưa đủ {a.phut:g} phút")
doi = [giay(s) for s in a.doi_san]

O, LE = 0.05, 1.0     # ô lưới 5 cm, lề 1 m quanh sân
nx, ny = round((RONG + 2 * LE) / O), round((DAI + 2 * LE) / O)
diem = {"xa": [], "gan": []}
for r in doc_csv("vi_tri.csv"):
    t, x, y, ai = float(r["t"]), float(r["x"]), float(r["y"]), r["nua"]
    if t > T[-1]:
        continue
    if sum(t >= d for d in doi) % 2:      # đã đổi sân: đổi người và xoay sân 180 độ
        x, y, ai = RONG - x, DAI - y, "gan" if ai == "xa" else "xa"
    diem[ai].append((x, y))

ban_do, tk = {}, {}
for ai, ten in (("xa", a.ten_xa), ("gan", a.ten_gan)):
    p = np.array(diem[ai]).reshape(-1, 2)
    h, _, _ = np.histogram2d(p[:, 1], p[:, 0], (ny, nx), ((-LE, DAI + LE), (-LE, RONG + LE)))
    # giá trị = số giây trên mỗi m2
    ban_do[ai] = cv2.GaussianBlur(h * dt / O ** 2, (0, 0), a.sigma / O, borderType=cv2.BORDER_CONSTANT)
    kc = np.abs(p[:, 1] - LUOI)           # khoảng cách tới lưới
    n = max(1, len(p))
    tk[ten] = {"giay_co_vi_tri": round(len(p) * dt, 1), "do_phu": round(len(p) / len(T), 3),
               "gan_luoi_%": round(100 * float((kc < 1.98).sum()) / n, 1),
               "giua_san_%": round(100 * float(((kc >= 1.98) & (kc < 4.34)).sum()) / n, 1),
               "cuoi_san_%": round(100 * float((kc >= 4.34).sum()) / n, 1)}
(DU_LIEU / "thong_ke.json").write_text(json.dumps(tk, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(tk, indent=1, ensure_ascii=False))

# Màu: nền sân xanh; lớp nhiệt trong suốt ở chỗ không có người, rồi xanh lam, lục, vàng, cam, đỏ khi thời gian tăng dần
XANH_SAN, XANH_NGOAI = "#2f7449", "#17442a"
nhiet = LinearSegmentedColormap.from_list("nhiet", [
    (0.00, to_rgba("#2f7fd0", 0.00)), (0.02, to_rgba("#2f7fd0", 0.05)), (0.07, to_rgba("#2f86cc", 0.85)),
    (0.16, to_rgba("#17b3bd", 0.97)), (0.28, to_rgba("#2ecf72", 1.00)), (0.42, to_rgba("#93dc2b", 1.00)),
    (0.58, to_rgba("#f2d826", 1.00)), (0.74, to_rgba("#f58a14", 1.00)), (0.89, to_rgba("#e6420c", 1.00)),
    (1.00, to_rgba("#c41a00", 1.00))])
mau = nhiet(np.linspace(0, 1, 256))
thang_mau = ListedColormap(mau[:, :3] * mau[:, 3:] + np.array(to_rgb(XANH_SAN)) * (1 - mau[:, 3:]))

fig, axs = plt.subplots(1, 3, figsize=(12, 7.4), layout="constrained", sharey=True)
muc = Normalize(0, max(m.max() for m in ban_do.values()))
for ax, (ten, m) in zip(axs, ((a.ten_xa, ban_do["xa"]), (a.ten_gan, ban_do["gan"]),
                              ("Cả hai", ban_do["xa"] + ban_do["gan"]))):
    ax.set_facecolor(XANH_NGOAI)
    ax.add_patch(plt.Rectangle((0, 0), RONG, DAI, color=XANH_SAN, lw=0, zorder=0))
    ax.imshow(m, extent=(-LE, RONG + LE, DAI + LE, -LE), cmap=nhiet, norm=muc, interpolation="bilinear", zorder=1)
    for (x1, y1), (x2, y2) in cac_vach_san():
        ax.plot([x1, x2], [y1, y2], color="white", lw=1.2, alpha=0.9, zorder=2)
    ax.plot([0, RONG], [LUOI, LUOI], color="white", lw=2.2, ls=(0, (4, 2)), zorder=2)
    ax.set(title=ten, xlabel="x (m)")
axs[0].set_ylabel("y (m)")
fig.colorbar(ScalarMappable(muc, thang_mau), ax=axs, shrink=0.6, label="Thời gian (giây/m²)")
fig.suptitle(f"Vùng hoạt động trong {min(co, a.phut):.1f} phút góc toàn sân (nét đứt: lưới)")
fig.savefig(DU_LIEU / "heatmap.png", dpi=160)
print(f"Đã lưu {DU_LIEU / 'heatmap.png'}")
