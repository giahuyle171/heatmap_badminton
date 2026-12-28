"""Bước 5: huấn luyện CNN từ đầu và đo sai số trên tập kiểm tra.

python b5_huan_luyen.py --epoch 60
"""
import argparse
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from chung import CROP_PX, DU_LIEU, doc_csv, doc_goc_quay, doi_diem
from mo_hinh import RA, FootNet, chuan_hoa, giai_ma

ap = argparse.ArgumentParser()
ap.add_argument("--epoch", type=int, default=60)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-3)
a = ap.parse_args()
torch.manual_seed(0)
rng = np.random.default_rng(0)
tb = "cuda" if torch.cuda.is_available() else "cpu"

meta = {r["anh"]: r for r in doc_csv("crops.csv")}
nhan = sorted((r for r in doc_csv("nhan.csv") if r["x1"]), key=lambda r: r["anh"])
if len(nhan) < 50:
    raise SystemExit(f"Mới có {len(nhan)} nhãn, cần thêm nhãn trước khi huấn luyện")
X = np.stack([cv2.imread(str(DU_LIEU / "crops" / r["anh"])) for r in nhan])
Y = np.float32([[[r["x1"], r["y1"]], [r["x2"], r["y2"]]] for r in nhan])

# Chia theo KHỐI THỜI GIAN 20 s: hai khung sát nhau gần như giống hệt nhau, nếu chia ngẫu nhiên
# từng ảnh thì chúng rơi vào cả tập huấn luyện lẫn kiểm tra và sai số đo được sẽ đẹp giả tạo.
khoi_tg = np.array([int(float(meta[r["anh"]]["t"]) // 20) for r in nhan])
ds_khoi = rng.permutation(np.unique(khoi_tg))
n_kt = max(1, round(0.15 * len(ds_khoi)))
la_test, la_val = np.isin(khoi_tg, ds_khoi[:n_kt]), np.isin(khoi_tg, ds_khoi[n_kt:2 * n_kt])
la_train = ~la_test & ~la_val
if min(la_train.sum(), la_val.sum(), la_test.sum()) == 0:
    raise SystemExit("Nhãn tập trung trong khoảng thời gian quá ngắn, cần nhãn trải đều hơn")
print(f"train {la_train.sum()}, val {la_val.sum()}, test {la_test.sum()} ảnh, chạy trên {tb}")


def tang_cuong(x, y):
    """Lật ngang, xoay nhẹ, co giãn, dịch, đổi sáng."""
    M = cv2.getRotationMatrix2D((CROP_PX / 2, CROP_PX / 2), rng.uniform(-8, 8), rng.uniform(0.85, 1.15))
    M[:, 2] += rng.uniform(-10, 10, 2)
    x = cv2.warpAffine(x, M, (CROP_PX, CROP_PX), borderMode=cv2.BORDER_REPLICATE)
    y = y @ M[:, :2].T + M[:, 2]
    if rng.random() < 0.5:
        x, y = x[:, ::-1], np.stack([CROP_PX - y[:, 0], y[:, 1]], 1)
    y = y[np.argsort(y[:, 0])]
    x = np.clip(x * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    return x, np.float32(y)


def ban_do(y):
    """Nhãn -> phân bố Gauss trên lưới 64x64, tổng bằng 1."""
    r = torch.arange(RA, device=y.device)
    c = y / 2 - 0.5
    d = (r[None, None, None, :] - c[..., 0, None, None]) ** 2 + (r[None, None, :, None] - c[..., 1, None, None]) ** 2
    g = torch.exp(-d / (2 * 1.5 ** 2)).flatten(2)
    return g / (g.sum(-1, keepdim=True) + 1e-9)


def du_doan(net, x):
    net.eval()
    with torch.no_grad():
        return np.concatenate([giai_ma(net(chuan_hoa(x[i:i + 64]).to(tb)))[0].cpu().numpy()
                               for i in range(0, len(x), 64)])


net = FootNet().to(tb)
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-3)
idx = np.flatnonzero(la_train)
moi_epoch = int(np.ceil(len(idx) / a.batch))
lich = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epoch * moi_epoch)
tot, nhat_ky = 1e9, []
for ep in range(a.epoch):
    net.train()
    tong = 0
    for b in np.array_split(rng.permutation(idx), moi_epoch):
        bx, by = zip(*(tang_cuong(X[i], Y[i]) for i in b))
        lg = net(chuan_hoa(np.stack(bx)).to(tb)).flatten(2).log_softmax(-1)
        loss = -(ban_do(torch.tensor(np.stack(by)).to(tb)) * lg).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lich.step()
        tong += loss.item()
    e = np.linalg.norm(du_doan(net, X[la_val]) - Y[la_val], axis=-1).mean()
    nhat_ky.append([ep, tong / moi_epoch, float(e)])
    if e < tot:
        tot = e
        torch.save(net.state_dict(), DU_LIEU / "footnet.pt")
    if ep % 5 == 0 or ep == a.epoch - 1:
        print(f"epoch {ep:3d}  loss {tong / moi_epoch:.3f}  sai số val {e:.2f} px")

# Đánh giá trên tập test, chưa từng dùng để huấn luyện hay chọn model
net.load_state_dict(torch.load(DU_LIEU / "footnet.pt", map_location=tb))
P = du_doan(net, X[la_test])
goc = doc_goc_quay()


def ra_met(p, r):
    m = meta[r["anh"]]
    s = float(m["canh"]) / CROP_PX
    return doi_diem(goc[int(m["goc"])]["H"], p * s + [float(m["x0"]), float(m["y0"])]).mean(0)


nt = [r for r, k in zip(nhan, la_test) if k]
em = np.array([np.linalg.norm(ra_met(p, r) - ra_met(y, r)) for p, y, r in zip(P, Y[la_test], nt)])
nua = np.array([meta[r["anh"]]["nua"] for r in nt])
kq = {"so_tham_so": sum(p.numel() for p in net.parameters()),
      "so_anh": {"train": int(la_train.sum()), "val": int(la_val.sum()), "test": int(la_test.sum())},
      "test_px_trung_binh": round(float(np.linalg.norm(P - Y[la_test], axis=-1).mean()), 2),
      "test_m_trung_binh": round(float(em.mean()), 3), "test_m_trung_vi": round(float(np.median(em)), 3),
      "test_m_theo_nua_san": {n: round(float(em[nua == n].mean()), 3) for n in np.unique(nua)},
      "nhat_ky": nhat_ky}
(DU_LIEU / "ket_qua_train.json").write_text(json.dumps(kq, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in kq.items() if k != "nhat_ky"}, indent=1, ensure_ascii=False))
nk = np.array(nhat_ky)
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.plot(nk[:, 0], nk[:, 2])
ax.set(xlabel="Epoch", ylabel="Sai số trên tập val (px)", yscale="log")
fig.savefig(DU_LIEU / "duong_hoc.png", dpi=160)

o = []
for i in range(min(16, len(P))):
    v = cv2.resize(X[la_test][i], (256, 256))
    for d, mau in ((Y[la_test][i], (0, 255, 0)), (P[i], (0, 0, 255))):
        for p in d:
            cv2.circle(v, (int(p[0] * 2), int(p[1] * 2)), 4, mau, 2)
    o.append(v)
o += [np.zeros((256, 256, 3), np.uint8)] * (-len(o) % 4)
cv2.imwrite(str(DU_LIEU / "xem_test.jpg"), np.vstack([np.hstack(o[i:i + 4]) for i in range(0, len(o), 4)]))
print("Xem du_lieu/xem_test.jpg: xanh lá = nhãn, đỏ = dự đoán")
