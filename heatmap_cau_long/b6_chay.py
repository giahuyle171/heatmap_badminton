"""Bước 6: chạy CNN trên mọi khung, đổi ra mét, làm mượt; có thể xuất video demo.

python b6_chay.py tran.mp4 --demo 2:00 2:40

Vị trí để vẽ heatmap được tính 10 lần mỗi giây. Riêng đoạn demo, CNN chạy trên TỪNG khung hình để các điểm
bám theo bàn chân; khung nào CNN không chắc thì không vẽ điểm, thay vì giữ lại điểm cũ.
"""
import argparse

import cv2
import numpy as np
import torch

from chung import (CROP_M, CROP_PX, DAI, DU_LIEU, LUOI, RONG, cac_vach_san, cat_anh, doc_csv, doc_goc_quay, doc_khung,
                   doi_diem, ghi_csv, giay, loc_diem_lac, sua_nhac_chan, thong_tin)
from mo_hinh import RA, FootNet, chuan_hoa, giai_ma

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--tin-cay", type=float, default=0.3, help="bỏ dự đoán có độ tin cậy thấp hơn mức này")
ap.add_argument("--v-max", type=float, default=8.0, help="tốc độ tối đa hợp lý, m/s")
ap.add_argument("--khong-sua-nhay", action="store_true", help="giữ nguyên vị trí lúc bàn chân rời sàn")
ap.add_argument("--demo", nargs=2, metavar=("TU", "DEN"), help="đoạn cần xuất video demo")
a = ap.parse_args()

tb = "cuda" if torch.cuda.is_available() else "cpu"
net = FootNet().to(tb)
net.load_state_dict(torch.load(DU_LIEU / "footnet.pt", map_location=tb))
net.eval()
goc = doc_goc_quay()
fps, _ = thong_tin(a.video)

# 1. Danh sách ô cắt cần chạy CNN: o_cat[(khung, nửa sân)] = (góc quay, [x0, y0, cạnh])
o_cat, giay_cua = {}, {}
for r in doc_csv("nguoi.csv"):
    f = int(r["frame"])
    o_cat[f, r["nua"]] = int(r["goc"]), np.array([float(r["x0"]), float(r["y0"]), float(r["canh"])])
    giay_cua[f] = float(r["t"])
mau_10hz = sorted(o_cat)
tu, den = (int(giay(v) * fps) for v in a.demo) if a.demo else (0, 0)
for nua in ("xa", "gan"):
    ds = [f for f, n in mau_10hz if n == nua]
    for u, v in zip(ds, ds[1:]):
        (gu, ou), (gv, ov) = o_cat[u, nua], o_cat[v, nua]
        # khung nằm giữa hai lần tìm người: nội suy ô cắt; bỏ qua nếu vừa mất dấu hoặc vừa cắt cảnh
        if v - u > 0.35 * fps or gu != gv or np.hypot(*(ou - ov)[:2]) > 0.6 * ou[2]:
            continue
        for f in range(max(u + 1, tu), min(v, den)):
            w = (f - u) / (v - u)
            o_cat[f, nua] = gu, ou * (1 - w) + ov * w
theo_f = {}
for f, nua in o_cat:
    theo_f.setdefault(f, []).append(nua)

# 2. CNN: chan[(khung, nửa sân)] = (pixel của 2 bàn chân, mét của 2 bàn chân, độ tin cậy của 2 bàn chân)
tam = (np.arange(RA) + 0.5) / RA
chan, lo_anh, lo_khoa = {}, [], []


def vung_duoc_chon(f, nua):
    """Các ô của bản đồ 64 x 64 có thể là chân của người này, để không bắt nhầm chân đối thủ đứng sát lưới."""
    g, o = o_cat[f, nua]
    X, Y = np.meshgrid(o[0] + tam * o[2], o[1] + tam * o[2])
    H = goc[g]["H"]
    y = (H[1, 0] * X + H[1, 1] * Y + H[1, 2]) / (H[2, 0] * X + H[2, 1] * Y + H[2, 2])
    if nua == "xa":
        return y <= LUOI + 0.5
    # người gần camera được nới 1,2 m qua lưới, vì lúc bật nhảy vị trí bị đẩy về phía xa
    duoc = y >= LUOI - 1.2
    if (f, "xa") in chan:       # một bàn chân đã thuộc về người ở xa thì không tính cho người ở gần nữa
        for q, c in zip(chan[f, "xa"][0], chan[f, "xa"][2]):
            if c >= a.tin_cay:
                duoc &= np.hypot(X - q[0], Y - q[1]) > 0.3 * o[2] / CROP_M
    return duoc


def chay_lo():
    if not lo_anh:
        return
    with torch.no_grad():
        ban_do = net(chuan_hoa(np.stack(lo_anh)).to(tb))
    for nua in ("xa", "gan"):
        k = [i for i, (_, n) in enumerate(lo_khoa) if n == nua]
        if not k:
            continue
        duoc = torch.as_tensor(np.stack([vung_duoc_chon(*lo_khoa[i]) for i in k])).to(tb)
        p, tc = giai_ma(ban_do[k].masked_fill(~duoc[:, None], -1e4))
        for i, pi, c in zip(k, p.cpu().numpy(), tc.cpu().numpy()):
            g, o = o_cat[lo_khoa[i]]
            px = pi * o[2] / CROP_PX + o[:2]
            chan[lo_khoa[i]] = px, doi_diem(goc[g]["H"], px), c
    lo_anh.clear()
    lo_khoa.clear()


for f, img in doc_khung(a.video, theo_f):
    for nua in theo_f[f]:
        lo_anh.append(cat_anh(img, *o_cat[f, nua][1]))
        lo_khoa.append((f, nua))
    if len(lo_anh) >= 64:
        chay_lo()
chay_lo()

# 3. Quỹ đạo của từng người ở 10 Hz: bỏ điểm lạc, sửa lúc nhấc chân, lọc trung vị trong cửa sổ 0,5 s
kq, quy_dao = [], {}
so_khung = len(doc_csv("khung.csv"))
for nua in ("xa", "gan"):
    ds = []
    for f, n in mau_10hz:
        if n == nua and (f, n) in chan:
            # đổi TỪNG bàn chân sang mét rồi mới lấy trung điểm, vì phối cảnh không giữ trung điểm
            x, y = chan[f, n][1].mean(0)
            if chan[f, n][2].min() >= a.tin_cay and -1.5 <= x <= RONG + 1.5 and -1.5 <= y <= DAI + 1.5:
                ds.append(f)
    if not ds:
        continue
    T, F = np.array([giay_cua[f] for f in ds]), np.array([chan[f, nua][1] for f in ds], float)
    giu = loc_diem_lac(T, F.mean(1), a.v_max)
    lac, ds, T, F = int((~giu).sum()), np.array(ds)[giu], T[giu], F[giu]
    so = 0
    if not a.khong_sua_nhay:
        F, so = sua_nhac_chan(T, F)
    XY = F.mean(1)
    XY = np.array([np.median(XY[l:h], 0) for l, h in zip(np.searchsorted(T, T - 0.251), np.searchsorted(T, T + 0.251))])
    quy_dao[nua] = ds, XY
    kq += [[int(f), giay_cua[f], o_cat[f, nua][0], nua, *(round(float(v), 3) for v in xy),
            *(round(float(v), 1) for v in chan[f, nua][0].ravel())] for f, xy in zip(ds, XY)]
    print(f"Người ở nửa sân {nua}: có vị trí ở {len(ds) / so_khung:.0%} số khung, "
          f"đã bỏ {lac} điểm lạc và sửa {so} lần nhấc chân")
kq.sort()
ghi_csv("vi_tri.csv", ["frame", "t", "goc", "nua", "x", "y", "px1", "py1", "px2", "py2"], kq)

# 4. Video demo
if a.demo:
    MAU = {"xa": (60, 120, 255), "gan": (255, 170, 40)}

    def diem_chan(f, nua):
        """Pixel của từng bàn chân ở khung f; trung vị 3 khung liền nhau để bỏ các lần nháy một khung."""
        if (f, nua) not in chan:
            return []
        gan = [chan[k, nua] for k in (f - 1, f, f + 1) if (k, nua) in chan]
        ra = []
        for c in (0, 1):
            if chan[f, nua][2][c] >= a.tin_cay:
                p = [k[0][c] for k in gan if k[2][c] >= a.tin_cay]
                ra.append(np.median(p, 0) if len(p) == 3 else chan[f, nua][0][c])
        return ra

    def vi_tri_san(f, nua):
        """Vị trí trên sân ở khung f, nội suy giữa hai mẫu 10 Hz; None nếu đang mất dấu."""
        if nua not in quy_dao:
            return None
        ds, XY = quy_dao[nua]
        j = int(np.searchsorted(ds, f))
        if j < len(ds) and ds[j] == f:
            return XY[j]
        if 0 < j < len(ds) and ds[j] - ds[j - 1] <= 0.55 * fps:
            u, v = ds[j - 1], ds[j]
            if np.hypot(*(XY[j] - XY[j - 1])) <= a.v_max * (v - u) / fps + 0.4:
                return XY[j - 1] + (XY[j] - XY[j - 1]) * (f - u) / (v - u)
        i = min((k for k in (j - 1, j) if 0 <= k < len(ds)), key=lambda k: abs(ds[k] - f))
        return XY[i] if abs(ds[i] - f) <= 0.15 * fps else None

    out, vet = None, {"xa": [], "gan": []}
    for f, img in doc_khung(a.video, range(tu, den)):
        h, w = img.shape[:2]
        if out is None:
            out = cv2.VideoWriter(str(DU_LIEU / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            s = h * 0.45 / DAI
        ho, wo = int(DAI * s) + 20, int(RONG * s) + 20
        o = np.full((ho, wo, 3), (70, 95, 40), np.uint8)
        P = lambda q: (int(q[0] * s) + 10, int(q[1] * s) + 10)
        for u, v in cac_vach_san() + [((0, DAI / 2), (RONG, DAI / 2))]:
            cv2.line(o, P(u), P(v), (230, 230, 230), 1, cv2.LINE_AA)
        for nua in ("xa", "gan"):
            for q in diem_chan(f, nua):
                cv2.circle(img, tuple(int(round(float(v))) for v in q), max(4, h // 130), MAU[nua], -1, cv2.LINE_AA)
            vt = vi_tri_san(f, nua)
            vet[nua] = [k for k in vet[nua] if f - k[0] <= 3 * fps] + ([(f, vt)] if vt is not None else [])
            for (i, u), (j, v) in zip(vet[nua], vet[nua][1:]):
                if j - i <= 0.5 * fps and np.hypot(*(v - u)) < 1:       # không nối qua chỗ cắt cảnh
                    cv2.line(o, P(u), P(v), MAU[nua], 2, cv2.LINE_AA)
            if vt is not None:
                cv2.circle(o, P(vt), 6, MAU[nua], -1, cv2.LINE_AA)
        img[10:10 + ho, w - wo - 10:w - 10] = o
        out.write(img)
    if out is not None:
        out.release()
        print(f"Đã xuất {DU_LIEU / 'demo.mp4'}")
