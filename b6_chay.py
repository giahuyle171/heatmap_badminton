"""Bước 6: chạy CNN trên mọi khung, đổi ra mét, làm mượt; có thể xuất video demo.

python b6_chay.py tran.mp4 --demo 2:00 2:40

Vị trí để vẽ heatmap được tính 10 lần mỗi giây. Riêng đoạn demo, CNN chạy trên TỪNG khung hình để các điểm
bám theo bàn chân; bàn chân bị che thì không vẽ điểm, thay vì vẽ nhầm lên đầu gối. Sân thu nhỏ ở góc phải
có vị trí hiện tại của hai người và heatmap cộng dồn từ đầu đoạn demo, cập nhật ở mỗi khung hình.
"""
import argparse

import cv2
import numpy as np
import torch

from chung import (CROP_M, CROP_PX, DAI, DU_LIEU, LUOI, RONG, cac_vach_san, cat_anh, doc_csv, doc_goc_quay, doc_khung,
                   doi_diem, ghi_csv, giay, lap_chan_khuat, loc_diem_lac, sua_nhac_chan, thong_tin, to_mau_nhiet)
from mo_hinh import RA, FootNet, chuan_hoa, giai_ma

ap = argparse.ArgumentParser()
ap.add_argument("video")
# Khi bàn chân bị che, CNN vẫn chọn một điểm (đầu gối, bàn tay, người đứng trước) nhưng độ tin cậy thường dưới 0,88
ap.add_argument("--tin-cay", type=float, default=0.88, help="bỏ dự đoán có độ tin cậy thấp hơn mức này")
# Che giả lập 1 đến 1,5 giây: vị trí nội suy lệch trung bình 0,24 m, nhỏ hơn độ làm mượt 0,3 m của heatmap
ap.add_argument("--che-toi-da", type=float, default=1.5, help="nội suy vị trí khi bàn chân bị che không quá số giây này")
ap.add_argument("--v-max", type=float, default=8.0, help="tốc độ tối đa hợp lý, m/s")
ap.add_argument("--khong-sua-nhay", action="store_true", help="giữ nguyên vị trí lúc bàn chân rời sàn")
ap.add_argument("--demo", nargs=2, metavar=("TU", "DEN"), help="đoạn cần xuất video demo")
ap.add_argument("--co-ban-do", type=float, default=0.5, help="chiều cao sân thu nhỏ trong demo so với khung hình")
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
    x = chuan_hoa(np.stack(lo_anh)).to(tb)
    with torch.no_grad():       # chạy thêm ảnh lật gương (đổi chỗ hai bản đồ trái, phải) rồi lấy trung bình
        ban_do = (net(x) + net(x.flip(-1)).flip(-1, 1)) / 2
    for nua in ("xa", "gan"):
        k = [i for i, (_, n) in enumerate(lo_khoa) if n == nua]
        if not k:
            continue
        duoc = torch.as_tensor(np.stack([vung_duoc_chon(*lo_khoa[i]) for i in k])).to(tb)
        p, tc = giai_ma(ban_do[k].masked_fill(~duoc[:, None], -1e4))
        if nua == "xa":     # chân bị che thì CNN hay nhìn sang chân người gần (vùng đã loại): phần còn lại không đáng tin
            tc = tc * (ban_do[k].flatten(2).softmax(-1) * duoc.flatten(1)[:, None]).sum(-1)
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

# 3. Quỹ đạo của từng người ở 10 Hz: lấp lúc chân bị che, bỏ điểm lạc, sửa lúc nhấc chân, lọc trung vị trong 0,5 s
kq, quy_dao = [], {}
so_khung = len(doc_csv("khung.csv"))
for nua in ("xa", "gan"):
    ds = np.array([f for f, n in mau_10hz if n == nua and (f, n) in chan], int)
    if not len(ds):
        continue
    T, F = np.array([giay_cua[f] for f in ds]), np.array([chan[f, nua][1] for f in ds], float)
    ro = np.array([chan[f, nua][2] for f in ds]) >= a.tin_cay
    F, du = lap_chan_khuat(T, F, ro, a.che_toi_da)
    # đổi TỪNG bàn chân sang mét rồi mới lấy trung điểm, vì phối cảnh không giữ trung điểm
    x, y = F.mean(1).T
    du &= (-1.5 <= x) & (x <= RONG + 1.5) & (-1.5 <= y) & (y <= DAI + 1.5)
    if not du.any():
        continue
    che, ds, T, F = int((du & ~ro.all(1)).sum()), ds[du], T[du], F[du]
    giu = loc_diem_lac(T, F.mean(1), a.v_max)
    lac, ds, T, F = int((~giu).sum()), ds[giu], T[giu], F[giu]
    so = 0
    if not a.khong_sua_nhay:
        F, so = sua_nhac_chan(T, F)
    XY = F.mean(1)
    XY = np.array([np.median(XY[l:h], 0) for l, h in zip(np.searchsorted(T, T - 0.251), np.searchsorted(T, T + 0.251))])
    quy_dao[nua] = ds, XY
    kq += [[int(f), giay_cua[f], o_cat[f, nua][0], nua, *(round(float(v), 3) for v in xy),
            *(round(float(v), 1) for v in chan[f, nua][0].ravel())] for f, xy in zip(ds, XY)]
    print(f"Người ở nửa sân {nua}: có vị trí ở {len(ds) / so_khung:.0%} số khung, "
          f"đã nội suy {che} khung có bàn chân bị che, bỏ {lac} điểm lạc và sửa {so} lần nhấc chân")
kq.sort()
ghi_csv("vi_tri.csv", ["frame", "t", "goc", "nua", "x", "y", "px1", "py1", "px2", "py2"], kq)

# 4. Video demo
if a.demo:
    MAU = {"xa": (60, 120, 255), "gan": (255, 170, 40)}

    def diem_ve(nua):
        """Các điểm cần vẽ của một người: {khung: [pixel của từng bàn chân thấy rõ]}.

        Chân bị che thì không vẽ. Chỗ mất dấu chỉ được nối nếu dài tối đa 2 khung và bàn chân dịch dưới 0,35 m (dịch xa
        hơn là lúc hai chân bắt chéo, nối sẽ ra điểm ở ống chân). Bỏ các điểm chỉ lóe lên dưới 3 khung.
        """
        ve = {}
        for c in (0, 1):
            ro = np.array([f for f in range(tu, den) if (f, nua) in chan and chan[f, nua][2][c] >= a.tin_cay], int)
            p = np.array([chan[f, nua][0][c] for f in ro]).reshape(-1, 2)
            met = np.array([o_cat[f, nua][1][2] / CROP_M for f in ro])      # số pixel của 1 m
            cach, xa = np.diff(ro), np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.35 * met[1:]
            cat = np.flatnonzero((cach > 3) | ((cach > 1) & xa)) + 1
            for d, p in zip(np.split(ro, cat), np.split(p, cat)):
                if len(d) < 3:
                    continue
                p[1:-1] = np.median([p[:-2], p[1:-1], p[2:]], 0)    # trung vị 3 lần liền nhau, bỏ các lần nháy một khung
                for f in range(d[0], d[-1] + 1):
                    ve.setdefault(f, []).append((np.interp(f, d, p[:, 0]), np.interp(f, d, p[:, 1])))
        return ve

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

    O, LE, SIGMA = 0.05, 0.8, 0.3       # ô lưới, lề quanh sân và độ làm mượt của heatmap, mét
    nx, ny = round((RONG + 2 * LE) / O), round((DAI + 2 * LE) / O)
    tich_luy = np.zeros((ny, nx), np.float32)       # số giây đã có người đứng ở mỗi ô, tính từ đầu đoạn demo
    out, diem = None, {nua: diem_ve(nua) for nua in MAU}
    for f, img in doc_khung(a.video, range(tu, den)):
        h, w = img.shape[:2]
        if out is None:
            out = cv2.VideoWriter(str(DU_LIEU / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            s = h * a.co_ban_do / (DAI + 2 * LE)
            wo, ho = round((RONG + 2 * LE) * s), round((DAI + 2 * LE) * s)
            net_ve = max(1, round(h / 720))
        P = lambda q: (round((q[0] + LE) * s), round((q[1] + LE) * s))
        vi_tri = {nua: vi_tri_san(f, nua) for nua in ("xa", "gan")}
        for nua, vt in vi_tri.items():
            for q in diem[nua].get(f, []):
                cv2.circle(img, tuple(int(round(float(v))) for v in q), max(4, h // 130), MAU[nua], -1, cv2.LINE_AA)
            if vt is not None:
                i, j = int((vt[1] + LE) / O), int((vt[0] + LE) / O)
                if 0 <= i < ny and 0 <= j < nx:
                    tich_luy[i, j] += 1 / fps

        # giây/m2; mức đỏ nhất là chỗ đứng lâu nhất tới lúc này, nhưng không dưới 4 để vài giây đầu chưa đỏ ngay
        nhiet = cv2.GaussianBlur(tich_luy / O ** 2, (0, 0), SIGMA / O, borderType=cv2.BORDER_CONSTANT)
        nhiet = cv2.resize(nhiet / max(4.0, float(nhiet.max())), (wo, ho), interpolation=cv2.INTER_LINEAR)
        o = to_mau_nhiet(nhiet, P((0, 0)), P((RONG, DAI)))
        for u, v in cac_vach_san():
            cv2.line(o, P(u), P(v), (255, 255, 255), net_ve, cv2.LINE_AA)
        for x in np.arange(0, RONG, 0.6):       # lưới: nét đứt
            cv2.line(o, P((x, LUOI)), P((min(x + 0.35, RONG), LUOI)), (255, 255, 255), 2 * net_ve, cv2.LINE_AA)
        for nua, vt in vi_tri.items():
            if vt is not None:
                r = max(5, h // 120)
                cv2.circle(o, P(vt), r + 2 * net_ve, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(o, P(vt), r + net_ve, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(o, P(vt), r - 1, MAU[nua], -1, cv2.LINE_AA)
        x0, y0 = w - wo - h // 50, h // 50
        img[y0:y0 + ho, x0:x0 + wo] = o
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + wo, y0 + ho), (255, 255, 255), net_ve, cv2.LINE_AA)
        out.write(img)
    if out is not None:
        out.release()
        print(f"Đã xuất {DU_LIEU / 'demo.mp4'}")
