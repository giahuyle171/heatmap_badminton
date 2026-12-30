"""Bước 3: tìm hai vận động viên bằng trừ nền, rồi xuất ảnh cắt để gán nhãn.

python b3_tim_nguoi.py tran.mp4 --so-anh 800

Nền = trung vị của nhiều khung cùng góc quay. Khác MOG2, nền này không hỏng khi video
cắt cảnh và không "nuốt" vận động viên đứng yên vài giây.
"""
import argparse
import shutil

import cv2
import numpy as np

from chung import (CROP_M, DAI, DU_LIEU, LUOI, RONG, cat_anh, doc_csv, doc_goc_quay, doc_khung, doi_diem,
                   ghi_csv, px_moi_met)

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--so-anh", type=int, default=800, help="số ảnh cắt xuất ra để gán nhãn")
ap.add_argument("--nguong", type=int, default=28, help="chênh lệch màu tối thiểu so với nền, 0..255")
ap.add_argument("--le", type=float, default=1.0, help="chấp nhận bàn chân ngoài biên bao nhiêu mét")
ap.add_argument("--khong-xuat-anh", action="store_true", help="chỉ tìm người, không xuất ảnh để gán nhãn")
a = ap.parse_args()

goc = doc_goc_quay()
khung = [(int(r["frame"]), float(r["t"]), int(r["goc"])) for r in doc_csv("khung.csv")]
theo_f = {f: (t, g) for f, t, g in khung}

# 1. Nền trung vị cho từng góc quay
lay = {i: [f for f, _, g in khung if g == i] for i in range(len(goc))}
lay = {i: {fs[k] for k in np.linspace(0, len(fs) - 1, min(60, len(fs))).astype(int)} for i, fs in lay.items() if fs}
anh = {i: [] for i in lay}
for f, img in doc_khung(a.video, set().union(*lay.values())):
    anh[theo_f[f][1]].append(img)
nen = {}
for i, ds in anh.items():
    # tính theo từng dải để đỡ tốn RAM
    nen[i] = np.vstack([np.median(np.stack([d[y:y + 60] for d in ds]), 0).astype(np.uint8)
                        for y in range(0, ds[0].shape[0], 60)])
    cv2.imwrite(str(DU_LIEU / f"nen_{i}.png"), nen[i])


def vung_quan_tam(g, h, w):
    """Khung chữ nhật chứa sân, lề và chiều cao người, để không phải xử lý cả ảnh."""
    p = doi_diem(g["H_inv"], [[-a.le, -a.le], [RONG + a.le, -a.le], [RONG + a.le, DAI + a.le], [-a.le, DAI + a.le]])
    x0, y0 = p.min(0) - [20, 2.5 * px_moi_met(g["H_inv"], RONG / 2, 0)]
    x1, y1 = p.max(0) + 20
    return max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))


def loc_vung(m, g, dx, dy, cat=None, cao_px=0):
    """Giữ các vùng có kích thước cỡ người và chân nằm trên sân.

    `cat`: phần đã bị xóa khỏi `m` khi tách hai người dính nhau. Vùng nào có đáy chạm vào phần đó thì đã mất chân.
    Đầu vẫn thấy được, nên hàng bàn chân của vùng này = đỉnh đầu + `cao_px`, chiều cao đo được lúc chưa bị che.
    """
    n, nhan, st, _ = cv2.connectedComponentsWithStats(m)
    kq = []
    for j in range(1, n):
        x, y, w, h, dt = st[j]
        if dt < 60:
            continue
        # điểm chạm sàn tạm thời: giữa phần thấp nhất của vùng
        b = max(2, h // 12)
        day = nhan[y + h - b:y + h, x:x + w] == j
        h_du = h
        if cat is not None and cao_px > h:
            o = slice(max(0, y + h - b - 3), y + h + 3), slice(max(0, x - 3), x + w + 3)
            vien = cv2.dilate((nhan[o] == j).astype(np.uint8), np.ones((5, 5), np.uint8))
            if (vien & cat[o]).any():
                h_du = cao_px
        cx, cy = dx + x + float(np.nonzero(day)[1].mean()), dy + y + h_du
        X, Y = doi_diem(g["H"], [[cx, cy]])[0]
        if not (-a.le <= X <= RONG + a.le and -a.le <= Y <= DAI + a.le):
            continue
        s = px_moi_met(g["H_inv"], X, Y)
        if h_du < 0.6 * s or h > 5 * s or dt < 0.12 * s * s:
            continue
        # tâm ngang của ô cắt là chân thấp nhất; khi xoạc dài thì dịch ô để chân kia không sát mép hoặc ra ngoài
        cao = int(min(h, 0.8 * s))
        trai, phai = np.percentile(np.nonzero(nhan[y + h - cao:y + h, x:x + w] == j)[1], [2, 98]) + dx + x
        rong = 0.36 * CROP_M * s
        tam = (trai + phai) / 2 if phai - trai > 2 * rong else min(max(cx, phai - rong), trai + rong)
        kq.append((dt / (s * s), cx, cy, X, Y, s, tam, h))
    return kq


def tim_nguoi(m, g, dx, dy, cao):
    """Trả về các vùng có thể là vận động viên, và True nếu hai người đang dính thành một vùng.

    `cao`: chiều cao gần nhất của từng người lúc không dính nhau, {"xa": pixel, "gan": số lần của s}.
    """
    kq = loc_vung(m, g, dx, dy)
    gan = [u for u in kq if u[4] >= LUOI]
    if not gan or len(gan) < len(kq):
        return kq, False
    # Không thấy ai ở nửa sân xa: có thể hai người dính thành một vùng. Phần nằm dưới chân lưới trong ảnh
    # chỉ có thể là người gần, nên bề ngang của phần đó cho biết cột ảnh nào thuộc về người gần.
    # Xóa phần dưới chân lưới và các cột đó rồi tìm lại người xa trong phần còn lại.
    _, cx, cy, _, _, s, *_ = max(gan)
    cx, cy = int(cx - dx), int(cy - dy)
    luoi = int(doi_diem(g["H_inv"], [[RONG / 2, LUOI]])[0, 1] - dy)
    duoi = np.zeros_like(m)
    duoi[luoi:cy, max(0, int(cx - 1.2 * s)):int(cx + 1.2 * s)] = 1
    cot = np.flatnonzero((m & duoi).any(0))
    trai, phai = (cot[0], cot[-1]) if len(cot) else (cx, cx)
    trai, phai = min(trai, cx - 0.3 * s) - 0.1 * s, max(phai, cx + 0.3 * s) + 0.1 * s
    con = m.copy()
    con[luoi:] = 0
    con[max(0, int(cy - cao.get("gan", 1.85) * s)):, max(0, int(trai)):int(phai)] = 0
    # Phép xóa này cắt mất chân của người xa. Nếu lấy phần còn lại làm cả người thì ô cắt bị đẩy lên cao, bàn chân
    # nằm ngoài ô và CNN sẽ chọn đầu gối. Vì vậy hàng bàn chân được tính từ đỉnh đầu.
    return kq + [u for u in loc_vung(con, g, dx, dy, m - con, cao.get("xa", 0)) if u[4] < LUOI], True


def ung_vien(img, g, nen_g, roi, cao):
    """Trừ nền rồi tìm các vùng chuyển động có thể là vận động viên."""
    x0, y0, x1, y1 = roi
    d = cv2.absdiff(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0), nen_g).max(2)
    m = (d > a.nguong).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(5, int(0.15 * px_moi_met(g["H_inv"], RONG / 2, LUOI))) | 1
    # nối theo chiều dọc: mép lưới trắng cắt ngang người ở nửa sân xa
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, 3), np.uint8))
    return tim_nguoi(m, g, x0, y0, cao)


hang, truoc, do_cao = [], {}, {"xa": [], "gan": []}
roi = {i: vung_quan_tam(goc[i], *n.shape[:2]) for i, n in nen.items()}
nen_mo = {i: cv2.GaussianBlur(n[roi[i][1]:roi[i][3], roi[i][0]:roi[i][2]], (5, 5), 0) for i, n in nen.items()}
for f, img in doc_khung(a.video, theo_f):
    t, gi = theo_f[f]
    # chiều cao mỗi người = trung vị của 1 giây gần nhất lúc hai người không dính nhau
    cao = {n: float(np.median([h for _, h in v[-10:]])) for n, v in do_cao.items() if v and t - v[-1][0] < 5}
    uv, dinh = ung_vien(img, goc[gi], nen_mo[gi], roi[gi], cao)
    for nua in ("xa", "gan"):
        c = [u for u in uv if (u[4] < LUOI) == (nua == "xa")]
        if not c:
            continue
        cu = truoc.get(nua)
        if cu and t - cu[0] < 1.0:    # ưu tiên vùng to, gần vị trí ngay trước đó
            c = max(c, key=lambda u: min(u[0], 1.0) - 0.4 * np.hypot(u[3] - cu[1], u[4] - cu[2]))
        else:
            c = max(c, key=lambda u: u[0])
        truoc[nua] = (t, c[3], c[4])
        if not dinh:
            do_cao[nua].append((t, c[7] if nua == "xa" else min(c[7] / c[5], 1.85)))
        canh = CROP_M * c[5]
        hang.append([f, t, gi, nua, round(c[6] - canh / 2, 1), round(c[2] - 0.75 * canh, 1), round(canh, 1)])

ghi_csv("nguoi.csv", ["frame", "t", "goc", "nua", "x0", "y0", "canh"], hang)
for nua in ("xa", "gan"):
    print(f"Tìm thấy người ở nửa sân {nua}: {sum(h[3] == nua for h in hang) / len(khung):.0%} số khung")

if a.khong_xuat_anh:
    raise SystemExit(0)

# 2. Xuất ảnh cắt, chia đều theo thời gian và theo hai nửa sân
thu_muc = DU_LIEU / "crops"
if thu_muc.exists():
    if (DU_LIEU / "nhan.csv").exists():
        raise SystemExit("Đã có nhan.csv nên giữ nguyên ảnh cắt cũ (nguoi.csv vẫn được cập nhật).")
    shutil.rmtree(thu_muc)
thu_muc.mkdir()
can = {}
for nua in ("xa", "gan"):
    ds = [h for h in hang if h[3] == nua]
    if ds:
        for k in np.unique(np.linspace(0, len(ds) - 1, min(a.so_anh // 2, len(ds))).astype(int)):
            can.setdefault(ds[k][0], []).append(ds[k])
mau = []
for f, img in doc_khung(a.video, can):
    for h in can[f]:
        ten = f"{f:07d}_{h[3]}.png"
        cv2.imwrite(str(thu_muc / ten), cat_anh(img, *h[4:]))
        mau.append([ten, *h])
ghi_csv("crops.csv", ["anh", "frame", "t", "goc", "nua", "x0", "y0", "canh"], mau)
print(f"Đã xuất {len(mau)} ảnh vào {thu_muc}")
