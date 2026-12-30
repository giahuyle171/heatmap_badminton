"""Các hàm dùng chung: kích thước sân, homography, đọc video, so khớp góc quay.

Hệ tọa độ sân (mét): x = 0..6.10 từ trái sang phải, y = 0..13.40 từ vạch cuối sân
XA camera đến vạch cuối sân GẦN camera. Lưới ở y = 6.70.
"""
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

RONG, DAI, LUOI = 6.10, 13.40, 6.70
# Thứ tự bấm: xa-trái, xa-phải, gần-phải, gần-trái (góc NGOÀI cùng, tức biên đánh đôi)
GOC_SAN = np.float32([[0, 0], [RONG, 0], [RONG, DAI], [0, DAI]])
# Giao điểm vạch giữa với hai vạch giao cầu ngắn, dùng để kiểm tra homography
DIEM_KIEM_TRA = np.float32([[RONG / 2, LUOI - 1.98], [RONG / 2, LUOI + 1.98]])

DU_LIEU = Path(os.environ.get("HEATMAP_DU_LIEU", "du_lieu"))   # chay_tat_ca.py đổi sang thư mục riêng
CROP_M = 2.6     # cạnh vùng cắt quanh vận động viên, tính bằng mét
CROP_PX = 128    # kích thước ảnh đưa vào CNN


def cac_vach_san():
    """Các đoạn thẳng của sân, đơn vị mét."""
    v = [((0, y), (RONG, y)) for y in (0, 0.76, LUOI - 1.98, LUOI + 1.98, DAI - 0.76, DAI)]
    v += [((x, 0), (x, DAI)) for x in (0, 0.46, RONG - 0.46, RONG)]
    v += [((RONG / 2, 0), (RONG / 2, LUOI - 1.98)), ((RONG / 2, LUOI + 1.98), (RONG / 2, DAI))]
    return v


# Màu heatmap của sân thu nhỏ trong demo, cùng bảng màu với b7_heatmap.py: (mức 0..1, màu, độ đậm)
XANH_SAN, XANH_NGOAI = "#2f7449", "#17442a"
MOC_NHIET = [(0.00, "#2f7fd0", 0.00), (0.02, "#2f7fd0", 0.05), (0.07, "#2f86cc", 0.85), (0.16, "#17b3bd", 0.97),
             (0.28, "#2ecf72", 1.00), (0.42, "#93dc2b", 1.00), (0.58, "#f2d826", 1.00), (0.74, "#f58a14", 1.00),
             (0.89, "#e6420c", 1.00), (1.00, "#c41a00", 1.00)]


def to_mau_nhiet(m, goc_tren, goc_duoi):
    """Đổi ma trận mức nhiệt 0..1 thành ảnh BGR trên nền sân; hai góc sân tính bằng pixel của ảnh ra."""
    bgr = lambda ma: np.array([int(ma[i:i + 2], 16) for i in (5, 3, 1)], np.float32)
    muc = [k[0] for k in MOC_NHIET]
    x = np.linspace(0, 1, 256)
    mau = np.stack([np.interp(x, muc, kenh) for kenh in np.array([bgr(k[1]) for k in MOC_NHIET]).T], 1)
    dam = np.interp(x, muc, [k[2] for k in MOC_NHIET])[:, None]
    nen = np.empty((*m.shape, 3), np.float32)
    nen[:] = bgr(XANH_NGOAI)
    cv2.rectangle(nen, goc_tren, goc_duoi, bgr(XANH_SAN).tolist(), -1)
    i = np.uint8(np.clip(m, 0, 1) * 255)
    return np.uint8(nen * (1 - dam[i]) + mau[i] * dam[i])


def doi_diem(H, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def H_anh_sang_san(goc_px):
    return cv2.getPerspectiveTransform(np.float32(goc_px), GOC_SAN)


def px_moi_met(H_inv, x, y):
    """Số pixel ứng với 1 m theo phương ngang tại điểm (x, y) mét trên sân."""
    a, b = doi_diem(H_inv, [[x - 0.5, y], [x + 0.5, y]])
    return float(np.linalg.norm(a - b))


def doc_goc_quay():
    """Đọc du_lieu/san.json, trả về danh sách góc quay kèm homography và ảnh mẫu."""
    ds = json.loads((DU_LIEU / "san.json").read_text(encoding="utf-8"))
    for i, g in enumerate(ds):
        g["H"] = H_anh_sang_san(g["goc"])
        g["H_inv"] = np.linalg.inv(g["H"])
        g["anh"] = cv2.imread(str(DU_LIEU / f"goc_{i}.png"))
    return ds


def anh_bien(img):
    """Ảnh biên thu nhỏ còn 320 x 180, dùng để so góc quay."""
    nho = cv2.cvtColor(cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    nho = nho.astype(np.float32)
    bien = cv2.magnitude(cv2.Sobel(nho, cv2.CV_32F, 1, 0), cv2.Sobel(nho, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(np.minimum(bien, 200), (0, 0), 1.5)


def o_san(goc_px, w, h, k=16):
    """Chia vùng sân trong ảnh 320 x 180 thành các ô k x k, trả về chỉ số điểm ảnh của từng ô."""
    mask = np.zeros((180, 320), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.float32(goc_px) * [320 / w, 180 / h]), 1)
    ys, xs = np.nonzero(mask)
    o = []
    for y in range(ys.min(), ys.max(), k):
        for x in range(xs.min(), xs.max(), k):
            m = np.zeros_like(mask)
            m[y:y + k, x:x + k] = mask[y:y + k, x:x + k]
            if m.sum() >= k * k / 2:
                o.append(np.flatnonzero(m))
    return o


def do_giong(bien, mau, o):
    """Độ giống của hai ảnh biên trong vùng sân, khoảng 0..1.

    Tính hệ số tương quan riêng từng ô rồi lấy TRUNG VỊ. Vận động viên chỉ che vài ô nên không kéo điểm
    xuống, còn khi đổi góc quay thì hầu hết các ô đều lệch.
    """
    def chuan(v):
        v = v - v.mean()
        return v / (np.linalg.norm(v) + 1e-3 * len(v))
    a, b = bien.ravel(), mau.ravel()
    return float(np.median([chuan(a[i]) @ chuan(b[i]) for i in o]))


def doc_khung(video, chon):
    """Đọc tuần tự, chỉ giải mã đầy đủ các khung có số thứ tự trong `chon`."""
    chon = set(chon)
    cuoi = max(chon) if chon else -1
    cap = cv2.VideoCapture(str(video))
    i = 0
    while i <= cuoi and cap.grab():
        if i in chon:
            ok, img = cap.retrieve()
            if ok:
                yield i, img
        i += 1
    cap.release()


def thong_tin(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {video}")
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def giay(s):
    """'12:30' hoặc '750' -> 750.0 giây."""
    kq = 0.0
    for p in str(s).split(":"):
        kq = kq * 60 + float(p)
    return kq


def doc_csv(ten):
    with open(DU_LIEU / ten, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ghi_csv(ten, cot, hang):
    DU_LIEU.mkdir(exist_ok=True)
    with open(DU_LIEU / ten, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cot)
        w.writerows(hang)


def cat_anh(img, x0, y0, canh):
    """Cắt ô vuông cạnh `canh` px từ (x0, y0), rồi đưa về CROP_PX x CROP_PX."""
    s = CROP_PX / canh
    M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
    return cv2.warpAffine(img, M, (CROP_PX, CROP_PX), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def loc_diem_lac(T, XY, v_max=8.0, phat=4):
    """Bỏ các điểm lạc: giữ chuỗi nhiều điểm nhất mà hai điểm liền nhau không nhanh hơn `v_max` m/s.

    Chuỗi được phép đứt (video cắt cảnh nên người đổi chỗ đột ngột), nhưng mỗi lần đứt bị trừ `phat` điểm.
    Vì vậy một cụm lạc vài khung bị bỏ, còn đoạn dài sau chỗ cắt cảnh vẫn được giữ. Trả về mặt nạ True/False.
    """
    n = len(T)
    diem, truoc, tot = np.zeros(n), np.full(n, -1), np.zeros(n, int)    # tot[j]: chỉ số tốt nhất trong 0..j
    for j in range(n):
        cao, tu = 0.0, -1
        if j and diem[tot[j - 1]] - phat > cao:
            cao, tu = diem[tot[j - 1]] - phat, tot[j - 1]
        i = j - 1
        while i >= 0 and T[j] - T[i] < 0.5:
            if diem[i] > cao and np.hypot(*(XY[j] - XY[i])) <= v_max * (T[j] - T[i]) + 0.4:
                cao, tu = diem[i], i
            i -= 1
        if i >= 0 and diem[tot[i]] > cao:       # mất dấu từ 0,5 giây trở lên: không xét tốc độ
            cao, tu = diem[tot[i]], tot[i]
        diem[j], truoc[j] = cao + 1, tu
        tot[j] = j if j == 0 or diem[j] >= diem[tot[j - 1]] else tot[j - 1]
    giu, j = np.zeros(n, bool), tot[-1] if n else -1
    while j >= 0:
        giu[j] = True
        j = truoc[j]
    return giu


def lap_chan_khuat(T, F, ro, toi_da=1.5):
    """Ước lượng vị trí bàn chân trong lúc bị che. F: (n, 2, 2) mét; ro: (n, 2), True ở chỗ CNN chắc chắn.

    Mỗi bàn chân được nội suy theo thời gian giữa hai lần thấy rõ gần nhất của chính nó, nếu hai lần đó cách nhau
    không quá `toi_da` giây. Trả về F đã lấp và mặt nạ các mẫu có đủ hai bàn chân.
    """
    F, du = np.array(F, float), np.ones(len(T), bool)
    for c in (0, 1):
        k = np.flatnonzero(ro[:, c])
        if len(k) == 0:
            return F, np.zeros(len(T), bool)
        j = np.searchsorted(k, np.arange(len(T)))       # k[j - 1] và k[j]: lần thấy rõ ngay trước và ngay sau
        giua = (j > 0) & (j < len(k))
        hep = giua & (T[k[np.minimum(j, len(k) - 1)]] - T[k[np.maximum(j - 1, 0)]] <= toi_da + 1e-6)
        du &= ro[:, c] | hep
        for i in (0, 1):
            F[:, c, i] = np.interp(T, T[k], F[k, c, i])
    return F, du


def sua_nhac_chan(T, F, cua_so=0.5, nguong=0.3):
    """Sửa lúc bàn chân rời sàn. F: (n, 2, 2) là tọa độ mét của hai bàn chân theo thời gian T.

    Homography chỉ đúng với điểm nằm trên mặt sân. Khi chân nhấc lên, vị trí tính ra bị đẩy về phía XA camera
    (y giảm) rồi trở lại lúc chạm sàn. Phép đóng hình thái học theo thời gian lấp các chỗ lõm hẹp hơn `cua_so`
    giây và sâu từ `nguong` mét; bước chạy một chiều không bị thay đổi. Trả về F đã sửa và số lần sửa.
    """
    F, so = np.array(F, float), 0
    for i in range(1, len(F)):      # hai chân có thể bắt chéo: ghép mỗi chân với chân gần nhất ở khung trước
        if np.linalg.norm(F[i] - F[i - 1], axis=1).sum() > np.linalg.norm(F[i][::-1] - F[i - 1], axis=1).sum():
            F[i] = F[i][::-1].copy()
    dau, cuoi = np.searchsorted(T, T - cua_so / 2 - 1e-6), np.searchsorted(T, T + cua_so / 2 + 1e-6)
    for c in (0, 1):
        y = F[:, c, 1].copy()
        gian = np.array([y[l:h].max() for l, h in zip(dau, cuoi)])
        lom = np.array([gian[l:h].min() for l, h in zip(dau, cuoi)]) - y
        k = np.flatnonzero(lom > 0.08)
        for doan in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
            if len(doan) and lom[doan].max() >= nguong:
                F[doan, c, 1] += lom[doan]
                so += 1
    return F, so
