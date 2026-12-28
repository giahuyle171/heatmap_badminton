"""Bước 1: bấm 4 góc sân cho mỗi góc quay toàn sân.

python b1_chon_goc_san.py tran.mp4 --tai 1:05            (góc quay đầu tiên)
python b1_chon_goc_san.py tran.mp4 --tai 8:20 --them     (thêm góc quay khác, nếu có)
"""
import argparse
import json

import cv2
import numpy as np

from chung import (DIEM_KIEM_TRA, DU_LIEU, H_anh_sang_san, cac_vach_san, doi_diem, giay, thong_tin)

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--tai", required=True, help="thời điểm thấy rõ toàn sân, ví dụ 1:05")
ap.add_argument("--them", action="store_true", help="giữ các góc quay đã chọn và thêm góc mới")
a = ap.parse_args()

fps, _ = thong_tin(a.video)
cap = cv2.VideoCapture(a.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(giay(a.tai) * fps))
ok, img = cap.read()
if not ok:
    raise SystemExit("Không đọc được khung hình ở thời điểm này")

TEN = ["goc XA-TRAI", "goc XA-PHAI", "goc GAN-PHAI", "goc GAN-TRAI",
       "KIEM TRA: vach giua x vach giao cau ngan, nua san XA",
       "KIEM TRA: vach giua x vach giao cau ngan, nua san GAN"]
tl = min(1.0, 1400 / img.shape[1])   # thu nhỏ để vừa màn hình
diem = []


def bam(e, x, y, *_):
    if e == cv2.EVENT_LBUTTONDOWN and len(diem) < 6:
        diem.append([x / tl, y / tl])


cv2.namedWindow("san")
cv2.setMouseCallback("san", bam)
while True:
    ve = img.copy()
    if len(diem) >= 4:   # vẽ lại toàn bộ vạch sân để kiểm tra bằng mắt
        Hi = np.linalg.inv(H_anh_sang_san(diem[:4]))
        for p, q in cac_vach_san():
            u, v = doi_diem(Hi, [p, q])
            cv2.line(ve, tuple(map(int, u)), tuple(map(int, v)), (0, 255, 255), 1, cv2.LINE_AA)
    for p in diem:
        cv2.circle(ve, tuple(map(int, p)), 5, (0, 0, 255), 2)
    ve = cv2.resize(ve, None, fx=tl, fy=tl)
    chu = "Bam: " + TEN[len(diem)] if len(diem) < 6 else "ENTER = luu"
    cv2.putText(ve, chu + "   (z = bo diem cuoi, q = thoat)", (10, 28), 0, 0.7, (0, 0, 0), 4)
    cv2.putText(ve, chu + "   (z = bo diem cuoi, q = thoat)", (10, 28), 0, 0.7, (255, 255, 255), 1)
    cv2.imshow("san", ve)
    k = cv2.waitKey(20) & 0xFF
    if k == ord("z") and diem:
        diem.pop()
    elif k == ord("q"):
        raise SystemExit("Đã thoát, không lưu")
    elif k in (13, 10) and len(diem) == 6:
        break
cv2.destroyAllWindows()

sai = np.linalg.norm(doi_diem(H_anh_sang_san(diem[:4]), diem[4:]) - DIEM_KIEM_TRA, axis=1) * 100
print(f"Sai số homography tại 2 điểm kiểm tra: xa {sai[0]:.1f} cm, gần {sai[1]:.1f} cm")
if sai.max() > 20:
    print("Sai số lớn hơn 20 cm: nên bấm lại cho chính xác hơn.")

DU_LIEU.mkdir(exist_ok=True)
tep = DU_LIEU / "san.json"
ds = json.loads(tep.read_text(encoding="utf-8")) if a.them and tep.exists() else []
cv2.imwrite(str(DU_LIEU / f"goc_{len(ds)}.png"), img)
ds.append({"tai": a.tai, "goc": diem[:4], "sai_so_cm": [round(float(s), 1) for s in sai]})
tep.write_text(json.dumps(ds, indent=1), encoding="utf-8")
print(f"Đã lưu góc quay số {len(ds) - 1}")
