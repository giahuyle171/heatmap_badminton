"""Bước 2: giữ các khung hình đúng góc toàn sân, bỏ cận cảnh, khán giả, chiếu lại.

python b2_loc_canh.py tran.mp4 --tu 1:00 --den 25:00
"""
import argparse

import cv2
import numpy as np

from chung import DU_LIEU, anh_bien, do_giong, doc_goc_quay, doc_khung, ghi_csv, giay, o_san, thong_tin

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--tu", default="0")
ap.add_argument("--den", default=None)
ap.add_argument("--hz", type=float, default=10, help="số khung lấy mẫu mỗi giây")
ap.add_argument("--nguong", type=float, default=0.6, help="độ giống tối thiểu so với ảnh mẫu, 0..1")
a = ap.parse_args()

fps, n = thong_tin(a.video)
buoc = max(1, round(fps / a.hz))
cuoi = min(n, int(giay(a.den) * fps)) if a.den else n
goc = doc_goc_quay()
mau = [(anh_bien(g["anh"]), o_san(g["goc"], g["anh"].shape[1], g["anh"].shape[0])) for g in goc]

hang, diem_so, vd_giu, vd_bo = [], [], [], []
for f, img in doc_khung(a.video, range(int(giay(a.tu) * fps), cuoi, buoc)):
    bien = anh_bien(img)
    s = [do_giong(bien, *m) for m in mau]
    i = int(np.argmax(s))
    diem_so.append(s[i])
    giu = s[i] >= a.nguong
    if giu:
        hang.append([f, round(f / fps, 3), i, round(s[i], 3)])
    nhom = vd_giu if giu else vd_bo
    if len(diem_so) % 97 == 0 and len(nhom) < 12:
        nhom.append(cv2.resize(img, (320, 180)))

ghi_csv("khung.csv", ["frame", "t", "goc", "diem"], hang)
print(f"Giữ {len(hang)}/{len(diem_so)} khung = {len(hang) * buoc / fps / 60:.1f} phút góc toàn sân")
print("Phân bố độ giống (0.0 -> 1.0):", np.histogram(diem_so, 10, (0, 1))[0].tolist())
for ten, nhom in (("giu", vd_giu), ("bo", vd_bo)):
    if nhom:
        nhom += [np.zeros_like(nhom[0])] * (-len(nhom) % 4)
        cv2.imwrite(str(DU_LIEU / f"xem_{ten}.jpg"),
                    np.vstack([np.hstack(nhom[j:j + 4]) for j in range(0, len(nhom), 4)]))
print(f"Mở xem_giu.jpg và xem_bo.jpg trong {DU_LIEU} để kiểm tra; lọc sai thì đổi --nguong")
