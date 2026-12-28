"""Bước 4: chuyển nhãn keypoint xuất từ Roboflow thành du_lieu/nhan.csv.

python b4_tu_roboflow.py tep_xuat_tu_roboflow.zip      (định dạng COCO Keypoint)

Nhận tệp .zip, thư mục đã giải nén hoặc một tệp .json. Mỗi người có 2 điểm, thứ tự không quan trọng.
"""
import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from chung import CROP_PX, DU_LIEU, doc_csv, ghi_csv

ap = argparse.ArgumentParser()
ap.add_argument("nguon")
a = ap.parse_args()

p = Path(a.nguon)
if p.is_dir():
    cac_json = [f.read_text(encoding="utf-8") for f in sorted(p.rglob("*.json"))]
elif p.suffix.lower() == ".zip":
    with zipfile.ZipFile(p) as z:
        cac_json = [z.read(n).decode("utf-8") for n in sorted(z.namelist()) if n.endswith(".json")]
else:
    cac_json = [p.read_text(encoding="utf-8")]


def chon_ban_chan(ds):
    """Ảnh có nhiều cặp điểm (người khác, hoặc nhãn thừa ở đầu, vai): lấy cặp ở bàn chân.

    Bước 3 luôn cắt ảnh sao cho chân vận động viên nằm gần (1/2, 3/4) của ảnh.
    """
    dich = np.float32([CROP_PX / 2, 0.73 * CROP_PX])
    chinh = min(ds, key=lambda q: np.linalg.norm(q.mean(0) - dich))
    # mỗi chiếc giày bị gán riêng một cặp điểm: gộp các cặp cùng độ cao rồi tách thành chân trái, chân phải
    def hep(q):
        return np.ptp(q[:, 0]) < 12
    gan = [q for q in ds if q is chinh or (hep(chinh) and hep(q) and abs(q[:, 1].mean() - chinh[:, 1].mean()) < 12
                                          and abs(q[:, 0].mean() - chinh[:, 0].mean()) < 80)]
    if len(gan) == 1:
        return chinh
    p = np.concatenate(gan)
    p = p[np.argsort(p[:, 0])]
    c = int(np.argmax(np.diff(p[:, 0]))) + 1
    return np.stack([p[:c].mean(0), p[c:].mean(0)])


hop_le = {r["anh"] for r in doc_csv("crops.csv") if (DU_LIEU / "crops" / r["anh"]).exists()}
nhan, nguon, la, thieu, doi_ten, trung, nhieu = {}, {}, 0, 0, 0, 0, 0
anh_nhieu = set()
for nd in cac_json:
    d = json.loads(nd)
    if "images" not in d or "annotations" not in d:
        continue
    theo_anh = {}
    for an in d["annotations"]:
        theo_anh.setdefault(an["image_id"], []).append(an.get("keypoints") or [])
    for im in d["images"]:
        # Roboflow đổi tên tệp, nhưng vẫn giữ phần "0001234_xa" của tên gốc
        m = re.search(r"(\d{7})_(xa|gan)", (im.get("extra") or {}).get("name") or im["file_name"])
        ten = f"{m[1]}_{m[2]}.png" if m else None
        if m and ten not in hop_le:
            # ảnh tải lên từ thư mục du_lieu_<trận>: khi gộp vào du_lieu, số khung được cộng thêm k triệu
            ung = [t for t in (f"{int(m[1]) + k * 1_000_000:07d}_{m[2]}.png" for k in range(1, 9)) if t in hop_le]
            if len(ung) == 1:
                ten = ung[0]
                doi_ten += 1
        if ten not in hop_le:
            la += 1
            continue
        ung_vien = []
        for k in theo_anh.get(im["id"], []):
            k = np.float32(k).reshape(-1, 3)
            k = k[k[:, 2] > 0, :2]          # v = 0: điểm đã bị xóa
            if len(k) == 2:
                ung_vien.append(k * [CROP_PX / im["width"], CROP_PX / im["height"]])
            elif len(k):
                thieu += 1
        if ung_vien:
            k = chon_ban_chan(ung_vien)
            if len(ung_vien) > 1:
                nhieu += 1
                anh_nhieu.add(ten)
            moi = [f"{v:.1f}" for v in k[np.argsort(k[:, 0])].ravel()]
        else:
            moi = [""] * 4
        if ten in nhan:
            if nguon[ten] == m[0]:
                raise SystemExit(f"Ảnh {m[0]} xuất hiện nhiều lần. Hãy tạo lại phiên bản trên Roboflow, KHÔNG bật Augmentation.")
            # cùng một ảnh được tải lên từ cả hai thư mục: giữ bản đã có nhãn
            trung += 1
            if nhan[ten][0] or not moi[0]:
                continue
        nhan[ten], nguon[ten] = moi, m[0]

bo = sum(not v[0] for v in nhan.values())
if len(nhan) == bo:
    raise SystemExit("Không đọc được nhãn nào. Kiểm tra đã xuất đúng định dạng COCO Keypoint và lớp có đúng 2 điểm.")
if (DU_LIEU / "nhan.csv").exists():
    shutil.copy(DU_LIEU / "nhan.csv", DU_LIEU / "nhan_cu.csv")
    print("Đã có nhan.csv, bản cũ được lưu thành nhan_cu.csv")
ghi_csv("nhan.csv", ["anh", "x1", "y1", "x2", "y2"], [[k, *nhan[k]] for k in sorted(nhan)])
print(f"nhan.csv: {len(nhan) - bo} ảnh có nhãn, {bo} ảnh bỏ qua")
if doi_ten:
    print(f"{doi_ten} ảnh lấy từ thư mục riêng của trận thêm sau, đã khớp với ảnh trong du_lieu")
if trung:
    print(f"{trung} ảnh được tải lên hai lần từ hai thư mục, chỉ giữ một bản")
if nhieu:
    print(f"{nhieu} ảnh có nhiều hơn một cặp điểm, code chỉ lấy cặp ở bàn chân của người giữa ảnh")
if thieu:
    print(f"{thieu} khung người không có đủ 2 điểm nên không dùng")
nghi = sorted(nguon[t] for t, v in nhan.items() if v[0] and (float(v[1]) + float(v[3])) / 2 < 0.47 * CROP_PX)
if nghi:
    print(f"CẢNH BÁO: {len(nghi)} ảnh chỉ có nhãn ở nửa trên của ảnh, có thể đã gán nhầm lên thân người. Hãy sửa trên Roboflow:")
    print("  " + ", ".join(nghi))
if la:
    print(f"{la} ảnh không thuộc du_lieu/crops nên không dùng")

# Ảnh để kiểm tra bằng mắt: nhãn cuối cùng vẽ lên ảnh cắt, ưu tiên các ảnh có nhiều cặp điểm
co = [t for t in sorted(nhan) if nhan[t][0]]
uu = [t for t in co if t in anh_nhieu]
chon = [uu[i] for i in np.unique(np.linspace(0, len(uu) - 1, min(24, len(uu))).astype(int))] if uu else []
con = [t for t in co if t not in anh_nhieu]
if con:
    chon += [con[i] for i in np.unique(np.linspace(0, len(con) - 1, min(48 - len(chon), len(con))).astype(int))]
o = []
for t in chon:
    v = cv2.resize(cv2.imread(str(DU_LIEU / "crops" / t)), (192, 192))
    x1, y1, x2, y2 = (int(float(c) * 1.5) for c in nhan[t])
    cv2.circle(v, (x1, y1), 4, (0, 255, 0), 2)
    cv2.circle(v, (x2, y2), 4, (0, 255, 0), 2)
    cv2.putText(v, t[:-4], (4, 14), 0, 0.42, (0, 255, 255) if t in anh_nhieu else (255, 255, 255), 1)
    o.append(v)
o += [np.zeros((192, 192, 3), np.uint8)] * (-len(o) % 8)
cv2.imwrite(str(DU_LIEU / "xem_nhan.jpg"), np.vstack([np.hstack(o[i:i + 8]) for i in range(0, len(o), 8)]))
print("Mở du_lieu/xem_nhan.jpg để kiểm tra nhãn (tên màu vàng: ảnh có nhiều cặp điểm)")
