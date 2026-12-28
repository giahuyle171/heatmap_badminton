"""Lấy ảnh từ một trận để gán nhãn: tạo mới du_lieu/ hoặc nối thêm vào du_lieu/ đã có.

python them_tran.py tran_2.mp4 --tai 0:40 --so-anh 400
python them_tran.py tran.mp4 --tai 6:30 --tu 6:00 --so-anh 400     (trận 2 nằm ở nửa sau của cùng video)

python them_tran.py --chi-gop du_lieu_tran_2          (gộp thư mục đã có ảnh, không chạy lại)

Nếu chưa có du_lieu/ thì lệnh này tạo mới, thay cho bước 1, 2, 3 của trận đầu. Lệnh này chạy bước 1, 2, 3 cho trận mới trong thư mục riêng
du_lieu_<tên video>/, rồi nối ảnh vào cuối du_lieu/crops. Ảnh và nhãn đã có không bị thay đổi.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from chung import DU_LIEU, doc_csv, ghi_csv

ap = argparse.ArgumentParser()
ap.add_argument("video", nargs="?")
ap.add_argument("--chi-gop", metavar="THU_MUC", help="chỉ gộp thư mục du_lieu_<tên> đã có ảnh vào du_lieu/")
ap.add_argument("--tai", help="thời điểm thấy rõ toàn sân của trận mới")
ap.add_argument("--tu", help="chỉ lấy video từ thời điểm này, ví dụ 6:00")
ap.add_argument("--den", help="chỉ lấy video đến thời điểm này")
ap.add_argument("--so-anh", type=int, default=400)
ap.add_argument("--nguong-canh", default="0.6", help="ngưỡng của bước 2")
ap.add_argument("--nguong-nguoi", default="28", help="ngưỡng của bước 3")
a = ap.parse_args()
if not a.chi_gop and not (a.video and a.tai):
    ap.error("cần tên video và --tai, hoặc --chi-gop THU_MUC")

lam_moi = not (DU_LIEU / "crops.csv").exists()
if lam_moi and (any(DU_LIEU.glob("nhan*.csv")) or any((DU_LIEU / "crops").glob("*.png"))):
    raise SystemExit("du_lieu/ còn nhãn hoặc ảnh cũ nhưng thiếu crops.csv. Muốn làm lại từ đầu thì "
                     "đổi tên cả thư mục du_lieu thành du_lieu_cu rồi chạy lại.")
if a.chi_gop and not (Path(a.chi_gop) / "crops.csv").exists():
    raise SystemExit(f"{a.chi_gop} không có crops.csv nên chưa gộp được")
if not a.chi_gop and not Path(a.video).is_file():
    raise SystemExit(f"Không thấy video: {a.video}")
tep_ds = DU_LIEU / "cac_tran.json"
da_co = json.loads(tep_ds.read_text(encoding="utf-8")) if tep_ds.exists() else []
if a.chi_gop:
    ten = Path(a.chi_gop).resolve().name.removeprefix("du_lieu_")
else:
    ten = "_".join([Path(a.video).stem] + [v.replace(":", "p") for v in (a.tu, a.den) if v])
doan = (["--tu", a.tu] if a.tu else []) + (["--den", a.den] if a.den else [])
if ten in da_co:
    raise SystemExit(f"Trận {ten} đã được thêm trước đó, không cần gộp nữa. "
                     f"du_lieu/crops hiện có {len(doc_csv('crops.csv'))} ảnh.")

moi = Path(a.chi_gop) if a.chi_gop else Path(f"du_lieu_{ten}")
moi.mkdir(exist_ok=True)
thu_muc = Path(__file__).resolve().parent
cac_buoc = [] if a.chi_gop else [
    ["b1_chon_goc_san.py", a.video, "--tai", a.tai],
    ["b2_loc_canh.py", a.video, "--nguong", a.nguong_canh, *doan],
    ["b3_tim_nguoi.py", a.video, "--nguong", a.nguong_nguoi, "--so-anh", str(a.so_anh)]]
for tep, *ts in cac_buoc:
    print(f"\n=== {tep} ===", flush=True)
    if subprocess.run([sys.executable, str(thu_muc / tep), *ts],
                      env={**os.environ, "HEATMAP_DU_LIEU": str(moi)}).returncode:
        raise SystemExit(f"Dừng lại vì {tep} chưa hoàn thành, du_lieu/ chưa bị thay đổi")

# Số khung của trận thứ k được cộng k triệu, nên tên ảnh không trùng và vẫn đúng dạng 0001234_xa.png
(DU_LIEU / "crops").mkdir(parents=True, exist_ok=True)
cu = [] if lam_moi else doc_csv("crops.csv")
k = max((int(r["frame"]) for r in cu), default=-1) // 1_000_000 + 1
san = [] if lam_moi else json.loads((DU_LIEU / "san.json").read_text(encoding="utf-8"))
san_moi = json.loads((moi / "san.json").read_text(encoding="utf-8"))
COT = ["anh", "frame", "t", "goc", "nua", "x0", "y0", "canh"]
hang = [[r[c] for c in COT] for r in cu]
with open(moi / "crops.csv", newline="", encoding="utf-8") as tep_csv:
    anh_moi = list(csv.DictReader(tep_csv))
for r in anh_moi:
    f = int(r["frame"]) + k * 1_000_000
    anh = f"{f:07d}_{r['nua']}.png"
    shutil.copy(moi / "crops" / r["anh"], DU_LIEU / "crops" / anh)
    # cộng thời gian để bước 5 không trộn hai trận vào cùng một khối 20 giây
    hang.append([anh, f, float(r["t"]) + k * 1_000_000, int(r["goc"]) + len(san), r["nua"], r["x0"], r["y0"], r["canh"]])
for i in range(len(san_moi)):
    shutil.copy(moi / f"goc_{i}.png", DU_LIEU / f"goc_{len(san) + i}.png")
(DU_LIEU / "san.json").write_text(json.dumps(san + san_moi, indent=1), encoding="utf-8")
ghi_csv("crops.csv", COT, hang)
tep_ds.write_text(json.dumps(da_co + [ten], ensure_ascii=False), encoding="utf-8")
print(f"\nĐã thêm {len(hang) - len(cu)} ảnh của trận {ten}. du_lieu/crops hiện có {len(hang)} ảnh.")
print("Tiếp theo: gán nhãn phần ảnh mới, huấn luyện, rồi dùng chay_tat_ca.py cho từng trận.")
