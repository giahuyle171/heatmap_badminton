"""Xử lý một video bằng model đã huấn luyện: chạy liền bước 1, 2, 3, 6, 7.

python chay_tat_ca.py tran.mp4 --tai 1:05 --ten-xa "Người A" --ten-gan "Người B"

Lần đầu phải bấm 4 góc sân và 2 điểm kiểm tra, các bước sau tự chạy. Chạy lại cùng video thì
dùng lại góc sân đã lưu (thêm --chon-lai-goc để bấm lại). Kết quả nằm trong ket_qua_<tên video>/,
nên không ghi đè dữ liệu huấn luyện trong du_lieu/.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--tai", help="thời điểm thấy rõ toàn sân để bấm góc, ví dụ 1:05")
ap.add_argument("--tu", help="chỉ lấy video từ thời điểm này, ví dụ 6:00")
ap.add_argument("--den", help="chỉ lấy video đến thời điểm này")
ap.add_argument("--chon-lai-goc", action="store_true")
ap.add_argument("--model", default="du_lieu/footnet.pt")
ap.add_argument("--demo", nargs=2, metavar=("TU", "DEN"), help="xuất video demo cho đoạn này")
ap.add_argument("--phut", default="10")
ap.add_argument("--ten-xa", default="VDV ban đầu ở nửa sân xa")
ap.add_argument("--ten-gan", default="VDV ban đầu ở nửa sân gần")
ap.add_argument("--doi-san", nargs="*", default=[])
ap.add_argument("--nguong-canh", default="0.6", help="ngưỡng của bước 2")
ap.add_argument("--nguong-nguoi", default="28", help="ngưỡng của bước 3")
a = ap.parse_args()

if not Path(a.video).is_file():
    raise SystemExit(f"Không thấy video: {a.video}")
if not Path(a.model).is_file():
    raise SystemExit(f"Chưa có model {a.model}: cần làm bước 1 đến 5 một lần trước")
kq = Path("_".join(["ket_qua", Path(a.video).stem] + [v.replace(":", "p") for v in (a.tu, a.den) if v]))
doan = (["--tu", a.tu] if a.tu else []) + (["--den", a.den] if a.den else [])
can_chon_goc = a.chon_lai_goc or not (kq / "san.json").exists()
if can_chon_goc and not a.tai:
    raise SystemExit("Cần --tai, ví dụ --tai 1:05, để bấm 4 góc sân")
kq.mkdir(exist_ok=True)
shutil.copy(a.model, kq / "footnet.pt")

cac_buoc = []
if can_chon_goc:
    cac_buoc.append(["b1_chon_goc_san.py", a.video, "--tai", a.tai])
cac_buoc += [
    ["b2_loc_canh.py", a.video, "--nguong", a.nguong_canh, *doan],
    ["b3_tim_nguoi.py", a.video, "--nguong", a.nguong_nguoi, "--khong-xuat-anh"],
    ["b6_chay.py", a.video] + (["--demo", *a.demo] if a.demo else []),
    ["b7_heatmap.py", "--phut", a.phut, "--ten-xa", a.ten_xa, "--ten-gan", a.ten_gan]
    + (["--doi-san", *a.doi_san] if a.doi_san else []),
]
thu_muc = Path(__file__).resolve().parent
moi_truong = {**os.environ, "HEATMAP_DU_LIEU": str(kq)}
for i, (tep, *ts) in enumerate(cac_buoc, 1):
    print(f"\n=== [{i}/{len(cac_buoc)}] {tep} ===", flush=True)
    if subprocess.run([sys.executable, str(thu_muc / tep), *ts], env=moi_truong).returncode:
        raise SystemExit(f"Dừng lại vì {tep} chưa hoàn thành")
print(f"\nXong. Mở {kq / 'heatmap.png'}")
