"""So heatmap của nhóm với nhãn người gán trong ShuttleSet (Momota – Chou, Korea Open 2019).

python so_sanh_shuttleset.py --tu 7:30 --den 32:45      chỉ vẽ heatmap từ nhãn của đoạn này
python so_sanh_shuttleset.py ket_qua_momota_chen_7p30_45p00  so với kết quả của chay_tat_ca.py

ShuttleSet ghi vị trí hai người tại mỗi cú đánh (khoảng 0,9 giây một lần). Lệnh thứ hai so theo hai cách:
- so_sanh_heatmap.png: chỉ lấy vị trí tại đúng các thời điểm đánh cầu, dùng để tính sai số.
- heatmap_chuan_10_phut.png: nhãn trong đúng 10 phút mà bước 7 đã vẽ ở heatmap.png, cùng bố cục, cùng
  đơn vị, cùng thang màu. so_sanh_10_phut.png đặt hai heatmap này cạnh nhau.
Độ lệch giờ giữa video của nhóm và nhãn được tự tìm.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb, to_rgba

from chung import DAI, H_anh_sang_san, LUOI, RONG, cac_vach_san, doi_diem, giay

NHAN = Path(__file__).resolve().parent / "shuttleset_momota"
FPS_NHAN = 25.0      # cột frame_num / 25 khớp cột time trong cả hai ván
# homography.csv của ShuttleSet, trận 3: xa-trái, xa-phải, gần-phải, gần-trái, ảnh rộng 1280
GOC_NHAN = [[420.6, 286.2], [858.8, 287.0], [1009.0, 660.4], [266.2, 659.2]]
TEN = {"A": "Momota", "B": "Chou Tien Chen"}
NUA = {1: {"A": "xa", "B": "gan"}, 2: {"A": "gan", "B": "xa"}}    # đổi sân sau ván 1
DOI_SAN = 34 * 60    # giờ của nhãn; ván 1 hết lúc 32:43, ván 2 bắt đầu lúc 35:27
O, LE = 0.05, 1.0    # ô lưới 5 cm, lề 1 m, giống bước 7


def doc_nhan():
    """Mỗi phần tử: t (giây), người, nửa sân, người này có đang đánh cầu không, x, y (mét)."""
    H, kq, bo = H_anh_sang_san(GOC_NHAN), [], 0
    for van in (1, 2):
        with open(NHAN / f"set{van}.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for cot, danh in (("player", True), ("opponent", False)):
                    ai = r["player"] if danh else ("B" if r["player"] == "A" else "A")
                    px = [r[f"{cot}_location_{k}"] for k in "xy"]
                    if "" in px:
                        bo += 1
                        continue
                    x, y = map(float, doi_diem(H, [[float(v) for v in px]])[0])
                    nua = NUA[van][ai]
                    if (y < LUOI) != (nua == "xa"):    # nhãn ghi nhầm người
                        bo += 1
                        continue
                    kq.append((float(r["frame_num"]) / FPS_NHAN, ai, nua, danh, x, y))
    return kq, bo


def doc_nhom(thu_muc):
    vt = {"xa": [], "gan": []}
    with open(thu_muc / "vi_tri.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vt[r["nua"]].append((float(r["t"]), float(r["x"]), float(r["y"])))
    if not vt["xa"] or not vt["gan"]:
        raise SystemExit("vi_tri.csv thiếu một trong hai nửa sân")
    return {k: np.array(sorted(v)) for k, v in vt.items()}


def lay_tai(v, t, xa_nhat=0.2):
    """Vị trí của nhóm tại các thời điểm t; NaN nếu mẫu gần nhất cách quá `xa_nhat` giây."""
    j = np.clip(np.searchsorted(v[:, 0], t), 1, len(v) - 1)
    gan = np.minimum(np.abs(v[j, 0] - t), np.abs(v[j - 1, 0] - t))
    p = np.stack([np.interp(t, v[:, 0], v[:, k]) for k in (1, 2)], 1)
    p[gan > xa_nhat] = np.nan
    return p


def khoang_cach(nhom, nhan, lech):
    d = np.full(len(nhan["t"]), np.nan)
    for nua, v in nhom.items():
        m = nhan["nua"] == nua
        d[m] = np.linalg.norm(lay_tai(v, nhan["t"][m] + lech) - nhan["p"][m], axis=1)
    return d


def tim_lech(nhom, nhan):
    """Độ lệch giờ làm nhiều nhãn nhất nằm trong 1 m của kết quả; tìm thô rồi tìm tinh."""
    t0 = min(v[0, 0] for v in nhom.values()) - nhan["t"].max()
    t1 = max(v[-1, 0] for v in nhom.values()) - nhan["t"].min()
    tho = np.arange(np.floor(t0), np.ceil(t1), 0.2)
    diem = np.array([(khoang_cach(nhom, nhan, s) < 1.0).sum() for s in tho])
    s0 = tho[diem.argmax()]
    nhi = diem[np.abs(tho - s0) > 5]
    tinh = np.arange(s0 - 1, s0 + 1.001, 0.04)
    tb = [np.nanmedian(khoang_cach(nhom, nhan, s)) for s in tinh]
    return float(tinh[int(np.argmin(tb))]), diem.max() / max(1, nhi.max() if len(nhi) else 0)


def ban_do(p, sigma, moi_diem=None):
    """Mật độ trên mỗi m2. Mỗi vị trí tính là `moi_diem` giây; bỏ trống thì tính theo % số vị trí."""
    nx, ny = round((RONG + 2 * LE) / O), round((DAI + 2 * LE) / O)
    h, _, _ = np.histogram2d(p[:, 1], p[:, 0], (ny, nx), ((-LE, DAI + LE), (-LE, RONG + LE)))
    h *= (100 / h.sum() if moi_diem is None else moi_diem) / O ** 2
    return cv2.GaussianBlur(h, (0, 0), sigma / O, borderType=cv2.BORDER_CONSTANT)


def giong_nhau(a, b):
    return {"phan_chung_%": round(float(np.minimum(a / a.sum(), b / b.sum()).sum()) * 100, 1),
            "tuong_quan": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 3)}


def xoay(p, nua, goc):
    """Đưa về phía sân của ván 1 (giống --doi-san ở bước 7)."""
    p = p.copy()
    m = nua != goc
    p[m] = [RONG, DAI] - p[m]
    return p


# Cùng kiểu màu với bước 7: nền sân xanh, lớp nhiệt trong suốt rồi xanh lam, lục, vàng, cam, đỏ
XANH_SAN, XANH_NGOAI = "#2f7449", "#17442a"
NHIET = LinearSegmentedColormap.from_list("nhiet", [
    (0.00, to_rgba("#2f7fd0", 0.00)), (0.02, to_rgba("#2f7fd0", 0.05)), (0.07, to_rgba("#2f86cc", 0.85)),
    (0.16, to_rgba("#17b3bd", 0.97)), (0.28, to_rgba("#2ecf72", 1.00)), (0.42, to_rgba("#93dc2b", 1.00)),
    (0.58, to_rgba("#f2d826", 1.00)), (0.74, to_rgba("#f58a14", 1.00)), (0.89, to_rgba("#e6420c", 1.00)),
    (1.00, to_rgba("#c41a00", 1.00))])


def ve(cac_o, tep, tieu_de, don_vi="Mật độ (% số vị trí / m²)", dinh=None, rong=None, dpi=150):
    """`dinh`: giá trị lớn nhất của thang màu; bỏ trống thì lấy theo dữ liệu."""
    mau = NHIET(np.linspace(0, 1, 256))
    thang_mau = ListedColormap(mau[:, :3] * mau[:, 3:] + np.array(to_rgb(XANH_SAN)) * (1 - mau[:, 3:]))
    fig, axs = plt.subplots(1, len(cac_o), figsize=(rong or 3.6 * len(cac_o) + 1, 7.4), layout="constrained",
                            sharey=True)
    muc = Normalize(0, dinh or max(m.max() for _, m in cac_o))
    for ax, (ten, m) in zip(axs, cac_o):
        ax.set_facecolor(XANH_NGOAI)
        ax.add_patch(plt.Rectangle((0, 0), RONG, DAI, color=XANH_SAN, lw=0, zorder=0))
        ax.imshow(m, extent=(-LE, RONG + LE, DAI + LE, -LE), cmap=NHIET, norm=muc, interpolation="bilinear", zorder=1)
        for (x1, y1), (x2, y2) in cac_vach_san():
            ax.plot([x1, x2], [y1, y2], color="white", lw=1.2, alpha=0.9, zorder=2)
        ax.plot([0, RONG], [LUOI, LUOI], color="white", lw=2.2, ls=(0, (4, 2)), zorder=2)
        ax.set(title=ten, xlabel="x (m)")
    axs[0].set_ylabel("y (m)")
    fig.colorbar(ScalarMappable(muc, thang_mau), ax=axs, shrink=0.6, label=don_vi)
    fig.suptitle(tieu_de)
    fig.savefig(tep, dpi=dpi)
    plt.close(fig)
    print(f"Đã lưu {tep}")


def phut_giay(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def ve_chuan(nhan, tu, den, tep, sigma, phut=10.0, lech=0.0, dinh=0.0):
    """Heatmap chỉ từ nhãn trong đoạn tu..den của video, cùng khổ và cùng ba ô với heatmap.png của bước 7.

    Nhãn chỉ có vị trí lúc đánh cầu, nên mật độ được nhân lên cho tổng thời gian mỗi người bằng `phut` phút.
    Trả về bản đồ của từng người và giá trị lớn nhất của thang màu.
    """
    t, b = nhan["t"] + lech, {}
    for ai in "AB":
        m = (t >= tu) & (t <= den) & (nhan["ai"] == ai)
        if not m.any():
            raise SystemExit(f"Không có nhãn nào của {TEN[ai]} từ {phut_giay(tu)} đến {phut_giay(den)}")
        b[ai] = ban_do(xoay(nhan["p"][m], nhan["nua"][m], NUA[1][ai]), sigma, phut * 60 / m.sum())
        print(f"Đoạn {phut_giay(tu)}–{phut_giay(den)}: {m.sum()} vị trí của {TEN[ai]}")
    dinh = max(dinh, *(m.max() for m in b.values()))
    ve([(TEN["A"], b["A"]), (TEN["B"], b["B"]), ("Cả hai", b["A"] + b["B"])], tep,
       f"Heatmap từ nhãn ShuttleSet, đoạn {phut_giay(tu)}–{phut_giay(den)} (nét đứt: lưới)",
       f"Thời gian, quy đổi về {phut:.3g} phút (giây/m²)", dinh, rong=12, dpi=160)
    return b, dinh


def so_10_phut(tm, nhom, nhan, lech, sigma, phut=10.0):
    """So heatmap.png của bước 7 với nhãn trong đúng khoảng thời gian mà bước 7 đã cộng."""
    with open(tm / "khung.csv", newline="", encoding="utf-8") as f:
        T = np.array([float(r["t"]) for r in csv.DictReader(f)])
    dt = float(np.median(np.diff(T)))
    T = T[:round(phut * 60 / dt)]           # giống bước 7: chỉ đếm các khung góc toàn sân
    co, doi, cua = len(T) * dt / 60, DOI_SAN + lech, {"A": [], "B": []}
    for nua, v in nhom.items():
        v = v[v[:, 0] <= T[-1]]
        for van, m in ((1, v[:, 0] < doi), (2, v[:, 0] >= doi)):
            ai = "A" if NUA[van]["A"] == nua else "B"
            cua[ai].append(v[m, 1:] if van == 1 else [RONG, DAI] - v[m, 1:])
    g = {ai: ban_do(np.concatenate(v), sigma, dt) for ai, v in cua.items()}
    chuan, dinh = ve_chuan(nhan, T[0], T[-1], tm / "heatmap_chuan_10_phut.png", sigma, co, lech,
                           max(m.max() for m in g.values()))
    ve([(f"{TEN[ai]}: {ten}", b[ai]) for ai in "AB" for ten, b in (("nhãn", chuan), ("nhóm", g))],
       tm / "so_sanh_10_phut.png",
       f"Cùng {co:.1f} phút góc toàn sân, từ {phut_giay(T[0])} đến {phut_giay(T[-1])} (nét đứt: lưới)",
       "Thời gian (giây/m²)", dinh)
    return {"tu": phut_giay(T[0]), "den": phut_giay(T[-1]), "phut_goc_toan_san": round(co, 2),
            **{TEN[ai]: giong_nhau(chuan[ai], g[ai]) for ai in "AB"}}


def tom_tat(d):
    if not len(d):
        return {"so_vi_tri": 0}
    return {"so_vi_tri": len(d), "trung_binh_m": round(float(d.mean()), 3),
            "trung_vi_m": round(float(np.median(d)), 3), "p90_m": round(float(np.percentile(d, 90)), 3),
            "trong_0.5m_%": round(100 * float((d <= 0.5).mean()), 1),
            "trong_1m_%": round(100 * float((d <= 1).mean()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ket_qua", nargs="?", help="thư mục có vi_tri.csv; bỏ trống thì chỉ vẽ heatmap từ nhãn")
    ap.add_argument("--tu", help="khi không có thư mục: chỉ lấy nhãn từ thời điểm này, ví dụ 7:30")
    ap.add_argument("--den", help="khi không có thư mục: chỉ lấy nhãn đến thời điểm này")
    ap.add_argument("--dinh", type=float, default=0.0,
                    help="khi không có thư mục: giá trị lớn nhất của thang màu, để dùng chung thang với heatmap khác")
    ap.add_argument("--lech", type=float, help="giờ video của nhóm trừ giờ của nhãn (giây); bỏ trống thì tự tìm")
    ap.add_argument("--sigma", type=float, default=0.3, help="độ làm mượt, mét")
    a = ap.parse_args()

    ds, bo = doc_nhan()
    nhan = {"t": np.array([r[0] for r in ds]), "ai": np.array([r[1] for r in ds]),
            "nua": np.array([r[2] for r in ds]), "danh": np.array([r[3] for r in ds]),
            "p": np.array([r[4:] for r in ds])}
    print(f"Nhãn: {len(ds)} vị trí (bỏ {bo} vị trí thiếu hoặc ghi nhầm người)")
    if not a.ket_qua:
        tu, den = giay(a.tu) if a.tu else nhan["t"].min(), giay(a.den) if a.den else nhan["t"].max()
        ve_chuan(nhan, tu, den, "heatmap_chuan.png", a.sigma, dinh=a.dinh)
        return

    tm = Path(a.ket_qua)
    if not (tm / "vi_tri.csv").is_file():
        raise SystemExit(f"Không thấy {tm / 'vi_tri.csv'}: cần chạy chay_tat_ca.py trước")
    nhom = doc_nhom(tm)
    lech, ro = (a.lech, None) if a.lech is not None else tim_lech(nhom, nhan)
    dau, cuoi = min(v[0, 0] for v in nhom.values()), max(v[-1, 0] for v in nhom.values())
    trong = (nhan["t"] + lech >= dau) & (nhan["t"] + lech <= cuoi)
    if not trong.any():
        raise SystemExit("Không có nhãn nào nằm trong khoảng thời gian của vi_tri.csv: kiểm tra lại --lech")
    nhan = {k: v[trong] for k, v in nhan.items()}
    print(f"Độ lệch giờ: {lech:+.2f} giây; {len(nhan['t'])} nhãn nằm trong đoạn video đã xử lý")

    q = np.full_like(nhan["p"], np.nan)
    for nua, v in nhom.items():
        m = nhan["nua"] == nua
        q[m] = lay_tai(v, nhan["t"][m] + lech)
    co = ~np.isnan(q[:, 0])
    if not co.any():
        raise SystemExit("Không ghép được vị trí nào với nhãn: kiểm tra lại --lech")
    e = q - nhan["p"]
    d = np.linalg.norm(e, axis=1)
    kq = {"lech_gio_s": round(lech, 2), "nhan_trong_doan": len(co), "ghep_duoc_%": round(100 * float(co.mean()), 1),
          "tat_ca": tom_tat(d[co]),
          "lech_he_thong_m": {"x": round(float(e[co, 0].mean()), 3), "y": round(float(e[co, 1].mean()), 3)},
          "nua_san_xa": tom_tat(d[co & (nhan["nua"] == "xa")]),
          "nua_san_gan": tom_tat(d[co & (nhan["nua"] == "gan")]),
          "nguoi_danh_cau": tom_tat(d[co & nhan["danh"]]),
          "nguoi_cho_cau": tom_tat(d[co & ~nhan["danh"]])}

    # Góc sân nhóm bấm so với góc sân của ShuttleSet, quy về ảnh rộng 1280
    if (tm / "goc_0.png").is_file() and (tm / "san.json").is_file():
        anh = cv2.imread(str(tm / "goc_0.png"))
        g = np.array(json.loads((tm / "san.json").read_text(encoding="utf-8"))[0]["goc"]) * 1280 / anh.shape[1]
        kq["lech_goc_san_px"] = [round(float(v), 1) for v in np.linalg.norm(g - GOC_NHAN, axis=1)]

    o = []
    for ai in "AB":
        m = co & (nhan["ai"] == ai)
        if not m.any():
            continue
        cap = [ban_do(xoay(p[m], nhan["nua"][m], NUA[1][ai]), a.sigma) for p in (nhan["p"], q)]
        kq[TEN[ai]] = {**tom_tat(d[m]), "heatmap": giong_nhau(*cap)}
        o += [(f"{TEN[ai]}: nhãn", cap[0]), (f"{TEN[ai]}: nhóm", cap[1])]
    ve(o, tm / "so_sanh_heatmap.png",
       f"Cùng {int(co.sum())} vị trí tại lúc đánh cầu, sai số trung vị {np.median(d[co]):.2f} m (nét đứt: lưới)")

    if (tm / "khung.csv").is_file():
        kq["heatmap_10_phut"] = so_10_phut(tm, nhom, nhan, lech, a.sigma)

    with open(tm / "sai_so_tung_vi_tri.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_video", "nguoi", "nua", "dang_danh", "x_nhan", "y_nhan", "x_nhom", "y_nhom", "sai_so_m"])
        for i in np.flatnonzero(co):
            w.writerow([round(nhan["t"][i] + lech, 2), TEN[nhan["ai"][i]], nhan["nua"][i], int(nhan["danh"][i]),
                        *(round(float(v), 3) for v in (*nhan["p"][i], *q[i], d[i]))])
    (tm / "so_sanh.json").write_text(json.dumps(kq, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(kq, indent=1, ensure_ascii=False))
    if (ro is not None and ro < 1.3) or kq["tat_ca"]["trong_1m_%"] < 50:
        print("CẢNH BÁO: kết quả không khớp rõ với nhãn. Kiểm tra: đúng trận chưa, video có bị cắt bỏ đoạn giữa "
              "không (cần video liền mạch), góc sân bấm đúng chưa. Chưa nên dùng các số này trong báo cáo.")
    t = nhan["t"] + lech
    if kq["ghep_duoc_%"] < 90 or t.min() - dau > 120 or cuoi - t.max() > 120:
        print("LƯU Ý: một phần video không ghép được với nhãn. Bình thường nếu phần đó là khởi động hoặc sau trận, "
              "hoặc nếu bước 3 bỏ sót người; nếu video đã bị cắt bỏ đoạn giữa thì hãy dùng video liền mạch.")


if __name__ == "__main__":
    main()
