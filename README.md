# Heatmap vùng hoạt động của vận động viên cầu lông

Từ video truyền hình một trận đánh đơn, chương trình tìm bàn chân của từng vận động viên, đổi sang tọa độ thật trên sân (mét) rồi cộng dồn trong 10 phút để vẽ heatmap.

Bàn chân được tìm bằng **FootNet**, một mạng CNN nhỏ do nhóm tự gán nhãn và huấn luyện từ đầu. Dự án không dùng Mediapipe, YOLO hay trọng số huấn luyện sẵn.

![Heatmap trận Momota – Lee Chong Wei](hinh/heatmap.png)

*Kento Momota – Lee Chong Wei, chung kết Malaysia Open 2018, thống kê trên 9,8 phút góc toàn sân.*

- **Video demo (1 phút 30 giây):** [demo/demo.mp4](demo/demo.mp4)
- **Báo cáo:** [ĐIỀN: link báo cáo]
- **Model đã huấn luyện:** [du_lieu/footnet.pt](du_lieu/footnet.pt) (1,9 MB)

## Phương pháp

![Sơ đồ các bước xử lý](hinh/sodo.png)

1. **Chọn góc sân:** bấm 4 góc ngoài cùng của sân để tính homography từ ảnh sang sân 6,10 × 13,40 m.
2. **Lọc cảnh:** lấy 10 khung hình mỗi giây, chỉ giữ góc toàn sân, bỏ cận cảnh và chiếu lại.
3. **Tìm người:** trừ nền trung vị, rồi cắt một ảnh 128 × 128 quanh chân mỗi người. Khi hai người chồng lên nhau trong khung hình, hàng bàn chân của người ở xa được tính từ đỉnh đầu và chiều cao đo ngay trước đó, để ảnh cắt vẫn có bàn chân.
4. **FootNet:** tìm vị trí hai bàn chân trong ảnh cắt (478.770 tham số). Mạng chạy trên ảnh cắt và ảnh lật gương của nó rồi lấy trung bình. Bàn chân có độ tin cậy dưới 0,88 được coi là bị che.
5. **Đổi ra mét:** đổi từng bàn chân sang tọa độ sân, nội suy lúc bàn chân bị che không quá 1,5 giây, lấy trung điểm, bỏ điểm lạc và làm mượt.
6. **Heatmap:** cộng dồn thời gian ở từng vị trí. Khi hai người đổi sân, tọa độ được xoay 180° để luôn cộng đúng người.

![Một khung hình của video demo](hinh/demo.png)

*Chấm cam và xanh là bàn chân do FootNet tìm được; bàn chân bị che thì không có chấm. Góc phải là sân nhìn từ trên xuống, có vị trí hiện tại của hai người và heatmap cộng dồn từ đầu đoạn demo.*

## Cài đặt

Cần Python 3.9 trở lên và máy có màn hình, vì bước chọn góc sân mở một cửa sổ để bấm chuột. Không bắt buộc có GPU.

```bash
git clone [ĐIỀN: link repo]
cd [ĐIỀN: tên repo]
pip install -r requirements.txt
```

## Chạy với model có sẵn

Video trận đấu không nằm trong repo. Chép video vào thư mục này rồi chạy:

```bash
python chay_tat_ca.py tran.mp4 --tai 1:05 --ten-xa "Người A" --ten-gan "Người B"
```

Khi cửa sổ hiện ra, bấm lần lượt 4 góc ngoài cùng của sân (xa trái, xa phải, gần phải, gần trái), rồi 2 điểm kiểm tra là giao của vạch giữa với hai vạch giao cầu ngắn. Nhấn `Enter` để lưu, `z` để bỏ điểm vừa bấm, `q` để thoát. Nếu sai số in ra lớn hơn 20 cm thì nên bấm lại bằng `--chon-lai-goc`.

| Tham số | Ý nghĩa |
|---|---|
| `--tai 1:05` | Thời điểm thấy rõ toàn sân để bấm góc. Bắt buộc ở lần chạy đầu |
| `--ten-xa`, `--ten-gan` | Tên người ban đầu ở nửa sân xa và gần camera |
| `--doi-san 7:35` | Các thời điểm hai người đổi sân, cách nhau bằng dấu cách |
| `--tu`, `--den` | Chỉ dùng một đoạn của video |
| `--demo 2:00 3:30` | Xuất thêm video demo cho đoạn này, có heatmap thời gian thực ở góc phải |
| `--phut 10` | Số phút thống kê, mặc định là 10 |
| `--chon-lai-goc` | Bấm lại góc sân thay vì dùng góc đã lưu (cần kèm `--tai`) |

Mọi mốc thời gian tính theo video đưa vào. Kết quả nằm trong `ket_qua_<tên video>/`, có thêm `_<tu>_<den>` nếu dùng hai tham số đó:

| Tệp | Nội dung |
|---|---|
| `heatmap.png` | Heatmap của từng người và của cả hai |
| `thong_ke.json` | Độ phủ và tỉ lệ thời gian gần lưới, giữa sân, cuối sân |
| `vi_tri.csv` | Vị trí trên sân (mét) và pixel hai bàn chân ở từng khung hình |
| `demo.mp4` | Video demo, nếu có `--demo` |

### Tạo lại kết quả trong báo cáo

```bash
python chay_tat_ca.py LEE_Mo.mp4 --tai 0:05 --ten-xa "Momota" --ten-gan "LEE C.W" --doi-san 7:35 --demo 2:00 3:30
```

`LEE_Mo.mp4` là video trận Momota – Lee Chong Wei dài 9 phút 58 giây, nhóm đã cắt phần lớn cảnh thừa: [ĐIỀN: link video].

## Dữ liệu

| Trận (chung kết đơn nam) | Dùng để |
|---|---|
| Chen Long – Lee Chong Wei, Vô địch thế giới 2015 | Huấn luyện và đánh giá FootNet: 800 ảnh |
| Kento Momota – Lee Chong Wei, Malaysia Open 2018 | Huấn luyện và đánh giá FootNet: 400 ảnh; heatmap kết quả và demo |
| Kento Momota – Chou Tien Chen, Korea Open 2019 ([video](https://www.youtube.com/watch?v=eugfCRwSBJo)) | Kiểm tra độc lập, không có ảnh nào trong dữ liệu huấn luyện |

Nhóm gán nhãn trên Roboflow, mỗi ảnh hai điểm ở giữa đế giày. Có 1.197 ảnh được dùng: 814 train, 179 val, 204 test, chia theo khối thời gian 20 giây để ảnh gần giống nhau không rơi vào hai tập khác nhau.

Ảnh và nhãn không nằm trong repo: [ĐIỀN: link dữ liệu, hoặc xóa dòng này].

## Kết quả

**FootNet trên 204 ảnh test** (cùng video với ảnh huấn luyện)

| Chỉ số | Giá trị |
|---|---|
| Sai số trung bình trên ảnh 128 × 128 | 2,12 pixel |
| Sai số vị trí trên sân, trung bình / trung vị | 9,1 cm / 4,1 cm |
| Sai số trung bình ở nửa sân gần / xa | 8,0 cm / 10,2 cm |

**Kiểm tra độc lập với nhãn [ShuttleSet](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet)**, trận Momota – Chou Tien Chen, 1.330 vị trí lúc đánh cầu

| Chỉ số | Giá trị |
|---|---|
| Sai số vị trí, trung bình / trung vị | 0,548 m / 0,509 m |
| Tỉ lệ vị trí lệch không quá 1 m | 94,7% |
| Tương quan giữa hai heatmap, Momota / Chou Tien Chen | 0,942 / 0,938 |
| Phần chung của hai heatmap, Momota / Chou Tien Chen | 82,7% / 81,2% |

![So sánh heatmap từ nhãn ShuttleSet và từ hệ thống](hinh/so_sanh_shuttleset.png)

**Thời gian theo khoảng cách đến lưới**, trận Momota – Lee Chong Wei

| Vận động viên | Độ phủ | Gần lưới (< 1,98 m) | Giữa sân | Cuối sân (≥ 4,34 m) |
|---|---|---|---|---|
| Kento Momota | 98,3% | 1,7% | 62,2% | 36,1% |
| Lee Chong Wei | 99,3% | 2,2% | 73,2% | 24,6% |

Độ phủ là tỉ lệ khung hình góc toàn sân mà hệ thống có vị trí của người đó, tính cả lúc nội suy vì bàn chân bị che.

Các số so sánh với ShuttleSet ở trên đo bằng bản code trước khi thêm phần xử lý bàn chân bị che, nên chạy lại bằng code hiện tại có thể ra số hơi khác. Để chạy lại, lưu video của trận thành `momota_chen.mp4` rồi chạy:

```bash
python chay_tat_ca.py momota_chen.mp4 --tai 7:38 --tu 7:30 --den 45:00 --demo 20:05 20:34 --doi-san 34:00 --ten-xa "Momota" --ten-gan "Chou Tien Chen"
python so_sanh_shuttleset.py ket_qua_momota_chen_7p30_45p00
```

## Huấn luyện lại từ đầu

> Bước 5 ghi đè `du_lieu/footnet.pt`. Hãy sao lưu model có sẵn trước khi chạy.

```bash
python b1_chon_goc_san.py tran_1.mp4 --tai 1:05          # bấm góc sân
python b2_loc_canh.py tran_1.mp4                         # giữ khung hình góc toàn sân
python b3_tim_nguoi.py tran_1.mp4 --so-anh 800           # tìm người, cắt ảnh vào du_lieu/crops
python them_tran.py tran_2.mp4 --tai 0:40 --so-anh 400   # tùy chọn: thêm ảnh từ trận khác
```

Tải ảnh trong `du_lieu/crops` lên Roboflow, gán 2 điểm bàn chân cho mỗi ảnh và xuất dạng COCO Keypoint, không bật Augmentation. Sau đó:

```bash
python b4_tu_roboflow.py tep_xuat.zip                    # tạo du_lieu/nhan.csv
python b5_huan_luyen.py --epoch 60                       # huấn luyện, đánh giá, lưu footnet.pt
```

Hai lệnh cuối chạy được trên Google Colab bằng `huan_luyen_colab.ipynb`, cách làm ghi ở đầu notebook.

## Cấu trúc thư mục

```text
├── chay_tat_ca.py            chạy toàn bộ quy trình trên một video
├── b1_chon_goc_san.py        chọn góc sân, tính homography
├── b2_loc_canh.py            lọc khung hình góc toàn sân
├── b3_tim_nguoi.py           trừ nền, tìm người, cắt ảnh
├── b4_tu_roboflow.py         chuyển nhãn từ Roboflow
├── b5_huan_luyen.py          huấn luyện và đánh giá FootNet
├── b6_chay.py                tìm bàn chân, đổi ra mét, xuất video demo
├── b7_heatmap.py             thống kê và vẽ heatmap
├── them_tran.py              thêm ảnh huấn luyện từ trận khác
├── mo_hinh.py                kiến trúc FootNet
├── chung.py                  hàm dùng chung: homography, đọc video, làm sạch quỹ đạo
├── so_sanh_shuttleset.py     so sánh với nhãn ShuttleSet
├── shuttleset_momota/        nhãn ShuttleSet của trận Momota – Chou Tien Chen
├── huan_luyen_colab.ipynb    notebook huấn luyện trên Colab
├── du_lieu/footnet.pt        model đã huấn luyện
├── demo/demo.mp4             video demo
└── hinh/                     hình dùng trong README
```

## Hạn chế

- Heatmap kết quả thống kê trên 9,8 phút, thiếu khoảng 15 giây so với 10 phút.
- Trên sân mà model chưa từng học, sai số trung bình khoảng 0,55 m so với nhãn ShuttleSet.
- Bàn chân bị đối thủ hoặc chân kia che thì vị trí chỉ là ước lượng. Che giả lập ở nửa sân xa của trận Momota – Lee Chong Wei cho thấy vị trí nội suy lệch trung bình khoảng 0,13 m. Che quá 1,5 giây thì khung hình đó không được tính.
- Lúc bật nhảy, bàn chân rời mặt sân nên homography không còn đúng. Chương trình chỉ sửa được một phần.
- Phải bấm góc sân và nhập thời điểm đổi sân bằng tay. Chưa hỗ trợ đánh đôi và camera lia hoặc zoom liên tục.

## Thành viên

[ĐIỀN: môn học, giảng viên, số nhóm]

| Họ tên | MSSV | Công việc |
|---|---|---|
| [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |
| [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |
| [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |
| [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |

## Nguồn sử dụng

- Thư viện: OpenCV, NumPy, Matplotlib, PyTorch.
- Nhãn đối chiếu: W.-Y. Wang, Y.-C. Huang, T.-U. Ik, W.-C. Peng, "ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis", [arXiv:2306.04948](https://arxiv.org/abs/2306.04948), 2023. Giấy phép MIT, xem [shuttleset_momota/LICENSE](shuttleset_momota/LICENSE).
- Video và hình ảnh trận đấu thuộc về đơn vị phát sóng, chỉ dùng cho mục đích học tập.
