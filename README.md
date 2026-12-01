# Phân loại lỗi hạt cà phê nhân và xếp hạng chất lượng lô hàng

Đề tài cuối kỳ học phần **Thị giác máy tính (CSE3062)**. Sinh viên: Lê Văn Thành Long. GVHD: Bùi Huy Kiên.

Hệ thống kết hợp **xử lý ảnh số (DIP)** để tách từng hạt và **CNN** để phân loại
lỗi từng hạt, nhằm thay thế khâu nhặt và đếm hạt lỗi thủ công khi kiểm tra mẫu
cà phê nhân Robusta.

```mermaid
flowchart LR
    A[Ảnh mẫu<br/>hộp đèn, nền trắng] --> B[Tiền xử lý<br/>cân bằng trắng, Gaussian]
    B --> C[Phân đoạn<br/>max S, 255-V + Otsu<br/>mở/đóng, lấp lỗ]
    C --> D[Tách hạt dính<br/>distance transform<br/>+ watershed]
    D --> E[Cắt từng hạt<br/>khung theo kích thước<br/>hạt điển hình]
    E --> F[CNN MobileNetV3<br/>6 lớp]
    F --> G[Đếm, % lỗi<br/>báo cáo mẫu]
```

## Lớp hạt

| Chỉ số | Lớp | Tiếng Việt |
|---|---|---|
| 0 | `good` | Hạt tốt |
| 1 | `black` | Hạt đen |
| 2 | `brown_sour` | Hạt nâu / chua |
| 3 | `broken` | Hạt vỡ, mảnh |
| 4 | `insect_damaged` | Hạt sâu đục |
| 5 | `moldy` | Hạt mốc, lên men |

## Tiến độ theo lộ trình

| Tuần | Nội dung | Trạng thái |
|---|---|---|
| 1 | Module tách hạt (DIP), script tách hàng loạt, quy ước chụp ảnh | ✅ Code xong; còn chụp 300–500 ảnh thật |
| 2 | Gán nhãn (Label Studio), chia tập, huấn luyện CNN, 2 baseline, đánh giá | ✅ Code xong; chạy khi có ảnh đã gán nhãn |
| 3 | Tinh chỉnh, đánh giá, app Streamlit, đóng gói | ⏳ |
| 4 | Báo cáo, slide, demo | ⏳ |

Toàn bộ pipeline tuần 1–2 đã chạy thử đầu-cuối trên **ảnh tổng hợp**
(`scripts/00_make_synthetic.py`). Kết quả trên ảnh tổng hợp chỉ để kiểm tra
code, **không dùng trong báo cáo**.

## Cài đặt

Yêu cầu Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows  (Linux/macOS: source .venv/bin/activate)
# PyTorch bản CPU (laptop không GPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q                    # kiểm thử nhanh
```

## Quy trình chạy (tuần 1–2)

```bash
# 1. Tách hạt toàn bộ ảnh trong data/raw -> data/crops + data/manifest.csv
python scripts/01_segment.py --overlay

# 2. Tạo task Label Studio (mỗi hạt đã có sẵn hộp nhãn "good")
python scripts/02_labelstudio_export.py --mode regions
#    -> gán nhãn theo docs/huong-dan-gan-nhan.md, export JSON

# 3. Đọc nhãn -> data/labels.csv + data/gt_boxes.csv
python scripts/03_labelstudio_import.py --export labelstudio/export.json

# 4. Chia train/val/test 70/15/15 theo ảnh (test chỉ ảnh tự chụp)
python scripts/04_split.py

# 5. Baseline 1: đặc trưng thủ công + SVM
python scripts/05_baseline_svm.py

# 6. Phương án đề xuất: CNN (thêm --public nếu có USK-Coffee để pretrain)
python scripts/06_train_cnn.py
python scripts/06_train_cnn.py --arch resnet18      # so sánh backbone (tùy chọn)

# 7. Baseline 2: YOLOv8n
python scripts/07_baseline_yolo.py prepare
python scripts/07_baseline_yolo.py train            # --device 0 nếu có GPU

# 8. Đánh giá đầu-cuối và so sánh 3 phương án trên tập test
python scripts/08_evaluate.py --methods svm cnn yolo
```

Kết quả nằm trong `reports/`:

| File | Nội dung |
|---|---|
| `comparison_test.md` | Bảng so sánh 3 phương án (F1 từng lớp, F1 macro, đếm hạt, thời gian/ảnh) |
| `e2e_<method>_test_confusion.png` | Confusion matrix đầu-cuối (có cột *missed* = hạt bị bỏ sót) |
| `qualitative/<method>/` | Ảnh minh họa kết quả cho mục 5.1 của báo cáo |
| `cnn_<arch>_curves.png` | Đường loss / F1 khi huấn luyện |
| `cnn_<arch>_test_errors.csv` | Danh sách hạt CNN phân loại sai để phân tích lỗi |
| `split_summary.csv` | Số hạt mỗi lớp trong từng tập |

Thử pipeline khi chưa có ảnh thật:

```bash
python scripts/00_make_synthetic.py images --n 60
python scripts/01_segment.py --overlay
python scripts/00_make_synthetic.py ls-export
python scripts/03_labelstudio_import.py --export data/synthetic_gt/ls_export.json
python scripts/04_split.py && python scripts/05_baseline_svm.py
python scripts/08_evaluate.py --methods svm
```

Xóa `data/raw/syn*`, `data/*.csv` và `data/crops/` trước khi chạy với ảnh thật.

## Cấu trúc thư mục

```
configs/default.yaml        Toàn bộ tham số (DIP, chia tập, CNN, SVM, YOLO)
src/coffeecv/
  preprocess.py             Resize, cân bằng trắng (gray-world / white-patch), Gaussian
  segment.py                Otsu trên max(S, 255-V), hình thái học, watershed, cắt hạt
  features.py               Đặc trưng màu (HSV, Lab), hình dạng, kết cấu (LBP, GLCM)
  cnn.py                    MobileNetV3 / ResNet18, augmentation, bộ phân loại suy luận
  predictors.py             Giao diện dự đoán đầu-cuối chung cho CNN, SVM, YOLO
  data.py                   Manifest, nhãn, chia tập theo ảnh
  metrics.py                F1, confusion matrix, đếm hạt, IoU
  synthetic.py              Sinh ảnh tổng hợp để kiểm thử
scripts/00..09              Các bước của pipeline (chạy theo thứ tự)
labelstudio/                Cấu hình giao diện gán nhãn
docs/huong-dan-gan-nhan.md  Hướng dẫn gán nhãn
tests/                      Kiểm thử tự động
```

## Các quyết định thiết kế chính

- **Kênh tiền cảnh `max(S, 255 − V)`**: nền trắng có S thấp và V cao; hạt
  xanh/nâu có S cao, hạt đen có V thấp. Gộp thành một kênh cho phép dùng Otsu tự
  động, không cần chỉnh ngưỡng theo từng lô ảnh.
- **Lấp lỗ sau hình thái học**: lỗ sâu đục không được làm thủng mặt nạ hạt.
- **Watershed chỉ áp dụng cho vùng lớn hơn ~1,6 lần hạt điển hình**: tránh chia
  nhỏ hạt đơn; marker là cực đại cục bộ của distance transform, khoảng cách tối
  thiểu tỉ lệ với bán kính hạt điển hình.
- **Khung cắt tỉ lệ với hạt điển hình của ảnh**, không co giãn từng hạt về cùng
  kích thước: hạt vỡ vẫn nhỏ hơn hạt nguyên trong ảnh đưa vào CNN, nên CNN giữ
  được dấu hiệu kích thước của lớp `broken` (có test kiểm tra).
- **Chia tập theo ảnh** (không theo hạt) và theo từng session thiết bị/ánh
  sáng: tránh rò rỉ điều kiện chụp giữa train và test. Tập test chỉ gồm ảnh tự chụp.
- **Gán nhãn theo vùng có sẵn hộp từ DIP**: người gán nhãn chủ yếu đổi nhãn hạt
  lỗi; hộp được sửa trở thành ground truth cho đánh giá đếm hạt và cho YOLO, nên
  không phải gán nhãn hai lần.
- **USK-Coffee chỉ dùng pretrain nhị phân good/defect**: bộ dữ liệu này là
  Arabica với 4 lớp defect/longberry/peaberry/premium, không phân biệt loại lỗi
  nên không ánh xạ được sang 6 lớp của đề tài.
- **Đánh giá đầu-cuối**: hạt bị bỏ sót được tính là dự đoán sai, nên F1 phản
  ánh cả lỗi tách hạt và lỗi phân loại; so sánh công bằng với YOLO.

## Ghi chú

- Ảnh và mô hình không đưa lên git (xem `data/README.md`).
- Quy đổi kết quả theo TCVN 4193 và xếp hạng lô sẽ làm ở tuần 3, cùng ứng dụng Streamlit.
