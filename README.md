# Phân loại lỗi hạt cà phê nhân và xếp hạng chất lượng lô hàng

Đề tài cuối kỳ học phần **Thị giác máy tính (CSE3062)**. Sinh viên: Lê Văn Thành Long. GVHD: Bùi Huy Kiên.

Hệ thống kết hợp **xử lý ảnh số (DIP)** để tách từng hạt và **CNN** để phân loại
lỗi từng hạt, nhằm thay thế khâu nhặt và đếm hạt lỗi thủ công khi kiểm tra mẫu
cà phê nhân.

```mermaid
flowchart LR
    A[Ảnh khay<br/>nhiều hạt, nền trắng] --> B[Tiền xử lý<br/>cân bằng trắng, Gaussian]
    B --> C[Phân đoạn<br/>max S, 255-V<br/>ngưỡng Otsu nới lỏng<br/>mở/đóng, lấp lỗ]
    C --> D[Tách hạt dính<br/>distance transform<br/>+ watershed]
    D --> E[Cắt từng hạt<br/>khung theo hạt<br/>điển hình]
    E --> F[CNN MobileNetV3<br/>7 lớp]
    F --> G[Đếm, % lỗi<br/>báo cáo mẫu]
```

## Dữ liệu

Theo hướng dẫn của giảng viên, đề tài dùng dữ liệu công khai (không tự chụp):

| Bộ | Dùng cho | Ghi chú |
|---|---|---|
| Coffee Green Bean with 17 Defects (Arwatchananukul et al., 2024) | 6 lớp lỗi | 979 ảnh, mỗi ảnh 1 hạt |
| USK-Coffee (Febriana et al., 2022) | lớp hạt tốt (`premium`) | 8.000 ảnh, mỗi ảnh 1 hạt |

Cách tải và đặt thư mục: xem [`data/README.md`](data/README.md).

| Chỉ số | Lớp | Gộp từ (Kaggle 17 lỗi / USK) |
|---|---|---|
| 0 | `good` – hạt tốt | USK `premium` |
| 1 | `black` – hạt đen | Full Black, Partial Black |
| 2 | `brown_sour` – nâu/chua | Full Sour, Partial Sour |
| 3 | `broken` – vỡ | Broken, Cut |
| 4 | `insect_damaged` – sâu đục | Severe / Slight Insect Damage |
| 5 | `moldy` – mốc | Fungus Damage |
| 6 | `other_defect` – lỗi khác | Dry Cherry, Fade, Floater, Husk, Immature, Parchment, Shell, Withered |

## Cài đặt (Windows)

Cần Python 3.10 trở lên. Trong terminal (cmd) tại thư mục dự án:

```bat
setup.bat
```

Script tạo `.venv`, cài PyTorch bản CPU cùng các thư viện, rồi chạy kiểm thử.
Kiểm tra toàn bộ pipeline trên dữ liệu giả lập (ghi vào thư mục `smoke\`,
không đụng tới `data\`):

```bat
smoke_test.bat
```

## Quy trình chạy

```bash
python scripts/01_import_public.py      # 1. Nhập dữ liệu: tách nền (DIP), chuẩn hóa kích thước, 7 lớp
python scripts/02_split.py              # 2. Chia train/val/test 70/15/15, phân tầng theo nguồn và lớp
python scripts/03_make_trays.py         # 3. Ghép khay 20–45 hạt trên nền trắng (có hạt dính nhau)
python scripts/04_tray_crops.py         # 4. Tách hạt từ khay bằng chuỗi DIP, gán nhãn tự động
python scripts/05_baseline_svm.py       # 5. Baseline 1: đặc trưng thủ công + SVM
python scripts/06_train_cnn.py          # 6. Đề xuất: CNN MobileNetV3 (transfer learning)
python scripts/07_baseline_yolo.py prepare
python scripts/07_baseline_yolo.py train          # 7. Baseline 2: YOLOv8n trên ảnh khay
python scripts/08_evaluate.py --methods svm cnn yolo   # 8. Đánh giá đầu-cuối trên khay test
```

Sau bước 1, mở `data/overlays/` để kiểm tra tách nền (viền đỏ = mặt nạ hạt).

Kết quả nằm trong `reports/`:

| File | Nội dung |
|---|---|
| `comparison_test.md` | Bảng so sánh 3 phương án (F1 từng lớp, F1 macro, đếm hạt, thời gian/ảnh) |
| `e2e_<method>_test_confusion.png` | Confusion matrix đầu-cuối (cột *missed* = hạt bị bỏ sót) |
| `qualitative/<method>/` | Ảnh minh họa kết quả trên khay (mục 5.1 báo cáo) |
| `svm_test_*`, `cnn_<arch>_test_*` | Kết quả phân loại từng hạt |
| `cnn_<arch>_curves.png` | Đường loss / F1 khi huấn luyện |
| `cnn_<arch>_test_errors.csv` | Danh sách hạt CNN phân loại sai, để phân tích lỗi |
| `tray_segmentation.csv` | Kết quả tách hạt từng khay (số hạt thật / tách được / ghép được) |

## Cấu trúc thư mục

```
configs/default.yaml        Toàn bộ tham số (dữ liệu, DIP, chia tập, CNN, SVM, YOLO)
configs/smoke.yaml          Cấu hình chạy thử (kế thừa default, ghi vào smoke/)
src/coffeecv/
  preprocess.py             Resize, cân bằng trắng (gray-world / white-patch), Gaussian
  segment.py                Điểm tiền cảnh (nền trắng / nền ước lượng từ viền), Otsu nới lỏng,
                            hình thái học, watershed, cắt hạt
  public_data.py            Nhập dữ liệu công khai: tách nền, cutout, chuẩn hóa kích thước
  trays.py                  Ghép khay nhiều hạt từ cutout
  features.py               Đặc trưng màu (HSV, Lab), hình dạng, kết cấu (LBP, GLCM)
  cnn.py                    MobileNetV3 / ResNet18, augmentation, bộ phân loại suy luận
  predictors.py             Giao diện dự đoán đầu-cuối chung cho CNN, SVM, YOLO
  data.py                   Manifest, nhãn, chia tập
  metrics.py                F1, confusion matrix, đếm hạt, IoU
  synthetic.py              Sinh ảnh tổng hợp để kiểm thử
scripts/00..09              Các bước của pipeline
scripts/photos_*            (Tùy chọn) luồng ảnh tự chụp + Label Studio
tests/                      Kiểm thử tự động (python -m pytest -q)
```

## Các quyết định thiết kế chính

- **Tách nền thay cho nền gốc.** Hai bộ dữ liệu chụp với nền và máy ảnh khác
  nhau. Nếu đưa nguyên ảnh vào, mô hình có thể đoán lớp theo nền (mọi hạt tốt
  đều từ USK). DIP tách hạt bằng khoảng cách màu Lab tới màu nền (ước lượng từ
  viền ảnh, Otsu), rồi dán hạt lên nền trắng chung.
- **Chuẩn hóa kích thước theo từng bộ.** Mỗi bộ được co giãn sao cho đường kính
  hạt trung vị bằng 80 px. Trong cùng một bộ, hạt vỡ vẫn nhỏ hơn hạt nguyên,
  nên dấu hiệu kích thước của lớp `broken` được giữ.
- **Cân bằng độ phân giải hiệu dụng giữa hai bộ.** Hạt tốt (USK, ảnh 256 px)
  và hạt lỗi (Kaggle, ảnh 500 px) có độ nét khác nhau; nếu giữ nguyên, mô hình
  có thể học "độ nét" thay vì đặc điểm hạt. Mọi hạt được thu về cùng độ phân
  giải thấp nhất rồi mới đưa về kích thước chuẩn. Trên ảnh mẫu, chênh lệch độ
  nét (phương sai Laplacian) giảm từ 325 so với 248 xuống 237 so với 248.
- **Khay ghép để đánh giá đúng bài toán.** Dữ liệu công khai mỗi ảnh một hạt,
  còn bài toán thật là một khay nhiều hạt. Khay ghép từ hạt của đúng tập đó
  (không rò rỉ giữa các tập) cho phép đánh giá cả tách hạt, đếm và phân loại,
  và làm dữ liệu cho YOLO.
- **Train giống hệt cách chạy.** CNN/SVM học trên ảnh hạt cắt từ khay train qua
  đúng chuỗi DIP lúc suy luận. Khi thử học trên ảnh cắt thẳng từ ảnh gốc, F1
  đầu-cuối của SVM trên dữ liệu giả lập chỉ còn 0,53 dù F1 từng hạt là 0,99, vì
  ảnh lúc train và lúc chạy lệch nhau về độ nét và viền mặt nạ.
- **Ngưỡng Otsu nới lỏng** (`otsu_relax: 0.6`). Khay có nhiều hạt sẫm màu kéo
  ngưỡng Otsu lên, làm mất hạt nhạt màu (Fade, Immature). Ngưỡng được hạ về phía
  mức nền.
- **Watershed** chỉ áp dụng cho vùng lớn hơn khoảng 1,6 lần hạt điển hình; marker
  là cực đại cục bộ của distance transform.
- **Chia tập phân tầng theo (nguồn, lớp)**, cố định seed. Lớp hiếm (`moldy`)
  vẫn có mặt ở cả 3 tập. CV của SVM nhóm theo hạt gốc (một hạt nằm ở nhiều khay).
- **Đánh giá đầu-cuối:** hạt bị bỏ sót được tính là dự đoán sai, nên F1 phản
  ánh cả lỗi tách hạt và lỗi phân loại; so sánh công bằng với YOLO.

## Hạn chế cần nêu trong báo cáo

- Hạt tốt (USK, Indonesia) và hạt lỗi (Kaggle, Thái Lan) đến từ hai nguồn; tách
  nền giảm nhưng không loại hết khác biệt về màu do máy ảnh và ánh sáng.
- Khay là ảnh ghép: không có bóng đổ hay hạt chồng lên nhau như ảnh chụp thật.
- Độ phóng to trong bộ Kaggle không đồng đều giữa các ảnh (hạt chiếm 7–37% khung),
  nên kích thước tuyệt đối của hạt không đáng tin; lớp `broken` chủ yếu dựa vào hình dạng.
- Cả hai bộ là Arabica, trong khi Việt Nam chủ yếu là Robusta.
