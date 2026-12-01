# Hướng dẫn gán nhãn bằng Label Studio (luồng ảnh tự chụp – tùy chọn)

> Luồng chính của đề tài dùng dữ liệu công khai đã có nhãn, **không cần** gán nhãn.
> Tài liệu này chỉ dùng khi muốn bổ sung ảnh khay tự chụp (`scripts/photos_*`).

## 1. Cài đặt và khởi động

Nên cài Label Studio trong một môi trường riêng để tránh xung đột thư viện.

```bash
python -m venv .venv-ls
.venv-ls\Scripts\activate            # Windows  (Linux/macOS: source .venv-ls/bin/activate)
pip install label-studio

# Cho phép Label Studio đọc ảnh trực tiếp từ thư mục dự án
set LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
set LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=D:\duong\dan\toi\coffee-bean-defect
label-studio start
```

(Trên Linux/macOS thay `set` bằng `export`.)

## 2. Tạo project

1. Chạy tách hạt: `python scripts/photos_01_segment.py --overlay`
2. Tạo task: `python scripts/photos_02_labelstudio_export.py --mode regions`
3. Trong Label Studio: **Create Project** →
   - *Labeling Setup* → *Custom template* → dán nội dung `labelstudio/config_regions.xml`
   - *Settings → Cloud Storage → Add Source Storage → Local files*:
     đường dẫn tuyệt đối tới thư mục `data/raw`, **không** bấm *Sync* (task đã có sẵn)
   - *Import* → chọn `labelstudio/tasks.json`
4. *Settings → Annotation*: bật **Use predictions to prelabel tasks**

Mỗi task là một ảnh mẫu. Mọi hạt module DIP tách được đã có sẵn một hộp mang
nhãn `good`. Việc của người gán nhãn:

| Thao tác | Khi nào |
|---|---|
| Chọn hộp → bấm phím 2–6 | Hạt là hạt lỗi (đổi nhãn) |
| Chọn hộp → Backspace | Hộp không phải hạt (bụi, vỏ lụa) hoặc 1 hộp chứa 2 hạt |
| Bấm phím lớp rồi kéo hộp mới | Hạt bị bỏ sót hoặc cần tách thủ công cụm hạt |
| Submit | Đã kiểm tra hết hạt trong ảnh |

Hộp thừa/sót do người gán nhãn sửa chính là **ground truth** để đánh giá module
tách hạt (tỉ lệ đếm đúng), đồng thời là nhãn cho baseline YOLO.

## 3. Phím tắt và dấu hiệu nhận biết

| Phím | Lớp | Dấu hiệu chính (đối chiếu bảng lỗi chuẩn trước khi gán) |
|---|---|---|
| 1 | `good` – hạt tốt | Màu xanh xám/xanh vàng đồng đều, nguyên vẹn |
| 2 | `black` – hạt đen | Đen toàn phần hoặc một phần bề mặt |
| 3 | `brown_sour` – hạt nâu/chua | Nâu đỏ, vàng nâu bất thường |
| 4 | `broken` – hạt vỡ/mảnh | Nhỏ hơn hạt nguyên rõ rệt, có cạnh gãy |
| 5 | `insect_damaged` – sâu đục | Có lỗ tròn nhỏ trên bề mặt |
| 6 | `moldy` – mốc/lên men | Vết loang, màu không đều, đốm trắng/xám |

Quy tắc khi một hạt có nhiều lỗi: chọn lỗi **nặng hơn** theo bảng phân loại
trong TCVN 4193 (đối chiếu trực tiếp với tiêu chuẩn, không đoán). Hạt nghi ngờ:
ghi chú vào ô *Ghi chú* để nhờ người làm QC kiểm tra lại.

## 4. Xuất nhãn

*Export* → **JSON** → lưu thành `labelstudio/export.json`, rồi:

```bash
python scripts/photos_03_labelstudio_import.py --export labelstudio/export.json
python scripts/02_split.py
```

Script in ra số hạt ghép được, số hộp thừa/sót của module tách hạt và phân bố
nhãn. Nếu một lớp có quá ít mẫu (dưới khoảng 50 hạt), chụp thêm khay hạt lỗi đó
hoặc cân nhắc gộp lớp (xem mục Rủi ro trong đề xuất).

## 5. Gán nhãn vòng 2 (tăng tốc bằng mô hình)

Sau khi đã có mô hình CNN từ đợt nhãn đầu, có thể dùng mô hình gán sẵn nhãn cho
ảnh mới, người gán nhãn chỉ sửa chỗ sai:

```bash
python scripts/09_predict_crops.py --unlabeled --out reports/pred_unlabeled.csv
python scripts/photos_02_labelstudio_export.py --mode regions --only-unlabeled --pred-csv reports/pred_unlabeled.csv
```

Lưu ý ghi lại trong báo cáo rằng nhãn vòng 2 được người kiểm tra lại toàn bộ.
