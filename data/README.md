# Dữ liệu

Ảnh không đưa lên git. Tải hai bộ dữ liệu công khai dưới đây rồi giải nén vào
`data/public/`. Script chỉ cần **tên thư mục lớp** (ví dụ `Full Black`,
`premium`), không phụ thuộc số tầng thư mục, nên giải nén lồng thêm một cấp
cũng không sao.

## 1. Coffee Green Bean with 17 Defects (Kaggle)

- Trang tải: https://www.kaggle.com/datasets/sujitraarw/coffee-green-bean-with-17-defects-original
  (cần đăng nhập Kaggle → nút **Download**)
- 979 ảnh 500×500, mỗi ảnh một hạt Arabica, 17 loại lỗi, không có hạt tốt.
- Trích dẫn: Arwatchananukul, S., Xu, D., Charoenkwan, P., Moon, S. A., & Saengrayap, R. (2024).
  Implementing a deep learning model for defect classification in Thai Arabica green coffee beans.
  *Smart Agricultural Technology, 9*, 100680. https://doi.org/10.1016/j.atech.2024.100680
- Giải nén sao cho có: `data/public/kaggle17/.../Full Black/*.jpg`, `.../Broken/*.jpg`, …

## 2. USK-Coffee

- Trang chính thức: https://coffee.comvislab-usk.org/ (có bản sao trên Roboflow Universe).
- 8.000 ảnh, 4 lớp `defect`, `longberry`, `peaberry`, `premium`. Đề tài chỉ dùng `premium` làm hạt tốt.
- Trích dẫn: Febriana, A., Muchtar, K., Dawood, R., & Lin, C.-Y. (2022). USK-COFFEE Dataset:
  A multi-class green Arabica coffee bean dataset for deep learning. *2022 IEEE International
  Conference on Cybernetics and Computational Intelligence (CyberneticsCom)*, 469–473.
  https://doi.org/10.1109/CyberneticsCom55287.2022.9865489
- Giải nén sao cho có: `data/public/usk/.../premium/*.png`

## Cấu trúc sau khi chạy pipeline

```
data/
├── public/kaggle17/ , public/usk/   # dữ liệu gốc đã tải
├── cutouts/        # bước 1: hạt đã tách nền (PNG trong suốt), chuẩn hóa kích thước
├── crops/          # bước 1: hạt trên nền trắng (để xem)
├── overlays/       # bước 1: ảnh kiểm tra tách nền (viền đỏ = mặt nạ hạt)
├── manifest.csv, labels.csv, splits.csv
├── trays/          # bước 3: khay nhiều hạt ghép từ cutout + gt_boxes.csv
├── tray_crops/     # bước 4: hạt cắt từ khay bằng chuỗi DIP (dữ liệu train/test bộ phân loại)
└── yolo/           # bước 7: dữ liệu YOLO
```

Ánh xạ lớp và giới hạn số ảnh mỗi lớp nằm trong `configs/default.yaml` (mục `datasets`).
