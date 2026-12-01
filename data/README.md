# Dữ liệu

Thư mục này không đưa ảnh lên git. Ảnh gốc, ảnh cắt và nhãn được lưu trên
Google Drive. Sau khi clone repo, tải về và đặt theo cấu trúc sau:

```
data/
├── raw/                      # ẢNH TỰ CHỤP – mỗi thư mục con là một session
│   ├── phoneA_L1/            #   <thiết bị>_<mức ánh sáng>
│   │   ├── IMG_0001.jpg
│   │   └── ...
│   ├── phoneA_L2/
│   ├── webcam_L1/
│   └── ...
├── public/usk/               # USK-Coffee (tùy chọn, chỉ dùng để pretrain)
│   ├── train/{defect,longberry,peaberry,premium}/
│   └── val/{defect,longberry,peaberry,premium}/
├── manifest.csv              # sinh bởi scripts/01_segment.py
├── labels.csv                # sinh bởi scripts/03_labelstudio_import.py
├── gt_boxes.csv              # sinh bởi scripts/03_labelstudio_import.py
└── splits.csv                # sinh bởi scripts/04_split.py
```

## Quy ước chụp ảnh

| Hạng mục | Quy ước |
|---|---|
| Nền | Giấy/mica trắng mờ, không bóng |
| Ánh sáng | Hộp đèn LED cố định; 2–3 mức (L1 mạnh, L2 trung bình, L3 yếu) |
| Thiết bị | 2 thiết bị (ví dụ phoneA, webcam), cố định chân đế, chụp vuông góc |
| Số hạt/ảnh | 20–50 hạt, rải thưa, hạn chế hạt chồng lên nhau |
| Mép ảnh | Không để hạt chạm mép ảnh (hạt chạm mép sẽ bị bỏ qua) |
| Tên thư mục | `<thiết bị>_<mức ánh sáng>`, ví dụ `phoneA_L1` |

Nên chụp riêng thêm các khay chỉ gồm hạt lỗi hiếm (sâu đục, mốc) để tăng số
mẫu cho các lớp này; các ảnh đó vẫn được chia tập theo ảnh như bình thường.
