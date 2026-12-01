"""Giải nén dữ liệu công khai đã tải về vào data/public/.

Tự tìm file .zip trong thư mục Downloads (hoặc --from), nhận diện theo nội dung:
- zip có thư mục lớp của bộ Kaggle 17 lỗi (Full Black, Broken, ...) -> data/public/kaggle17/
- zip có thư mục/đường dẫn chứa "premium", "longberry", ... (USK-Coffee) -> data/public/usk/
Google Drive có thể chia thư mục lớn thành nhiều zip (-001, -002, ...): giải nén hết.

    python scripts/00_unpack_data.py
    python scripts/00_unpack_data.py --from D:\\tai_ve
"""
from __future__ import annotations

import zipfile
from pathlib import Path

from _common import base_parser, get_cfg, resolve

KAGGLE_HINTS = {"full black", "partial black", "full sour", "broken", "fungus damange", "fungus damage",
                "floater", "withered", "dry cherry"}
USK_HINTS = {"premium", "longberry", "peaberry"}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def kind_of(zf: zipfile.ZipFile) -> str | None:
    parts = set()
    n_img = 0
    for name in zf.namelist():
        if name.lower().endswith(IMG_EXTS):
            n_img += 1
            parts.update(p.strip().lower() for p in Path(name).parts[:-1])
    if n_img == 0:
        return None
    if len(parts & KAGGLE_HINTS) >= 3:
        return "kaggle17"
    if parts & USK_HINTS:
        return "usk"
    return None


def main():
    p = base_parser(__doc__)
    p.add_argument("--from", dest="src", default=str(Path.home() / "Downloads"))
    args = p.parse_args()
    cfg = get_cfg(args)
    src = Path(args.src)
    zips = sorted(src.glob("*.zip"), key=lambda z: z.stat().st_mtime, reverse=True)
    if not zips:
        raise SystemExit(f"Không thấy file .zip nào trong {src}")

    found = {"kaggle17": [], "usk": []}
    for z in zips:
        try:
            with zipfile.ZipFile(z) as zf:
                k = kind_of(zf)
        except zipfile.BadZipFile:
            print(f"[bỏ qua] {z.name}: không đọc được (có thể đang tải dở)")
            continue
        if k:
            found[k].append(z)

    for k, files in found.items():
        if not files:
            print(f"[{k}] KHÔNG thấy file zip phù hợp trong {src}")
            continue
        dest = resolve(cfg["datasets"][k]["dir"])
        dest.mkdir(parents=True, exist_ok=True)
        if k == "kaggle17":
            files = files[:1]  # chỉ cần bản mới nhất
        n = 0
        for z in files:
            with zipfile.ZipFile(z) as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(IMG_EXTS)]
                for m in members:
                    zf.extract(m, dest)
                n += len(members)
            print(f"[{k}] {z.name}: {len(members)} ảnh")
        print(f"[{k}] đã giải nén {n} ảnh -> {dest}")


if __name__ == "__main__":
    main()
