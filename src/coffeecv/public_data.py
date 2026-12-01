"""Nhập bộ dữ liệu công khai dạng "mỗi ảnh một hạt, thư mục theo lớp".

Với mỗi ảnh:
1. Tiền xử lý + phân đoạn bằng DIP với nền ước lượng từ viền ảnh (bg_mode=border),
   lấy thành phần liên thông lớn nhất làm hạt.
2. Cắt hạt thành "cutout" RGBA (alpha = mặt nạ), tức là đã TÁCH NỀN.
3. Chuẩn hóa kích thước: mọi bộ dữ liệu được co giãn sao cho đường kính hạt
   TRUNG VỊ của bộ đó bằng target_diameter. Trong cùng một bộ, hạt vỡ vẫn nhỏ
   hơn hạt nguyên -> giữ được dấu hiệu kích thước tương đối.
4. Ảnh đưa vào CNN/SVM = cutout dán giữa khung trắng cạnh
   crop_canvas_factor x target_diameter, giống hệt cách cắt hạt từ ảnh khay.

Tách nền + nền trắng chung là cách DIP giúp ghép hai bộ dữ liệu chụp khác nhau
(Kaggle 17 lỗi và USK-Coffee) mà mô hình không "học vẹt" theo màu nền.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .data import IMG_EXTS
from .preprocess import preprocess
from .segment import binary_mask


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", s)).strip().lower()


def list_class_images(root: Path, mapping: dict) -> list[tuple[Path, str, str]]:
    """Trả về [(đường dẫn ảnh, tên lớp gốc, lớp đề tài)], lớp gốc = tên thư mục cha."""
    mp = {norm_name(k): v for k, v in mapping.items()}
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        orig = p.parent.name
        tgt = mp.get(norm_name(orig))
        if tgt:
            out.append((p, orig, tgt))
    return out


def extract_bean(img_bgr: np.ndarray, pre_cfg: dict, seg_cfg: dict, min_area_frac: float = 0.01):
    """Tách hạt lớn nhất. Trả về dict(color, mask, bbox, area, scale) hoặc None."""
    pre = preprocess(img_bgr, pre_cfg)
    mask = binary_mask(pre["smooth"], seg_cfg)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < min_area_frac * mask.size:
        return None
    x, y, w, h = (int(v) for v in stats[i, :4])
    m = (cc == i).astype(np.uint8) * 255
    return {"color": pre["color"], "mask": m, "bbox": (x, y, w, h), "area": area, "scale": pre["scale"]}


def make_cutout(bean: dict, scale: float, pad: int = 2) -> np.ndarray:
    """Cắt hạt thành ảnh BGRA đã tách nền và co giãn theo hệ số chuẩn hóa."""
    x, y, w, h = bean["bbox"]
    H, W = bean["mask"].shape
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    bgr = bean["color"][y0:y1, x0:x1]
    a = bean["mask"][y0:y1, x0:x1]
    a = cv2.GaussianBlur(a, (3, 3), 0)  # mềm biên để ghép khay không bị răng cưa
    rgba = np.dstack([bgr, a])
    if abs(scale - 1.0) > 1e-3:
        nw, nh = max(1, round(rgba.shape[1] * scale)), max(1, round(rgba.shape[0] * scale))
        rgba = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return rgba


def paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    """Dán ảnh BGRA lên canvas BGR tại góc (x, y) bằng alpha blending (tại chỗ)."""
    h, w = rgba.shape[:2]
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = src[..., 3:4].astype(np.float32) / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (src[..., :3] * a + dst * (1 - a)).astype(np.uint8)


def crop_from_cutout(rgba: np.ndarray, canvas: int, out_size: int, bg_value: int = 255) -> np.ndarray:
    h, w = rgba.shape[:2]
    side = max(canvas, h, w)
    board = np.full((side, side, 3), bg_value, np.uint8)
    paste_rgba(board, rgba, (side - w) // 2, (side - h) // 2)
    return cv2.resize(board, (out_size, out_size), interpolation=cv2.INTER_AREA)


def read_rgba(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise IOError(f"Không đọc được cutout RGBA: {path}")
    return img
