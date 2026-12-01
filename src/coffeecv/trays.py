"""Ghép "khay" nhiều hạt trên nền trắng từ các cutout đã tách nền.

Bộ dữ liệu công khai mỗi ảnh chỉ có một hạt, trong khi bài toán thực tế là ảnh
một khay 20-50 hạt. Khay ghép giúp:
- đánh giá ĐẦU-CUỐI (tách hạt + phân loại + đếm) như khi dùng thật,
- có dữ liệu phát hiện (hộp bao) để huấn luyện baseline YOLO.
Chỉ dùng cutout của cùng một tập (train/val/test) cho khay của tập đó, nên
không rò rỉ hạt giữa các tập. Ground truth hộp bao biết chính xác.
"""
from __future__ import annotations

import cv2
import numpy as np

from .public_data import paste_rgba


def rotate_rgba(rgba: np.ndarray, angle: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    ys, xs = np.nonzero(out[..., 3] > 10)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else out


def _background(H, W, rng):
    bg = np.full((H, W, 3), 245, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    vign = 1 - 0.06 * ((((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4)
    bg = bg * vign[..., None] + rng.normal(0, 4, 3)  # ám màu nhẹ như ánh sáng thật
    bg += rng.normal(0, 1.5, bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


def compose_tray(beans: list[tuple[np.ndarray, str, str]], rng: np.random.Generator,
                 target_diameter: float, touch_prob: float = 0.25):
    """beans: [(cutout BGRA, nhãn, crop_id)]. Trả về (ảnh BGR, [gt dict])."""
    n = len(beans)
    cell = 2.0 * target_diameter
    cols = int(np.ceil(np.sqrt(n * 4 / 3)))
    rows = int(np.ceil(n / cols))
    W, H = int((cols + 1) * cell), int((rows + 1) * cell)
    img = _background(H, W, rng)
    occ = np.zeros((H, W), np.uint8)
    gts, last = [], None

    for rgba, label, cid in beans:
        r = rotate_rgba(rgba, float(rng.uniform(0, 360)))
        h, w = r.shape[:2]
        alpha = r[..., 3] > 127
        placed = None
        for attempt in range(300):
            if last is not None and rng.random() < touch_prob and attempt < 60:
                # đặt sát hạt trước theo hướng ngẫu nhiên
                lx, ly, lw, lh = last
                ang = rng.uniform(0, 2 * np.pi)
                d = 0.5 * (max(lw, lh) + max(w, h)) * rng.uniform(0.75, 0.95)
                cx, cy = lx + lw / 2 + d * np.cos(ang), ly + lh / 2 + d * np.sin(ang)
                x, y = int(cx - w / 2), int(cy - h / 2)
            else:
                x, y = int(rng.uniform(8, W - w - 8)), int(rng.uniform(8, H - h - 8))
            if x < 8 or y < 8 or x + w > W - 8 or y + h > H - 8:
                continue
            if np.any(occ[y:y + h, x:x + w][alpha]):
                continue  # chồng lên hạt khác
            placed = (x, y)
            break
        if placed is None:
            continue  # khay quá chật: bỏ hạt này
        x, y = placed
        paste_rgba(img, r, x, y)
        occ[y:y + h, x:x + w][alpha] = 1
        ys, xs = np.nonzero(alpha)
        box = (x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        gts.append({"x": box[0], "y": box[1], "w": box[2], "h": box[3], "label": label, "crop_id": cid})
        last = (x, y, w, h)
    return img, gts
