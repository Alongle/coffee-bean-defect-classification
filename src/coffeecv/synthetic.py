"""Sinh ảnh hạt cà phê TỔNG HỢP để kiểm thử pipeline (smoke test).

KHÔNG dùng để huấn luyện hay báo cáo kết quả: ảnh tổng hợp chỉ giúp kiểm tra
code chạy đúng đầu-cuối khi chưa có ảnh thật. Mỗi ảnh đi kèm ground truth
(nhãn lớp, tâm, mặt nạ) nên đo được tỉ lệ đếm đúng của module tách hạt.
"""
from __future__ import annotations

import cv2
import numpy as np

# Màu nền BGR gần đúng của từng lớp (chỉ mang tính minh họa).
_BASE_COLORS = {
    "good": (110, 150, 140),
    "black": (35, 35, 40),
    "brown_sour": (40, 80, 140),
    "broken": (110, 150, 140),
    "insect_damaged": (110, 150, 140),
    "moldy": (100, 140, 135),
    "other_defect": (140, 185, 200),
}


def _draw_bean(canvas, gt, idx, cls, center, axes, angle, rng):
    mask = np.zeros(canvas.shape[:2], np.uint8)
    if cls == "broken":
        axes = (int(axes[0] * 0.6), int(axes[1] * 0.75))
        cv2.ellipse(mask, center, axes, angle, 0, 220, 255, -1)
    else:
        cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    mask[gt > 0] = 0  # không vẽ đè lên hạt trước

    base = np.array(_BASE_COLORS[cls], np.float32) + rng.normal(0, 8, 3)
    layer = np.empty(canvas.shape, np.float32)
    layer[:] = base
    layer += rng.normal(0, 6, canvas.shape)  # kết cấu nhiễu
    # Đường rãnh giữa hạt.
    groove = np.zeros_like(mask)
    cv2.ellipse(groove, center, (max(2, axes[0] - 4), 1), angle, 0, 360, 255, 2)
    layer[groove > 0] *= 0.75

    if cls == "insect_damaged":
        for _ in range(rng.integers(2, 5)):
            off = rng.integers(-axes[1] // 2, axes[1] // 2 + 1, 2)
            cv2.circle(layer, (center[0] + int(off[0]), center[1] + int(off[1])),
                       int(rng.integers(2, 4)), (20, 25, 30), -1)
    if cls == "moldy":
        for _ in range(rng.integers(2, 4)):
            off = rng.integers(-axes[1] // 2, axes[1] // 2 + 1, 2)
            cv2.circle(layer, (center[0] + int(off[0]), center[1] + int(off[1])),
                       int(rng.integers(4, 9)), (170, 190, 200), -1)
        layer = cv2.GaussianBlur(layer, (7, 7), 0)
    if cls == "black" and rng.random() < 0.3:  # đen một phần
        half = np.zeros_like(mask)
        cv2.ellipse(half, center, axes, angle, 0, 180, 255, -1)
        layer[half > 0] = (110, 150, 140)

    sel = mask > 0
    canvas[sel] = np.clip(layer[sel], 0, 255).astype(np.uint8)
    gt[sel] = idx
    return sel.any()


def make_image(n_beans: int, classes: list[str], rng: np.random.Generator,
               size: tuple[int, int] = (900, 1200), touch_prob: float = 0.25,
               cast: bool = True):
    H, W = size
    canvas = np.full((H, W, 3), 245, np.uint8)
    if cast:  # ám màu + vignette nhẹ để thử cân bằng trắng
        tint = rng.normal(0, 6, 3)
        yy, xx = np.mgrid[0:H, 0:W]
        vign = 1 - 0.08 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
        canvas = np.clip(canvas.astype(np.float32) * vign[..., None] + tint, 0, 255).astype(np.uint8)
    gt = np.zeros((H, W), np.int32)
    beans = []
    a, b = 34, 24  # bán trục hạt
    cols = int(np.sqrt(n_beans * W / H)) + 1
    rows = int(np.ceil(n_beans / cols))
    sx, sy = W / (cols + 1), H / (rows + 1)
    k = 0
    for r in range(rows):
        for c in range(cols):
            if k >= n_beans:
                break
            cx = int(sx * (c + 1) + rng.normal(0, 6))
            cy = int(sy * (r + 1) + rng.normal(0, 6))
            if c > 0 and rng.random() < touch_prob and beans:
                # kéo sát hạt bên trái để tạo cụm dính
                px, py = beans[-1]["center"]
                if abs(py - cy) < sy / 2:
                    cx = px + 2 * a - 6
            cls = classes[int(rng.integers(len(classes)))]
            ang = int(rng.integers(0, 180))
            axes = (int(a * rng.uniform(0.9, 1.1)), int(b * rng.uniform(0.9, 1.1)))
            if _draw_bean(canvas, gt, k + 1, cls, (cx, cy), axes, ang, rng):
                beans.append({"id": k + 1, "class": cls, "center": (cx, cy)})
                k += 1
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    return canvas, gt, beans


def make_single_bean(cls: str, rng: np.random.Generator, size: int = 500, axes=(90, 60),
                     bg_color=(225, 225, 220)):
    """Ảnh MỘT hạt trên nền đồng màu (giả lập bộ dữ liệu công khai kiểu Kaggle/USK)."""
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = np.clip(np.array(bg_color) + rng.normal(0, 3, 3), 0, 255)
    canvas = np.clip(canvas + rng.normal(0, 2, canvas.shape), 0, 255).astype(np.uint8)
    gt = np.zeros((size, size), np.int32)
    ax = (int(axes[0] * rng.uniform(0.9, 1.1)), int(axes[1] * rng.uniform(0.9, 1.1)))
    c = (size // 2 + int(rng.normal(0, size * 0.03)), size // 2 + int(rng.normal(0, size * 0.03)))
    _draw_bean(canvas, gt, 1, cls, c, ax, int(rng.integers(0, 180)), rng)
    return cv2.GaussianBlur(canvas, (3, 3), 0)
