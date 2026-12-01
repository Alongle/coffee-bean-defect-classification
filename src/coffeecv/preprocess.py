"""Tiền xử lý ảnh (DIP): thay đổi kích thước, cân bằng trắng, lọc Gaussian.

Thứ tự: resize -> cân bằng trắng -> lọc Gaussian.
- Resize trước để mọi bước sau chạy nhanh trên CPU.
- Cân bằng trắng trước khi lọc để màu nền trắng ổn định giữa các thiết bị
  và mức ánh sáng; màu sắc là đặc trưng chính của hạt đen / nâu.
- Gaussian làm mượt nhiễu cảm biến trước khi lấy ngưỡng. Ảnh đã cân bằng
  trắng (chưa lọc) được giữ lại để cắt hạt, tránh làm mờ kết cấu (lỗ sâu đục).
"""
from __future__ import annotations

import cv2
import numpy as np


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def gray_world(img: np.ndarray) -> np.ndarray:
    """Giả thiết gray-world: trung bình mỗi kênh bằng nhau."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def white_patch(img: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Đưa vùng sáng nhất (nền trắng) về trắng trung tính.

    Phù hợp với hộp chụp nền trắng: nền chiếm phần lớn ảnh nên phân vị cao
    của mỗi kênh chính là màu nền.
    """
    f = img.astype(np.float32)
    ref = np.percentile(f.reshape(-1, 3), percentile, axis=0)
    gain = 255.0 / np.maximum(ref, 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def white_balance(img: np.ndarray, method: str = "grayworld") -> np.ndarray:
    if method == "grayworld":
        return gray_world(img)
    if method == "white_patch":
        return white_patch(img)
    if method == "none":
        return img
    raise ValueError(f"Phương pháp cân bằng trắng không hợp lệ: {method}")


def preprocess(img_bgr: np.ndarray, cfg: dict) -> dict:
    """Trả về dict: 'color' (ảnh đã cân bằng trắng), 'smooth' (đã lọc), 'scale'."""
    img, scale = resize_max_side(img_bgr, int(cfg.get("max_side", 2000)))
    color = white_balance(img, cfg.get("white_balance", "grayworld"))
    k = int(cfg.get("gaussian_ksize", 5)) | 1  # kernel phải lẻ
    smooth = cv2.GaussianBlur(color, (k, k), 0)
    return {"color": color, "smooth": smooth, "scale": scale}
