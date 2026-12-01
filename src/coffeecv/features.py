"""Đặc trưng thủ công cho Baseline 1 (DIP + SVM).

Ba nhóm đặc trưng, ứng với bảng "dấu hiệu thị giác" trong đề xuất:
- Màu (hạt đen, nâu/chua, mốc): thống kê và histogram trên HSV và CIE L*a*b*.
- Hình dạng (hạt vỡ): diện tích tương đối, chu vi, độ tròn, độ đặc, tỉ lệ cạnh,
  độ lệch tâm của ellipse khớp.
- Kết cấu (sâu đục, mốc): histogram LBP đồng nhất và đặc trưng GLCM.
Tất cả chỉ tính trên pixel thuộc hạt (bỏ nền trắng).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

WHITE_THR = 235  # pixel có cả 3 kênh >= ngưỡng này coi là nền


def bean_mask_from_crop(crop: np.ndarray) -> np.ndarray:
    return ~np.all(crop >= WHITE_THR, axis=2)


def color_features(crop: np.ndarray, m: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[m].astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
    feats = []
    for arr in (hsv, lab):
        feats += list(arr.mean(0)) + list(arr.std(0))
        feats += list(np.percentile(arr, [10, 50, 90], axis=0).ravel())
    # Tỉ lệ pixel tối (hạt đen một phần) và histogram Hue 12 bin.
    feats.append(float((lab[:, 0] < 60).mean()))
    hue_hist = np.histogram(hsv[:, 0], bins=12, range=(0, 180))[0].astype(np.float32)
    feats += list(hue_hist / max(1.0, hue_hist.sum()))
    return np.asarray(feats, np.float32)


def shape_features(m: np.ndarray) -> np.ndarray:
    m8 = m.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros(8, np.float32)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perim = cv2.arcLength(c, True)
    hull = cv2.convexHull(c)
    hull_area = max(cv2.contourArea(hull), 1.0)
    x, y, w, h = cv2.boundingRect(c)
    circ = 4 * np.pi * area / max(perim ** 2, 1.0)
    solidity = area / hull_area
    if len(c) >= 5:
        (_, _), (MA, ma), _ = cv2.fitEllipse(c)
        major, minor = max(MA, ma), max(min(MA, ma), 1e-3)
        ecc = np.sqrt(max(0.0, 1 - (minor / major) ** 2))
        ellipse_fill = area / (np.pi * major * minor / 4)
    else:
        major = minor = ecc = ellipse_fill = 0.0
    # Diện tích chuẩn hóa theo kích thước khung: khung tỉ lệ với hạt điển hình
    # của ảnh nên đây là KÍCH THƯỚC TƯƠNG ĐỐI.
    rel_area = area / m.size
    return np.asarray([rel_area, perim / m.shape[0], circ, solidity,
                       max(w, h) / max(min(w, h), 1), ecc, ellipse_fill,
                       major / m.shape[0]], np.float32)


def texture_features(crop: np.ndarray, m: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist = np.histogram(lbp[m], bins=10, range=(0, 10))[0].astype(np.float32)
    hist /= max(1.0, hist.sum())
    # GLCM trên hình chữ nhật trong hạt (lượng tử 32 mức), nền bị loại bằng mức 0.
    q = (gray // 8).astype(np.uint8) + 1
    q[~m] = 0
    glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=33, symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0
    s = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = glcm / np.maximum(s, 1)
    props = [graycoprops(glcm, p).mean() for p in ("contrast", "homogeneity", "energy", "correlation")]
    # Độ biến thiên cục bộ: lỗ sâu đục tạo điểm tối nhỏ tương phản cao.
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return np.asarray(list(hist) + props + [float(np.abs(lap[m]).mean()), float(lap[m].std())], np.float32)


def extract_features(crop: np.ndarray) -> np.ndarray:
    m = bean_mask_from_crop(crop)
    if m.sum() < 20:
        m = np.ones(crop.shape[:2], bool)
    return np.concatenate([color_features(crop, m), shape_features(m), texture_features(crop, m)])


# Vị trí từng nhóm trong vector 67 chiều (dùng cho thí nghiệm bỏ bớt nhóm đặc trưng).
FEATURE_GROUPS = {"color": (0, 43), "shape": (43, 51), "texture": (51, 67)}
