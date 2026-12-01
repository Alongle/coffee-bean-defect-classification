"""Phân đoạn và tách từng hạt cà phê trên nền trắng (DIP).

Chuỗi xử lý:
1. Ảnh "độ tiền cảnh" F = max(S, 255 - V) trong không gian HSV.
   Nền trắng có S thấp và V cao nên F nhỏ; hạt xanh/nâu có S cao, hạt đen có
   V thấp nên F lớn. Một kênh duy nhất cho phép dùng Otsu tự động.
2. Ngưỡng Otsu trên F -> mặt nạ nhị phân.
3. Hình thái học: mở (xóa bụi, vỏ lụa) rồi đóng (lấp rãnh giữa hạt),
   sau đó lấp lỗ bên trong (lỗ sâu đục không được làm thủng mặt nạ).
4. Thành phần liên thông; ước lượng diện tích hạt điển hình = trung vị.
5. Thành phần lớn hơn ~1.6 lần hạt điển hình được coi là cụm hạt dính nhau,
   tách bằng distance transform + cực đại cục bộ + watershed.
6. Lọc vùng quá nhỏ; cắt từng hạt lên khung vuông nền trắng.

Kích thước khung cắt tỉ lệ với đường kính hạt điển hình của ẢNH (không phải
của từng hạt), nên hạt vỡ vẫn trông nhỏ hơn trong ảnh cắt: CNN giữ được
thông tin kích thước tương đối, vốn là dấu hiệu chính của lớp "broken".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .preprocess import preprocess


@dataclass
class Bean:
    bean_id: int
    bbox: tuple[int, int, int, int]  # x, y, w, h trên ảnh đã resize
    area: int
    centroid: tuple[float, float]
    contour: np.ndarray
    mask: np.ndarray            # mặt nạ cục bộ (h, w) uint8 {0,255}
    split_from_cluster: bool = False
    crop: np.ndarray | None = field(default=None, repr=False)


@dataclass
class SegmentationResult:
    beans: list[Bean]
    color: np.ndarray            # ảnh đã cân bằng trắng (BGR)
    fg_mask: np.ndarray          # mặt nạ tiền cảnh sau hình thái học
    labels: np.ndarray           # ảnh nhãn (0 = nền)
    scale: float                 # hệ số resize so với ảnh gốc
    typical_area: float
    warnings: list[str]


def foreground_score(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1]
    inv_v = 255 - hsv[..., 2]
    return np.maximum(s, inv_v)


def _kernel(k: int) -> np.ndarray:
    k = max(1, int(k))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def border_contrast_score(img_bgr: np.ndarray, border_frac: float = 0.05) -> np.ndarray:
    """Độ tiền cảnh cho nền BẤT KỲ (đồng màu): khoảng cách màu CIE Lab tới màu nền.

    Màu nền ước lượng bằng trung vị các pixel ở dải viền ảnh (giả thiết hạt nằm
    giữa ảnh, không chạm viền). Khoảng cách Lab gần với cảm nhận màu của mắt
    nên tách được cả hạt đen trên nền xám lẫn hạt xanh trên nền trắng.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, int(border_frac * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    return cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def binary_mask(smooth_bgr: np.ndarray, cfg: dict) -> np.ndarray:
    if cfg.get("bg_mode", "white") == "border":
        score = border_contrast_score(smooth_bgr)
    else:
        score = foreground_score(smooth_bgr)
    otsu, _ = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu bị kéo lên khi khay có nhiều hạt sẫm màu -> hạt nhạt (phai màu, non) bị
    # mất. Hạ ngưỡng về phía mức nền (trung vị điểm số, vì nền chiếm phần lớn ảnh).
    relax = float(cfg.get("otsu_relax", 1.0))
    bg = float(np.median(score))
    thr = min(otsu, bg + relax * (otsu - bg)) if otsu > bg else otsu
    mask = ((score > thr) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(cfg.get("open_ksize", 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(cfg.get("close_ksize", 7)))
    filled = ndi.binary_fill_holes(mask > 0)
    return (filled * 255).astype(np.uint8)


def _split_clusters(fg: np.ndarray, cfg: dict) -> tuple[np.ndarray, float, set[int]]:
    """Gán nhãn thành phần, tách cụm hạt bằng watershed.

    Trả về (labels, typical_area, tập nhãn sinh ra từ việc tách cụm).
    """
    n, cc, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    if len(areas) == 0:
        return cc.astype(np.int32), 0.0, set()

    # Ước lượng diện tích hạt điển hình: trung vị của các vùng không quá nhỏ.
    med = float(np.median(areas))
    typical = float(np.median(areas[(areas > 0.3 * med) & (areas < 1.6 * med)])) if np.any(
        (areas > 0.3 * med) & (areas < 1.6 * med)) else med

    labels = np.zeros_like(cc, dtype=np.int32)
    next_label = 1
    split_labels: set[int] = set()
    radius = np.sqrt(typical / np.pi)
    use_ws = bool(cfg.get("watershed", True))
    rel = float(cfg.get("dist_thresh", 0.45))

    for i in range(1, n):
        comp = cc == i
        area = stats[i, cv2.CC_STAT_AREA]
        if not use_ws or area < 1.6 * typical:
            labels[comp] = next_label
            next_label += 1
            continue

        x, y, w, h = stats[i, :4]
        sub = comp[y:y + h, x:x + w]
        dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
        peaks = peak_local_max(
            dist,
            min_distance=max(3, int(0.6 * radius)),
            threshold_abs=rel * radius,
            labels=sub.astype(np.int32),
            exclude_border=False,
        )
        if len(peaks) <= 1:
            labels[comp] = next_label
            next_label += 1
            continue
        markers = np.zeros_like(dist, dtype=np.int32)
        for j, (r, c) in enumerate(peaks, start=1):
            markers[r, c] = j
        ws = watershed(-dist, markers, mask=sub)
        for j in np.unique(ws):
            if j == 0:
                continue
            region = np.zeros_like(labels, dtype=bool)
            region[y:y + h, x:x + w] = ws == j
            labels[region] = next_label
            split_labels.add(next_label)
            next_label += 1
    return labels, typical, split_labels


def make_crop(color: np.ndarray, bean: Bean, canvas: int, out_size: int, pad: int,
              bg_value: int = 255) -> np.ndarray:
    """Cắt hạt lên khung vuông nền trắng, giữ tỉ lệ kích thước tương đối."""
    x, y, w, h = bean.bbox
    H, W = color.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    patch = color[y0:y1, x0:x1].copy()
    m = np.zeros(patch.shape[:2], np.uint8)
    m[y - y0:y - y0 + h, x - x0:x - x0 + w] = bean.mask
    m = cv2.dilate(m, _kernel(3))
    patch[m == 0] = bg_value

    ph, pw = patch.shape[:2]
    side = max(canvas, ph, pw)  # hạt lớn bất thường: khung nở ra, không bị cắt cụt
    board = np.full((side, side, 3), bg_value, np.uint8)
    oy, ox = (side - ph) // 2, (side - pw) // 2
    board[oy:oy + ph, ox:ox + pw] = patch
    return cv2.resize(board, (out_size, out_size), interpolation=cv2.INTER_AREA)


def segment_image(img_bgr: np.ndarray, pre_cfg: dict, seg_cfg: dict,
                  with_crops: bool = True) -> SegmentationResult:
    pre = preprocess(img_bgr, pre_cfg)
    color, smooth = pre["color"], pre["smooth"]
    fg = binary_mask(smooth, seg_cfg)
    labels, typical, split_labels = _split_clusters(fg, seg_cfg)

    warnings: list[str] = []
    min_area = float(seg_cfg.get("min_area_ratio", 0.15)) * typical
    max_area = float(seg_cfg.get("max_area_ratio", 6.0)) * typical
    canvas = int(round(float(seg_cfg.get("crop_canvas_factor", 2.0)) * 2 * np.sqrt(typical / np.pi)))
    out_size = int(seg_cfg.get("crop_size", 224))
    pad = int(seg_cfg.get("crop_pad", 6))
    bg = int(seg_cfg.get("bg_value", 255))

    beans: list[Bean] = []
    H, W = labels.shape
    for lab in np.unique(labels):
        if lab == 0:
            continue
        region = (labels == lab).astype(np.uint8) * 255
        area = int(cv2.countNonZero(region))
        if area < min_area:
            continue
        if area > max_area:
            warnings.append(f"Vùng quá lớn ({area}px ≈ {area / max(typical, 1):.1f} hạt) – có thể hạt dính chặt")
        cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        touches_border = x == 0 or y == 0 or x + w >= W or y + h >= H
        if touches_border:
            warnings.append(f"Hạt chạm mép ảnh tại ({x},{y}) – đã bỏ qua")
            continue
        M = cv2.moments(cnt)
        cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] else (x + w / 2, y + h / 2)
        bean = Bean(
            bean_id=len(beans),
            bbox=(x, y, w, h),
            area=area,
            centroid=(cx, cy),
            contour=cnt,
            mask=region[y:y + h, x:x + w].copy(),
            split_from_cluster=int(lab) in split_labels,
        )
        if with_crops:
            bean.crop = make_crop(color, bean, canvas, out_size, pad, bg)
        beans.append(bean)

    # Sắp xếp theo hàng rồi theo cột để mã hạt ổn định, dễ đối chiếu khi gán nhãn.
    row_h = max(1.0, np.sqrt(typical))
    beans.sort(key=lambda b: (int(b.centroid[1] // row_h), b.centroid[0]))
    for i, b in enumerate(beans):
        b.bean_id = i

    return SegmentationResult(beans, color, fg, labels, pre["scale"], typical, warnings)


def draw_overlay(res: SegmentationResult, texts: list[str] | None = None,
                 colors: list[tuple[int, int, int]] | None = None) -> np.ndarray:
    """Vẽ đường viền và mã/nhãn từng hạt lên ảnh để kiểm tra trực quan."""
    vis = res.color.copy()
    for i, b in enumerate(res.beans):
        col = colors[i] if colors else ((0, 165, 255) if b.split_from_cluster else (0, 200, 0))
        cv2.drawContours(vis, [b.contour], -1, col, 2)
        label = texts[i] if texts else str(b.bean_id)
        cx, cy = int(b.centroid[0]), int(b.centroid[1])
        cv2.putText(vis, label, (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
