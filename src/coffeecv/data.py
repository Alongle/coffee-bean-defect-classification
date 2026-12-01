"""Quản lý manifest (danh sách hạt), nhãn và phân chia train/val/test.

Quy ước dữ liệu tự chụp:
    data/raw/<thiết_bị>_<ánh_sáng>/<tên_ảnh>.jpg   ví dụ  data/raw/phoneA_L1/IMG_0012.jpg
Thư mục con đầu tiên gọi là "session" và được lưu trong manifest để có thể
báo cáo kết quả theo thiết bị / mức ánh sáng.

Mã hạt (crop_id) = <image_id>_b<bean_id 3 chữ số>, image_id = đường dẫn tương
đối của ảnh, thay "/" bằng "__" và bỏ phần mở rộng.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

MANIFEST_COLS = ["crop_id", "image_id", "source", "session", "image_path", "bean_id",
                 "crop_path", "x", "y", "w", "h", "area", "split_from_cluster", "scale",
                 "img_w", "img_h"]
# x, y, w, h: hộp bao của hạt tính trên ẢNH GỐC (pixel), img_w/img_h: kích thước ảnh gốc.


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS)


def image_id_from_path(path: Path, root: Path) -> str:
    rel = Path(path).resolve().relative_to(Path(root).resolve())
    return "__".join(rel.with_suffix("").parts)


def session_from_path(path: Path, root: Path) -> str:
    rel = Path(path).resolve().relative_to(Path(root).resolve())
    return rel.parts[0] if len(rel.parts) > 1 else "default"


def crop_id(image_id: str, bean_id: int) -> str:
    return f"{image_id}_b{bean_id:03d}"


def load_labeled(cfg) -> pd.DataFrame:
    """Ghép manifest + nhãn + phân chia; chỉ giữ hạt đã có nhãn hợp lệ."""
    man = pd.read_csv(cfg.path("manifest"))
    lab = pd.read_csv(cfg.path("labels"))
    df = man.merge(lab[["crop_id", "label"]], on="crop_id", how="inner")
    df = df[df["label"].isin(cfg.class_list)].copy()
    split_path = cfg.path("splits")
    if split_path.exists():
        sp = pd.read_csv(split_path)
        df = df.merge(sp[["image_id", "split"]], on="image_id", how="left")
    df["y"] = df["label"].map(cfg.class_to_idx)
    return df.reset_index(drop=True)


def split_by_image(df: pd.DataFrame, classes: list[str], ratios=(0.7, 0.15, 0.15),
                   seed: int = 42, test_sources=("self",), trials: int = 2000) -> pd.DataFrame:
    """Chia tập THEO ẢNH để các hạt cùng một ảnh không rơi vào hai tập khác nhau
    (tránh rò rỉ điều kiện chụp giữa train và test).

    Tìm ngẫu nhiên nhiều phương án, chọn phương án có phân bố lớp ở mỗi tập gần
    phân bố tổng nhất và mỗi lớp đều xuất hiện ở val/test nếu có thể.
    Ảnh có source không thuộc test_sources (dữ liệu công khai) chỉ vào train/val.
    """
    counts = (df.groupby(["image_id", "label"]).size().unstack(fill_value=0)
              .reindex(columns=classes, fill_value=0))
    src = df.groupby("image_id")["source"].first().reindex(counts.index)
    sess = df.groupby("image_id")["session"].first().reindex(counts.index)
    total = counts.sum(axis=0).to_numpy(float)
    target = total / max(total.sum(), 1)

    eligible = np.array([s in test_sources for s in src])
    ids = counts.index.to_numpy()
    C = counts.to_numpy(float)
    rng = np.random.default_rng(seed)
    r_tr, r_va, r_te = ratios

    best, best_score = None, np.inf
    for _ in range(trials):
        assign = np.empty(len(ids), dtype=object)
        # Chia theo từng session để mỗi thiết bị/ánh sáng có mặt ở cả 3 tập.
        for s in np.unique(sess):
            idx = np.where(sess.to_numpy() == s)[0]
            idx = rng.permutation(idx)
            el = idx[eligible[idx]]
            nel = idx[~eligible[idx]]
            n_te = min(int(round(len(idx) * r_te)), len(el))
            assign[el[:n_te]] = "test"
            rest = np.concatenate([el[n_te:], nel])
            rest = rng.permutation(rest)
            n_va = int(round(len(idx) * r_va))
            assign[rest[:n_va]] = "val"
            assign[rest[n_va:]] = "train"
        score = 0.0
        for name, r in (("train", r_tr), ("val", r_va), ("test", r_te)):
            sel = assign == name
            part = C[sel].sum(0)
            if r > 0 and part.sum() > 0:
                score += np.abs(part / part.sum() - target).sum()
                # phạt nếu một lớp có trong dữ liệu nhưng vắng mặt ở tập này
                score += 0.5 * np.sum((total > 0) & (part == 0))
                score += abs(sel.mean() - r)
            elif r > 0:
                score += 10
        if score < best_score:
            best, best_score = assign.copy(), score

    return pd.DataFrame({"image_id": ids, "split": best, "source": src.to_numpy(),
                         "session": sess.to_numpy()})
