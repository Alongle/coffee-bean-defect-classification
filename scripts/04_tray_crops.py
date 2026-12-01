"""Bước 4 – Cắt hạt từ khay bằng CHÍNH chuỗi DIP lúc chạy thật, gán nhãn tự động.

"Train giống hệt cách chạy": ảnh hạt dùng để huấn luyện SVM/CNN được cắt từ các
khay qua đúng các bước tiền xử lý -> phân đoạn -> watershed -> cắt hạt như khi
hệ thống nhận một ảnh khay mới. Nhờ vậy mô hình không bị lệch giữa ảnh lúc
huấn luyện và lúc suy luận (màu sau cân bằng trắng, viền mặt nạ, độ nét...).

Nhãn: ghép vùng hạt với hộp ground truth của khay bằng Hungarian theo IoU.
Vùng không ghép được (hai hạt dính chưa tách, mảnh vụn) bị bỏ và được đếm để
đánh giá module tách hạt.

    python scripts/04_tray_crops.py
-> data/tray_crops/<tập>/*.png, data/tray_crops.csv
"""
from __future__ import annotations

import shutil
import time

import numpy as np
import pandas as pd
from _common import base_parser, get_cfg, imread, imwrite, rel, resolve
from scipy.optimize import linear_sum_assignment

from coffeecv.metrics import box_iou
from coffeecv.segment import segment_image


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = get_cfg(args)
    thr = float(cfg["yolo"]["iou_match"])
    tr = cfg.path("trays_dir")
    trays = pd.read_csv(tr / "trays.csv")
    gt = pd.read_csv(tr / "gt_boxes.csv")
    by_img = {k: g for k, g in gt.groupby("image_id")}
    out_dir = cfg.path("tray_crops_dir")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    rows, stats = [], []
    for k, r in enumerate(trays.itertuples(), 1):
        img = imread(resolve(r.image_path))
        t0 = time.perf_counter()
        res = segment_image(img, cfg["preprocess"], cfg["segment"])
        dt = time.perf_counter() - t0
        g = by_img.get(r.image_id, pd.DataFrame(columns=gt.columns))
        s = res.scale
        pboxes = [tuple(v / s for v in b.bbox) for b in res.beans]
        gboxes = list(zip(g["x"], g["y"], g["w"], g["h"]))
        match = {}
        if gboxes and pboxes:
            iou = np.array([[box_iou(a, b) for b in pboxes] for a in gboxes])
            ri, ci = linear_sum_assignment(-iou)
            match = {int(a): int(b) for a, b in zip(ri, ci) if iou[a, b] >= thr}
        for gi, bi in match.items():
            gr = g.iloc[gi]
            cid = f"{r.image_id}_b{bi:03d}"
            path = out_dir / r.split / f"{cid}.png"
            imwrite(path, res.beans[bi].crop)
            rows.append({"crop_id": cid, "crop_path": rel(path), "label": gr["label"], "split": r.split,
                         "image_id": r.image_id, "bean": gr["crop_id"],
                         "source": str(gr["crop_id"]).split("__")[0]})
        stats.append({"image_id": r.image_id, "split": r.split, "gt": len(gboxes), "pred": len(pboxes),
                      "matched": len(match), "sec": dt})
        if k % 20 == 0 or k == len(trays):
            print(f"[{k}/{len(trays)}] khay")

    df = pd.DataFrame(rows)
    df.to_csv(cfg.path("tray_crops"), index=False)
    st = pd.DataFrame(stats)
    cfg.path("reports_dir").mkdir(parents=True, exist_ok=True)
    st.to_csv(cfg.path("reports_dir") / "tray_segmentation.csv", index=False)
    print("\nChất lượng tách hạt trên khay (theo tập):")
    for sp, g in st.groupby("split"):
        print(f"  {sp:5s}: {g['matched'].sum()}/{g['gt'].sum()} hạt ghép được "
              f"({100 * g['matched'].sum() / max(1, g['gt'].sum()):.1f}%), "
              f"đếm đúng {100 * (g['gt'] == g['pred']).mean():.0f}% khay, {g['sec'].mean():.2f}s/khay")
    print("\nSố ảnh hạt theo lớp:")
    print(pd.crosstab(df["label"], df["split"]).reindex(cfg.class_list, fill_value=0).to_string())
    print(f"\n-> {cfg.path('tray_crops')}")


if __name__ == "__main__":
    main()
