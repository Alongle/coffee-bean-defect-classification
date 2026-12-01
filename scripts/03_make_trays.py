"""Bước 3 – Ghép khay nhiều hạt từ cutout (đánh giá đầu-cuối + dữ liệu cho YOLO).

Khay của tập nào chỉ dùng hạt của tập đó. Mỗi hạt xuất hiện trays.rounds[tập]
lần (mỗi lần xoay và vị trí khác nhau). Kết quả:
    data/trays/images/<tập>/tray_<tập>_0000.jpg
    data/trays/trays.csv     image_id, image_path, split, n_beans
    data/trays/gt_boxes.csv  image_id, gt_idx, x, y, w, h, label, crop_id

    python scripts/03_make_trays.py
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from _common import base_parser, get_cfg, imwrite, rel, resolve

from coffeecv.public_data import read_rgba
from coffeecv.trays import compose_tray


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = get_cfg(args)
    tc = cfg["trays"]
    target = float(cfg["ingest"]["target_diameter"])
    rng = np.random.default_rng(cfg["split"]["seed"])

    man = pd.read_csv(cfg.path("manifest"))
    lab = pd.read_csv(cfg.path("labels"))
    sp = pd.read_csv(cfg.path("splits"))
    df = man.merge(lab[["crop_id", "label"]], on="crop_id").merge(sp[["image_id", "split"]], on="image_id")
    df = df[df["cutout_path"].notna() & df["label"].isin(cfg.class_list)]
    if df.empty:
        raise SystemExit("Không có cutout nào – chạy scripts/01_import_public.py và 02_split.py trước.")

    root = cfg.path("trays_dir")
    if root.exists():
        shutil.rmtree(root)
    trays, gts = [], []
    for split, part in df.groupby("split"):
        rounds = int(tc["rounds"].get(split, 1))
        items = [(r.cutout_path, r.label, r.crop_id) for r in part.itertuples()] * rounds
        order = rng.permutation(len(items))
        i, k = 0, 0
        while i < len(order):
            n = int(rng.integers(int(tc["beans_min"]), int(tc["beans_max"]) + 1))
            chunk = [items[j] for j in order[i:i + n]]
            i += n
            beans = [(read_rgba(resolve(c)), lb, cid) for c, lb, cid in chunk]
            img, gt = compose_tray(beans, rng, target, float(tc["touch_prob"]))
            iid = f"tray_{split}_{k:04d}"
            path = root / "images" / split / f"{iid}.jpg"
            imwrite(path, img)
            trays.append({"image_id": iid, "image_path": rel(path), "split": split, "n_beans": len(gt),
                          "img_w": img.shape[1], "img_h": img.shape[0]})
            for gi, g in enumerate(gt):
                gts.append({"image_id": iid, "gt_idx": gi, **g})
            k += 1
        print(f"[{split}] {k} khay, {sum(t['n_beans'] for t in trays if t['split'] == split)} hạt "
              f"(mỗi hạt x{rounds})")
    pd.DataFrame(trays).to_csv(root / "trays.csv", index=False)
    pd.DataFrame(gts).to_csv(root / "gt_boxes.csv", index=False)
    print(f"-> {root / 'trays.csv'}")


if __name__ == "__main__":
    main()
