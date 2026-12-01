"""Bước 2 – Chia train/val/test 70/15/15 THEO ẢNH.

Dữ liệu công khai (mỗi ảnh một hạt): chia phân tầng chính xác theo (nguồn, lớp),
nên lớp hiếm như "moldy" vẫn có mặt ở cả 3 tập. Kết quả cố định theo seed.

    python scripts/02_split.py
"""
from __future__ import annotations

import pandas as pd
from _common import base_parser, get_cfg

from coffeecv.data import split_by_image


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = get_cfg(args)
    sc = cfg["split"]

    man = pd.read_csv(cfg.path("manifest"))
    lab = pd.read_csv(cfg.path("labels"))
    df = man.merge(lab[["crop_id", "label"]], on="crop_id")
    df = df[df["label"].isin(cfg.class_list)]
    if df.empty:
        raise SystemExit("Chưa có hạt nào được gán nhãn.")

    sp = split_by_image(df, cfg.class_list, tuple(sc["ratios"]), sc["seed"], tuple(sc["test_sources"]))
    sp.to_csv(cfg.path("splits"), index=False)

    df = df.merge(sp[["image_id", "split"]], on="image_id")
    table = pd.crosstab(df["label"], df["split"]).reindex(index=cfg.class_list, fill_value=0)
    table = table.reindex(columns=[c for c in ("train", "val", "test") if c in table.columns])
    table.loc["Tổng hạt"] = table.sum()
    imgs = sp["split"].value_counts()
    print("Số ảnh:", {k: int(imgs.get(k, 0)) for k in ("train", "val", "test")})
    print(table.to_string())
    print("\nTheo session (số ảnh):")
    print(pd.crosstab(sp["session"], sp["split"]).to_string())
    print(f"\n-> {cfg.path('splits')}")
    cfg.path("reports_dir").mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.path("reports_dir") / "split_summary.csv")


if __name__ == "__main__":
    main()
