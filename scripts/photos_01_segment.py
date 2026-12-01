"""(Luồng ảnh tự chụp, tùy chọn) Bước 1 – Tách hạt hàng loạt: ảnh mẫu -> ảnh từng hạt + manifest.csv.

Ví dụ:
    python scripts/photos_01_segment.py                       # ảnh tự chụp trong data/raw
    python scripts/photos_01_segment.py --limit 5 --overlay   # thử nhanh 5 ảnh, lưu ảnh kiểm tra
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from _common import base_parser, get_cfg, imread, imwrite, rel

from coffeecv.data import (MANIFEST_COLS, crop_id, image_id_from_path, list_images,
                           session_from_path)
from coffeecv.segment import draw_overlay, segment_image


def main():
    p = base_parser(__doc__)
    p.add_argument("--input", help="thư mục ảnh (mặc định paths.raw_images)")
    p.add_argument("--source", default="self", help="self | public | ... (ghi vào manifest)")
    p.add_argument("--overlay", action="store_true", help="lưu ảnh viền hạt để kiểm tra")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--append", action="store_true", help="nối thêm vào manifest hiện có")
    args = p.parse_args()
    cfg = get_cfg(args)

    root = Path(args.input).resolve() if args.input else cfg.path("raw_images")
    crops_dir, ov_dir = cfg.path("crops_dir"), cfg.path("overlays_dir")
    images = list_images(root)
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"Không tìm thấy ảnh trong {root}")

    rows, times, n_warn = [], [], 0
    for k, path in enumerate(images, 1):
        img = imread(path)
        t0 = time.perf_counter()
        res = segment_image(img, cfg["preprocess"], cfg["segment"])
        times.append(time.perf_counter() - t0)
        iid = image_id_from_path(path, root)
        sess = session_from_path(path, root)
        s = res.scale
        for b in res.beans:
            cid = crop_id(iid, b.bean_id)
            cpath = crops_dir / iid / f"{cid}.png"
            imwrite(cpath, b.crop)
            x, y, w, h = b.bbox
            rows.append({
                "crop_id": cid, "image_id": iid, "source": args.source, "session": sess,
                "image_path": rel(path),
                "bean_id": b.bean_id,
                "crop_path": rel(cpath),
                "x": round(x / s, 1), "y": round(y / s, 1), "w": round(w / s, 1), "h": round(h / s, 1),
                "area": round(b.area / s / s), "split_from_cluster": int(b.split_from_cluster),
                "scale": round(s, 5), "img_w": img.shape[1], "img_h": img.shape[0],
            })
        if args.overlay:
            imwrite(ov_dir / f"{iid}.jpg", draw_overlay(res))
        n_warn += len(res.warnings)
        for w in res.warnings:
            print(f"  [!] {iid}: {w}")
        print(f"[{k}/{len(images)}] {iid}: {len(res.beans)} hạt, {times[-1]:.2f}s")

    df = pd.DataFrame(rows, columns=MANIFEST_COLS)
    out = cfg.path("manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out.exists():
        old = pd.read_csv(out)
        old = old[~old["image_id"].isin(df["image_id"].unique())]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"\nĐã ghi {len(rows)} hạt từ {len(images)} ảnh -> {out}")
    print(f"Thời gian tách hạt TB: {sum(times) / len(times):.2f}s/ảnh; cảnh báo: {n_warn}")


if __name__ == "__main__":
    main()
