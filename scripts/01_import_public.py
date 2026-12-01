"""Bước 1 – Nhập dữ liệu công khai (Kaggle 17 lỗi + USK-Coffee) qua chuỗi DIP.

Mỗi ảnh (một hạt) -> tách nền -> cutout RGBA chuẩn hóa kích thước -> ảnh hạt
nền trắng 224x224 cho CNN/SVM. Ghi manifest.csv và labels.csv (nhãn lấy từ tên
thư mục, ánh xạ theo configs/default.yaml > datasets).

Mỗi bộ chạy 2 lượt: lượt 1 đo diện tích hạt của mọi ảnh để lấy trung vị (hệ số
chuẩn hóa kích thước), lượt 2 cắt và lưu.

    python scripts/01_import_public.py                 # mọi bộ trong config
    python scripts/01_import_public.py --only kaggle17 # một bộ
    python scripts/01_import_public.py --overlay 30    # lưu 30 ảnh kiểm tra tách nền / bộ
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pandas as pd
from _common import base_parser, get_cfg, imread, imwrite, rel, resolve

from coffeecv.data import MANIFEST_COLS
from coffeecv.public_data import crop_from_cutout, extract_bean, list_class_images, make_cutout


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.strip().lower()).strip("-")


def main():
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="+", help="chỉ nhập các bộ này")
    p.add_argument("--overlay", type=int, default=20, help="số ảnh kiểm tra tách nền lưu cho mỗi bộ")
    args = p.parse_args()
    cfg = get_cfg(args)
    ic, sc = cfg["ingest"], dict(cfg["segment"])
    sc["bg_mode"] = ic["bg_mode"]
    pre = dict(cfg["preprocess"])
    pre["white_balance"] = ic["white_balance"]
    target = float(ic["target_diameter"])
    canvas = int(round(float(sc["crop_canvas_factor"]) * target))
    out_size, bg = int(sc["crop_size"]), int(sc["bg_value"])
    rng = np.random.default_rng(cfg["split"]["seed"])

    # ---- Lượt 1 (mọi bộ): chọn ảnh, đo đường kính hạt trung vị ----
    plans = []
    for name, ds in cfg["datasets"].items():
        if args.only and name not in args.only:
            continue
        root = resolve(ds["dir"])
        items = list_class_images(root, ds["mapping"])
        if not items:
            print(f"[{name}] KHÔNG thấy ảnh nào khớp mapping trong {root} – bỏ qua")
            continue
        # Giới hạn số ảnh mỗi lớp (lấy ngẫu nhiên nhưng cố định theo seed)
        caps = ds.get("max_per_class") or {}
        df = pd.DataFrame(items, columns=["path", "orig", "label"])
        keep = []
        for lab, g in df.groupby("label"):
            cap = caps.get(lab)
            keep.append(g.sample(n=cap, random_state=int(rng.integers(1 << 31))) if cap and len(g) > cap else g)
        df = pd.concat(keep).sort_values("path").reset_index(drop=True)
        print(f"[{name}] {len(df)} ảnh: " + ", ".join(f"{k}={v}" for k, v in df['label'].value_counts().items()))

        areas, failed = {}, []
        t0 = time.perf_counter()
        for r in df.itertuples():
            b = extract_bean(imread(r.path), pre, sc, float(ic["min_area_frac"]))
            if b is None:
                failed.append(r.path)
            else:
                areas[r.path] = b["area"] / (b["scale"] ** 2)  # diện tích trên ảnh gốc
        if not areas:
            print(f"[{name}] tách hạt thất bại toàn bộ – kiểm tra nền ảnh")
            continue
        med_d = 2 * np.sqrt(np.median(list(areas.values())) / np.pi)
        print(f"[{name}] đường kính hạt trung vị {med_d:.0f}px; tách hỏng {len(failed)} ảnh; "
              f"{1000 * (time.perf_counter() - t0) / len(df):.0f} ms/ảnh")
        plans.append((name, df, set(failed), med_d))

    # Cân bằng độ phân giải hiệu dụng: mọi hạt được thu về đường kính d_min (bộ có
    # độ phân giải thấp nhất) rồi mới phóng lên target_diameter. Nếu không, hạt từ
    # bộ ảnh nhỏ (USK 256px, toàn hạt tốt) sẽ mờ hơn hạt từ bộ ảnh lớn (Kaggle
    # 500px, toàn hạt lỗi) và mô hình có thể học "mờ = hạt tốt".
    d_min = min(p[3] for p in plans) if plans else 0
    match = bool(ic.get("match_resolution", True))

    rows, labels = [], []
    for name, df, failed, med_d in plans:
        k_low = (d_min / med_d) if match else (target / med_d)
        k_up = (target / d_min) if match else 1.0
        print(f"[{name}] hệ số: thu {k_low:.3f} rồi phóng {k_up:.3f} (đường kính chuẩn {target:.0f}px)")
        # Lượt 2: cắt, chuẩn hóa, lưu. Ảnh kiểm tra lấy đều từ các lớp gốc.
        per = max(1, int(np.ceil(args.overlay / max(1, df["orig"].nunique()))))
        ov_paths = set(df.groupby("orig").head(per)["path"]) if args.overlay else set()
        for r in df.itertuples():
            if r.path in failed:
                continue
            img = imread(r.path)
            b = extract_bean(img, pre, sc, float(ic["min_area_frac"]))
            cut = make_cutout(b, k_low / b["scale"])
            if abs(k_up - 1) > 1e-3:
                cut = cv2.resize(cut, (max(1, round(cut.shape[1] * k_up)), max(1, round(cut.shape[0] * k_up))),
                                 interpolation=cv2.INTER_AREA if k_up < 1 else cv2.INTER_CUBIC)
            crop = crop_from_cutout(cut, canvas, out_size, bg)
            cid = f"{name}__{slug(r.orig)}__{slug(r.path.stem)}"
            cpath = cfg.path("cutouts_dir") / name / r.label / f"{cid}.png"
            kpath = cfg.path("crops_dir") / name / r.label / f"{cid}.png"
            imwrite(cpath, cut)
            imwrite(kpath, crop)
            s = b["scale"]
            x, y, w, h = b["bbox"]
            rows.append({
                "crop_id": cid, "image_id": cid, "source": name, "session": name,
                "image_path": rel(r.path), "bean_id": 0, "crop_path": rel(kpath),
                "x": round(x / s, 1), "y": round(y / s, 1), "w": round(w / s, 1), "h": round(h / s, 1),
                "area": round(b["area"] / s / s), "split_from_cluster": 0, "scale": round(s, 5),
                "img_w": img.shape[1], "img_h": img.shape[0],
                "cutout_path": rel(cpath), "orig_class": r.orig,
            })
            labels.append({"crop_id": cid, "image_id": cid, "label": r.label})
            if r.path in ov_paths:
                vis = b["color"].copy()
                cnts, _ = cv2.findContours(b["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(vis, cnts, -1, (0, 0, 255), 2)
                side = cv2.resize(crop, (vis.shape[0], vis.shape[0]))
                imwrite(cfg.path("overlays_dir") / name / f"{cid}.jpg", np.hstack([vis, side]))
        if failed:
            cfg.path("reports_dir").mkdir(parents=True, exist_ok=True)
            out = cfg.path("reports_dir") / f"ingest_failed_{name}.csv"
            pd.DataFrame({"path": [rel(f) for f in failed]}).to_csv(out, index=False)
            print(f"[{name}] danh sách ảnh tách hỏng -> {out}")

    if not rows:
        raise SystemExit("Không nhập được ảnh nào. Kiểm tra thư mục data/public/... (xem data/README.md)")
    man = pd.DataFrame(rows, columns=MANIFEST_COLS)
    lab = pd.DataFrame(labels)
    if args.only and cfg.path("manifest").exists():  # giữ các bộ khác đã nhập trước đó
        old = pd.read_csv(cfg.path("manifest"))
        man = pd.concat([old[~old["source"].isin(args.only)], man], ignore_index=True)
        oldl = pd.read_csv(cfg.path("labels"))
        lab = pd.concat([oldl[oldl["crop_id"].isin(man["crop_id"]) & ~oldl["crop_id"].isin(lab["crop_id"])], lab])
    cfg.path("manifest").parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(cfg.path("manifest"), index=False, encoding="utf-8")
    lab.to_csv(cfg.path("labels"), index=False, encoding="utf-8")
    print(f"\nĐã nhập {len(man)} hạt -> {cfg.path('manifest')}")
    print(pd.crosstab(lab["label"], man.set_index("crop_id").loc[lab["crop_id"], "source"].to_numpy())
          .reindex(cfg.class_list, fill_value=0).to_string())
    print(f"Ảnh kiểm tra tách nền: {cfg.path('overlays_dir')}")


if __name__ == "__main__":
    main()
