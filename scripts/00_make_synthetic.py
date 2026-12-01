"""Bước 0 (chỉ để kiểm thử) – Sinh dữ liệu TỔNG HỢP để chạy thử pipeline.

  public    : giả lập 2 bộ dữ liệu công khai (mỗi ảnh 1 hạt, thư mục theo lớp,
              tên thư mục giống Kaggle 17 lỗi và USK-Coffee, nền và độ phóng khác nhau)
              -> thư mục datasets.*.dir trong config (từ chối ghi nếu đã có dữ liệu)
  images    : ảnh khay nhiều hạt (luồng ảnh tự chụp, tùy chọn)
  ls-export : file export Label Studio giả cho luồng ảnh tự chụp

    python scripts/00_make_synthetic.py --config configs/smoke.yaml public --per-class 25
KHÔNG đưa kết quả trên dữ liệu tổng hợp vào báo cáo.
"""
from __future__ import annotations

import json
import uuid

import cv2
import numpy as np
from _common import ROOT, base_parser, get_cfg, imwrite, resolve

from coffeecv.synthetic import make_image

GT_DIR = ROOT / "data" / "synthetic_gt"


def cmd_images(cfg, args):
    rng = np.random.default_rng(args.seed)
    raw = cfg.path("raw_images")
    GT_DIR.mkdir(parents=True, exist_ok=True)
    # Tần suất lớp lệch như thực tế: hạt tốt chiếm đa số.
    probs = np.array([0.45, 0.11, 0.11, 0.11, 0.11, 0.11])
    pool = [c for c, p in zip(cfg.class_list, probs) for _ in range(int(p * 100))]
    for sess in args.sessions:
        for i in range(args.n // len(args.sessions)):
            img, gt, beans = make_image(int(rng.integers(25, 45)), pool, rng, touch_prob=0.25)
            name = f"syn_{i:04d}"
            imwrite(raw / sess / f"{name}.jpg", img)
            np.savez_compressed(GT_DIR / f"{sess}__{name}.npz", gt=gt,
                                classes=np.array([b["class"] for b in beans]),
                                ids=np.array([b["id"] for b in beans]))
    print(f"Đã sinh {args.n} ảnh tổng hợp vào {raw}")


KAGGLE_DIRS = {
    "Full Black": "black", "Partial Black": "black", "Full Sour": "brown_sour", "Partial Sour": "brown_sour",
    "Broken": "broken", "Cut": "broken", "Severe Insect Damange": "insect_damaged",
    "Slight Insect Damage": "insect_damaged", "Fungus Damange": "moldy",
    "Dry Cherry": "other_defect", "Fade": "other_defect", "Floater": "other_defect", "Husk": "other_defect",
    "Immature": "other_defect", "Parchment": "other_defect", "Shell": "other_defect", "Withered": "other_defect",
}


def cmd_public(cfg, args):
    from coffeecv.synthetic import make_single_bean
    rng = np.random.default_rng(args.seed)
    kdir, udir = resolve(cfg["datasets"]["kaggle17"]["dir"]), resolve(cfg["datasets"]["usk"]["dir"])
    for d in (kdir, udir):
        if d.exists() and any(d.rglob("*.*")) and not args.force:
            raise SystemExit(f"{d} đã có dữ liệu – không ghi đè dữ liệu thật (dùng --force nếu chắc chắn).")
    for folder, cls in KAGGLE_DIRS.items():
        for i in range(args.per_class):
            img = make_single_bean(cls, rng, 500, (90, 60), (225, 225, 220))
            imwrite(kdir / folder / f"{folder.replace(' ', '_')}_{i}.jpg", img)
    for split, n in (("train", args.per_class * 6), ("test", args.per_class * 2)):
        for cls_dir, cls in (("premium", "good"), ("defect", "black")):
            for i in range(n // 2 if cls_dir == "defect" else n):
                img = make_single_bean(cls, rng, 256, (40, 27), (70, 75, 85))  # nền tối, phóng nhỏ hơn
                imwrite(udir / split / cls_dir / f"{cls_dir}_{split}_{i}.png", img)
    print(f"Đã sinh dữ liệu giả lập vào {kdir} và {udir}")


def cmd_ls_export(cfg, args):
    """Tạo file giống export JSON của Label Studio (RectangleLabels) từ ground truth."""
    tasks = []
    for f in sorted(GT_DIR.glob("*.npz")):
        d = np.load(f)
        gt, classes, ids = d["gt"], d["classes"], d["ids"]
        H, W = gt.shape
        sess, name = f.stem.split("__", 1)
        results = []
        for cid, cls in zip(ids, classes):
            ys, xs = np.nonzero(gt == cid)
            if len(xs) == 0:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            results.append({
                "id": uuid.uuid4().hex[:10], "type": "rectanglelabels",
                "from_name": "label", "to_name": "image",
                "original_width": W, "original_height": H,
                "value": {"x": 100 * x0 / W, "y": 100 * y0 / H,
                          "width": 100 * (x1 - x0) / W, "height": 100 * (y1 - y0) / H,
                          "rotation": 0, "rectanglelabels": [str(cls)]},
            })
        tasks.append({"id": len(tasks) + 1,
                      "data": {"image": f"/data/local-files/?d=data/raw/{sess}/{name}.jpg"},
                      "annotations": [{"result": results, "was_cancelled": False}]})
    out = GT_DIR / "ls_export.json"
    out.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    print(f"Đã tạo export giả {len(tasks)} ảnh -> {out}")


def main():
    p = base_parser(__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("images")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--sessions", nargs="+", default=["synA_L1", "synB_L2"])
    sub.add_parser("ls-export")
    pb = sub.add_parser("public")
    pb.add_argument("--per-class", type=int, default=25, help="số ảnh mỗi thư mục lớp Kaggle")
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument("--force", action="store_true")
    args = p.parse_args()
    cfg = get_cfg(args)
    {"images": cmd_images, "ls-export": cmd_ls_export, "public": cmd_public}[args.cmd](cfg, args)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    main()
