"""Bước 0 (chỉ để kiểm thử) – Sinh ảnh hạt TỔNG HỢP và file export Label Studio giả.

Dùng khi chưa có ảnh thật, để chạy thử toàn bộ pipeline đầu-cuối:
    python scripts/00_make_synthetic.py images --n 40
    python scripts/01_segment.py --overlay
    python scripts/00_make_synthetic.py ls-export      # giả lập người gán nhãn
    python scripts/03_labelstudio_import.py --export data/synthetic_gt/ls_export.json
KHÔNG đưa kết quả trên ảnh tổng hợp vào báo cáo.
"""
from __future__ import annotations

import json
import uuid

import cv2
import numpy as np
from _common import ROOT, base_parser, get_cfg, imwrite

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
    args = p.parse_args()
    cfg = get_cfg(args)
    {"images": cmd_images, "ls-export": cmd_ls_export}[args.cmd](cfg, args)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    main()
