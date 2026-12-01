"""Bước 7 – Baseline 2: YOLOv8n phát hiện + phân loại hạt trực tiếp trên ảnh mẫu.

Trả lời câu hỏi "DIP có giúp ích không?": YOLO bỏ qua bước tách hạt bằng DIP,
học cả vị trí lẫn loại lỗi từ ảnh toàn cảnh.

Dữ liệu YOLO là các khay ghép ở bước 5 (hộp bao biết chính xác), cùng phân
chia train/val/test với CNN/SVM nên so sánh công bằng.

    python scripts/07_baseline_yolo.py prepare
    python scripts/07_baseline_yolo.py train            # cần: pip install ultralytics
    (đánh giá trên test: scripts/08_evaluate.py --methods yolo ...)
"""
from __future__ import annotations

import shutil

import pandas as pd
import yaml
from _common import base_parser, get_cfg, resolve


def cmd_prepare(cfg, args):
    tr = cfg.path("trays_dir")
    if not (tr / "trays.csv").exists():
        raise SystemExit("Chưa có khay – chạy scripts/03_make_trays.py trước.")
    gt = pd.read_csv(tr / "gt_boxes.csv")
    trays = pd.read_csv(tr / "trays.csv")
    c2i = cfg.class_to_idx
    root = cfg.path("yolo_dir")
    if root.exists():
        shutil.rmtree(root)

    n = {"train": 0, "val": 0, "test": 0}
    by_img = {k: g for k, g in gt.groupby("image_id")}
    for r in trays.itertuples():
        src = resolve(r.image_path)
        W, H = r.img_w, r.img_h
        img_dst = root / "images" / r.split / f"{r.image_id}{src.suffix.lower()}"
        lbl_dst = root / "labels" / r.split / f"{r.image_id}.txt"
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, img_dst)  # copy thay vì symlink: Windows cần quyền admin để symlink
        lines = []
        for b in by_img.get(r.image_id, pd.DataFrame()).itertuples():
            cx, cy = (b.x + b.w / 2) / W, (b.y + b.h / 2) / H
            lines.append(f"{c2i[b.label]} {cx:.6f} {cy:.6f} {b.w / W:.6f} {b.h / H:.6f}")
        lbl_dst.write_text("\n".join(lines), encoding="utf-8")
        n[r.split] += 1

    data = {"path": str(root.resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {i: c for i, c in enumerate(cfg.class_list)}}
    (root / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Dataset YOLO: {n} ảnh -> {root / 'data.yaml'}")


def cmd_train(cfg, args):
    from ultralytics import YOLO
    yc = cfg["yolo"]
    data = cfg.path("yolo_dir") / "data.yaml"
    if not data.exists():
        raise SystemExit("Chạy 'prepare' trước.")
    model = YOLO(yc["model"])
    proj = cfg.path("models_dir") / "yolo"
    model.train(data=str(data), imgsz=int(yc["imgsz"]), epochs=args.epochs or int(yc["epochs"]),
                batch=int(yc["batch"]), device=args.device, project=str(proj), name="yolov8n",
                exist_ok=True, seed=cfg["split"]["seed"], patience=20,
                # tăng cường phù hợp ảnh chụp từ trên xuống: xoay/lật tự do, hue nhỏ
                degrees=180, flipud=0.5, fliplr=0.5, hsv_h=0.005, hsv_s=0.3, hsv_v=0.2, mosaic=0.5)
    best = proj / "yolov8n" / "weights" / "best.pt"
    shutil.copy2(best, cfg.path("models_dir") / "yolov8n_best.pt")
    print(f"-> {cfg.path('models_dir') / 'yolov8n_best.pt'}")


def main():
    p = base_parser(__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int)
    t.add_argument("--device", default="cpu", help="cpu | 0 (GPU)")
    args = p.parse_args()
    cfg = get_cfg(args)
    {"prepare": cmd_prepare, "train": cmd_train}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
