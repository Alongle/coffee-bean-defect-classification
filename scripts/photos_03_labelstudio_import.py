"""(Luồng ảnh tự chụp, tùy chọn) Bước 3 – Đọc file export JSON của Label Studio -> labels.csv + gt_boxes.csv.

- labels.csv   : crop_id, image_id, label  (nhãn từng hạt do module tách hạt sinh ra)
- gt_boxes.csv : hộp bao ground truth từng hạt trên ảnh gốc (kể cả hạt module bỏ sót),
                 dùng để đánh giá đếm hạt và làm dữ liệu cho baseline YOLO.

Ghép hộp Label Studio với hạt trong manifest: trước hết theo id (hộp gán sẵn giữ
nguyên id = crop_id), sau đó ghép tối ưu theo IoU (thuật toán Hungarian) với
ngưỡng --iou.

Ví dụ:
    python scripts/photos_03_labelstudio_import.py --export labelstudio/export.json
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
from _common import ROOT, base_parser, get_cfg
from scipy.optimize import linear_sum_assignment

from coffeecv.data import image_id_from_path
from coffeecv.metrics import box_iou


def image_id_of_task(task: dict, raw_root: Path) -> str:
    if "image_id" in task.get("data", {}):
        return task["data"]["image_id"]
    url = task["data"]["image"]
    q = parse_qs(urlparse(url).query)
    rel = unquote(q["d"][0]) if "d" in q else unquote(urlparse(url).path).split("/")[-1]
    return image_id_from_path(ROOT / rel, raw_root)


def final_annotation(task: dict) -> list | None:
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    anns.sort(key=lambda a: a.get("updated_at") or a.get("created_at") or "")
    return anns[-1]["result"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--export", required=True, help="file JSON export từ Label Studio")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--mode", choices=["auto", "regions", "crops"], default="auto")
    args = p.parse_args()
    cfg = get_cfg(args)
    classes = set(cfg.class_list)

    tasks = json.loads(Path(args.export).read_text(encoding="utf-8"))
    man = pd.read_csv(cfg.path("manifest"))
    by_img = {k: g for k, g in man.groupby("image_id")}
    raw_root = cfg.path("raw_images")

    labels, gt_rows = [], []
    stats = {"tasks": 0, "skipped": 0, "matched": 0, "seg_extra": 0, "seg_missed": 0, "bad_label": 0}
    for task in tasks:
        result = final_annotation(task)
        if result is None:
            stats["skipped"] += 1
            continue
        stats["tasks"] += 1
        mode = args.mode
        if mode == "auto":
            mode = "crops" if any(r.get("type") == "choices" for r in result) else "regions"

        if mode == "crops":
            cid = task["data"].get("crop_id")
            ch = [r for r in result if r.get("type") == "choices"]
            if cid and ch:
                lab = ch[0]["value"]["choices"][0]
                if lab in classes:
                    labels.append({"crop_id": cid, "image_id": task["data"].get("image_id", ""), "label": lab})
                else:
                    stats["bad_label"] += 1
            continue

        iid = image_id_of_task(task, raw_root)
        beans = by_img.get(iid)
        rects = [r for r in result if r.get("type") == "rectanglelabels" and r["value"].get("rectanglelabels")]
        gts = []
        for r in rects:
            v = r["value"]
            W, H = r["original_width"], r["original_height"]
            lab = v["rectanglelabels"][0]
            if lab not in classes:
                stats["bad_label"] += 1
                continue
            gts.append({"ls_id": r.get("id"), "label": lab,
                        "box": (v["x"] * W / 100, v["y"] * H / 100, v["width"] * W / 100, v["height"] * H / 100)})

        match = {}  # gt index -> crop_id
        if beans is not None and len(gts):
            ids = set(beans["crop_id"])
            for gi, g in enumerate(gts):
                if g["ls_id"] in ids:
                    match[gi] = g["ls_id"]
            rest_g = [gi for gi in range(len(gts)) if gi not in match]
            used = set(match.values())
            rest_b = beans[~beans["crop_id"].isin(used)]
            if rest_g and len(rest_b):
                iou = np.array([[box_iou(gts[gi]["box"], (b.x, b.y, b.w, b.h)) for b in rest_b.itertuples()]
                                for gi in rest_g])
                ri, ci = linear_sum_assignment(-iou)
                for a, b in zip(ri, ci):
                    if iou[a, b] >= args.iou:
                        match[rest_g[a]] = rest_b["crop_id"].iloc[b]

        for gi, g in enumerate(gts):
            x, y, w, h = g["box"]
            cid = match.get(gi, "")
            gt_rows.append({"image_id": iid, "gt_idx": gi, "x": round(x, 1), "y": round(y, 1),
                            "w": round(w, 1), "h": round(h, 1), "label": g["label"], "crop_id": cid})
            if cid:
                labels.append({"crop_id": cid, "image_id": iid, "label": g["label"]})
        n_b = 0 if beans is None else len(beans)
        stats["matched"] += len(match)
        stats["seg_extra"] += n_b - len(match)
        stats["seg_missed"] += len(gts) - len(match)

    out_l = cfg.path("labels")
    pd.DataFrame(labels).drop_duplicates("crop_id", keep="last").to_csv(out_l, index=False)
    if gt_rows:
        pd.DataFrame(gt_rows).to_csv(out_l.parent / "gt_boxes.csv", index=False)
    lab_df = pd.DataFrame(labels)
    print(f"Task đã gán: {stats['tasks']} (bỏ qua {stats['skipped']} chưa gán)")
    if gt_rows:
        print(f"Hạt ghép được: {stats['matched']} | hộp thừa của module tách hạt: {stats['seg_extra']} "
              f"| hạt module bỏ sót: {stats['seg_missed']}")
    if stats["bad_label"]:
        print(f"[!] {stats['bad_label']} nhãn không thuộc danh sách lớp – đã bỏ")
    if len(lab_df):
        print("\nPhân bố nhãn:\n" + lab_df["label"].value_counts().to_string())
    print(f"\n-> {out_l}")


if __name__ == "__main__":
    main()
