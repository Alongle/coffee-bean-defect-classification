"""Bước 8 – Đánh giá ĐẦU-CUỐI và so sánh 3 phương án trên các khay của tập test.

Mỗi phương án nhận ảnh khay (nhiều hạt), trả về danh sách hạt (hộp + lớp). Dự đoán được
ghép với ground truth (gt_boxes.csv) bằng Hungarian theo IoU >= yolo.iou_match.

Chỉ số:
- Phân loại theo hạt: accuracy, F1 từng lớp, F1 macro, confusion matrix.
  Hạt thật bị bỏ sót được tính là dự đoán sai (cột "missed") nên F1 phản ánh
  cả lỗi tách hạt lẫn lỗi phân loại.
- Tách/đếm hạt: tỉ lệ ảnh đếm đúng tuyệt đối, MAE số hạt, số hạt thừa/sót.
- Nghiệp vụ: sai số tuyệt đối % hạt lỗi của mẫu (căn cứ xếp hạng lô).
- Vận hành: thời gian xử lý mỗi ảnh trên CPU (trung bình, p95).

    python scripts/08_evaluate.py --methods svm cnn yolo
"""
from __future__ import annotations

import json
import time

import cv2
import numpy as np
import pandas as pd
from _common import base_parser, get_cfg, imread, imwrite, resolve
from scipy.optimize import linear_sum_assignment

from coffeecv.metrics import box_iou, classification_metrics, count_accuracy, plot_confusion

# BGR, một màu riêng cho mỗi lớp: tốt, đen, nâu/chua, vỡ, sâu đục, mốc, lỗi khác
PALETTE = [(60, 180, 75), (30, 30, 30), (40, 80, 160), (0, 140, 255), (40, 40, 220), (180, 60, 160), (200, 160, 0)]
SHORT = {"good": "", "black": "den", "brown_sour": "nau/chua", "broken": "vo", "insect_damaged": "sau",
         "moldy": "moc", "other_defect": "khac"}


def build_predictor(method, cfg, args):
    from coffeecv.predictors import SegmentClassifyPredictor, SVMClassifier, YoloPredictor
    mdir = cfg.path("models_dir")
    if method == "svm":
        return SegmentClassifyPredictor(cfg, SVMClassifier(mdir / "svm.joblib"))
    if method == "cnn":
        from coffeecv.cnn import CNNClassifier
        ck = args.cnn_ckpt or mdir / f"cnn_{cfg['cnn']['arch']}.pt"
        return SegmentClassifyPredictor(cfg, CNNClassifier(ck))
    if method == "yolo":
        yc = cfg["yolo"]
        return YoloPredictor(mdir / "yolov8n_best.pt", int(yc["imgsz"]), float(yc["conf"]))
    raise ValueError(method)


def match(gt_boxes, pred_boxes, thr):
    if not len(gt_boxes) or not len(pred_boxes):
        return {}
    iou = np.array([[box_iou(g, p) for p in pred_boxes] for g in gt_boxes])
    ri, ci = linear_sum_assignment(-iou)
    return {int(a): int(b) for a, b in zip(ri, ci) if iou[a, b] >= thr}


def draw(img, preds, names):
    vis = img.copy()
    t = max(2, img.shape[1] // 600)
    for p in preds:
        x, y, w, h = (int(v) for v in p["box"])
        col = PALETTE[p["cls"] % len(PALETTE)]
        if "contour" in p:
            cnt = (p["contour"] / p["scale"]).astype(np.int32)  # contour trên ảnh đã resize
            cv2.drawContours(vis, [cnt], -1, col, t)
        else:
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, t)
        if p["cls"] != 0:
            cv2.putText(vis, SHORT.get(names[p["cls"]], names[p["cls"]]), (x, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, col, t)
    return vis


def main():
    p = base_parser(__doc__)
    p.add_argument("--methods", nargs="+", default=["svm", "cnn", "yolo"])
    p.add_argument("--split", default="test")
    p.add_argument("--cnn-ckpt")
    p.add_argument("--source", choices=["trays", "photos"], default="trays",
                   help="trays: khay ghép từ dữ liệu công khai (mặc định); photos: ảnh tự chụp")
    p.add_argument("--n-vis", type=int, default=6, help="số ảnh minh họa lưu cho mỗi phương án")
    args = p.parse_args()
    cfg = get_cfg(args)
    names = cfg.class_list
    n_cls = len(names)
    thr = float(cfg["yolo"]["iou_match"])
    out = cfg.path("reports_dir")

    if args.source == "trays":
        tr = cfg.path("trays_dir")
        gt = pd.read_csv(tr / "gt_boxes.csv")
        imgs = pd.read_csv(tr / "trays.csv")
    else:  # ảnh tự chụp đã gán nhãn bằng Label Studio
        gt = pd.read_csv(cfg.path("labels").parent / "gt_boxes.csv")
        man = pd.read_csv(cfg.path("manifest"))
        imgs = man.groupby("image_id")["image_path"].first().reset_index().merge(
            pd.read_csv(cfg.path("splits"))[["image_id", "split"]], on="image_id")
    paths = imgs.set_index("image_id")["image_path"]
    ids = imgs[imgs["split"] == args.split]["image_id"].tolist()
    if not ids:
        raise SystemExit(f"Không có ảnh nào trong tập {args.split}.")
    print(f"Đánh giá {len(ids)} ảnh tập {args.split}")

    summary = []
    for method in args.methods:
        try:
            pred_fn = build_predictor(method, cfg, args)
        except (FileNotFoundError, ImportError, ModuleNotFoundError) as e:
            print(f"[{method}] bỏ qua: {e}")
            continue
        img0 = imread(resolve(paths[ids[0]]))
        pred_fn.predict(img0)  # khởi động (nạp mô hình, cấp phát bộ nhớ) – không tính giờ

        y_true, y_pred, times, tc, pc, extra, defect_err = [], [], [], [], [], 0, []
        for k, iid in enumerate(ids):
            img = imread(resolve(paths[iid]))
            t0 = time.perf_counter()
            preds = pred_fn.predict(img)
            times.append(time.perf_counter() - t0)
            g = gt[gt["image_id"] == iid]
            gboxes = list(zip(g["x"], g["y"], g["w"], g["h"]))
            m = match(gboxes, [q["box"] for q in preds], thr)
            for gi, lab in enumerate(g["label"]):
                y_true.append(names.index(lab))
                y_pred.append(preds[m[gi]]["cls"] if gi in m else n_cls)  # n_cls = bỏ sót
            extra += len(preds) - len(m)
            tc.append(len(g))
            pc.append(len(preds))
            true_def = float((g["label"] != names[0]).mean()) if len(g) else 0.0
            pred_def = float(np.mean([q["cls"] != 0 for q in preds])) if preds else 0.0
            defect_err.append(abs(true_def - pred_def) * 100)
            if k < args.n_vis:
                imwrite(out / "qualitative" / method / f"{iid}.jpg", draw(img, preds, names))

        cm_names = names + ["missed"]
        mt = classification_metrics(np.array(y_true), np.array(y_pred), cm_names)
        # F1 macro chỉ tính trên các lớp thật (không tính cột "missed").
        mt["f1_macro"] = float(np.mean([mt["per_class"][c]["f1-score"] for c in names]))
        mt["count"] = count_accuracy(tc, pc)
        mt["count"]["extra_detections"] = int(extra)
        mt["count"]["missed_beans"] = int(sum(1 for v in y_pred if v == n_cls))
        mt["defect_pct_abs_err"] = {"mean": float(np.mean(defect_err)), "max": float(np.max(defect_err))}
        mt["sec_per_image"] = {"mean": float(np.mean(times)), "p95": float(np.percentile(times, 95))}
        with open(out / f"e2e_{method}_{args.split}.json", "w", encoding="utf-8") as f:
            json.dump(mt, f, ensure_ascii=False, indent=2)
        plot_confusion(np.array(mt["confusion_matrix"])[:n_cls + 1, :n_cls + 1], cm_names,
                       out / f"e2e_{method}_{args.split}_confusion.png",
                       title=f"{method} – F1 macro {mt['f1_macro']:.3f}")
        summary.append({
            "Phương án": method, "Accuracy": mt["accuracy"], "F1 macro": mt["f1_macro"],
            **{f"F1 {c}": mt["per_class"][c]["f1-score"] for c in names},
            "Đếm đúng (% ảnh)": 100 * mt["count"]["exact_rate"], "MAE đếm": mt["count"]["mae"],
            "Sai số % lỗi (TB)": mt["defect_pct_abs_err"]["mean"],
            "s/ảnh (TB)": mt["sec_per_image"]["mean"], "s/ảnh (p95)": mt["sec_per_image"]["p95"],
        })
        print(f"[{method}] F1 macro {mt['f1_macro']:.3f} | acc {mt['accuracy']:.3f} | "
              f"đếm đúng {100 * mt['count']['exact_rate']:.0f}% ảnh | {mt['sec_per_image']['mean']:.2f}s/ảnh")

    if summary:
        df = pd.DataFrame(summary)
        df.to_csv(out / f"comparison_{args.split}.csv", index=False)
        md = df.to_markdown(index=False, floatfmt=".3f") if _has_tabulate() else df.to_string(index=False)
        (out / f"comparison_{args.split}.md").write_text(
            f"# So sánh phương án – tập {args.split} ({len(ids)} ảnh)\n\n{md}\n", encoding="utf-8")
        print(f"\n-> {out / f'comparison_{args.split}.md'}")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
