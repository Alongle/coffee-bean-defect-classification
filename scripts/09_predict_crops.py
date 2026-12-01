"""Bước 9 (tiện ích) – Dự đoán nhãn cho các hạt trong manifest bằng mô hình đã huấn luyện.

Dùng để gán nhãn sẵn cho đợt ảnh mới (Label Studio vòng 2) hoặc rà soát nhãn
nghi sai (hạt có nhãn khác dự đoán với độ tin cậy cao).

    python scripts/09_predict_crops.py --unlabeled --out reports/pred_unlabeled.csv
    python scripts/09_predict_crops.py --model svm --out reports/pred_all_svm.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from _common import base_parser, get_cfg, imread, resolve


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["cnn", "svm"], default="cnn")
    p.add_argument("--cnn-ckpt")
    p.add_argument("--unlabeled", action="store_true", help="chỉ hạt chưa có trong labels.csv")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = get_cfg(args)

    man = pd.read_csv(cfg.path("manifest"))
    if args.unlabeled and cfg.path("labels").exists():
        man = man[~man["crop_id"].isin(pd.read_csv(cfg.path("labels"))["crop_id"])]
    if man.empty:
        raise SystemExit("Không còn hạt nào để dự đoán.")

    if args.model == "cnn":
        from coffeecv.cnn import CNNClassifier
        clf = CNNClassifier(args.cnn_ckpt or cfg.path("models_dir") / f"cnn_{cfg['cnn']['arch']}.pt")
    else:
        from coffeecv.predictors import SVMClassifier
        clf = SVMClassifier(cfg.path("models_dir") / "svm.joblib")

    names = cfg.class_list
    rows = []
    for start in range(0, len(man), 256):
        part = man.iloc[start:start + 256]
        idx, proba = clf.predict([imread(resolve(x)) for x in part["crop_path"]])
        for cid, k, pr in zip(part["crop_id"], idx, proba):
            rows.append({"crop_id": cid, "label": names[int(k)], "conf": round(float(np.max(pr)), 4)})
        print(f"{min(start + 256, len(man))}/{len(man)}")
    pd.DataFrame(rows).to_csv(resolve(args.out), index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
