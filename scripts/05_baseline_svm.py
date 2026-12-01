"""Bước 5 – Baseline 1: DIP tách hạt + đặc trưng màu/hình dạng/kết cấu + SVM.

Trả lời câu hỏi "Học sâu có cần không?": nếu SVM trên đặc trưng thủ công đã đạt
gần CNN thì không cần mô hình phức tạp hơn.

- Chọn siêu tham số (C, gamma) bằng GridSearch + StratifiedGroupKFold theo hạt
  gốc trên train (một hạt xuất hiện ở nhiều khay phải nằm cùng một fold), chọn theo F1 macro; đánh giá cuối trên val và test.
- Lưu mô hình: models/svm.joblib ; báo cáo: reports/svm_*.json/png

    python scripts/05_baseline_svm.py
"""
from __future__ import annotations

import time

import joblib
import numpy as np
from _common import base_parser, get_cfg, imread, resolve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from coffeecv.data import load_labeled
from coffeecv.features import extract_features
from coffeecv.metrics import classification_metrics, save_report


def featurize(df):
    t0 = time.perf_counter()
    X = np.stack([extract_features(imread(resolve(p))) for p in df["crop_path"]])
    return X, (time.perf_counter() - t0) / max(len(df), 1)


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = get_cfg(args)
    sc = cfg["svm"]
    names = cfg.class_list

    df = load_labeled(cfg)
    if "split" not in df or df["split"].isna().all():
        raise SystemExit("Chưa có dữ liệu – chạy các bước 1→4 trước.")
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    print(f"Số hạt train/val/test: {len(tr)}/{len(va)}/{len(te)}")

    Xtr, t_feat = featurize(tr)
    print(f"Trích đặc trưng: {Xtr.shape[1]} chiều, {t_feat * 1000:.1f} ms/hạt")

    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    grid = {"svc__C": sc["C_grid"], "svc__gamma": sc["gamma_grid"]}
    n_groups = tr["group"].nunique()
    cv = StratifiedGroupKFold(n_splits=min(int(sc["cv_folds"]), n_groups), shuffle=True,
                              random_state=cfg["split"]["seed"])
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    gs.fit(Xtr, tr["y"], groups=tr["group"])
    print(f"Tham số tốt nhất: {gs.best_params_} (F1 macro CV = {gs.best_score_:.3f})")

    model = gs.best_estimator_
    out_dir = cfg.path("reports_dir")
    for name, part in (("val", va), ("test", te)):
        if part.empty:
            continue
        X, _ = featurize(part)
        t0 = time.perf_counter()
        pred = model.predict(X)
        t_pred = (time.perf_counter() - t0) / len(part)
        m = classification_metrics(part["y"].to_numpy(), pred, names)
        m.update({"ms_per_bean_features": t_feat * 1000, "ms_per_bean_predict": t_pred * 1000,
                  "best_params": {k: str(v) for k, v in gs.best_params_.items()}})
        save_report(m, names, out_dir, f"svm_{name}")
        print(f"[{name}] accuracy={m['accuracy']:.3f}  F1 macro={m['f1_macro']:.3f}")

    mdir = cfg.path("models_dir")
    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": names}, mdir / "svm.joblib")
    print(f"-> {mdir / 'svm.joblib'}")


if __name__ == "__main__":
    main()
