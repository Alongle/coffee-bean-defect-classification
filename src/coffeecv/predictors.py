"""Bộ dự đoán ĐẦU-CUỐI trên một ảnh mẫu, chung giao diện cho cả 3 phương án.

predict(img_bgr) -> list[dict(box=(x, y, w, h) trên ảnh gốc, cls=int, conf=float)]

- SegmentClassifyPredictor: DIP tách hạt + bộ phân loại từng hạt (CNN hoặc SVM)
- YoloPredictor: YOLOv8 phát hiện + phân loại trực tiếp trên ảnh
"""
from __future__ import annotations

import numpy as np

from .features import extract_features
from .segment import segment_image


class SVMClassifier:
    def __init__(self, path):
        import joblib
        obj = joblib.load(path)
        self.model, self.classes = obj["model"], obj["classes"]

    def predict(self, crops):
        if not crops:
            return np.zeros(0, int), np.zeros((0, len(self.classes)))
        X = np.stack([extract_features(c) for c in crops])
        pred = self.model.predict(X)
        # SVM không cho xác suất: dùng softmax của decision_function làm độ tin cậy tương đối.
        d = self.model.decision_function(X)
        d = np.exp(d - d.max(1, keepdims=True))
        return pred, d / d.sum(1, keepdims=True)


class SegmentClassifyPredictor:
    def __init__(self, cfg, classifier):
        self.pre, self.seg = cfg["preprocess"], cfg["segment"]
        self.clf = classifier
        self.last_seg = None

    def predict(self, img_bgr):
        res = segment_image(img_bgr, self.pre, self.seg)
        self.last_seg = res
        idx, proba = self.clf.predict([b.crop for b in res.beans])
        s = res.scale
        return [{"box": tuple(v / s for v in b.bbox), "cls": int(k), "conf": float(proba[i].max()),
                 "contour": b.contour, "scale": s} for i, (b, k) in enumerate(zip(res.beans, idx))]


class YoloPredictor:
    def __init__(self, weights, imgsz=960, conf=0.25, device="cpu"):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def predict(self, img_bgr):
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device,
                               verbose=False)[0]
        out = []
        for (x0, y0, x1, y1), c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                          r.boxes.conf.cpu().numpy()):
            out.append({"box": (float(x0), float(y0), float(x1 - x0), float(y1 - y0)),
                        "cls": int(c), "conf": float(p)})
        return out
