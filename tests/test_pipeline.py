"""Kiểm thử nhanh trên ảnh tổng hợp: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coffeecv.config import load_config  # noqa: E402
from coffeecv.data import split_by_image  # noqa: E402
from coffeecv.features import FEATURE_GROUPS, extract_features  # noqa: E402
from coffeecv.metrics import box_iou  # noqa: E402
from coffeecv.preprocess import gray_world  # noqa: E402
from coffeecv.segment import segment_image  # noqa: E402
from coffeecv.synthetic import make_image  # noqa: E402

CFG = load_config()


def test_gray_world_removes_cast():
    img = np.full((50, 50, 3), (200, 220, 240), np.uint8)
    out = gray_world(img).reshape(-1, 3).mean(0)
    assert np.ptp(out) < 2


def test_segment_counts_touching_beans():
    rng = np.random.default_rng(1)
    exact = 0
    for _ in range(5):
        img, _, beans = make_image(35, CFG.class_list, rng, touch_prob=0.4)
        res = segment_image(img, CFG["preprocess"], CFG["segment"])
        exact += len(res.beans) == len(beans)
        assert abs(len(res.beans) - len(beans)) <= 1
        assert all(b.crop.shape == (224, 224, 3) for b in res.beans)
    assert exact >= 4


def test_relative_size_preserved_in_crops():
    """Hạt vỡ phải trông nhỏ hơn hạt nguyên trong ảnh cắt (khung theo hạt điển hình)."""
    rng = np.random.default_rng(2)
    img, gt, beans = make_image(30, ["good", "broken"], rng, touch_prob=0.0)
    res = segment_image(img, CFG["preprocess"], CFG["segment"])
    areas = {"good": [], "broken": []}
    for b in res.beans:
        cx, cy = (int(v / res.scale) for v in b.centroid)
        bid = gt[cy, cx]
        if bid:
            cls = next(x["class"] for x in beans if x["id"] == bid)
            areas[cls].append((b.crop.min(axis=2) < 235).mean())
    assert np.median(areas["broken"]) < 0.8 * np.median(areas["good"])


def test_features_length():
    rng = np.random.default_rng(3)
    img, _, _ = make_image(10, ["good"], rng)
    res = segment_image(img, CFG["preprocess"], CFG["segment"])
    f = extract_features(res.beans[0].crop)
    assert f.shape == (max(v[1] for v in FEATURE_GROUPS.values()),)
    assert np.isfinite(f).all()


def test_split_by_image_no_leak_and_test_only_self():
    rows = []
    rng = np.random.default_rng(0)
    for i in range(40):
        src = "self" if i < 30 else "public"
        for j in range(20):
            rows.append({"image_id": f"img{i}", "source": src, "session": f"s{i % 2}",
                         "label": CFG.class_list[int(rng.integers(6))]})
    df = pd.DataFrame(rows)
    sp = split_by_image(df, CFG.class_list, trials=200)
    assert sp["image_id"].is_unique
    assert set(sp[sp["split"] == "test"]["source"]) == {"self"}
    frac = sp["split"].value_counts(normalize=True)
    assert 0.6 < frac["train"] < 0.8


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 10, 10)) - 1 / 3) < 1e-9


def test_border_mode_extracts_bean_on_dark_background():
    from coffeecv.public_data import extract_bean
    from coffeecv.synthetic import make_single_bean
    rng = np.random.default_rng(5)
    sc = dict(CFG["segment"], bg_mode="border")
    pre = dict(CFG["preprocess"], white_balance="none")
    for bg in [(70, 75, 85), (225, 225, 220)]:
        for cls in ["good", "black", "broken"]:
            b = extract_bean(make_single_bean(cls, rng, 300, (60, 40), bg), pre, sc)
            assert b is not None
            assert 0.01 < b["area"] / b["mask"].size < 0.2


def test_compose_tray_no_overlap_and_boxes_inside():
    from coffeecv.public_data import extract_bean, make_cutout
    from coffeecv.synthetic import make_single_bean
    from coffeecv.trays import compose_tray
    rng = np.random.default_rng(6)
    sc = dict(CFG["segment"], bg_mode="border")
    pre = dict(CFG["preprocess"], white_balance="none")
    beans = []
    for i in range(25):
        b = extract_bean(make_single_bean("good", rng, 300, (60, 40)), pre, sc)
        beans.append((make_cutout(b, 0.8), "good", f"c{i}"))
    img, gts = compose_tray(beans, rng, 80, touch_prob=0.4)
    assert len(gts) >= 23
    H, W = img.shape[:2]
    assert all(0 <= g["x"] and g["x"] + g["w"] <= W and 0 <= g["y"] and g["y"] + g["h"] <= H for g in gts)
    res = segment_image(img, CFG["preprocess"], CFG["segment"])
    assert abs(len(res.beans) - len(gts)) <= 2


def test_stratified_split_single_bean_keeps_rare_class():
    rows = [{"image_id": f"i{i}", "source": "kaggle17", "session": "kaggle17",
             "label": "moldy" if i < 10 else "good"} for i in range(200)]
    sp = split_by_image(pd.DataFrame(rows), CFG.class_list, test_sources=("kaggle17",))
    lab = {f"i{i}": ("moldy" if i < 10 else "good") for i in range(200)}
    for s in ("train", "val", "test"):
        assert any(lab[i] == "moldy" for i in sp[sp["split"] == s]["image_id"])
