"""(Luồng ảnh tự chụp, tùy chọn) Bước 2 – Tạo task Label Studio để gán nhãn (gán sẵn bằng kết quả tách hạt).

Hai chế độ:
  regions (khuyến nghị): mỗi task = một ẢNH mẫu, mỗi hạt đã tách sẵn là một hộp
      gán trước nhãn "good" (hoặc nhãn mô hình dự đoán nếu có --pred-csv).
      Người gán nhãn chỉ cần: đổi nhãn hạt lỗi, xóa hộp sai, vẽ thêm hạt bị sót.
      Vì đa số hạt là hạt tốt nên cách này nhanh hơn nhiều so với gán từng hạt,
      đồng thời sinh ra ground truth hộp bao cho đánh giá đếm hạt và cho YOLO.
  crops: mỗi task = một ảnh hạt đã cắt, chọn 1 trong 6 lớp (phím tắt 1-6).

Ví dụ:
    python scripts/photos_02_labelstudio_export.py --mode regions
    python scripts/photos_02_labelstudio_export.py --mode regions --pred-csv reports/cnn_pred_unlabeled.csv
"""
from __future__ import annotations

import json
from urllib.parse import quote

import pandas as pd
from _common import ROOT, base_parser, get_cfg

LS_DIR = ROOT / "labelstudio"
COLORS = ["#2ca02c", "#111111", "#8c564b", "#ff7f0e", "#d62728", "#9467bd", "#17becf"]


def ls_url(rel_path: str) -> str:
    # Label Studio phục vụ file cục bộ khi bật LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED
    # và LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = thư mục gốc dự án.
    return "/data/local-files/?d=" + quote(rel_path.replace("\\", "/"))


def write_configs(cfg) -> None:
    LS_DIR.mkdir(exist_ok=True)
    vi = cfg["class_names_vi"]
    labels = "\n".join(
        f'    <Label value="{c}" alias="{c}" hotkey="{i + 1}" background="{COLORS[i % len(COLORS)]}" '
        f'hint="{vi.get(c, c)}"/>' for i, c in enumerate(cfg.class_list))
    (LS_DIR / "config_regions.xml").write_text(f"""<View>
  <Header value="Đổi nhãn hạt lỗi · xóa hộp sai (Backspace) · vẽ thêm hạt bị sót"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" opacity="0.25">
{labels}
  </RectangleLabels>
  <TextArea name="note" toName="image" placeholder="Ghi chú (ánh sáng, hạt nghi ngờ...)" rows="1"/>
</View>
""", encoding="utf-8")
    choices = "\n".join(f'    <Choice value="{c}" hotkey="{i + 1}" hint="{vi.get(c, c)}"/>'
                        for i, c in enumerate(cfg.class_list))
    (LS_DIR / "config_crops.xml").write_text(f"""<View>
  <Image name="image" value="$image" maxWidth="320px"/>
  <Choices name="label" toName="image" choice="single-radio" showInline="true" required="true">
{choices}
  </Choices>
</View>
""", encoding="utf-8")


def main():
    p = base_parser(__doc__)
    p.add_argument("--mode", choices=["regions", "crops"], default="regions")
    p.add_argument("--pred-csv", help="CSV crop_id,label để gán trước bằng dự đoán mô hình")
    p.add_argument("--only-unlabeled", action="store_true", help="bỏ ảnh/hạt đã có trong labels.csv")
    p.add_argument("--out", default=str(LS_DIR / "tasks.json"))
    args = p.parse_args()
    cfg = get_cfg(args)
    write_configs(cfg)

    man = pd.read_csv(cfg.path("manifest"))
    pred = {}
    if args.pred_csv:
        pdf = pd.read_csv(args.pred_csv)
        pred = dict(zip(pdf["crop_id"], pdf["label"]))
    if args.only_unlabeled and cfg.path("labels").exists():
        done = set(pd.read_csv(cfg.path("labels"))["crop_id"])
        if args.mode == "regions":
            done_imgs = set(man[man["crop_id"].isin(done)]["image_id"])
            man = man[~man["image_id"].isin(done_imgs)]
        else:
            man = man[~man["crop_id"].isin(done)]

    tasks = []
    if args.mode == "regions":
        for iid, g in man.groupby("image_id", sort=True):
            W, H = int(g["img_w"].iloc[0]), int(g["img_h"].iloc[0])
            result = []
            for r in g.itertuples():
                result.append({
                    "id": r.crop_id, "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                    "original_width": W, "original_height": H, "image_rotation": 0,
                    "value": {"x": 100 * r.x / W, "y": 100 * r.y / H, "width": 100 * r.w / W,
                              "height": 100 * r.h / H, "rotation": 0,
                              "rectanglelabels": [pred.get(r.crop_id, cfg.class_list[0])]},
                })
            tasks.append({
                "data": {"image": ls_url(g["image_path"].iloc[0]), "image_id": iid,
                         "session": g["session"].iloc[0], "n_beans_auto": len(g)},
                "predictions": [{"model_version": "pred" if pred else "segmentation", "result": result}],
            })
    else:
        for r in man.itertuples():
            t = {"data": {"image": ls_url(r.crop_path), "crop_id": r.crop_id, "image_id": r.image_id}}
            if r.crop_id in pred:
                t["predictions"] = [{"model_version": "pred", "result": [{
                    "from_name": "label", "to_name": "image", "type": "choices",
                    "value": {"choices": [pred[r.crop_id]]}}]}]
            tasks.append(t)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    print(f"Đã tạo {len(tasks)} task ({args.mode}) -> {args.out}")
    print(f"Cấu hình giao diện: {LS_DIR / ('config_' + args.mode + '.xml')}")


if __name__ == "__main__":
    main()
