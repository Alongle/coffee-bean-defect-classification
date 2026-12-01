"""Bước 6 – Phương án đề xuất: CNN (MobileNetV3, transfer learning) phân loại từng hạt.

Huấn luyện trên ảnh hạt cắt từ các khay train ở bước 4 (cùng chuỗi DIP lúc chạy thật), chọn mô hình
theo F1 macro trên val, báo cáo trên test.

Kỹ thuật huấn luyện: đóng băng backbone vài epoch đầu (chỉ học head) rồi mở toàn
bộ; AdamW + cosine LR; cross-entropy có trọng số lớp và label smoothing (lớp lỗi
hiếm); early stopping.

    python scripts/06_train_cnn.py
    python scripts/06_train_cnn.py --arch resnet18    # so sánh backbone
    python scripts/06_train_cnn.py --epochs 3         # chạy thử nhanh
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from _common import base_parser, get_cfg, resolve
from torch.utils.data import DataLoader

from coffeecv.cnn import CropDataset, build_model, build_transforms, set_backbone_trainable
from coffeecv.data import load_labeled
from coffeecv.metrics import classification_metrics, save_report


def make_loader(paths, ys, img_size, train, bs, workers):
    ds = CropDataset(paths, ys, build_transforms(img_size, train))
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train and len(ds) > bs)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        ps.append(model(xb.to(device)).argmax(1).cpu().numpy())
        ys.append(yb.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_stage(model, train_loader, val_loader, n_classes, class_names, cc, device,
                epochs, tag, out_dir: Path):
    counts = np.bincount(train_loader.dataset.targets, minlength=n_classes).astype(float)
    if cc["class_weighting"]:
        w = counts.sum() / np.maximum(counts, 1) / n_classes
        w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    else:
        w = None
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=float(cc["label_smoothing"]))

    best_f1, best_state, wait, hist = -1.0, None, 0, []
    # Không để giai đoạn đóng băng chiếm hết số epoch khi chạy ngắn (vd. --epochs 3).
    freeze = min(int(cc["freeze_epochs"]), epochs // 3)
    opt = sched = None
    for ep in range(1, epochs + 1):
        if ep == 1 or ep == freeze + 1:
            set_backbone_trainable(model, ep > freeze)
            params = [p for p in model.parameters() if p.requires_grad]
            lr = float(cc["lr"]) if ep <= freeze else float(cc["lr"]) * 0.3
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(cc["weight_decay"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - ep + 1))
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        yv, pv = predict(model, val_loader, device)
        m = classification_metrics(yv, pv, class_names)
        hist.append({"epoch": ep, "loss": tot / max(n, 1), "val_acc": m["accuracy"],
                     "val_f1_macro": m["f1_macro"], "sec": time.time() - t0})
        print(f"[{tag}] ep {ep:02d} loss {hist[-1]['loss']:.4f}  val acc {m['accuracy']:.3f}  "
              f"F1 {m['f1_macro']:.3f}  ({hist[-1]['sec']:.0f}s)")
        if m["f1_macro"] > best_f1 + 1e-4:
            best_f1, best_state, wait = m["f1_macro"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if ep > freeze and wait >= int(cc["patience"]):
                print(f"[{tag}] early stopping tại epoch {ep}")
                break
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(out_dir / f"cnn_{tag}_history.csv", index=False)
    plot_history(hist, out_dir / f"cnn_{tag}_curves.png")
    return model, best_f1


def plot_history(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(hist)
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(h["epoch"], h["loss"], label="train loss", color="#555")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(h["epoch"], h["val_f1_macro"], label="val F1 macro", color="#1f77b4")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("F1 macro")
    fig.legend(loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--arch", help="ghi đè cnn.arch")
    p.add_argument("--epochs", type=int, help="ghi đè cnn.epochs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    cfg = get_cfg(args)
    cc = dict(cfg["cnn"])
    if args.arch:
        cc["arch"] = args.arch
    if args.epochs:
        cc["epochs"] = args.epochs
    torch.manual_seed(cfg["split"]["seed"])
    np.random.seed(cfg["split"]["seed"])
    names = cfg.class_list
    out_dir = cfg.path("reports_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    mdir = cfg.path("models_dir")
    mdir.mkdir(parents=True, exist_ok=True)
    bs, nw, size = int(cc["batch_size"]), int(cc["num_workers"]), int(cc["img_size"])

    model = build_model(cc["arch"], len(names), pretrained=bool(cc["pretrained"])).to(args.device)

    # ----- Huấn luyện -----
    df = load_labeled(cfg)
    if "split" not in df or df["split"].isna().all():
        raise SystemExit("Chưa có dữ liệu – chạy các bước 1→4 trước.")
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    print("Số hạt:", {k: len(v) for k, v in parts.items()})
    loaders = {s: make_loader([resolve(x) for x in d["crop_path"]], d["y"].tolist(), size, s == "train", bs, nw)
               for s, d in parts.items() if len(d)}
    model, best = train_stage(model, loaders["train"], loaders["val"], len(names), names, cc,
                              args.device, int(cc["epochs"]), cc["arch"], out_dir)

    ck_path = mdir / f"cnn_{cc['arch']}.pt"
    torch.save({"arch": cc["arch"], "classes": names, "img_size": size,
                "state_dict": model.state_dict(),
                "val_f1_macro": best}, ck_path)
    print(f"-> {ck_path}")

    # ----- Đánh giá trên val/test (phân loại hạt, dùng hạt đã tách & gán nhãn) -----
    model.to("cpu")
    for s in ("val", "test"):
        if s not in loaders:
            continue
        yt, yp = predict(model, make_loader([resolve(x) for x in parts[s]["crop_path"]],
                                            parts[s]["y"].tolist(), size, False, bs, 0), "cpu")
        m = classification_metrics(yt, yp, names)
        m["arch"] = cc["arch"]
        save_report(m, names, out_dir, f"cnn_{cc['arch']}_{s}")
        print(f"[{s}] accuracy={m['accuracy']:.3f}  F1 macro={m['f1_macro']:.3f}")
        if s == "test":
            wrong = parts[s][yt != yp][["crop_id", "crop_path", "label"]].copy()
            wrong["pred"] = [names[i] for i in yp[yt != yp]]
            wrong.to_csv(out_dir / f"cnn_{cc['arch']}_test_errors.csv", index=False)
    with open(out_dir / f"cnn_{cc['arch']}_config.json", "w", encoding="utf-8") as f:
        json.dump(cc, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
