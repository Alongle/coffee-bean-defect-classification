"""Mô hình CNN phân loại từng hạt (transfer learning) – cần PyTorch + torchvision.

Chọn MobileNetV3 vì đề xuất yêu cầu < 3 s/ảnh ~50 hạt trên CPU laptop:
MobileNetV3-Small ~2.5M tham số, ~0.06 GFLOPs/ảnh 224x224, đủ nhẹ để phân loại
cả mẫu trong một batch. ResNet-18 được giữ làm lựa chọn so sánh.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models, transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(arch: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="DEFAULT" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    elif arch == "resnet18":
        m = models.resnet18(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        raise ValueError(f"Kiến trúc không hỗ trợ: {arch}")
    return m


def head_parameters(model: nn.Module):
    return model.fc.parameters() if hasattr(model, "fc") else model.classifier.parameters()


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    head = set(id(p) for p in head_parameters(model))
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad = trainable


def replace_head(model: nn.Module, n_classes: int) -> None:
    if hasattr(model, "fc"):
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    else:
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, n_classes)


def build_transforms(img_size: int, train: bool):
    """Tăng cường dữ liệu có chủ đích cho ảnh hạt trên nền trắng:
    - Xoay 0-360°, lật: hạt không có hướng cố định trên khay.
    - Affine scale nhẹ (±8%): không phóng to nhiều vì kích thước TƯƠNG ĐỐI là
      dấu hiệu của hạt vỡ.
    - ColorJitter nhỏ, hue rất nhỏ: mô phỏng chênh lệch ánh sáng/thiết bị mà
      không biến hạt tốt thành hạt nâu (màu là dấu hiệu của lớp lỗi).
    - Nền được tô trắng (fill=255) để khớp ảnh cắt thật.
    """
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.ToPILImage(), T.Resize((img_size, img_size))] + norm)
    return T.Compose([
        T.ToPILImage(),
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.92, 1.08), fill=255),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
    ] + norm)


def read_rgb(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class CropDataset(Dataset):
    def __init__(self, paths: list, targets: list[int], transform):
        self.paths, self.targets, self.transform = list(paths), list(targets), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(read_rgb(self.paths[i])), self.targets[i]


class CNNClassifier:
    """Bộ phân loại dùng khi suy luận: nhận list ảnh hạt BGR, trả về (nhãn, xác suất)."""

    def __init__(self, ckpt_path: str | Path, device: str = "cpu"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.classes = ck["classes"]
        self.img_size = ck["img_size"]
        self.model = build_model(ck["arch"], len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.tf = build_transforms(self.img_size, train=False)

    @torch.inference_mode()
    def predict_proba(self, crops_bgr: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(crops_bgr), batch_size):
            xb = torch.stack([self.tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr[i:i + batch_size]])
            out.append(torch.softmax(self.model(xb.to(self.device)), 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)))

    def predict(self, crops_bgr):
        p = self.predict_proba(crops_bgr)
        return p.argmax(1), p
