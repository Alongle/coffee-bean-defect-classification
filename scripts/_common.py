"""Tiện ích dùng chung cho các script: thêm src/ vào sys.path, đọc ảnh Unicode."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Windows: khi output bị chuyển hướng ra file, Python dùng bảng mã cp1252 và lỗi
# khi in tiếng Việt -> ép UTF-8.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from coffeecv.config import load_config  # noqa: E402


def imread(path) -> np.ndarray:
    """cv2.imread không đọc được đường dẫn có dấu tiếng Việt trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return img


def imwrite(path, img, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Không ghi được ảnh: {path}")
    buf.tofile(str(path))


def rel(path) -> str:
    """Đường dẫn tương đối theo thư mục gốc dự án (dấu /), nếu được."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    return p


def get_cfg(args):
    return load_config(args.config)
