"""Đọc cấu hình YAML và giải quyết đường dẫn tương đối theo thư mục gốc dự án."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


class Config(dict):
    """dict có truy cập kiểu thuộc tính: cfg.segment.dist_thresh."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def path(self, key: str) -> Path:
        """Trả về đường dẫn tuyệt đối của cfg['paths'][key]."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def class_list(self) -> list[str]:
        return list(self["classes"])

    @property
    def class_to_idx(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self["classes"])}


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
