"""配置读取
用法：
    from src.classify.config import section
    p_moire = section("aug").get("p_moire", 0.55)

默认读 `configs/classify.yaml`。要换一份配置，用环境变量在启动前指定：
    PowerShell:  $env:WSGRE_CONFIG = "configs/exp_a.yaml"
    cmd:         set WSGRE_CONFIG=configs/exp_a.yaml
    python src/classify/train.py

不能用 --config：dataset/eval 在 import 时就要读强度参数，此时还未 argparse，命令行参数无效。
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ENV_VAR = "WSGRE_CONFIG"
DEFAULT_PATH = ROOT / "configs" / "classify.yaml"
DETECT_PATH = ROOT / "configs" / "detect.yaml"

_cache: dict[str, dict] = {}


def resolve(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    env = os.environ.get(ENV_VAR)
    return Path(env) if env else DEFAULT_PATH


def load(path: str | Path | None = None) -> dict:
    """读整份配置（带缓存）。文件不存在时返回空字典，调用方各自取默认值。"""
    p = resolve(path)
    key = str(p.resolve())
    if key not in _cache:
        if not p.exists():
            _cache[key] = {}
        else:
            with open(p, "rb") as f:
                _cache[key] = yaml.safe_load(f) or {}
    return _cache[key]


def section(name: str, path: str | Path | None = None) -> dict:
    return load(path).get(name, {})


def device(path: str | Path | None = None) -> str:
    """训练与验证共用：两侧配置都写在顶层 `device`。"""
    return str(load(path).get("device") or "auto")


def describe(path: str | Path | None = None) -> str:
    """给训练/验证脚本打印用：当前生效的配置文件。"""
    p = resolve(path)
    return f"{p}" + ("" if p.exists() else "（不存在，全部用内置缺省值）")


def train_dir(kind: str) -> Path:
    """训练输出目录（两个配置文件都写在 `train.out`）。

    检测：`configs/detect.yaml` 的 `train.out` -> `train/detect/`
    分类：`configs/classify.yaml` 的 `train.out` -> `train/classify/`
    """
    if kind == "detect":
        cfg: dict = {}
        if DETECT_PATH.exists():
            with open(DETECT_PATH, "rb") as fh:
                cfg = yaml.safe_load(fh) or {}
        return ROOT / str((cfg.get("train") or {}).get("out") or "train/detect")
    if kind == "classify":
        return ROOT / str(section("train").get("out") or "train/classify")
    raise ValueError(f"未知的训练侧：{kind}（只能是 detect / classify）")


def train_weights(kind: str) -> Path:
    """该训练目录下的 best.pt（README 的默认权重）。"""
    return train_dir(kind) / "best.pt"


def cfg_hash(path: str | Path | None = None) -> str:
    """当前生效配置的 sha256 前 12 位。

    写进 checkpoint / ONNX metadata / run_meta.json，用于记录"权重是什么配置训出来的"。
    配置只改注释也会变。
    """
    import hashlib

    p = resolve(path)
    if not p.exists():
        return "000000000000"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def pick_device(requested: str | None = None):
    """配置里的 `device` -> 真正可用的 torch.device，规则见 `src/device.py`。"""
    from src.device import resolve

    return resolve(requested)
