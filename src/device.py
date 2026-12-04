"""设备选择：配置里写 `auto` 就按 xpu → cuda → mps → cpu 取第一个可用的。

ROCm 版 torch 走的就是 `cuda`，不需要单独分支。Intel XPU 的补丁另由
`src/detect/ultralytics_xpu_patch.py` 按 `dev.type` 决定，与本模块无关。
"""
from __future__ import annotations


def _count(kind: str) -> int:
    """该后端的可用设备数，0 表示不可用。"""
    import torch

    if kind == "xpu":
        return torch.xpu.device_count() if getattr(torch, "xpu", None) else 0
    if kind == "cuda":
        return torch.cuda.device_count()
    if kind == "mps":
        backend = getattr(torch.backends, "mps", None)
        return 1 if backend is not None and backend.is_available() else 0
    return 1


def resolve(requested: str | None = None):
    """`requested` -> `(torch.device, 说明)`；说明为 None 表示按请求直接用上了。"""
    import torch

    want = str(requested or "auto").strip().lower()
    miss = None
    if want != "auto":
        try:
            dev = torch.device(want)
        except Exception:
            dev = None
        if dev is not None:
            n = _count(dev.type)
            if n and (dev.index is None or dev.index < n):
                return dev, None
        miss = f"{want} 不可用"
    for kind in ("xpu", "cuda", "mps"):
        if _count(kind):
            return torch.device(kind), (f"{miss}，改用 {kind}" if miss else None)
    return torch.device("cpu"), (f"{miss}，改用 cpu" if miss else None)
