"""训练中与「不训练」对比：把「是否达到不训练的水平」变成每个 epoch 都能看到的数字。

不训练 = 当前骨干的预训练权重原样输出（只取骨干特征，不接投影头、未训练）。
达标 = 在同一设置下 B 档 top-1 不低于它。

设置一致性：需要同一个 `eval.protocol()`

结果在 `train/classify/untrained.json`，一套设置只算一次。

用法（训练/验证脚本内部）：

    from src.classify import untrained
    base = untrained.load_or_compute(dev, samples)                  # 一次，之后走缓存
    print(untrained.describe(base))                                 # 日志记录对标什么
    print(untrained.format_compare(res, base))                      # 每个 eval 点打一次
    if not untrained.reached(res, base):
        ...                                                        # 未达标
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from src.classify.config import train_dir
from src.classify.eval import evaluate, protocol, protocol_hash

ROOT = Path(__file__).resolve().parents[2]
CACHE = train_dir("classify") / "untrained.json"


@torch.no_grad()
def untrained(dev, samples: list[dict], log=print) -> dict:
    """不训练：预训练骨干原样输出（不接投影头，避免随机 proj 干扰）。

    接投影的骨干这里也**只用骨干特征**：投影层是随机初始化的，算进不训练等于拿随机数当达标线。
    特征维度不同不影响余弦检索。
    """
    import torch.nn.functional as F

    from src.classify.model import EquipEncoder

    model = EquipEncoder(pretrained=True).to(dev).eval()
    encode = lambda x: F.normalize(model.features(x), dim=-1)   # noqa: E731
    res = evaluate(encode, samples, dev, log=lambda *_a: None)
    log(f"    不训练（{model.arch}）A {res['A']['top1']:.4f} / B {res['B']['top1']:.4f}")
    del model
    return res


def load_or_compute(dev, samples: list[dict], log=print, force: bool = False) -> dict:
    """读缓存或现算。缓存按**设置 hash + 骨干**分条存（换骨干结果完全不同，不能复用）。"""
    from src.classify.model import default_arch

    proto = protocol(n_query=len(samples))
    key = f"{protocol_hash(proto)}@{default_arch()}"
    store = _read_store()
    if not force and key in store:
        log(f"  不训练：复用缓存（{key}，{proto['n_query_classes']} 类）")
        return store[key]

    log(f"  不训练：现算（{key}，{proto['n_query_classes']} 类，一次性，之后都走缓存）")
    entry = {"hash": key, "protocol": proto,
             "created": time.strftime("%Y-%m-%d %H:%M:%S"),
             "untrained": untrained(dev, samples, log)}
    store[key] = entry
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"entries": store}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    return entry


def _read_store() -> dict:
    """读缓存：{"hash@骨干": 该设置下的不训练结果}。"""
    if not CACHE.exists():
        return {}
    try:
        raw = json.loads(CACHE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return dict(raw.get("entries") or {})


# ---------------------------------------------------------------- 对比与判定
def reached(ours: dict, base: dict) -> bool:
    """以 B 档 top-1 为准：是否追平/超过不训练。"""
    z = (base or {}).get("untrained")
    return bool(z and ours["B"]["top1"] >= z["B"]["top1"] - 1e-9)


def deltas(ours: dict, base: dict) -> dict:
    z = (base or {}).get("untrained")
    if not z:
        return {}
    return {"A": round(ours["A"]["top1"] - z["A"]["top1"], 4),
            "B": round(ours["B"]["top1"] - z["B"]["top1"], 4),
            "B_top5": round(ours["B"]["top5"] - z["B"]["top5"], 4)}


def summary_line(ours: dict, base: dict) -> str:
    """一行给日志用。"""
    z = (base or {}).get("untrained")
    if not z:
        return "（没有不训练的结果，无法判定是否达标）"
    d = ours["B"]["top1"] - z["B"]["top1"]
    return (f"B top-1 {ours['B']['top1']:.4f} vs 不训练 {z['B']['top1']:.4f}"
            f"（{d:+.4f}）{'达标' if reached(ours, base) else '未达标'}")


def format_compare(ours: dict, base: dict, title: str = "  与不训练对比") -> str:
    """多行对比块：本权重 vs 不训练 + Δ + 判定。"""
    p = (base or {}).get("protocol") or ours.get("protocol") or {}
    lines = [f"{title}（候选库 {p.get('n_gallery', '?')} 类、seed {p.get('seed', '?')}）",
             f"    本权重      A {ours['A']['top1']:.4f} / B {ours['B']['top1']:.4f}"
             f"   (B top-5 {ours['B']['top5']:.4f})"]
    z = (base or {}).get("untrained")
    if z:
        d = deltas(ours, base)
        lines.append(f"    不训练      A {z['A']['top1']:.4f} / B {z['B']['top1']:.4f}"
                     f"   Δ A {d['A']:+.4f} / B {d['B']:+.4f}"
                     f"   {'达标 [PASS]' if reached(ours, base) else '未达标 [FAIL]'}")
    lines.append(f"    → {summary_line(ours, base)}")
    return "\n".join(lines)


def describe(base: dict) -> str:
    """训练开始时打印一次：这次训练对标什么。"""
    if not base:
        return "不训练：无"
    p = base.get("protocol") or {}
    z = base.get("untrained") or {}
    b = z.get("B", {}).get("top1")
    return (f"不训练：B={b:.4f}（达标线），设置 {p.get('n_query_classes')} 类 / "
            f"候选库={p.get('n_gallery')}类、"
            f"seed={p.get('seed')}"
            if b is not None else "不训练：无")
