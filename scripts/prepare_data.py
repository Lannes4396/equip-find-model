"""数据准备：校验素材并生成训练/验证划分（数据集构建的第二步）。

只有【不随机】的内容在这里算，且只落一个文件：
  1. 校验装备表 / 图标是否齐全、图标是否可读（P 模式按 RGBA 读，正常，不算异常）
  2. 生成训练/验证划分（按类划分，验证类完全不参与训练；按 rarity 分层随机抽样 + type 补齐）
     -> data/library/split.json（{"train": [index…], "val": [index…]}）

不产出样本清单：类清单由 equip.json + icons512/ 现算，见 src/classify/dataset.py: library_samples()。
也不写异常报告文件 —— 需要动手的异常（缺图 / 尺寸不对 / 缺 rarity / 缺 type）只打印。

随机数据增强（背景、退化、形变等）全部在线做，不在此持久化。

用法:
    python scripts/prepare_data.py                     # --seed 固定则划分可复现
    python scripts/build_dataset.py split              # 等价（会先抓表）
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"

ICON_SIZE = (512, 512)     # 图标唯一尺寸（build_dataset.py 会把非 512 的重采样过来）


ICON_PREFIX = "Equip_L_"    # 图标保持 CDN 原名 Equip_L_<id>.png


def scan_icons(folder: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for p in folder.glob(f"{ICON_PREFIX}*.png"):
        tail = p.stem[len(ICON_PREFIX):]
        if tail.isdigit():
            out[int(tail)] = p
    return out


def probe_icon(path: Path) -> dict:
    """读取图标元信息，统一转 RGBA 以验证可读性。"""
    with Image.open(path) as im:
        orig_mode = im.mode
        orig_size = im.size
        im.convert("RGBA").load()
    return {"mode": orig_mode, "size": list(orig_size)}


def main() -> None:
    ap = argparse.ArgumentParser(description="校验素材并重建清单与划分")
    ap.add_argument("--data", type=Path, default=DATA, help="数据集根目录（默认仓库下的 data/）")
    ap.add_argument("--seed", type=int, default=0, help="划分抽样种子（固定后划分可复现）")
    args = ap.parse_args()

    data = args.data
    lib = data / "library"

    table_path = lib / "equip.json"
    if not table_path.exists():
        raise SystemExit(f"缺装备表 {table_path}，先跑 scripts/build_dataset.py library")
    table = {r["index"]: r for r in json.loads(table_path.read_text(encoding="utf-8"))}

    icon_dir = lib / "icons512"
    if not icon_dir.exists():
        raise SystemExit(f"缺图标目录 {icon_dir}（解包素材，需随仓库提供）")
    icons = scan_icons(icon_dir)

    missing_icon = sorted(set(table) - set(icons))     # 有表无图（330 属于这类，不写死名单）
    orphan_icon = sorted(set(icons) - set(table))

    samples: list[dict] = []
    anomalies: list[dict] = []

    for idx in sorted(icons):
        meta = table.get(idx)
        if meta is None:
            continue

        info = probe_icon(icons[idx])
        if tuple(info["size"]) != ICON_SIZE:
            anomalies.append({"index": idx, "kind": "size",
                              "detail": f'{info["size"]} != 512x512'})
        if info["mode"] == "P":
            anomalies.append({"index": idx, "kind": "mode", "detail": "P mode"})
        if meta.get("rarity") is None:
            anomalies.append({"index": idx, "kind": "no_rarity", "detail": ""})
        if meta.get("type") is None:
            anomalies.append({"index": idx, "kind": "no_type", "detail": ""})

        samples.append({
            "index": idx,
            "name": meta.get("name", ""),
            "rarity": meta.get("rarity"),
            "type": meta.get("type"),
        })

    # 有表无图的那几类（如 330）已在上面 `有表无图` 一行里报过，不再重复记成异常

    # ---- 划分：验证集按类挑，整个类不进训练 ----
    rarities = sorted({s["rarity"] for s in samples if s["rarity"] is not None})

    by_rarity: dict[int, list[dict]] = defaultdict(list)
    for s in samples:
        by_rarity[s["rarity"]].append(s)

    val_ids: set[int] = set()
    rng = random.Random(args.seed)                       # 固定种子：划分可复现
    for r in rarities:
        group = sorted(by_rarity[r], key=lambda s: s["index"])
        take = max(1, round(len(group) / 6))             # 每个 rarity 约 1/6 进验证集
        for s in rng.sample(group, min(take, len(group))):
            val_ids.add(s["index"])

    # 补齐 type 覆盖：每个 type 至少 1 个进验证集
    covered = {table[i].get("type") for i in val_ids if i in table}
    for t in sorted({s["type"] for s in samples if s["type"] is not None} - covered):
        cand = [s for s in samples if s["type"] == t and s["index"] not in val_ids]
        if cand:
            val_ids.add(min(cand, key=lambda s: s["index"])["index"])

    train = [s for s in samples if s["index"] not in val_ids]
    val = [s for s in samples if s["index"] in val_ids]

    # ---- 写文件：只写划分，不写清单（清单由 equip.json + icons512/ 现算）----
    split_path = lib / "split.json"
    split_path.write_text(
        json.dumps({"train": [s["index"] for s in train],
                    "val": [s["index"] for s in val]},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 报告 ----
    print(f"表内条目        : {len(table)}")
    print(f"图标文件        : {len(icons)}")
    print(f"可用样本        : {len(samples)}")
    print(f"  训练 / 验证   : {len(train)} / {len(val)}（种子 {args.seed}）")
    print(f"有表无图        : {missing_icon}")
    print(f"有图无表        : {orphan_icon}")
    kinds = Counter(a["kind"] for a in anomalies)
    if kinds.get("mode"):
        print(f"P 模式图标      : {kinds['mode']} 张（按 RGBA 读，正常）")
    actionable = [a for a in anomalies if a["kind"] != "mode"]
    print(f"需要处理的异常  : {len(actionable)} 条")
    for a in actionable[:10]:
        print(f"  {a['index']:>4}  {a['kind']:<12} {a['detail']}")

    def dist(items, key):
        return dict(sorted(Counter(s[key] for s in items).items(),
                           key=lambda x: (x[0] is None, x[0])))

    print(f"\nrarity 全量     : {dist(samples, 'rarity')}")
    print(f"  train         : {dist(train, 'rarity')}")
    print(f"  val           : {dist(val, 'rarity')}")
    n_types = len({s["type"] for s in samples if s["type"] is not None})
    print(f"\ntype 覆盖 train : {len({s['type'] for s in train})} / {n_types}")
    print(f"type 覆盖 val   : {len({s['type'] for s in val})} / {n_types}")

    print(f"\n产出: {split_path}")


if __name__ == "__main__":
    main()
