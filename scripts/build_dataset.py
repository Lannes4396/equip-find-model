#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集构建入口。

    python scripts/build_dataset.py             # library + split（默认）
    python scripts/build_dataset.py library     # 只抓装备表 + 体检素材（非 512 的图标重采样到 512）
    python scripts/build_dataset.py split       # 只重建划分（library/split.json）

数据集布局（默认 `<仓库>/data/`，可用 --data 换根）：

    library/equip.json      装备表（本脚本抓取，入库）
    library/icons512/       512×512 图标 <id>.png（网络下载，不入库）
    library/split.json      按类划分 train/val（本脚本生成，不入库）
    textures/               渲染用到的解包贴图（入库）
    real/                   真实整页截图（测试用，人工放置，不入库）

图标只有 512 一种尺寸：icons512/ 由 zjsnrwiki_scraper.py 从 CDN 下载，不要把 512 缩成
131 冒充解包图（缩放结果与游戏解包的 131px 不是同一张，见该脚本说明）。
可选：解包 equip_large_icon.unity3d 得到的 131px 贴图放到 library/icons131/，
分类训练按 configs/classify.yaml 的 data.icon_size 使用它。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCRAPER = ROOT / "scripts" / "zjsnrwiki_scraper.py"
PREPARE = ROOT / "scripts" / "prepare_data.py"

# 渲染真正用到的解包贴图（改这里 = 改数据集的必要素材清单）
REQUIRED_TEXTURES = (
    "ship_equip_back0.png", "ship_equip_back1.png", "ship_equip_back2.png",
    "ship_equip_back3.png", "ship_equip_back4.png", "ship_equip_back5.png",
    "ship_equip_back6.png",
    "ship_equip_empty.png", "ship_equip_no.png",
)
ICON_SIZE = (512, 512)    # 图标唯一尺寸；非这个尺寸的会在体检时重采样过来
ICON_PREFIX = "Equip_L_"  # 图标保持 CDN 原名 Equip_L_<id>.png，本地不改


def icon_id(path: Path) -> int | None:
    stem = Path(path).stem
    if not stem.startswith(ICON_PREFIX):
        return None
    tail = stem[len(ICON_PREFIX):]
    return int(tail) if tail.isdigit() else None


def run(script: Path, data: Path, *extra: str) -> None:
    cmd = [sys.executable, str(script), "--data", str(data), *extra]
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def normalize_icons(icon_dir: Path, fix: bool = True) -> tuple[list, list, list]:
    """逐张读图标：尺寸不是 512×512 的统一重采样到 512（RGBA 保存）。

    返回 (已修正, 仍不对, 坏图)；fix=False 时只报告、不动文件。
    顺带做可读性检查——坏图会在这里被抓出来，而不是等到训练时才炸。
    """
    from PIL import Image

    fixed: list[tuple[int, tuple[int, int]]] = []
    offsize: list[tuple[int, tuple[int, int]]] = []
    broken: list[tuple[int, str]] = []
    for p in sorted(icon_dir.glob(f"{ICON_PREFIX}*.png")):
        idx = icon_id(p)
        if idx is None:
            continue
        try:
            with Image.open(p) as im:
                size = im.size
                img = im.convert("RGBA") if size != ICON_SIZE else None
        except Exception as e:
            broken.append((idx, f"{type(e).__name__}: {e}"))
            continue
        if img is None:
            continue
        if not fix:
            offsize.append((idx, size))
            continue
        img.resize(ICON_SIZE, Image.LANCZOS).save(p)
        fixed.append((idx, size))
    return fixed, offsize, broken


ORPHAN_LIMIT = 50         # 有图无表超过这个数就不删（多半是表没抓全）


def check_assets(data: Path, fix: bool = True) -> bool:
    """抓完表之后体检并清理：**有表无图的表项删掉，有图无表的图标删掉**。

    数据集里不留用不了的项，训练侧不需要再判断"这个 id 有没有图"。
    尺寸不对会被重采样到 512；坏图、缺贴图致命。
    """
    lib = data / "library"
    table_path = lib / "equip.json"
    if not table_path.exists():
        print(f"[x] 缺装备表 {table_path}")
        return False
    table = json.loads(table_path.read_text(encoding="utf-8"))
    icon_dir = lib / "icons512"

    fixed, offsize, broken = (normalize_icons(icon_dir, fix) if icon_dir.exists()
                              else ([], [], []))
    icons = {i for p in icon_dir.glob(f"{ICON_PREFIX}*.png") if (i := icon_id(p)) is not None} \
        if icon_dir.exists() else set()
    ids = {r["index"] for r in table}

    dropped_rows = sorted(ids - icons)        # 有表无图
    dropped_icons = sorted(icons - ids)       # 有图无表
    if fix:
        if dropped_rows:
            kept = [r for r in table if r["index"] not in set(dropped_rows)]
            table_path.write_text(
                json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(f"[fix] 删表项 {len(dropped_rows)} 条（没有图标）：{dropped_rows}")
            table = kept
            ids = {r["index"] for r in kept}
        if dropped_icons and len(dropped_icons) <= ORPHAN_LIMIT:
            for p in icon_dir.glob(f"{ICON_PREFIX}*.png"):
                if icon_id(p) in set(dropped_icons):
                    p.unlink()
            print(f"[fix] 删图标 {len(dropped_icons)} 张（表里没有）：{dropped_icons}")
            icons = icons - set(dropped_icons)
        elif dropped_icons:
            print(f"[!] 有图无表 {len(dropped_icons)} 张，超过 {ORPHAN_LIMIT}，"
                  f"疑似表没抓全，先不删：{dropped_icons[:10]}")
    elif dropped_rows or dropped_icons:
        print(f"[!] 未清理（--no-fix）：有表无图 {dropped_rows} / 有图无表 {dropped_icons}")

    usable = len(ids & icons)
    tex_dir = data / "textures"
    missing_tex = [n for n in REQUIRED_TEXTURES if not (tex_dir / n).exists()]

    print(f"\n[check] 表 {len(table)} 条 / 图标 {len(icons)} 张 / 可用类 {usable}"
          f" / 贴图 {len(REQUIRED_TEXTURES) - len(missing_tex)}/{len(REQUIRED_TEXTURES)}")
    if len(table) != usable:
        print(f"[x] 表和图标不一致：{len(table)} vs {usable}（--no-fix 时属正常）")
    if fixed:
        print(f"[fix] 重采样到 {ICON_SIZE[0]}×{ICON_SIZE[1]} {len(fixed)} 张："
              f"{[(i, f'{s[0]}x{s[1]}') for i, s in fixed]}")
    if offsize:
        print(f"[!] 尺寸不对（--no-fix 未修正）{len(offsize)} 张："
              f"{[(i, f'{s[0]}x{s[1]}') for i, s in offsize]}")
    if broken:
        print(f"[x] 读不出来的图标 {len(broken)} 张：{broken[:10]}")
    if missing_tex:
        print(f"[x] 缺贴图：{missing_tex}")

    ok = not (missing_tex or broken or (not fix and (dropped_rows or dropped_icons)))
    print("[check] 素材齐" if ok else "[check] 素材不齐（上面的 [x] 先解决）")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="构建数据集：装备表 -> 素材体检 -> 清单与划分")
    ap.add_argument("step", nargs="?", default="all", choices=["all", "library", "split"])
    ap.add_argument("--data", type=Path, default=DATA, help="数据集根目录（默认仓库下的 data/）")
    ap.add_argument("--seed", type=int, default=0, help="划分抽样种子（传给 prepare_data.py）")
    ap.add_argument("--no-fix", dest="fix", action="store_false", default=True,
                    help="只报告，不把非 512×512 的图标重采样")
    args = ap.parse_args()

    ok = True
    if args.step in ("all", "library"):
        run(SCRAPER, args.data)
        ok = check_assets(args.data, fix=args.fix)
    if args.step in ("all", "split"):
        run(PREPARE, args.data, "--seed", str(args.seed))

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
