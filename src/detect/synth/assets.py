"""素材访问层：读取 data/ 并缓存。

素材只有一处，仓库根的 `data/`：
    library/equip.json   装备表
    library/icons512/    512×512 图标 Equip_L_<id>.png（网络原名，不入库）
    textures/            格子底 / 空槽与非装备槽图案（解包素材，入库）
    scene/               真实界面底图 + 区域规格（每个场景一个子目录）
训练两侧共用、只读引用。

约束：
- 读图统一 convert("RGBA")，图标里有 P 模式
- index=330 有表项但无图标，必须跳过
- 图标不再固定裁到 126：游戏绘制时会缩放，系数不确定，所以按 ICON_SCALE 随机缩放后
  居中贴到 126 的格子上，超出部分居中裁剪
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
LIBRARY = DATA / "library"      # equip.json
ICONS = LIBRARY / "icons512"    # 下载原名 Equip_L_<id>.png（512）
TEXTURES = DATA / "textures"    # ship_equip_back*.png / ship_equip_empty.png / ship_equip_no.png
SCENES = DATA / "scene"         # 每个场景一个子目录：base.jpg + scene.json
SHIP_M = LIBRARY / "ship_M"     # 舰船立绘 M_NORMAL_<id>.png（218×585）

BG_SRC = 126      # ship_equip_back{N}.png 原生边长
ICON_SRC = 512    # <id>.png 原生边长
CELL = 126        # 格子底图边长；图标缩放后居中贴到这一格上
ICON_SCALE = (0.18, 0.26)   # 512 × k = 92–133 px（相对 126 是 0.73–1.06 倍）
ICON_SCALE_LIB = 0.24       # 建嵌入库固定用这个系数（512 × 0.24 = 123）

AVATAR_SIZE = 128  # 缓存尺寸，不缓 512


@dataclass(frozen=True)
class Equipment:
    index: int
    name: str
    rarity: int
    type: int



ICON_FMT = "Equip_L_{}.png"     # 下载原名（CDN 就叫这个，本地不改）


def _load_table() -> dict[int, dict]:
    rows = json.loads((LIBRARY / "equip.json").read_text(encoding="utf-8"))
    return {r["index"]: r for r in rows}


@lru_cache(maxsize=1)
def equipment_list() -> list[Equipment]:
    """返回可用于合成的装备，已剔除无图标项。"""
    table = _load_table()
    out = []
    for idx in sorted(_icon_paths()):           # 只取有图表的类；无图的（如 330）自动跳过
        row = table[idx]
        out.append(
            Equipment(
                index=idx,
                name=row.get("name", ""),
                rarity=int(row.get("rarity") or 1),
                type=int(row.get("type") or 0),
            )
        )
    if not out:
        raise RuntimeError(f"no usable equipment found under {ICONS}")
    return out


@lru_cache(maxsize=1)
def _icon_paths() -> dict[int, Path]:
    """{id: 512 图标路径}，只含有图有表的类。"""
    out: dict[int, Path] = {}
    for idx in _load_table():
        p = ICONS / ICON_FMT.format(idx)
        if p.exists():
            out[idx] = p
    return out


def icon_path(index: int) -> Path:
    path = _icon_paths().get(index)
    if path is None:
        raise KeyError(f"icon {index} missing")
    return path


@lru_cache(maxsize=2048)
def icon_rgba(index: int, size: int = AVATAR_SIZE) -> Image.Image:
    """读取并预缩放的图标（512×512 原图）。"""
    return Image.open(icon_path(index)).convert("RGBA").resize((size, size), Image.LANCZOS)


def icon_alpha_bbox(index: int) -> tuple[int, int, int, int]:
    """图标不透明内容的外接框（512 原生坐标）。"""
    a = np.asarray(Image.open(icon_path(index)).convert("RGBA"))[..., 3]
    ys, xs = np.where(a > 8)
    if len(xs) == 0:
        size = a.shape[0]
        return (0, 0, size, size)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


@lru_cache(maxsize=512)
def cell_background(rarity: int, size: int) -> Image.Image:
    """格子底：游戏解包的 ship_equip_back{N}.png（126×126），等比缩放到 size。

    **N 必须是该装备表内的 rarity**：游戏里格子底色由装备星级决定，逐帧可复现。
    随机取背景等于往训练集里塞一个游戏里不存在的输入（分类侧同样如此）。

    """
    rarity = max(0, min(6, rarity))
    path = TEXTURES / f"ship_equip_back{rarity}.png"
    return Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)


@lru_cache(maxsize=512)
def back_texture(rarity: int, size: tuple[int, int]) -> Image.Image:
    """ship_equip_back{N}.png 铺满任意矩形（立绘区底图用，非格子）。"""
    rarity = max(0, min(6, rarity))
    path = TEXTURES / f"ship_equip_back{rarity}.png"
    return Image.open(path).convert("RGBA").resize(size, Image.LANCZOS)


@lru_cache(maxsize=1)
def portraits() -> list[Path]:
    """data/library/ship_M 下全部立绘路径；目录缺失时为空。"""
    if not SHIP_M.exists():
        return []
    return sorted(SHIP_M.glob("*.png"))


def portrait(rng: random.Random) -> Image.Image | None:
    """随机取一张立绘（RGBA）。没有素材时返回 None，由调用方回落。"""
    ps = portraits()
    if not ps:
        return None
    return Image.open(ps[rng.randrange(len(ps))]).convert("RGBA")


@lru_cache(maxsize=8192)
def place_icon(index: int, k: float, cell: int = CELL) -> Image.Image:
    """512 图标按 k 倍缩放，居中贴到 cell 见方的透明画布上；超出画布的部分居中裁剪。

    k 对应游戏绘制装备时的缩放系数；具体系数不确定，所以由调用方随机取
    （训练用 ICON_SCALE，建库用 ICON_SCALE_LIB）。k 量化到 0.01 便于缓存。
    缩放源是 `icon_rgba` 的 128px 缓存：一格最终只有几十像素，从 512 现场解 PNG 纯属浪费。
    """
    k = round(float(k), 2)
    side = max(1, round(ICON_SRC * k))
    im = icon_rgba(index, max(AVATAR_SIZE, side) if side > AVATAR_SIZE else AVATAR_SIZE)
    im = im.resize((side, side), Image.LANCZOS)
    if side > cell:
        off = (side - cell) // 2
        return im.crop((off, off, off + cell, off + cell))
    canvas = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
    o = (cell - side) // 2
    canvas.alpha_composite(im, (o, o))
    return canvas


def cell_icon(index: int, size: int, k: float, cell: int = CELL) -> Image.Image:
    """装备图标：512 按 k 倍缩放 → 居中贴到 cell → 缩放到 size。"""
    im = place_icon(index, k, cell)
    return im if size == cell else im.resize((size, size), Image.LANCZOS)



@lru_cache(maxsize=128)
def slot_texture(kind: str, size: int) -> Image.Image:
    """空装备槽 / 非装备槽的整格贴图（游戏解包，62×62）。

    kind: 'empty' → ship_equip_empty.png（+ 号）
          'non_slot' → ship_equip_no.png（斜线）
    """
    name = {"empty": "ship_equip_empty.png", "non_slot": "ship_equip_no.png"}[kind]
    return Image.open(TEXTURES / name).convert("RGBA").resize((size, size), Image.LANCZOS)


def equip_cell(index: int, rarity: int, k: float, size: int) -> Image.Image:
    """整格装备：rarity 底图 + 图标（512 × k 倍缩放后居中贴），返回 size 见方的 RGBA。

    底图与图标都直接从源图落到 size，不经过 CELL 中转——否则格子被画成非 126 边长时
    会多一次重采样。
    """
    cell = cell_background(rarity, size).convert("RGBA")
    cell.alpha_composite(place_icon(index, k, cell=size))
    return cell


def pick_icon(rng: random.Random) -> tuple[Equipment, str]:
    """随机取一件有图的装备。"""
    return rng.choice(equipment_list()), "large"


def describe() -> str:
    eq = equipment_list()
    rarities: dict[str, int] = {}
    for e in eq:
        rarities[e.rarity] = rarities.get(e.rarity, 0) + 1
    return (
        f"data        : {DATA}\n"
        f"equipment   : {len(eq)}\n"
        f"rarity dist : {dict(sorted(rarities.items()))}\n"
        f"icons       : {len(_icon_paths())}"
    )


if __name__ == "__main__":
    print(describe())
