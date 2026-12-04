"""装备识别训练 —— 数据集合成及数据增强。

流程：
  图标（data.icon_size：131px / 512px / both 时一对视图各用一套）按
  data.icon_scale_* 的绘制边长贴到 126 的格子尺寸
    + 该装备表内 rarity 对应的底图（126）
    + 按 data.p_ui_overlay 叠一层详情UI
    -> OpenCV 在小尺寸上做退化（30~60px 区间随机）
    -> 直接 resize 256x256
    -> /255、RGB、CHW

背景：按表内 rarity 固定，随机背景只在验证的 A 诊断。

空装备槽 / 非装备槽不在装备表里：整格图案直接取 data/textures/ship_equip_empty.png 与
ship_equip_no.png，index 记为 -1 / -2（< 0 即非装备），之后与装备格走同一条退化链。
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.classify.config import section as _section

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LIBRARY = DATA / "library"             # 装备库：equip.json（类定义）+ icons512/（512 图标）
ICONS512 = LIBRARY / "icons512"        # 下载原名 Equip_L_<id>.png（512）
ICONS131 = LIBRARY / "icons131"        # 解包原名 equip_large_<id>.png（131，可选）
SCENES = DATA / "scene"                # 每个场景一个子目录：base.jpg + scene.json
TEXTURES = DATA / "textures"           # 格子底等解包贴图
SPLIT_PATH = LIBRARY / "split.json"    # 按类划分 {"train": [index…], "val": [index…]}（prepare_data.py 生成）

RARITY = [1, 2, 3, 4, 5, 6]
ICON_FMT = {512: "Equip_L_{}.png", 131: "equip_large_{}.png"}
# 非装备类：index < 0，图案是整格的（没有图标、没有 rarity 底图）
NON_EQUIP_SAMPLES = (
    {"index": -1, "name": "空装备槽"},
    {"index": -2, "name": "非装备槽"},
)
SLOT_FILES = {-1: "ship_equip_empty.png", -2: "ship_equip_no.png"}


@lru_cache(maxsize=1)
def library_samples() -> tuple[dict, ...]:
    """可用类清单：equip.json 的元信息 + 真实存在的图标（512 优先）。

    顺序 = index 升序，与 embedded.bin / equip.json 的行序一致。
    清单完全由素材决定，不另存文件。
    """
    table = json.loads((LIBRARY / "equip.json").read_text(encoding="utf-8"))
    out: list[dict] = []
    for row in sorted(table, key=lambda r: int(r["index"])):
        idx = int(row["index"])
        path = ICONS512 / ICON_FMT[512].format(idx)
        if not path.exists():                    # 建库固定用 512，只有 131 的类退回 131
            path = ICONS131 / ICON_FMT[131].format(idx)
        if not path.exists():                    # 有表无图（如 index=330）跳过
            continue
        try:
            icon = path.relative_to(ROOT).as_posix()
        except ValueError:
            icon = path.as_posix()
        out.append({
            "index": idx,
            "name": row.get("name", ""),
            "rarity": row.get("rarity"),
            "type": row.get("type"),
            "icon": icon,                        # 建库/验证用这张（有 512 就用 512）
        })
    return tuple(out)


def gallery_samples() -> tuple[dict, ...]:
    """候选库的行序：装备类 + 两个非装备类（追加在末尾，已有行序不动）。"""
    return (*library_samples(), *NON_EQUIP_SAMPLES)


@lru_cache(maxsize=1)
def icon_paths() -> dict[int, dict[int, Path]]:
    """{id: {原生边长: 图标路径}}，只含有图的源；131 那套是可选的解包素材。"""
    out: dict[int, dict[int, Path]] = {}
    for idx in _table_ids():
        got = {src: p for src, p in
               ((512, ICONS512 / ICON_FMT[512].format(idx)),
                (131, ICONS131 / ICON_FMT[131].format(idx))) if p.exists()}
        if got:
            out[idx] = got
    return out


@lru_cache(maxsize=1)
def _table_ids() -> tuple[int, ...]:
    table = json.loads((LIBRARY / "equip.json").read_text(encoding="utf-8"))
    return tuple(int(r["index"]) for r in table)


def icon_candidates(index: int) -> list[Path]:
    """该装备按 data.icon_size 可用的图标源，顺序是 512 在前、131 在后。

    small / large 各自只用 131 / 512；both 两套都可用（缺哪套就退回另一套）。
    建库/验证不走这里：库必须逐次一致，固定用 512（见 `library_samples()`）。
    """
    got = icon_paths().get(index) or {}
    sizes = {"small": (131,), "large": (512,), "both": (512, 131)}[ICON_SIZE]
    return [got[s] for s in sizes if s in got]


def icon_source(index: int, view: int | None, rng: random.Random) -> Path:
    """训练用图标源：icon_size=both 时同一类的两个视图各用一套（0→512，1→131），
    其它模式两个视图同源；没有视图号（单张诊断图）时随机取。"""
    cands = icon_candidates(index)
    if ICON_SIZE == "both" and len(cands) > 1:
        return rng.choice(cands) if view is None else cands[view % len(cands)]
    return cands[0]


CELL = 126                                 # 格子底图边长；图标按边长贴到这一格上

# ---- 全部强度参数来自 configs/classify.yaml（括号内是缺省值）----
_D = _section("data")
_A = _section("aug")
SIZE = int(_D.get("size", 256))
BG_MODE = str(_D.get("bg_mode", "rarity"))         # rarity（默认，游戏真实行为）/ random（仅对照）
# use_split: true = 按 split.json 只训训练类，留出验证类（可量"新装备只入库"的开集泛化）；
#            false = 全部类都参与训练（部署前最终一次：没有留出类，也就没有选点依据）
USE_SPLIT = bool(_D.get("use_split", True))
SRC_MIN = int(_D.get("src_min", 30))               # 显示格子的目标尺度区间
SRC_MAX = int(_D.get("src_max", 60))
NATIVE_MIN = int(_D.get("native_min", 20))         # "先小后大"的原生渲染尺寸
NATIVE_MAX = int(_D.get("native_max", 40))
UPSAMPLE_P = float(_D.get("upsample_p", 0.5))
CLEAN_P = float(_D.get("clean_p", 0.15))           # 清晰端比例
CLEAN_MIN = int(_D.get("clean_min", 48))

# 图标绘制边长：游戏画装备时会缩放，边长不确定，所以训练随机、建库固定。
# 检测侧 `synth/assets.py: ICON_SCALE` 是同一规则，只是按 512 的系数写。
ICON_SIZE = str(_D.get("icon_size", "both"))
if ICON_SIZE not in ("small", "large", "both"):
    raise ValueError(f"data.icon_size 只能是 small / large / both，现在是 {ICON_SIZE!r}")
ICON_PX_MIN = int(_D.get("icon_scale_min", 98))
ICON_PX_MAX = int(_D.get("icon_scale_max", 135))
ICON_PX_LIB = int(_D.get("icon_scale_lib", 120))
P_UI_OVERLAY = float(_D.get("p_ui_overlay", 0.2))  # 格子上叠一层详情UI（真实截图里就有）

P_MOIRE = float(_A.get("p_moire", 0.55))
MOIRE_F = (float(_A.get("moire_f_min", 0.60)), float(_A.get("moire_f_max", 0.95)))
P_LINE_OVERLAY = float(_A.get("p_line_overlay", 0.50))
LINE_OVERLAY_N = (int(_A.get("line_overlay_min", 1)), int(_A.get("line_overlay_max", 4)))
P_JPEG = float(_A.get("p_jpeg", 0.95))
JPEG_PASSES = (int(_A.get("jpeg_passes_min", 2)), int(_A.get("jpeg_passes_max", 4)))
JPEG_Q = (int(_A.get("jpeg_q_min", 55)), int(_A.get("jpeg_q_max", 90)))

# ---- 框边建模：真实格子是检测器框出来的，框不一定正 ----
# 合成这边：格子放近白画布上 → 底下画一条阴影 → 随机裁一个正方形（可能裁歪一点）。
# 格子内部一个像素不动（icon + 星级底图，不掺白）。
P_REFRAME = float(_A.get("p_reframe", 0.0))
PAD_MAX = float(_A.get("pad_max", 0.04))
CROP_MIN = float(_A.get("crop_min", 0.96))
SHIFT_MAX = float(_A.get("shift_max", 0.02))
PAGE_WHITE = int(_A.get("page_white", 243))


_LOCAL_RNG = random.Random()


def bg_path(rarity: int) -> Path:
    """表内 rarity -> 该星级的格子底图（解包资源 ship_equip_back{n}.png，原生 126×126）。"""
    return TEXTURES / f"ship_equip_back{rarity}.png"


def _bg_cache() -> dict[int, np.ndarray]:
    cache: dict[int, np.ndarray] = {}
    for r in RARITY:
        p = bg_path(r)
        if not p.exists():
            raise FileNotFoundError(f"缺少星级背景: {p}")
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)   # 背景本身不透明，丢 alpha
        cache[r] = img
    return cache


_BG_CACHE: dict[int, np.ndarray] = {}


def backgrounds() -> dict[int, np.ndarray]:
    """6 张星级格子底图（首次使用时读盘）。

    不在 import 时读盘：缺素材时报错位置更清楚。
    """
    if not _BG_CACHE:
        _BG_CACHE.update(_bg_cache())
    return _BG_CACHE


def load_icon(path: Path) -> np.ndarray:
    """读为 RGBA。统一处理 P 模式等，走 IMREAD_UNCHANGED 后补齐 alpha。"""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"读取失败: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    return img


def scale_cell(icon_rgba: np.ndarray, px: int) -> np.ndarray:
    """图标按 px 边长缩放，居中贴到 CELL×CELL 画布；超出画布的部分居中裁剪。

    px 是图标在格子上的绘制边长（格子 126），游戏画装备时会缩放、边长不确定：
      - 训练：按 data.icon_scale_min/max 随机（98–135 px）；
      - 建库/验证：固定 data.icon_scale_lib（120 px）；库图尺寸必须确定，
        否则同一类在不同时刻算出不同向量。
    """
    px = max(1, int(round(px)))
    up = px > icon_rgba.shape[0]
    ic = cv2.resize(icon_rgba, (px, px),
                    interpolation=cv2.INTER_LANCZOS4 if up else cv2.INTER_AREA)
    out = np.zeros((CELL, CELL, icon_rgba.shape[2]), np.uint8)
    keep = min(px, CELL)
    src = max(0, (px - CELL) // 2)          # 超出画布：居中裁
    dst = max(0, (CELL - px) // 2)          # 小于画布：居中贴
    out[dst:dst + keep, dst:dst + keep] = ic[src:src + keep, src:src + keep]
    return out


def load_cell_icon(path: Path, px: int | None = None) -> np.ndarray:
    """读图标并贴到格子尺寸（训练 / 验证 / 建库都走这个入口）。"""
    return scale_cell(load_icon(path), ICON_PX_LIB if px is None else px)


@lru_cache(maxsize=len(SLOT_FILES))
def slot_texture(index: int) -> np.ndarray:
    """空槽 / 非装备槽的整格图案（data/textures，62×62 RGBA，alpha 全不透明）。"""
    return load_icon(TEXTURES / SLOT_FILES[index])


def slot_cell(index: int, size: int) -> np.ndarray:
    """整格图案缩放到 size 见方的 RGB；图案本身就是一整格，没有底图与图标。"""
    tex = slot_texture(index)
    up = size > tex.shape[0]
    im = cv2.resize(tex, (size, size),
                    interpolation=cv2.INTER_LANCZOS4 if up else cv2.INTER_AREA)
    return np.ascontiguousarray(im[..., :3])


@lru_cache(maxsize=1)
def ui_overlays() -> tuple[np.ndarray, ...]:
    """详情UI叠加层：场景素材里那一层整格 RGBA（`data/scene/<场景>/scene.json` 的 overlay）。

    检测侧 `synth/scene.py` 是把它画在格子之上；分类侧按同一张图叠，
    因为真实截图里这层 UI 就压在图标上。
    """
    out: list[np.ndarray] = []
    for spec_path in sorted(SCENES.glob("*/scene.json")):
        rel = json.loads(spec_path.read_text(encoding="utf-8")).get("overlay")
        if rel and (spec_path.parent / rel).exists():
            out.append(load_icon(spec_path.parent / rel))
    return tuple(out)


def ui_overlay(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """按 data.p_ui_overlay 在格子上叠一层详情UI（等比缩放到当前格子边长）。"""
    layers = ui_overlays()
    if not layers or rng.random() >= P_UI_OVERLAY:
        return img
    h, w = img.shape[:2]
    layer = layers[rng.randrange(len(layers))]
    ov = cv2.resize(layer, (w, h),
                    interpolation=cv2.INTER_AREA if w <= layer.shape[1] else cv2.INTER_LANCZOS4)
    alpha = ov[..., 3:4].astype(np.float32) / 255.0
    out = ov[..., :3].astype(np.float32) * alpha + img.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def composite(icon_rgba: np.ndarray, bg: np.ndarray, size: int) -> np.ndarray:
    """贴图按 alpha 叠到背景上，输出 size x size RGB uint8。

    调用前 `icon_rgba` 已由 `scale_cell()` 贴到与底图同尺寸，这里只缩放到 size。
    """
    ic = cv2.resize(icon_rgba, (size, size), interpolation=cv2.INTER_AREA)
    b = cv2.resize(bg, (size, size), interpolation=cv2.INTER_AREA)

    alpha = ic[..., 3:4].astype(np.float32) / 255.0
    rgb = ic[..., :3].astype(np.float32)
    out = rgb * alpha + b.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """在原始尺度上做退化：摩尔纹、后期加的文字/引线、多次 JPEG 重压缩。

    全部作用于小图，不先缩到 256：与真实传播过程一致。
    只建模截图里的失真：输入是游戏截图，没有镜头模糊、传感器噪声、白平衡漂移这类相机侧失真；
    "糊"来自小尺寸渲染后放大到 256，这里不额外叠高斯模糊。
    """
    h, w = img.shape[:2]

    # 1) 摩尔纹：非整数倍率降采样且不做低通（混叠自然产生）
    if rng.random() < P_MOIRE:
        f = rng.uniform(*MOIRE_F)
        small = cv2.resize(img, (max(4, int(w * f)), max(4, int(h * f))),
                           interpolation=cv2.INTER_NEAREST)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2) 攻略作者后期加的文字/引线（不是游戏 UI，也不是相机侧失真），密度低
    if rng.random() < P_LINE_OVERLAY:
        canvas = img.copy()
        for _ in range(rng.randint(*LINE_OVERLAY_N)):
            x0, y0 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            x1 = x0 + rng.randint(-w // 2, w // 2)
            y1 = y0 + rng.randint(-h // 2, h // 2)
            v = rng.randint(140, 255)
            color = (v, v, v)
            cv2.line(canvas, (x0, y0), (x1, y1), color, rng.randint(1, 2))
        img = canvas

    # 3) 多次 JPEG 重压缩：截图 → 上传 → 转发 → 再压缩，真实过程不止一次
    if rng.random() < P_JPEG:
        for _ in range(rng.randint(*JPEG_PASSES)):
            q = rng.randint(*JPEG_Q)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                   [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if not ok:
                break
            img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    return img


def degrade_params() -> dict:
    """当前这套退化参数（验证查询图也用它，所以算设置的一部分）。

    改了这里，验证题目就变了，所以这些值要算进设置 hash。
    """
    return {
        "p_moire": P_MOIRE, "moire_f": list(MOIRE_F),
        "p_line_overlay": P_LINE_OVERLAY, "line_overlay_n": list(LINE_OVERLAY_N),
        "p_ui_overlay": P_UI_OVERLAY,
        "p_jpeg": P_JPEG, "jpeg_passes": list(JPEG_PASSES), "jpeg_q": list(JPEG_Q),
        "p_reframe": P_REFRAME, "pad_max": PAD_MAX,
        "crop_min": CROP_MIN, "shift_max": SHIFT_MAX, "page_white": PAGE_WHITE,
    }


def reframe(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """把"正好是格子"的图变成"检测器框出来的样子"。

    格子形状不改（不拉变形）：放在近白画布上，底边压一条灰阴影，再随机裁一个正方形。
    裁偏一点就是"框歪、把格子切掉一点"，裁大一点就是"框松、带白边"。
    """
    h, w = img.shape[:2]
    m = int(round(h * PAD_MAX * rng.random()))          # 每边留的白边
    ch, cw = h + 2 * m, w + 2 * m
    canvas = np.full((ch, cw, 3), PAGE_WHITE, np.uint8)
    canvas[m:m + h, m:m + w] = img

    # 格子下方那条灰渐变阴影
    for i, k in enumerate((0.84, 0.91, 0.96), start=1):
        y = m + h + i - 1
        if y < ch:
            canvas[y, :] = np.clip(canvas[y, :].astype(np.float32) * k, 0, 255).astype(np.uint8)

    # 随机正方形裁（边长 ≤ 画布短边，位置可偏）——这一步就是"框"
    side = int(round(min(ch, cw) * rng.uniform(CROP_MIN, 1.0)))
    lim = max(0, int(round(h * SHIFT_MAX)))
    x0 = (cw - side) // 2 + rng.randint(-lim, lim)
    y0 = (ch - side) // 2 + rng.randint(-lim, lim)
    x0 = min(max(0, x0), cw - side)
    y0 = min(max(0, y0), ch - side)
    return canvas[y0:y0 + side, x0:x0 + side]


def to_tensor(img_rgb: np.ndarray) -> np.ndarray:
    """直接拉伸到 256x256 + /255。antialias 关闭，与 ONNX Resize 一致。"""
    r = cv2.resize(img_rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    x = r.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))  # CHW, RGB


class EquipDataset:
    """样本级数据集：取一行（或"一行 + 视图号"），组 batch 由训练循环决定。"""

    def __init__(self, samples: list[dict], seed: int | None = None, train: bool = True):
        self.samples = samples
        self.train = train
        self.seed = seed
        self._icons: dict[Path, np.ndarray] = {}

    def icon(self, path: Path) -> np.ndarray:
        """读图标并缓存；绘制边长每次采样现取，不能在这里定死。"""
        if path not in self._icons:
            self._icons[path] = load_icon(path)
        return self._icons[path]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, key):
        """key 是行号，或 (行号, 视图号)；视图号决定 icon_size=both 时用哪套图标源。"""
        i, view = key if isinstance(key, tuple) else (key, None)
        s = self.samples[i]
        rng = _LOCAL_RNG
        if not self.train:
            rng = random.Random((self.seed or 0) * 100003 + i)

        clean = self.train and rng.random() < CLEAN_P

        def cell(size: int) -> np.ndarray:
            """这一格在 size 边长下的图：非装备槽是整格图案，装备格是图标叠底图。"""
            if s["index"] < 0:
                return slot_cell(s["index"], size)
            return composite(icon, bg, size)

        if s["index"] > 0:
            # 图标源按 data.icon_size 取（131 解包图 / 512 下载图 / 一对视图各一套），
            # 绘制边长按 data.icon_scale_* 取；验证固定 512 + 建库边长
            if self.train:
                src = icon_source(s["index"], view, rng)
                px = rng.randint(ICON_PX_MIN, ICON_PX_MAX)
            else:
                src, px = ROOT / s["icon"], ICON_PX_LIB
            icon = scale_cell(self.icon(src), px)

            # 背景按表内 rarity 固定（游戏里格子底由装备星级决定，不是增强选择）。
            # 随机背景只在验证的 A 档里当诊断用（见 src/classify/eval.py），bg_mode=random 仅作对照。
            pool = backgrounds()
            if BG_MODE == "random":
                bg = pool[rng.choice(RARITY)]
            else:
                bg = pool[s["rarity"]] if s.get("rarity") in pool else pool[RARITY[0]]

        if not self.train:
            img = cell(48)                         # 验证/诊断：固定尺度、不退化
        else:
            if clean:
                # 清晰端：一次缩放、不抖动、不退化
                img = cell(rng.randint(CLEAN_MIN, SRC_MAX))
            else:
                target = rng.randint(SRC_MIN, SRC_MAX)
                if rng.random() < UPSAMPLE_P:
                    # 真实过程是先小后大：先渲染到较小的原生尺寸，再放大到目标尺度。
                    hi = min(NATIVE_MAX, target)
                    lo = min(max(NATIVE_MIN, int(round(target * 0.6))), hi)
                    n = rng.randint(lo, hi)
                    img = cv2.resize(cell(n), (target, target),
                                     interpolation=cv2.INTER_LINEAR)
                else:
                    img = cell(target)             # 只有一次缩放的情形
            if s["index"] > 0:
                # 详情UI在截图的这一刻就压在格子上了，所以先叠它、再模拟框边与压缩
                img = ui_overlay(img, rng)
            # 框边/比例：截图的这一刻就定了，应该在压缩之前
            if P_REFRAME and rng.random() < P_REFRAME:
                img = reframe(img, rng)
            if not clean:
                img = degrade(img, rng)
        return to_tensor(img), s["index"]


def build_datasets() -> tuple[EquipDataset, EquipDataset]:
    by_id = {s["index"]: s for s in library_samples()}
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    val = [by_id[i] for i in split["val"]]
    train = [by_id[i] for i in split["train"]] if USE_SPLIT else list(library_samples())
    train += list(NON_EQUIP_SAMPLES)
    return EquipDataset(train, train=True), EquipDataset(val, seed=1234, train=False)
