"""整页合成：随机背景页 + 退化链，并给出像素级真值框。

两种页面来源（见 `dataset.render_sample`）：
  - 真实界面场景：`scene.py`，布局坐标来自实测；
  - 随机背景页：`render_random_page`，先画一张随机底图，再随机撒真装备格 / 非装备槽 / 空装备槽。

切块与补边在 `dataset.py`，素材读取在 `assets.py`。
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.detect.synth import assets

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
TEXT_POOL = "蒙大拿俄亥俄罗斯福中途岛胜利皇家方丹衣阿华俾斯麦提尔皮茨维内托"

# ---- 三种格子 ----
# 检测只区分"槽"与背景：真装备格 / 非装备槽（斜线）/ 空装备槽（加号）都记 cls 0，
# 槽里是什么交给分类（库里的 -1 空装备槽、-2 非装备槽）。
NEG_SLOT_P = 0.15     # 非装备格的占比（真实截图里约 12%）
NON_SLOT_SHARE = 0.5  # 非装备格里"斜线"占多少，其余是"加号"
CELL_EDGE = (32, 64)  # 格子边长区间（px，退化前）
CELL_COUNT = (6, 40)  # 每页撒多少个格子


def neg_kind(rng: random.Random) -> str:
    """非装备格的两种贴图之一。"""
    return "non_slot" if rng.random() < NON_SLOT_SHARE else "empty"


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float
    cls: int = 0


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
_font_cache: dict[int, ImageFont.FreeTypeFont] = {}


def _font(size: int) -> ImageFont.FreeTypeFont:
    size = max(7, int(size))
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(FONT_PATH, size)
    return _font_cache[size]


def _rand_text(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(TEXT_POOL) for _ in range(n))


# --------------------------------------------------------------------------
# 随机背景
# --------------------------------------------------------------------------
def random_background(rng: random.Random, w: int, h: int) -> Image.Image:
    """随便画一张"像是某张界面截图"的底图：深色渐变 + 柔光 + 暗角 + 低对比面板/文字。

    只铺背景，不放任何格子；格子由 `render_random_page` 撒上去。
    渐变/柔光/暗角在 1/8 的缩略分辨率上算再放大——三者都是平滑场，放大看不出来，
    但省掉整页原分辨率的 exp，单页耗时因此掉一个量级。
    """
    r = np.random.default_rng(rng.randrange(1 << 30))
    sw, sh = max(32, w // 8), max(24, h // 8)

    # 1) 竖向渐变
    y = np.linspace(0, 1, sh, dtype=np.float32)[:, None, None]
    top = r.uniform(30, 95, 3).astype(np.float32)
    bot = top * float(r.uniform(0.30, 0.75))
    img = np.broadcast_to(top * (1 - y) + bot * y, (sh, sw, 3)).astype(np.float32)

    # 2) 1~2 团柔光
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    for _ in range(int(r.integers(1, 3))):
        cx, cy = float(r.uniform(0, sw)), float(r.uniform(0, sh))
        sig = float(r.uniform(0.20, 0.55)) * max(sw, sh)
        glow = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig)))
        img += glow[..., None] * r.uniform(35, 90, 3).astype(np.float32)

    # 3) 暗角
    nx = ((xx - sw / 2) / max(1.0, sw / 2)) ** 2
    ny = ((yy - sh / 2) / max(1.0, sh / 2)) ** 2
    img *= np.clip(1 - float(r.uniform(0.15, 0.45)) * (nx + ny) / 2, 0.35, 1.0)[..., None]
    img = np.clip(img, 0, 255)
    page = Image.fromarray(img.astype(np.uint8)).resize((w, h), Image.BICUBIC).convert("RGB")
    d = ImageDraw.Draw(page)

    def tint(x: int, y: int, rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
        """把 rgb 按 alpha 混到该处背景色上——省掉一整张页大小的 RGBA 叠加层。"""
        b = img[min(sh - 1, max(0, y * sh // h)), min(sw - 1, max(0, x * sw // w))]
        return tuple(int(round(float(b[i]) * (1 - alpha) + rgb[i] * alpha)) for i in range(3))

    # 4) 低对比面板 / 分隔线 / 文字：让背景"有界面感"，但都不该被当成装备格
    for _ in range(rng.randint(1, 4)):
        bw, bh = rng.randint(w // 6, w // 2), rng.randint(h // 10, h // 3)
        bx, by = rng.randint(0, w - bw), rng.randint(0, h - bh)
        rgb = tuple(int(v) for v in r.uniform(55, 140, 3))
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=rng.randint(2, 14),
                            fill=tint(bx + bw // 2, by + bh // 2, rgb, rng.uniform(0.10, 0.26)))
    for _ in range(rng.randint(0, 3)):
        line_y = rng.randint(0, h - 1)
        d.line([(0, line_y), (w, line_y)],
               fill=tint(w // 2, line_y, (255, 255, 255), rng.uniform(0.06, 0.18)),
               width=rng.choice([1, 2]))
    for _ in range(rng.randint(0, 3)):
        fs = rng.randint(10, max(11, h // 16))
        tx, ty = rng.randint(0, max(1, w // 2)), rng.randint(0, max(1, h - fs))
        d.text((tx, ty), _rand_text(rng, rng.randint(2, 6)), font=_font(fs),
               fill=tint(tx, ty, (232, 236, 244), rng.uniform(0.10, 0.28)))
    return page


# --------------------------------------------------------------------------
# 随机页：背景 + 撒格子
# --------------------------------------------------------------------------
def _place(rng: random.Random, edge: int, w: int, h: int,
           placed: list[tuple[int, int, int]], tries: int = 40) -> tuple[int, int] | None:
    """随机找一处与已放格子不重叠的位置；试满 tries 次仍冲突就放弃这个格子。"""
    for _ in range(tries):
        x, y = rng.randint(0, w - edge), rng.randint(0, h - edge)
        if not any(x < px + pe and px < x + edge and y < py + pe and py < y + edge
                   for px, py, pe in placed):
            return x, y
    return None


def render_random_page(rng: random.Random, with_equip: bool = True,
                       k: float = 1.0,
                       neg_slot_p: float = NEG_SLOT_P) -> tuple[Image.Image, list[Box]]:
    """随机背景图 + 随机撒格子，返回 (页, 真值框)。

    格子位置与边长都随机，压到别的格子就重抽。`neg_slot_p` 比例的格子画成非装备格
    （斜线 / 加号），三种格子都出框、都记 cls 0。
    `with_equip=False`：这一页一个真装备格都不画，只剩非装备槽与空装备槽。
    `k` 是分辨率倍率：画布与格子边长同乘，格子始终按目标像素直接生成。
    """
    w = max(8, round(rng.randint(900, 1800) * k))
    h = max(8, round(rng.randint(600, 1100) * k))
    page = random_background(rng, w, h)
    placed: list[tuple[int, int, int]] = []
    boxes: list[Box] = []

    for _ in range(rng.randint(*CELL_COUNT)):
        edge = max(8, round(rng.randint(*CELL_EDGE) * k))
        at = _place(rng, edge, w, h, placed)
        if at is None:
            continue
        x, y = at
        placed.append((x, y, edge))

        if with_equip and rng.random() >= neg_slot_p:
            eq, _ = assets.pick_icon(rng)
            cell = assets.equip_cell(eq.index, eq.rarity,
                                     rng.uniform(*assets.ICON_SCALE) * (edge / assets.CELL), edge)
        else:
            cell = assets.slot_texture(neg_kind(rng), edge)
        page.paste(cell, (x, y), cell)
        boxes.append(Box(float(x), float(y), float(edge), float(edge), 0))

    return page, boxes


# --------------------------------------------------------------------------
# 退化链
# --------------------------------------------------------------------------
def _jpeg(img: Image.Image, rng: random.Random, qmin: int = 60, qmax: int = 92) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(qmin, qmax), subsampling=rng.choice([0, 1, 2]))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _clip_boxes(
    boxes: list[Box], w: int, h: int, min_size: int = 6, min_ratio: float = 0.62
) -> list[Box]:
    out = []
    for b in boxes:
        x0, y0 = max(0.0, b.x), max(0.0, b.y)
        x1, y1 = min(float(w), b.x + b.w), min(float(h), b.y + b.h)
        bw, bh = x1 - x0, y1 - y0
        if bw < min_size or bh < min_size:
            continue
        if bw * bh < min_ratio * b.w * b.h:  # 被裁掉太多，框已不可信
            continue
        out.append(Box(x0, y0, bw, bh, b.cls))
    return out


def _resample(img: Image.Image, boxes: list[Box], rng: random.Random,
              scale: float) -> tuple[Image.Image, list[Box]]:
    """非整数倍率重采样。缩小时混叠自然产生摩尔纹（不做低通），放大时插值带来软化。"""
    old_w, old_h = img.size
    nw = max(8, int(round(old_w * scale)))
    nh = max(8, int(round(old_h * scale)))
    fx, fy = nw / old_w, nh / old_h
    interp = (
        rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_LANCZOS4])   # 缩小
        if scale < 1.0
        else rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])                # 放大
    )
    out = Image.fromarray(cv2.resize(np.asarray(img), (nw, nh), interpolation=interp))
    return out, [Box(b.x * fx, b.y * fy, b.w * fx, b.h * fy, b.cls) for b in boxes]


def degrade(
    img: Image.Image,
    boxes: list[Box],
    rng: random.Random,
    *,
    rounds: int | None = None,
    shrink: float = 0.45,
    q: tuple[int, int] = (62, 94),
    jpeg: bool = True,
) -> tuple[Image.Image, list[Box]]:
    """截图链路上的失真：`rounds` 轮"转发/转存"的缩放与 JPEG。分辨率不在这里决定。

    输入是游戏**截图**而非照片，所以没有镜头模糊、传感器噪声、白平衡漂移、透视畸变
    （见 `src/classify/dataset.py` 的 `degrade()`，两侧一致）。

    - `rounds`：转发了几轮（0 = 原图，一步都不走）
    - `shrink`：每轮最多缩小多少，单轮倍率 `U(1-shrink, 1)`
    - `q`：JPEG 质量区间

    `jpeg=False` 用于产出与推理侧原图直切块完全同源的原图样本。
    """
    if not jpeg or not rounds:
        return img, _clip_boxes(boxes, img.width, img.height)

    for _ in range(int(rounds)):
        s = rng.uniform(1.0 - shrink, 1.0)
        if s < 0.98:
            img, boxes = _resample(img, boxes, rng, s)
        img = _jpeg(img, rng, qmin=q[0], qmax=q[1])

    return img, _clip_boxes(boxes, img.width, img.height)
