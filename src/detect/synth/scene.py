"""真实界面渲染：把 data/scene/<场景>/scene.json 画成一整页，并给出格子真值框。

两种规格（`kind` 字段）：
  unit     一种卡片 = 一列 B + C + D；页面是“列 × 排”的网格，每排 0~6 个单元。
           规格来自实测坐标（场景1/2/3）。
  regions  区域列表，每块按 kind 画：image（舰船立绘）/ line（单行文本）/
           para（一段文本换行）/ digits（多排数字）/ slot（装备格 + 叠加层）。
           规格见场景4的 scene.json。

坐标全部来自实测，不在这里写死任何尺寸；改场景只改 scene.json。
坐标以 1080p 实测值为单位，渲染时统一乘 `k`（页面倍率），所以同一套坐标能画出任意
分辨率的整页；贴图素材从源图一步缩到目标像素，不存在“先落到基准尺寸再缩放”。
真值框只产出 slot，行首其余区域都是负样本。

用法：
    from src.detect.synth.scene import load, names
    page, boxes = load("scene1").render(random.Random(0), k=1.5)
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.detect.synth import assets, render

SCENES = assets.SCENES


def names() -> list[str]:
    """data/scene 下所有可用场景名（有 base 与 scene.json 的子目录）。"""
    if not SCENES.exists():
        return []
    return sorted(p.name for p in SCENES.iterdir()
                  if p.is_dir() and (p / "scene.json").exists() and (p / "base.jpg").exists())


def available() -> dict[str, "Scene"]:
    return {n: Scene(SCENES / n) for n in names()}


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _px(v: float, k: float) -> int:
    """基准坐标 → 目标像素。相邻边共用同一个函数，缩放后不会出现缝。"""
    return int(round(float(v) * k))


def _hx(s: str) -> tuple[int, int, int]:
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _art(rng: random.Random, w: int, h: int, k: float = 1.0) -> Image.Image:
    """随机图像：渐变底 + 柔光 + 堆叠圆角块 + 小图形（立绘缺失时的回落）。"""
    r = np.random.default_rng(rng.randrange(1 << 30))
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    hue = r.uniform(0, 1, 3)
    top = np.array([120, 140, 170], np.float32) * (0.6 + 0.8 * hue)
    bot = np.array([50, 60, 90], np.float32) * (0.6 + 0.8 * hue[::-1])
    img = (top[None, None, :] * (1 - y[..., None])
           + bot[None, None, :] * y[..., None]) * np.ones((1, w, 1), np.float32)
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    gx, gy = r.uniform(0.2, 0.8) * w, r.uniform(0.1, 0.5) * h
    glow = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (0.45 * max(w, 40)) ** 2)))
    img = img + glow[..., None] * np.array([90, 85, 70], np.float32)
    canvas = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    pal = [(int(r.integers(150, 235)), int(r.integers(120, 205)), int(r.integers(110, 195)))
           for _ in range(4)]
    lw = max(1, _px(2, k))
    for _ in range(int(r.integers(3, 7))):
        bw = int(r.integers(max(4, int(0.3 * w)), max(5, int(0.9 * w))))
        bh = int(r.integers(max(4, int(0.12 * h)), max(5, int(0.35 * h))))
        bx = int(r.integers(0, max(1, w - bw // 2)))
        by = int(r.integers(int(0.1 * h), max(int(0.1 * h) + 1, h - bh)))
        col = pal[int(r.integers(0, len(pal)))]
        dr.rounded_rectangle([bx - bw // 2, by - bh // 2, bx + bw // 2, by + bh // 2],
                             radius=int(min(bw, bh) * 0.35), fill=col + (225,),
                             outline=tuple(min(255, c + 45) for c in col) + (255,), width=lw)
    for _ in range(int(r.integers(0, 8))):
        rr = int(r.integers(4, max(5, min(26, w // 8, h // 8))))
        sx, sy = int(r.integers(rr, max(rr + 1, w - rr))), int(r.integers(rr, max(rr + 1, h - rr)))
        c = int(r.integers(0, 255))
        if r.random() < 0.5:
            dr.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], outline=(c, c, c, 200), width=lw)
        else:
            dr.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=(c, c, c, 120))
    canvas.alpha_composite(lay)
    return canvas


def _portrait(rng: random.Random, w: int, h: int, back: bool, crop: bool = True) -> Image.Image:
    """立绘区：可选星级底图铺底 + 舰船立绘。

    crop=True（格子里的小立绘区）：按目标宽度缩放、上边对齐只裁底部——游戏里就是这么
    显示胸像的；crop=False（详情页大图）：等比贴合、底部对齐、水平居中，不裁剪。
    底图取随机星级——格子底色由 rarity 决定是给模型学的，立绘底只是布景。
    """
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if back:
        im.paste(assets.back_texture(rng.randrange(7), (w, h)), (0, 0))
    p = assets.portrait(rng)
    if p is None:
        im.alpha_composite(_art(rng, w, h))
        return im
    if not crop:
        sc = min(w / p.width, h / p.height)
        nw, nh = max(1, round(p.width * sc)), max(1, round(p.height * sc))
        im.alpha_composite(p.resize((nw, nh), Image.LANCZOS), ((w - nw) // 2, h - nh))
        return im
    nh = max(1, round(p.height * w / p.width))
    p = p.resize((w, nh), Image.LANCZOS)
    if nh > h:
        p = p.crop((0, 0, w, h))
    im.alpha_composite(p, (0, 0))
    return im


def _glyph_h(text: str, size: int) -> int:
    f = render._font(size)
    _, t, _, b = f.getbbox(text)
    return b - t


def _font_for_height(text: str, target: int) -> "render.ImageFont.FreeTypeFont":
    lo, hi = 6, 200
    while lo < hi:
        mid = (lo + hi) // 2
        if _glyph_h(text, mid) < target:
            lo = mid + 1
        else:
            hi = mid
    return render._font(lo)


def _one_line(rng, im, box, color, glyph_h, bold=True):
    x, y, w, h = box
    dr = ImageDraw.Draw(im)
    n = rng.randint(2, 5)
    s = render._rand_text(rng, n)
    f = _font_for_height(s, glyph_h)
    while dr.textlength(s, font=f) > w - 4 and len(s) > 1:
        s = s[:-1]
    dr.text((x + 2, y + h / 2), s, font=f, fill=color, anchor="lm")


def _paragraph(rng, im, box, color, glyph_h, line_gap):
    x, y, w, h = box
    dr = ImageDraw.Draw(im)
    f = _font_for_height("汉", glyph_h)
    text = "".join(rng.choice(render.TEXT_POOL) for _ in range(rng.randint(110, 190)))
    lines, cur = [], ""
    for ch in text:
        if dr.textlength(cur + ch, font=f) > w - 6:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    pitch = glyph_h + line_gap
    keep = max(1, int((h - glyph_h) // pitch) + 1)
    for i, ln in enumerate(lines[:keep]):
        dr.text((x + 2, y + glyph_h / 2 + i * pitch), ln, font=f, fill=color, anchor="lm")


def _digits(rng, im, box, color, rows, hi):
    x, y, w, h = box
    dr = ImageDraw.Draw(im)
    f = _font_for_height("0", max(8, int(h / rows * 0.62)))
    r = _glyph_h("0", f.size)
    pitch = (h - r) / max(1, rows - 1)
    for i in range(rows):
        dr.text((x + w / 2, y + r / 2 + i * pitch), str(rng.randint(0, hi)),
                font=f, fill=color, anchor="mm")


def _slot(rng, box, overlay, neg_slot_p: float = 0.0):
    """装备格：rarity 底图 + 图标（随机缩放）+ 叠加层 + 叠加层上的两处文字。

    `neg_slot_p` 概率画成非装备格（斜线 / 加号，没有图标也没有叠加层）。
    图标边长按**格子占比**取（`ICON_SCALE` 的 0.73–1.06 倍），所以格子被画成任何
    边长时图标占比都不变；底图与图标都从源图一步缩到目标尺寸。
    """
    x, y, w, h = box
    if rng.random() < neg_slot_p:
        return assets.slot_texture(render.neg_kind(rng), w).convert("RGB")
    eq, _ = assets.pick_icon(rng)
    cell = assets.equip_cell(eq.index, eq.rarity,
                             rng.uniform(*assets.ICON_SCALE) * (w / assets.CELL), w)
    if overlay is not None:
        ov = overlay.resize((w, h), Image.LANCZOS)
        cell.paste(ov, (0, 0), ov)
    return cell.convert("RGB")


@dataclass
class Scene:
    root: Path

    def __post_init__(self):
        self.spec = json.loads((self.root / "scene.json").read_text(encoding="utf-8"))
        self.kind = self.spec.get("kind", "unit")
        self.page = Image.open(self.root / self.spec.get("base", "base.jpg")).convert("RGB")
        ov = self.spec.get("overlay")
        self.overlay = Image.open(self.root / ov).convert("RGBA") if ov else None

    @property
    def name(self) -> str:
        return self.root.name

    # ---------------- 公开方法 ----------------
    def render(self, rng: random.Random, k: float = 1.0,
               neg_slot_p: float = render.NEG_SLOT_P) -> tuple[Image.Image, list[render.Box]]:
        if self.kind == "regions":
            return self._render_regions(rng, k, neg_slot_p)
        return self._render_units(rng, k, neg_slot_p)

    def _canvas(self, k: float) -> tuple[int, int]:
        return (max(1, round(self.page.width * k)), max(1, round(self.page.height * k)))

    def _base(self, k: float) -> Image.Image:
        size = self._canvas(k)
        if size == self.page.size:
            return self.page.copy()
        return self.page.resize(size, Image.LANCZOS)

    # ---------------- unit 规格 ----------------
    def _unit_image(self, rng: random.Random, idx: int, k: float,
                    neg_slot_p: float) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
        """画一个单元，返回 (图, 4 个格子的相对坐标)。"""
        u = self.spec["unit"]
        col = {n: _hx(v) for n, v in self.spec["colors"].items()}
        W, H, ins = _px(u["w"], k), _px(u["h"], k), _px(u["inset"], k)
        x0, x1 = ins, W - ins
        b0, b1 = _px(u["rows"]["b"][0], k), _px(u["rows"]["b"][1], k)
        c1a, c1b = _px(u["rows"]["c1"][0], k), _px(u["rows"]["c1"][1], k)
        c2a, c2b = _px(u["rows"]["c2"][0], k), _px(u["rows"]["c2"][1], k)
        d0, d1 = _px(u["rows"]["d"][0], k), _px(u["rows"]["d"][1], k)

        im = Image.new("RGBA", (W, H), col["unit"] + (255,))
        im.alpha_composite(_portrait(rng, x1 - x0, b1 - max(b0, ins), True), (x0, max(b0, ins)))

        # C1
        dr = ImageDraw.Draw(im)
        dr.rectangle([x0, c1a, x1 - 1, c1b - 1], fill=col["c1"] + (255,))
        cfg = self.spec["c1"]
        h1 = c1b - c1a
        row_a = c1a + h1 * cfg["row_a"]
        row_b = c1a + h1 * cfg["row_b"]
        ty, nat = rng.choice(self.spec["text"]["types"])
        f_t = render._font(_px(cfg["type_size"], k))
        f_n = render._font(_px(cfg["nat_size"], k))
        pad = _px(cfg["pad_x"], k)
        dr.text((x0 + pad, row_a), ty, font=f_t, fill=col["text"], anchor="lm")
        dr.text((x0 + pad + dr.textlength(ty, font=f_t) + _px(2, k), row_a + _px(1, k)),
                f"({nat})", font=f_n, fill=col["text"], anchor="lm")
        lc = col["gold"] if rng.random() < 0.5 else col["lock_gray"]
        _lock(dr, x1 - _px(cfg["lock_right"], k), row_a, _px(cfg["lock_h"], k), lc)
        dr.line([x0 + _px(4, k), (row_a + row_b) / 2, x1 - _px(5, k), (row_a + row_b) / 2],
                fill=col["text"] + (110,), width=max(1, _px(1, k)))
        f_lv = render._font(_px(cfg["level_size"], k))
        lv = f"Lv.{rng.randint(1, 130)}"
        dr.text((x0 + pad, row_b), lv, font=f_lv,
                fill=rng.choice((col["level_gold"], col["text"])), anchor="lm")
        sx = x0 + pad + dr.textlength(lv, font=f_lv) + _px(12, k)
        star_r, star_gap = _px(cfg["star_r"], k), _px(cfg["star_gap"], k)
        for i in range(rng.randint(1, 5)):
            _star(dr, sx + i * star_gap + star_r + _px(1, k), row_b, star_r, col["gold"])

        # C2（不铺底）
        ships = self.spec["text"]["ships"]
        ship = ships[idx % len(ships)]
        h2 = c2b - c2a
        for row in self.spec["c2"]["rows"]:
            txt = f"/{ship['cls']}{idx + 1}号舰/" if row["kind"] == "ship_no" else ship["name"]
            dr.text(((x0 + x1) / 2, c2a + h2 * row["frac"]), txt,
                    font=render._font(_px(row["size"], k)), fill=col["text"], anchor="mm")

        # D：先铺底与全部投影，再贴格子
        dw, dh = x1 - x0, min(H - ins, d1) - d0
        panel = Image.new("RGBA", (dw, dh), col["d"] + (255,))
        side = _px(self.spec["slots"]["side"], k)
        sh, pad_s = _shadow_tile(side, self.spec["shadow"], k)
        xy = [(_px(a, k), _px(b, k)) for a, b in self.spec["slots"]["xy"]]
        for sxr, syr in xy:
            panel.alpha_composite(sh, (sxr - pad_s, syr - pad_s + _px(self.spec["shadow"]["dy"], k)))
        boxes = []
        for sxr, syr in xy:
            panel.paste(_slot(rng, (sxr, syr, side, side), None, neg_slot_p), (sxr, syr))
            boxes.append((sxr + x0, syr + d0, side, side))   # 格子坐标是 panel 内的，panel 贴在 (x0, d0)
        im.paste(panel, (x0, d0))
        return im.convert("RGB"), boxes

    def _render_units(self, rng: random.Random, k: float,
                      neg_slot_p: float) -> tuple[Image.Image, list[render.Box]]:
        u = self.spec["unit"]
        cols = [_px(v, k) for v in u["cols_x0"]]
        H = _px(u["h"], k)
        grid = self.spec.get("grid", {})
        rows = grid.get("rows", 1)
        pitch = _px(grid.get("row_pitch", u["h"]), k)
        dx, dy = _px(grid.get("dx", 0), k), _px(grid.get("dy", 0), k)
        y0 = _px(u["y0"], k)
        vp = self.spec.get("viewport")

        layer = Image.new("RGBA", self._canvas(k), (0, 0, 0, 0))
        boxes: list[render.Box] = []
        for r in range(rows):
            n = rng.randint(0, len(cols))          # 每排 0~6 个单元
            for c in range(n):
                unit, rel = self._unit_image(rng, r * len(cols) + c, k, neg_slot_p)
                ox, oy = cols[c] + dx, y0 + r * pitch + dy
                layer.paste(unit, (ox, oy))
                for sx, sy, sw, sh_ in rel:
                    boxes.append(render.Box(ox + sx, oy + sy, sw, sh_, 0))
        page = self._base(k)
        if vp:
            box = (_px(vp["x"][0], k), _px(vp["y"][0], k), _px(vp["x"][1], k), _px(vp["y"][1], k))
            crop = layer.crop(box)
            page.paste(crop, (box[0], box[1]), crop)
            boxes = _clip(boxes, box)
        else:
            page.paste(layer, (0, 0), layer)
        return page, boxes

    # ---------------- regions 规格 ----------------
    def _render_regions(self, rng: random.Random, k: float,
                        neg_slot_p: float) -> tuple[Image.Image, list[render.Box]]:
        page = self._base(k)
        boxes: list[render.Box] = []
        for r in self.spec["regions"]:
            kind = r["kind"]
            box = [_px(v, k) for v in r["box"]]
            if kind == "image":
                art = _portrait(rng, box[2], box[3], bool(r.get("back", False)), crop=False)
                page.paste(art, (box[0], box[1]), art)
            elif kind == "line":
                _one_line(rng, page, box, _hx(r["color"]), _px(r.get("glyph_h", 30), k),
                          r.get("bold", True))
            elif kind == "para":
                _paragraph(rng, page, box, _hx(r["color"]), _px(r.get("glyph_h", 20), k),
                           _px(r.get("line_gap", 16), k))
            elif kind == "digits":
                _digits(rng, page, box, _hx(r["color"]), r.get("rows", 6), r.get("hi", 120))
            elif kind == "slot":
                page.paste(_slot(rng, box, self.overlay, neg_slot_p), (box[0], box[1]))
                boxes.append(render.Box(box[0], box[1], box[2], box[3], 0))
        return page, boxes


# --------------------------------------------------------------------------
def _clip(boxes: list[render.Box], tile) -> list[render.Box]:
    """裁到视口内；可见面积不足一半的丢弃。

    页面本身没有裁剪（只是视口外的像素被底图盖住），所以框坐标仍是**整页坐标**，
    这里不能减去视口原点。
    """
    x0, y0, x1, y1 = tile
    out = []
    for b in boxes:
        ix0, iy0 = max(b.x, x0), max(b.y, y0)
        ix1, iy1 = min(b.x + b.w, x1), min(b.y + b.h, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (ix1 - ix0) * (iy1 - iy0) < 0.5 * b.w * b.h:
            continue
        out.append(render.Box(ix0, iy0, ix1 - ix0, iy1 - iy0, b.cls))
    return out


def _shadow_tile(side: int, sh: dict, k: float = 1.0) -> tuple[Image.Image, int]:
    from PIL import ImageFilter
    pad = _px(sh["pad"], k)
    t = Image.new("RGBA", (side + 2 * pad, side + 2 * pad), (0, 0, 0, 0))
    t.paste(Image.new("RGBA", (side, side), (0, 0, 0, int(sh["alpha"] * 255))), (pad, pad))
    return t.filter(ImageFilter.GaussianBlur(sh["blur"] * k)), pad


def _lock(dr, cx, cy, h, color):
    bw, bh = h * 0.72, h * 0.56
    top = cy - h * 0.5
    sw = max(1, round(h * 0.14))
    r = bw * 0.42
    dr.arc([cx - r, top, cx + r, top + bh * 1.9], 180, 360, fill=color, width=sw)
    dr.rounded_rectangle([cx - bw / 2, cy - bh * 0.10, cx + bw / 2, cy - bh * 0.10 + bh],
                         radius=bh * 0.22, fill=color)


def _star(dr, cx, cy, r, color):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.42
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    dr.polygon(pts, fill=color)


def load(name: str) -> Scene:
    return Scene(SCENES / name)
