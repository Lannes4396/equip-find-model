#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在真实截图上跑检测 + 分类，把结果画成一张可人工核对的图。

    python src/test.py
    python src/test.py --images data/real --limit 5
    python src/test.py -D train/detect/best.pt -C train/classify/best.pt

版式：
    上半：原图 + 检测框，框上只标序号；序号顺序按游戏内「N 号位」的排列规则重排
          （分组见 `slot_order()`：并查集分组 -> 组间按最小 Y / 最小 X -> 组内按行列）；
    下半：按格列出「序号 / 检测切分小图 / 库图（装备原图叠在底图上）/ 装备名」，
          两张图都 resize 到同样大小，一行排几个由原图宽度决定。
          库图用与建库完全相同的渲染：图标按 data.icon_scale_lib 的边长贴到该星级的底图上（图标含 A 通道）。

默认权重取 `configs/` 里设置的训练目录（两侧都是 `train.out`）：
    检测 `configs/detect.yaml` -> `train/detect/best.pt`
    分类 `configs/classify.yaml` -> `train/classify/best.pt`
"""
from __future__ import annotations

import argparse
import math
import sys
from functools import cmp_to_key
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classify.config import train_weights          # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
BOX_PX = 64          # 切分图 / 装备原图 / 底图的统一边长
MARGIN = 10
GAP = 10

PAGE_BG = (250, 250, 250)
BOX_COLOR = (60, 200, 90)
NUM_COLOR = (255, 235, 70)


def _font(px: int):
    """能写中文的字体；找不到就退回默认字体（这时候装备名会缺字）。"""
    for path in ("msyh.ttc", "simhei.ttf",
                 "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(path, px), True
        except Exception:
            continue
    return ImageFont.load_default(), False


def _resize(img: Image.Image, size: int) -> Image.Image:
    """直接 resize 到 size×size（与训练/建库的「拉伸到 256」同一做法，不做等比留边）。"""
    return img.convert("RGB").resize((size, size), Image.LANCZOS)


def _clip(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text + "…"


def _crop(page: Image.Image, box) -> Image.Image:
    x1, y1, x2, y2 = (int(v) for v in box)
    return page.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))


def slot_order(boxes: np.ndarray) -> list[int]:
    """按游戏内「N 号位」的排列规则排序检测框，返回原下标序列。

    只在模型没有输出容器（cls2）或容器没覆盖到这些格子时才用。
    分组（并查集）：|Δcx| < 1.5·((w1+w2)/2) 且 |Δcy| < 1.5·((h1+h2)/2) 视为同一号位；
    组间：按组内最小 Y，若两组最小 Y 之差 < 0.5·平均框高则改按最小 X 升序；
    组内：|Δy| < 0.5·h 时按 X 升序，否则按 Y 升序。
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    b = np.asarray(boxes, np.float32)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if (abs(cx[i] - cx[j]) < 1.5 * ((w[i] + w[j]) / 2)
                    and abs(cy[i] - cy[j]) < 1.5 * ((h[i] + h[j]) / 2)):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    def group_cmp(g1: list[int], g2: list[int]) -> int:
        my1, my2 = float(y1[g1].min()), float(y1[g2].min())
        hh = (float(h[g1].mean()) + float(h[g2].mean())) / 2
        if abs(my1 - my2) < 0.5 * hh:
            mx1, mx2 = float(x1[g1].min()), float(x1[g2].min())
            return -1 if mx1 < mx2 else (1 if mx1 > mx2 else 0)
        return -1 if my1 < my2 else 1

    def box_cmp(i: int, j: int) -> int:
        hh = (h[i] + h[j]) / 2
        if abs(cy[i] - cy[j]) < 0.5 * hh:
            return -1 if cx[i] < cx[j] else (1 if cx[i] > cx[j] else 0)
        return -1 if cy[i] < cy[j] else 1

    order: list[int] = []
    for g in sorted(groups.values(), key=cmp_to_key(group_cmp)):
        order.extend(sorted(g, key=cmp_to_key(box_cmp)))
    return order


def container_order(boxes: np.ndarray, cls: np.ndarray) -> list[int]:
    """用 cls2 容器给格子分组并排序，返回格子在 boxes 里的下标序列。

    组间：容器中心行优先（先按行容差聚行，再按 x）；组内：容器宽高比 ≥1.6 当一字形按 x，
    否则当田字形按 (行, 列)。没被任何容器覆盖的格子退回 slot_order 的几何排序，排在最后。
    """
    boxes = np.asarray(boxes, np.float32)
    cls = np.asarray(cls)
    cells = [i for i in range(len(boxes)) if cls[i] != 2]
    conts = [i for i in range(len(boxes)) if cls[i] == 2]
    if not cells:
        return []
    if not conts:
        return [cells[k] for k in slot_order(boxes[cells])]

    def cx(i: int) -> float:
        return float((boxes[i][0] + boxes[i][2]) / 2)

    def cy(i: int) -> float:
        return float((boxes[i][1] + boxes[i][3]) / 2)

    groups: dict[int | None, list[int]] = {c: [] for c in conts}
    for i in cells:
        hit = None
        for c in conts:
            x0, y0, x1, y1 = boxes[c]
            if x0 <= cx(i) <= x1 and y0 <= cy(i) <= y1:
                hit = c
                break
        groups.setdefault(hit, []).append(i)

    def rows(idx: list[int], tol: float) -> list[list[int]]:
        out: list[list[int]] = []
        for i in sorted(idx, key=cy):
            if out and abs(cy(i) - cy(out[-1][0])) <= tol:
                out[-1].append(i)
            else:
                out.append([i])
        return out

    def order_group(g: list[int], cont: int) -> list[int]:
        w = float(boxes[cont][2] - boxes[cont][0])
        h = float(boxes[cont][3] - boxes[cont][1])
        if w / max(h, 1e-6) >= 1.6:            # 一字形
            return sorted(g, key=cx)
        hh = float(np.median([boxes[i][3] - boxes[i][1] for i in g]))
        out: list[int] = []
        for row in rows(g, 0.5 * hh):          # 田字形：先按行，再按列
            out.extend(sorted(row, key=cx))
        return out

    ch = float(np.median([boxes[c][3] - boxes[c][1] for c in conts]))
    ordered_conts = sorted(conts, key=lambda c: (round(cy(c) / max(1.0, 0.5 * ch)), cx(c)))
    order: list[int] = []
    for c in ordered_conts:
        order.extend(order_group(groups[c], c))
    if groups.get(None):
        orphans = groups[None]
        order.extend(orphans[k] for k in slot_order(boxes[orphans]))
    return order


def build_bank(encoder, dev, batch: int = 32):
    """用当前编码器把库图编码成检索库（行序 = gallery_samples()）。"""
    import torch

    from src.classify.eval import bg_pool, gallery_samples, render_library

    samples = gallery_samples()
    bgs = bg_pool()
    arrs = [render_library(s, bgs) for s in samples]
    outs = []
    with torch.no_grad():
        for i in range(0, len(arrs), batch):
            x = torch.from_numpy(np.stack(arrs[i:i + batch])).to(dev)
            outs.append(encoder(x).float().cpu())
    z = torch.cat(outs).numpy()
    return samples, z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12), bgs


def encode_crops(encoder, dev, crops: list[Image.Image], batch: int = 32) -> np.ndarray:
    """格子图 -> L2 归一化嵌入 (N,512)。"""
    import torch

    from src.classify.dataset import to_tensor

    arrs = [to_tensor(np.asarray(c.convert("RGB"))) for c in crops]
    if not arrs:
        return np.zeros((0, 512), np.float32)
    outs = []
    with torch.no_grad():
        for i in range(0, len(arrs), batch):
            x = torch.from_numpy(np.stack(arrs[i:i + batch])).to(dev)
            outs.append(encoder(x).float().cpu())
    z = torch.cat(outs).numpy()
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)


def lib_image(sample: dict, bgs: dict[int, np.ndarray]) -> Image.Image | None:
    """建库同款渲染：图标按 data.icon_scale_lib 的边长贴到该星级底图上（A 通道叠加），126 尺寸。

    index < 0（空槽 / 非装备槽）没有图标与底图，也就没有可对照的库图，返回 None。
    """
    from src.classify.dataset import composite, load_cell_icon

    if sample["index"] < 0:
        return None
    icon = load_cell_icon(ROOT / sample["icon"])      # 126 尺寸的 RGBA
    return Image.fromarray(composite(icon, bgs[sample["rarity"]], icon.shape[0]))


def compose(page: Image.Image, boxes, cells: list[dict], box_px: int = BOX_PX) -> Image.Image:
    """上：原图 + 只标序号的框；下：每格「序号 / 切分图 / 装备原图 / 底图 / 装备名」。"""
    page = page.convert("RGB")
    W, H = page.size
    f_num, _ = _font(12)
    f_name, _ = _font(12)

    number_h, name_h = 16, 16
    group_w = box_px * 2 + 4
    group_h = number_h + box_px + name_h + 4
    cols = max(1, (W - 2 * MARGIN) // (group_w + GAP))
    rows = math.ceil(len(cells) / cols) if cells else 0
    panel_h = rows * (group_h + 6) + 2 * MARGIN if cells else 0

    canvas = Image.new("RGB", (W, H + panel_h), PAGE_BG)
    canvas.paste(page, (0, 0))
    dr = ImageDraw.Draw(canvas)

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        dr.rectangle([int(x1), int(y1), int(x2), int(y2)], outline=BOX_COLOR, width=2)
        dr.text((int(x1) + 2, max(0, int(y1))), str(i + 1), font=f_num, fill=NUM_COLOR,
                stroke_width=1, stroke_fill=(0, 0, 0))

    if panel_h:
        dr.line([(0, H), (W, H)], fill=(210, 210, 210), width=1)
    for i, cell in enumerate(cells):
        r, c = divmod(i, cols)
        x0 = MARGIN + c * (group_w + GAP)
        y0 = H + MARGIN + r * (group_h + 6)
        dr.text((x0, y0), str(i + 1), font=f_num, fill=(30, 30, 30))
        y_img = y0 + number_h
        canvas.paste(_resize(cell["crop"], box_px), (x0, y_img))
        if cell.get("lib") is not None:
            canvas.paste(_resize(cell["lib"], box_px), (x0 + box_px + 4, y_img))
        name = cell.get("name") or "-"
        dr.text((x0, y_img + box_px + 1), _clip(dr, name, f_name, group_w),
                font=f_name, fill=(20, 20, 20))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="真实截图上的检测 + 分类可视化")
    ap.add_argument("--conf", type=float, default=0.8,
                    help="检测阈值 0~1，低于它的框直接丢掉（默认 %(default)s）")
    ap.add_argument("-D", "--detectModel", default=str(train_weights("detect")),
                    help="检测权重 .pt（默认 %(default)s）")
    ap.add_argument("-C", "--classifyModel", default=str(train_weights("classify")),
                    help="分类权重 .pt（默认 %(default)s）")
    ap.add_argument("--images", type=Path, default=ROOT / "data" / "real",
                    help="整页截图目录（默认 %(default)s）")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "Images",
                    help="输出目录（默认 %(default)s）")
    ap.add_argument("--iou", type=float, default=0.45, help="同类 NMS IoU（默认 %(default)s）")
    ap.add_argument("--limit", type=int, default=0,
                    help="只处理前 N 张（调试用），0 = 全部（默认 %(default)s）")
    ap.add_argument("--device", default="auto",
                    help="auto / cuda:0 / xpu / mps / cpu（默认 %(default)s）")
    args = ap.parse_args()

    for p in (args.detectModel, args.classifyModel):
        if not Path(p).exists():
            raise SystemExit(f"找不到权重 {p}（可用 -D / -C 指定）")
    images = sorted(p for p in Path(args.images).iterdir()
                    if p.suffix.lower() in IMG_EXT) if Path(args.images).is_dir() else []
    if not images:
        raise SystemExit(f"{args.images} 下没有图片")
    if args.limit:
        images = images[: args.limit]

    from ultralytics import YOLO

    from src.classify.export import load_model
    from src.device import resolve
    from src.detect.predict import predict_objects

    dev, note = resolve(args.device)
    if note:
        print(f"[device] {note}")

    print(f"[test] 检测 {args.detectModel} / 分类 {args.classifyModel} / conf {args.conf}")
    det = YOLO(str(args.detectModel))
    encoder = load_model(Path(args.classifyModel), dev=dev)
    samples, bank, bgs = build_bank(encoder, dev)
    print(f"[test] 检索库 {bank.shape[0]} 类")

    args.out.mkdir(parents=True, exist_ok=True)
    lib_cache: dict[int, Image.Image] = {}
    total_cells = 0
    all_sim: list[float] = []

    for img_path in images:
        boxes, _, cls = predict_objects(det, img_path, conf=args.conf, iou=args.iou,
                                       device=str(dev))
        page = Image.open(img_path).convert("RGB")
        n_cont = int((cls == 2).sum()) if len(cls) else 0
        if len(boxes):
            boxes = boxes[container_order(boxes, cls)]   # 按 cls2 容器分组 + 组内几何排序
        crops = [_crop(page, b) for b in boxes]
        cells: list[dict] = []
        mean = 0.0
        if crops:
            sims = encode_crops(encoder, dev, crops) @ bank.T
            top = sims.argmax(1)
            all_sim.extend(sims.max(1).tolist())
            mean = float(np.mean(sims.max(1)))
            for i, crop in enumerate(crops):
                j = int(top[i])
                s = samples[j]
                idx = int(s["index"])
                if idx not in lib_cache:
                    lib_cache[idx] = lib_image(s, bgs)
                cells.append({"crop": crop, "lib": lib_cache[idx],
                              "index": idx, "name": s["name"]})
        viz = compose(page, boxes, cells)
        viz.save(args.out / f"{img_path.stem}.png")
        total_cells += len(boxes)
        print(f"[test] {img_path.name}: {len(boxes)} 格 / {n_cont} 个容器，"
              f"top-1 相似度均值 {mean:.3f}")

    mean = float(np.mean(all_sim)) if all_sim else 0.0
    print(f"[test] 共 {len(images)} 页 / {total_cells} 格，平均 top-1 相似度 {mean:.3f}"
          f" -> {args.out}")


if __name__ == "__main__":
    main()
