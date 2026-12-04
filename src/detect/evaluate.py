"""检测器验证与测试。主指标是**分档召回**，不是 mAP。

理由：后续分类是开集度量学习 + 余弦相似度，误框可以靠分数拒识，漏框无法挽回。
但"误框一律不管"也不对（误框比漏框更伤人），所以同时报 `false_per_image`。

两种数据源，同一个设置（整页进、整页出、跨块 NMS）：

    # 1) 在线合成验证页（不需要任何文件；页面由 seed 决定，可复现）
    python src/detect/evaluate.py --weights train/detect/best.pt

    # 2) 真实截图（目录里要有 pages/ + labels/）
    python src/detect/evaluate.py --weights ... --data data/real

合成验证的真值来自渲染器，是像素级精确的；真实截图的真值来自网页标注，
所以后者的数字量的是"与标注的一致性"。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))            # 直接 `python src/detect/evaluate.py` 时也能导入 src.*
SIZE_BUCKETS = ((0, 24), (24, 40), (40, 56), (56, 96), (96, 10**6))


def _bucket(px: float) -> str:
    for lo, hi in SIZE_BUCKETS:
        if lo <= px < hi:
            return f"{lo}-{hi if hi < 10**6 else 'inf'}"
    return "inf"


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float,
        cls: np.ndarray | None = None) -> np.ndarray:
    """贪心 NMS（纯 numpy）。与 src/detect/predict.py 同一实现，避免 XPU 上跑 torch NMS。

    给了 `cls` 就按类分开去重：不同类之间不互相压（用坐标偏移实现，索引与输入一致）。
    """
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    b = boxes if cls is None else boxes + np.asarray(cls, np.float32)[:, None] * 8192.0
    order = scores.argsort()[::-1]
    keep = []
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= iou_thres]
    return np.array(keep, np.int64)


def decode(pred: np.ndarray, conf: float, nc: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(4+nc, A) -> (xyxy, scores, cls)。cx,cy,w,h 在 tile 像素坐标里，cls 取分数最高的类。"""
    pred = pred.T                              # (A, 4+nc)
    b = pred[:, :4]
    s_all = pred[:, 4:4 + nc]
    cls = s_all.argmax(1)
    s = s_all[np.arange(len(cls)), cls]
    keep = s >= conf
    if not keep.any():
        return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                np.zeros(0, np.int64))
    b, s, cls = b[keep], s[keep], cls[keep]
    xyxy = np.stack((b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2), 1)
    return xyxy, s, cls.astype(np.int64)


def _score_pages(pages: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
                 conf: float, nms_iou: float, match_iou: float = 0.5,
                 names: list[str] | None = None) -> dict:
    """pages: [(块预测 xyxy（整页坐标）, 预测 cls, 真值 boxes, 真值 cls)] -> 统计。

    顶层指标（recall / by_size / gt_boxes）只算正样本（cls 0）；
    `by_class` 另给每一类的召回与误检。
    给了 `names`（每页一个标识，通常是文件名）就额外把漏检/误检的逐框明细放进 `errors`，
    用来回答"真实图上错在哪张图、多大的框"。
    `nms_iou` 只用于框去重，`match_iou` 用于召回匹配，两者不能混用。
    """
    per_bucket: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_class: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    fp_class: dict[int, int] = defaultdict(int)
    errors: list[dict] | None = [] if names is not None else None
    fp_total = det_total = all_ok = 0
    for k, (preds, pcls, gts, gcls) in enumerate(pages):
        matched = [False] * len(preds)
        ok = True
        for gt, gc in zip(gts, gcls):
            best, best_iou = -1, match_iou
            for i, p in enumerate(preds):
                if matched[i] or pcls[i] != gc:      # 只和同类框匹配
                    continue
                v = _iou(gt, p)
                if v >= best_iou:
                    best, best_iou = i, v
            per_class[int(gc)][1] += 1
            if gc == 0:
                key = _bucket(min(gt[2] - gt[0], gt[3] - gt[1]))
                per_bucket[key][1] += 1
            if best >= 0:
                matched[best] = True
                per_class[int(gc)][0] += 1
                if gc == 0:
                    per_bucket[key][0] += 1
            else:
                ok = False
                if errors is not None:
                    errors.append(_error(names[k], "miss", int(gc), gt))
        all_ok += int(ok and len(gts) > 0)
        det_total += len(preds)
        for i, m in enumerate(matched):
            if not m:
                fp_total += 1
                fp_class[int(pcls[i])] += 1
                if errors is not None:
                    errors.append(_error(names[k], "false", int(pcls[i]), preds[i]))

    hit = sum(v[0] for v in per_bucket.values())
    tot = sum(v[1] for v in per_bucket.values())
    n_pages = max(len(pages), 1)
    out = {
        "images": len(pages),
        "gt_boxes": tot,
        "recall": round(hit / tot, 4) if tot else 0.0,
        "by_size": {k: {"recall": round(v[0] / v[1], 4) if v[1] else 0.0, "n": v[1]}
                    for k, v in sorted(per_bucket.items())},
        "by_class": {c: {"n": v[1],
                         "recall": round(v[0] / v[1], 4) if v[1] else 0.0,
                         "false_per_image": round(fp_class[c] / n_pages, 2)}
                     for c, v in sorted(per_class.items())},
        "false_per_image": round(fp_total / n_pages, 2),
        "det_per_image": round(det_total / n_pages, 2),
        "all_correct_images": all_ok,
        "conf": conf,
        "nms_iou": nms_iou,
        "match_iou": match_iou,
    }
    if errors is not None:
        out["errors"] = errors
    return out


def _error(page: str, kind: str, cls: int, box: np.ndarray) -> dict:
    """一条漏检/误检明细：哪张页、哪个类、框在页面的哪里、多大。"""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    return {"page": page, "kind": kind, "cls": int(cls),
            "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "size": [round(x1 - x0, 1), round(y1 - y0, 1)]}


def _center_in(box: np.ndarray, cont: np.ndarray) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return bool(cont[0] <= cx <= cont[2] and cont[1] <= cy <= cont[3])


def _cells_inside(cont: np.ndarray, cells: np.ndarray) -> int:
    return sum(1 for c in cells if _center_in(c, cont))


def _center_in_any(box: np.ndarray, conts: np.ndarray) -> bool:
    return any(_center_in(box, c) for c in conts)


def error_summary(errors: list[dict]) -> str:
    """把逐框明细按 漏检/误检 × 尺寸档 压成一行，直接看哪一档没覆盖。"""
    cnt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for e in errors:
        cnt[e["kind"]][_bucket(min(e["size"]))] += 1
    parts = []
    for kind, label in (("miss", "漏检"), ("false", "误检")):
        if not cnt[kind]:
            continue
        n = sum(cnt[kind].values())
        detail = " ".join(f"{b}:{c}" for b, c in sorted(cnt[kind].items()))
        parts.append(f"{label} {n}（{detail}）")
    return "  ".join(parts)


# ---------------------------------------------------------------- 在线合成
def eval_synth(model, pages: int, device, conf: float = 0.8, iou: float = 0.5,
               match_iou: float = 0.5, seed: int = 2026, imgsz: int = 640,
               p_scene: float = 0.0, scene_names=None, log=print,
               render_scale: tuple[float, float] = (0.6, 2.0),
               native_ratio: float = 0.0,
               degrade_rounds: tuple[int, int] = (1, 3),
               degrade_shrink: float = 0.45,
               degrade_q: tuple[int, int] = (62, 94),
               neg_slot_p: float = 0.15) -> dict:
    """在**在线合成**的验证页上验证：整页渲染 -> 切块 -> 逐块前向 -> 跨块 NMS -> 分档召回。

    页面由 `seed + i` 唯一决定，所以同一 seed 下指标可复现、可比。
    合成页里非装备格 / 空装备槽占 `neg_slot_p`，统一记 cls 0：检测只有一类，槽里是什么由分类判断。
    """
    import torch

    from src.detect.synth import scene
    from src.detect.synth.dataset import IMGSZ, page_tiles, render_sample

    assert imgsz == IMGSZ
    model = model.to(device).eval()
    nc = int(model.model[-1].nc)
    out_pages: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    pool = {k: v for k, v in scene.available().items()
            if not scene_names or k in set(scene_names)}
    if p_scene > 0 and not pool:
        log("[eval-synth] 警告：p_scene>0 但 data/scene 下没有可用场景")

    for i in range(pages):
        rng = random.Random(seed * 1_000_003 + i)
        img, boxes = render_sample(rng, scene_pool=pool, p_scene=p_scene,
                                   render_scale=render_scale, native_ratio=native_ratio,
                                   degrade_rounds=degrade_rounds,
                                   degrade_shrink=degrade_shrink, degrade_q=degrade_q,
                                   neg_slot_p=neg_slot_p)
        tiles = page_tiles(img, boxes)
        origin = _origins(img.width, img.height)

        xyxy_all, score_all, cls_all = [], [], []
        with torch.no_grad():
            x = torch.from_numpy(np.stack([t[0] for t in tiles], 0)).to(device)
            pred = model(x)[0].float().cpu().numpy()          # (B, 4+nc, A)
        for k, (ox, oy) in enumerate(origin):
            b, s, c = decode(pred[k], conf, nc)
            if len(b):
                b[:, [0, 2]] += ox
                b[:, [1, 3]] += oy
                xyxy_all.append(b)
                score_all.append(s)
                cls_all.append(c)

        if xyxy_all:
            bb = np.concatenate(xyxy_all)
            ss = np.concatenate(score_all)
            cc = np.concatenate(cls_all)
            keep = nms(bb, ss, iou, cc)
            pred_boxes, pred_cls = bb[keep], cc[keep]
        else:
            pred_boxes = np.zeros((0, 4), np.float32)
            pred_cls = np.zeros(0, np.int64)

        gts = np.array([[b.x, b.y, b.x + b.w, b.y + b.h] for b in boxes], np.float32).reshape(-1, 4)
        gcls = np.array([b.cls for b in boxes], np.int64)
        out_pages.append((pred_boxes, pred_cls, gts, gcls))
        if log and (i + 1) % max(1, pages // 5) == 0:
            log(f"    {i + 1}/{pages} 页")

    return _score_pages(out_pages, conf, iou, match_iou)


def _origins(w: int, h: int) -> list[tuple[int, int]]:
    from src.detect.predict import tiles_for

    return [(t[0], t[1]) for t in tiles_for(w, h)]


# ---------------------------------------------------------------- 文件（真实截图）
def _page_dir(root: Path) -> Path:
    """整页截图目录 `pages/`。"""
    return root / "pages"


def eval_files(weights, data_path: Path, conf: float = 0.5,
               iou: float = 0.5, match_iou: float = 0.5, device: str | None = None,
               limit: int = 0) -> dict:
    from ultralytics import YOLO

    # 传目录：data/test 这种（pages/ 放原图，labels/ 放同名 .txt）
    # 传 yaml：只读 path 一个键，其余键（val/names）不读
    if data_path.is_dir():
        root = data_path
    else:
        import yaml

        data = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
        root = Path(data.get("path") or data_path.parent)
    gt_dir, img_dir = root / "labels", _page_dir(root)

    names = sorted(p.stem for p in gt_dir.glob("*.txt"))
    if limit:
        names = names[:limit]
    if not names:
        raise SystemExit(f"no labels under {gt_dir}")

    def _img(n: str) -> str:
        for ext in (".jpg", ".png", ".jpeg", ".webp"):
            p = img_dir / f"{n}{ext}"
            if p.exists():
                return str(p)
        raise SystemExit(f"找不到 {n} 对应的图片于 {img_dir}")

    model = YOLO(str(weights))
    nc = int(model.model.model[-1].nc)
    cont_n = cont_ok4 = cell_n = cell_in_cont = 0
    kwargs = dict(conf=conf, iou=iou, verbose=False)
    if device:
        kwargs["device"] = device

    # 必须切块：一张 1450×1431 的整页 letterbox 到 640，40px 的格子会缩到 20px 以下，
    # 模型直接一个框都出不来（实测 recall 掉到 0.50）。切法与 predict.py / 训练同源。
    from src.detect.predict import tiles_for

    from PIL import Image

    pages = []
    for name in names:
        ip = _img(name)
        im = Image.open(ip).convert("RGB")
        iw, ih = im.size
        all_box, all_score, all_cls = [], [], []
        for (x0, y0, x1, y1) in tiles_for(iw, ih):
            res = model.predict(im.crop((x0, y0, x1, y1)), **kwargs)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            b = res.boxes.xyxy.cpu().numpy().copy()
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            all_box.append(b)
            all_score.append(res.boxes.conf.cpu().numpy())
            all_cls.append(res.boxes.cls.cpu().numpy().astype(np.int64))
        if all_box:
            bb, ss = np.concatenate(all_box), np.concatenate(all_score)
            cc = np.concatenate(all_cls)
            keep = nms(bb, ss, iou, cc)
            preds, pred_cls = bb[keep], cc[keep]
        else:
            preds, pred_cls = np.zeros((0, 4), np.float32), np.zeros(0, np.int64)

        if nc > 2:      # 容器一致性：容器是否恰好套住 4 个格子（类号照常参与召回匹配）
            cont_boxes = preds[pred_cls == 2]
            cell_boxes = preds[pred_cls != 2]
            cont_n += len(cont_boxes)
            cell_n += len(cell_boxes)
            cont_ok4 += sum(1 for c in cont_boxes if _cells_inside(c, cell_boxes) == 4)
            cell_in_cont += sum(1 for c in cell_boxes if _center_in_any(c, cont_boxes))

        # 单类模型：非装备槽（1）并进 cls 0，容器（2）不参与；多类模型照标注原样读
        gts, gcls = [], []
        for ln in (gt_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            vals = [float(v) for v in p[:5]]
            c = int(vals[0])
            if nc == 1:
                if c == 2:
                    continue
                c = 0
            cx, cy, bw, bh = vals[1:]
            gts.append([(cx - bw / 2) * iw, (cy - bh / 2) * ih,
                        (cx + bw / 2) * iw, (cy + bh / 2) * ih])
            gcls.append(c)
        pages.append((preds, pred_cls, np.array(gts, np.float32).reshape(-1, 4),
                      np.array(gcls, np.int64)))
    res = _score_pages(pages, conf, iou, match_iou)
    if nc > 2:
        res["containers"] = {
            "n": cont_n,
            "ok4": round(cont_ok4 / cont_n, 3) if cont_n else 0.0,
            "cells_covered": round(cell_in_cont / cell_n, 3) if cell_n else 0.0,
        }
    return res


def real_eval_ready(testset_dir: Path) -> tuple[bool, str]:
    """检查真实截图测试集是否**真的有标注**。开了开关但没标注时只说明原因，不报错。"""
    root = Path(testset_dir)
    if not root.is_absolute():
        root = ROOT / root
    lab = root / "labels"
    img = _page_dir(root)
    if not img.is_dir():
        return False, f"没有图片目录（{img}）"
    if not lab.is_dir():
        return False, f"没有标注目录（{lab}）"
    n_lab = len(list(lab.glob("*.txt")))
    n_img = len([p for p in img.iterdir()
                 if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")])
    if n_lab == 0:
        return False, f"{lab} 下没有 *.txt 标注"
    return True, f"{n_lab} 页标注 / {n_img} 张图"


def eval_files_model(model, root: Path, conf: float = 0.8, iou: float = 0.5,
                     match_iou: float = 0.5, pages: list[str] | None = None,
                     errors_path: Path | None = None, extra: dict | None = None,
                     log=None) -> dict:
    """在文件数据集（真实截图）上测试**内存里的模型**（ultralytics DetectionModel）。

    与 `eval_synth` 同一套设置：切块（tiles_for，≤640）→ pad 到 640（114 灰）
    → 前向 → 反 letterbox → 跨块同类 NMS → 分档召回。区别只是真值来自标注文件，
    所以训练中可以直接拿 EMA 权重算，不必先存盘再用 `YOLO(path)` 读回来。

    pages: 只测这些页（给页面级划分用）；None = 全部。
    errors_path: 给了就把每个漏检/误检框（页名、类别、框、尺寸）追加成 JSONL；
    extra: 一起写进每条明细的附加字段（训练里用 {"epoch": e}）。
    """
    import torch
    from PIL import Image

    from src.detect.predict import tiles_for
    from src.detect.synth.dataset import page_tiles

    root = Path(root)
    if not root.is_absolute():
        root = ROOT / root
    img_dir, gt_dir = _page_dir(root), root / "labels"
    stems = sorted(p.stem for p in gt_dir.glob("*.txt"))
    if pages is not None:
        keep = set(pages)
        stems = [s for s in stems if s in keep or f"{s}.png" in keep
                 or f"{s}.jpg" in keep]
    if not stems:
        raise SystemExit(f"没有可测的页：{gt_dir}")

    def _img(stem: str) -> Path:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            p = img_dir / f"{stem}{ext}"
            if p.exists():
                return p
        raise SystemExit(f"找不到 {stem} 对应的图片于 {img_dir}")

    was_training = getattr(model, "training", False)
    model.eval()
    nc = int(model.model[-1].nc)
    cont_n = cont_ok4 = cell_n = cell_in_cont = 0
    out_pages: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        for k, stem in enumerate(stems, 1):
            im = Image.open(_img(stem)).convert("RGB")
            iw, ih = im.size
            # 复用训练侧的切块与 pad：保证与 eval_synth / 训练分布同一处理
            tiles = page_tiles(im, [])
            if tiles:
                x = torch.from_numpy(np.stack([t[0] for t in tiles], 0)).to(
                    next(model.parameters()).device)
                pred = model(x)[0].float().cpu().numpy()
            else:
                pred = np.zeros((0, 4 + nc, 8400), np.float32)
            boxes, scores, classes = [], [], []
            for j, (x0, y0, _, _) in enumerate(tiles_for(iw, ih)):
                b, s, c = decode(pred[j], conf, nc)
                if len(b):
                    b[:, [0, 2]] += x0
                    b[:, [1, 3]] += y0
                    boxes.append(b)
                    scores.append(s)
                    classes.append(c)
            if boxes:
                bb, ss = np.concatenate(boxes), np.concatenate(scores)
                cc = np.concatenate(classes)
                keep = nms(bb, ss, iou, cc)
                pred_boxes, pred_cls = bb[keep], cc[keep]
            else:
                pred_boxes, pred_cls = np.zeros((0, 4), np.float32), np.zeros(0, np.int64)

            if nc > 2:      # 容器一致性：容器是否恰好套住 4 个格子（类号照常参与召回匹配）
                cont_boxes = pred_boxes[pred_cls == 2]
                cell_boxes = pred_boxes[pred_cls != 2]
                cont_n += len(cont_boxes)
                cell_n += len(cell_boxes)
                cont_ok4 += sum(1 for c in cont_boxes if _cells_inside(c, cell_boxes) == 4)
                cell_in_cont += sum(1 for c in cell_boxes if _center_in_any(c, cont_boxes))

            # 单类模型：非装备槽（1）并进 cls 0，容器（2）不参与；多类模型照标注原样读
            gts, gcls = [], []
            for ln in (gt_dir / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
                p = ln.split()
                if len(p) < 5:
                    continue
                vals = [float(v) for v in p[:5]]
                c = int(vals[0])
                if nc == 1:
                    if c == 2:
                        continue
                    c = 0
                cx, cy, bw, bh = vals[1:]
                gts.append([(cx - bw / 2) * iw, (cy - bh / 2) * ih,
                            (cx + bw / 2) * iw, (cy + bh / 2) * ih])
                gcls.append(c)
            out_pages.append((pred_boxes, pred_cls,
                              np.array(gts, np.float32).reshape(-1, 4),
                              np.array(gcls, np.int64)))
            if log and k % 10 == 0:
                log(f"      {k}/{len(stems)} 页")
    if was_training:
        model.train()
    res = _score_pages(out_pages, conf, iou, match_iou, names=stems)
    if nc > 2:
        res["containers"] = {
            "n": cont_n,
            "ok4": round(cont_ok4 / cont_n, 3) if cont_n else 0.0,
            "cells_covered": round(cell_in_cont / cell_n, 3) if cell_n else 0.0,
        }
    if errors_path is not None:
        errors_path = Path(errors_path)
        errors_path.parent.mkdir(parents=True, exist_ok=True)
        with errors_path.open("a", encoding="utf-8") as fh:
            for e in res["errors"]:
                fh.write(json.dumps({**(extra or {}), **e}, ensure_ascii=False) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="按尺寸分档统计检测召回（在线合成 / 真实文件）")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None,
                    help="真实截图目录（含 pages/ + labels/）；不给则在**在线合成验证页**上验证")
    ap.add_argument("--pages", type=int, default=40, help="在线合成模式：验证多少页")
    ap.add_argument("--seed", type=int, default=2026, help="在线合成模式：页面种子（可复现）")
    ap.add_argument("--conf", type=float, default=0.8)
    ap.add_argument("--iou", type=float, default=0.5, help="同类 NMS 阈值（框去重）")
    ap.add_argument("--match-iou", type=float, default=0.5, help="召回匹配阈值（与 NMS 无关）")
    ap.add_argument("--device", default=None,
                    help="auto / cuda:0 / xpu / mps / cpu（默认 auto，按顺序取可用的）")
    ap.add_argument("--limit", type=int, default=0, help="文件模式：只测前 N 张，0 为全部")
    ap.add_argument("--scene-p", type=float, default=0.75,
                    help="在线合成模式：真实界面场景页占比（与 detect.yaml 的 scene_p 是同一个值）")
    ap.add_argument("--render-scale-min", type=float, default=0.6,
                    help="在线合成模式：渲染分辨率倍率下限（与 detect.yaml 同值）")
    ap.add_argument("--render-scale-max", type=float, default=2.0,
                    help="在线合成模式：渲染分辨率倍率上限（与 detect.yaml 同值）")
    ap.add_argument("--native-ratio", type=float, default=0.5,
                    help="在线合成模式：零退化页占比（与 detect.yaml 同值）")
    ap.add_argument("--neg-slot-p", type=float, default=0.15,
                    help="在线合成模式：非装备格 / 空装备槽占格子的比例（与 detect.yaml 同值）")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    from src.device import resolve

    dev, note = resolve(args.device)
    if note:
        print(f"[device] {note}")

    if args.data:
        summary = eval_files(args.weights, args.data, conf=args.conf,
                             iou=args.iou, match_iou=args.match_iou, device=str(dev),
                             limit=args.limit)
        summary["source"] = f"files:{args.data}"
    else:
        from ultralytics import YOLO

        model = YOLO(str(args.weights)).model
        summary = eval_synth(model, args.pages, dev, conf=args.conf, iou=args.iou,
                             match_iou=args.match_iou, seed=args.seed,
                             p_scene=float(getattr(args, "scene_p", 0.0) or 0.0),
                             render_scale=(args.render_scale_min, args.render_scale_max),
                             native_ratio=args.native_ratio,
                             neg_slot_p=args.neg_slot_p)
        summary["source"] = f"synth:pages={args.pages},seed={args.seed}"

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
