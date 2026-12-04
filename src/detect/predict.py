"""推理侧的切图分支：与训练数据的切法保持一致。

为什么必须有
------------
训练时数据被切成 ≤640 的块（格子保持原生 49px 左右）。若推理时仍把整页压到 640，
一张 1351×2601 的长图会把 42px 的格子压成 10px —— 实测模型直接一个框都输出不了。
规则本身很简单：`r = W/H` 不在 (1.0, 2.5] 就切块。

用法
----
    from src.detect.predict import predict_image       # 自动决定单图/切图
    boxes, scores = predict_image(model, path, conf=0.8, iou=0.45)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

TILE = 640
OVERLAP = 0.25


def tiles_for(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """每边 ≤TILE 的切块；够小就原样一块。

    块**不越出图片范围**：一边短于 TILE 时该边就是图片边长，缺的边距由调用方补齐
    （训练/验证补 114 灰，与 letterbox 同色；不能靠 `Image.crop` 越界补黑）。

    训练侧（`src/detect/synth/dataset.py: page_tiles`）、推理（`predict.py`）、
    验证（`evaluate.py`）用的都是这一个函数，三处不会漂移。
    """
    if w <= TILE and h <= TILE:
        return [(0, 0, w, h)]
    step = max(1, int(TILE * (1 - OVERLAP)))
    xs = list(range(0, max(1, w - TILE + 1), step))
    ys = list(range(0, max(1, h - TILE + 1), step))
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    return [(x, y, min(x + TILE, w), min(y + TILE, h)) for y in ys for x in xs]


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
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
    return np.array(keep, dtype=np.int64)


def predict_objects(model, path, conf: float = 0.8, iou: float = 0.45,
                    device: str = "cpu"):
    """自动单图/切图推理，返回 (xyxy, scores, cls)，坐标在原图坐标系；跨块按类做一次 NMS。"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    all_box, all_score, all_cls = [], [], []

    for (x0, y0, x1, y1) in tiles_for(w, h):
        crop = im.crop((x0, y0, x1, y1))
        r = model.predict(crop, conf=conf, iou=iou, verbose=False, device=device)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.cpu().numpy().copy()
        b[:, [0, 2]] += x0
        b[:, [1, 3]] += y0
        all_box.append(b)
        all_score.append(r.boxes.conf.cpu().numpy())
        all_cls.append(r.boxes.cls.cpu().numpy().astype(np.int64))
    if not all_box:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)
    boxes = np.concatenate(all_box)
    scores = np.concatenate(all_score)
    classes = np.concatenate(all_cls)
    keep = _nms(boxes + classes[:, None] * 8192.0, scores, iou)
    return boxes[keep], scores[keep], classes[keep]


def predict_image(model, path, conf: float = 0.8, iou: float = 0.45,
                  device: str = "cpu", single_class: bool = True):
    """自动单图/切图推理，返回 (xyxy, scores)，坐标在原图坐标系。跨块做一次 NMS。

    `single_class=True` 只留 cls 0（装备格）：只关心正样本框的调用方用这个。
    """
    boxes, scores, classes = predict_objects(model, path, conf=conf, iou=iou, device=device)
    if single_class:
        keep = classes == 0
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores
