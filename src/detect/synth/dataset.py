"""检测数据集：整页**在线合成**，不在磁盘上预生成 images/ 与 labels/。

与 `src/classify/dataset.py` 同一思路：`__getitem__` 里现场做完全部合成，真值框由
渲染器直接给出（像素级精确），不需要标注文件，也不需要 `dataset.yaml` 里的图片路径。

一段样本 = 一个 tile：

    渲染整页（场景 / 随机背景页） -> 按真实过程退化 -> 按 ≤imgsz 切块
      -> 随机取一块 -> 补边到 imgsz（114 灰） -> /255，CHW

按 tile 取而不是按整页：训练输入尺寸必须固定（BN + 批内堆叠），而一页切出的块数、
尺寸都不固定。切块规则与推理侧 `src/detect/predict.py: tiles_for` 是同一套。

验证不走 Dataset：整页渲染后逐块推理、跨块 NMS，见
`src/detect/evaluate.py: eval_synth`，与线上"整页进、整页出"一致。
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.detect.predict import tiles_for
from src.detect.synth import render, scene

PAD = 114          # ultralytics letterbox 的填充色
IMGSZ = 640        # 训练与推理共用；tiles_for 也按这个值切块


def render_sample(
    rng: random.Random,
    *,
    render_scale: tuple[float, float] = (0.6, 2.0),
    native_ratio: float = 0.0,
    degrade_rounds: tuple[int, int] = (1, 3),
    degrade_shrink: float = 0.45,
    degrade_q: tuple[int, int] = (62, 94),
    p_empty_page: float = 0.08,
    scene_pool: dict | None = None,
    p_scene: float = 0.0,
    neg_slot_p: float = render.NEG_SLOT_P,
) -> tuple[Image.Image, list[render.Box]]:
    """渲染一整页并按真实传播过程退化，返回 (图, 真值框)。

    - p_scene 比例的页走**真实界面场景**（`data/scene/`，坐标来自实测），其余走
      **随机背景图 + 随机撒格子**（真装备格 / 非装备槽 / 空装备槽）。
    - p_empty_page 比例的这一类页一个真装备格都不画（只剩空槽 / 非装备槽）——最强的负样本。
    - neg_slot_p：格子画成非装备格（斜线 / 加号）的比例。检测是单类，三种格子都记
      cls 0，槽里是什么由分类判断（库里的 -1 / -2）。
    - render_scale：分辨率倍率 k，渲染阶段唯一的尺度来源。整页按 `k ×` 目标像素直接
      绘制——格子、图标、立绘都从源图一步落到目标尺寸，画布、字号、行高、视口同乘。
      退化（`render.degrade`）不改变分辨率以外的任何内容。
    - native_ratio 比例的页**一步退化都不做**：不缩放、不 JPEG。推理侧是原图按
      `tiles_for` 直切，切出来的块与这里的原图同源。
    - degrade_rounds / degrade_shrink / degrade_q：其余页的转发轮数、每轮最大缩小比、
      JPEG 质量区间。
    """
    k = rng.uniform(*render_scale)
    from_scene = bool(scene_pool) and rng.random() < p_scene
    if from_scene:
        sc = scene_pool[rng.choice(list(scene_pool))]
        page, boxes = sc.render(rng, k=k, neg_slot_p=neg_slot_p)
    else:
        page, boxes = render.render_random_page(rng, with_equip=rng.random() >= p_empty_page,
                                                k=k, neg_slot_p=neg_slot_p)

    # native_ratio=0 时不抽这一支：验证页的随机流要跟历史 run 保持一致
    if native_ratio > 0 and rng.random() < native_ratio:
        return render.degrade(page, boxes, rng, rounds=0, jpeg=False)

    return render.degrade(page, boxes, rng,
                          rounds=rng.randint(*degrade_rounds),
                          shrink=degrade_shrink, q=degrade_q)


def clip_boxes(boxes: list[render.Box], tile: tuple[int, int, int, int]) -> list[render.Box]:
    """把页面级框裁到块内；只保留可见面积超过一半的框（切缝上的残缺目标会污染标签）。"""
    x0, y0, x1, y1 = tile
    out = []
    for b in boxes:
        ix0, iy0 = max(b.x, x0), max(b.y, y0)
        ix1, iy1 = min(b.x + b.w, x1), min(b.y + b.h, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (ix1 - ix0) * (iy1 - iy0) < 0.5 * b.w * b.h:
            continue
        out.append(render.Box(ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0, b.cls))
    return out


def pad_to_square(img: Image.Image, boxes: list[render.Box],
                  imgsz: int = IMGSZ) -> tuple[np.ndarray, np.ndarray]:
    """块补边到 imgsz×imgsz（右下补 114 灰）。

    返回 (CHW float32 /255, Nx4 **归一化 xywh**)。

    必须是归一化 xywh 而不是 xyxy：ultralytics 8.4.215 的 `v8DetectionLoss.preprocess`
    会在末尾自己乘 imgsz 并转 xyxy，即

        out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))

    若这里给归一化 xyxy，中心点会被当成宽高：一个 47px 的格子会变成跨越半个页面的
    巨型框，标签全错而 loss 照样能降，表现为训练 loss 很低但验证 recall=0。
    """
    a = np.asarray(img.convert("RGB"))
    h, w = a.shape[:2]
    canvas = np.full((imgsz, imgsz, 3), PAD, np.uint8)
    canvas[:h, :w] = a
    arr = canvas.astype(np.float32) / 255.0
    xyxy = np.array([[b.x, b.y, b.x + b.w, b.y + b.h] for b in boxes], np.float32).reshape(-1, 4)
    xyxy = np.clip(xyxy, 0, [w, h, w, h])
    xywh = np.stack(((xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                     xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]), 1) / imgsz
    return arr.transpose(2, 0, 1), xywh


def page_tiles(img: Image.Image, boxes: list[render.Box]) -> list[tuple[np.ndarray, np.ndarray]]:
    """整页 -> [(tile 图, 块内真值框)]。切法与推理侧同一套。"""
    out = []
    for tile in tiles_for(img.width, img.height):
        crop = img.crop(tile)
        out.append(pad_to_square(crop, clip_boxes(boxes, tile)))
    return out


class SynthPageDataset(Dataset):
    """在线合成数据集：`len` = 每 epoch 渲染的页数，每页取一块 tile。"""

    def __init__(
        self,
        pages: int,
        *,
        seed: int = 2026,
        imgsz: int = IMGSZ,
        native_ratio: float = 0.0,
        render_scale: tuple[float, float] = (0.6, 2.0),
        degrade_rounds: tuple[int, int] = (1, 3),
        degrade_shrink: float = 0.45,
        degrade_q: tuple[int, int] = (62, 94),
        p_empty_page: float = 0.08,
        p_scene: float = 0.0,
        scene_names: tuple[str, ...] | None = None,
        neg_slot_p: float = render.NEG_SLOT_P,
        train: bool = True,
    ):
        if imgsz != IMGSZ:
            raise ValueError(f"imgsz 必须 {IMGSZ}（tiles_for 按它切块）")
        self.pages = int(pages)
        self.seed = int(seed)
        self.imgsz = imgsz
        self.native_ratio = float(native_ratio)
        self.render_scale = render_scale
        self.degrade_rounds = degrade_rounds
        self.degrade_shrink = float(degrade_shrink)
        self.degrade_q = degrade_q
        self.p_empty_page = float(p_empty_page)
        self.neg_slot_p = float(neg_slot_p)
        self.train = train
        # 真实界面场景：data/scene 下每个子目录一套（base + scene.json）
        avail = scene.available()
        if scene_names:
            avail = {k: v for k, v in avail.items() if k in set(scene_names)}
        self.scene_pool = avail
        self.p_scene = float(p_scene)

    def __len__(self) -> int:
        return self.pages

    def __getitem__(self, i: int) -> dict:
        # 训练用未播种的全局 RNG；验证用 i 派生种子，保证可复现
        rng = random.Random() if self.train else random.Random(self.seed * 1_000_003 + i)
        img, boxes = render_sample(
            rng,
            render_scale=self.render_scale,
            native_ratio=self.native_ratio,
            degrade_rounds=self.degrade_rounds,
            degrade_shrink=self.degrade_shrink,
            degrade_q=self.degrade_q,
            p_empty_page=self.p_empty_page,
            scene_pool=self.scene_pool,
            p_scene=self.p_scene,
            neg_slot_p=self.neg_slot_p,
        )
        # 只补边要用的那一块：整页切出来的其它块本来就要丢，补边是纯浪费
        tiles = tiles_for(img.width, img.height)
        tile = tiles[rng.randrange(len(tiles))] if self.train else tiles[0]
        kept = clip_boxes(boxes, tile)
        arr, xywh = pad_to_square(img.crop(tile), kept)
        return {
            "img": arr,                                              # (3,S,S) float32 /255
            "bboxes": xywh,                                          # (N,4) 归一化 cx,cy,w,h
            "cls": np.array([[b.cls] for b in kept], np.float32).reshape(-1, 1),
        }


def collate(batch: list[dict]) -> dict:
    """把样本列表拼成训练循环要的 batch（img 堆叠、标签展平 + batch_idx）。"""
    import torch

    imgs = torch.from_numpy(np.stack([b["img"] for b in batch]))
    bboxes = np.concatenate([b["bboxes"] for b in batch], 0) if batch else np.zeros((0, 4), np.float32)
    cls = np.concatenate([b["cls"] for b in batch], 0) if batch else np.zeros((0, 1), np.float32)
    batch_idx = np.concatenate(
        [np.full(len(b["bboxes"]), i, np.float32) for i, b in enumerate(batch)], 0
    )
    return {
        "img": imgs,
        "bboxes": torch.from_numpy(bboxes.astype(np.float32)),
        "cls": torch.from_numpy(cls.astype(np.float32)),
        "batch_idx": torch.from_numpy(batch_idx.astype(np.float32)),
    }
