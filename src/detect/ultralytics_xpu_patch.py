"""让 ultralytics 检测损失在 Intel XPU 上可训练的最小补丁。

结论（在 Arc A750 上实测）
------------------------------
崩的不是「任何张量索引」，而是 `aten::index` / `aten::index_put_` 这一类内核：

    ✗ x[i0, i1]                tuple 形式（多下标）读写
    ✗ x[i]                     **一维**张量 + 一维 long 索引
    ✗ x[mask_bool]             布尔掩码取子集（masked_select）
    ✗ index_put_(...)          写
    ✓ x[m] = 1.0               布尔掩码**整体填充**
    ✓ x[i]                     **二维及以上**张量 + 一维 long 索引（走的是另一条内核）
    ✓ index_select / index_copy_ / gather / scatter_ / scatter_add_
    ✓ 基本切片（含切片赋值）
    ✓ topk / masked_fill_ / one_hot / where / clamp

所以修法是：把上面 ✗ 的写法改写成 index_select / index_copy_ / gather 的等价形式，
而不是去「绕过所有索引」。本模块改四处损失代码 + 把验证搬 CPU，其余行不动，因此可与上游逐行对照。

用法
----
    from src.detect import ultralytics_xpu_patch
    ultralytics_xpu_patch.apply()  # 必须在 model.train() 之前；只在 device=xpu 时需要

    python src/detect/train.py --device xpu --xpu-patch

只在 torch 2.15.0+xpu（Arc A750）上验证过必须打；上游修好这些内核后就不需要了。
"""
from __future__ import annotations

import torch

_APPLIED = False
PATCHED: list[str] = []


def _select_rows3d(t: torch.Tensor, flat: torch.Tensor, na: int) -> torch.Tensor:
    """等价于 `t[b, a]`（t 为 (bs, na, C)，flat = b*na + a），只走 index_select。"""
    return t.reshape(t.shape[0] * na, *t.shape[2:]).index_select(0, flat)


def _patch_preprocess() -> None:
    """`out[batch_idx, within_idx] = targets[:, 1:]` → 展平后 index_copy_。"""
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.ops import xywh2xyxy

    original = v8DetectionLoss.preprocess

    def preprocess(self, targets, batch_size, scale_tensor):
        nl, ne = targets.shape
        if nl == 0:
            return torch.zeros(batch_size, 0, ne - 1, device=self.device)

        batch_idx = targets[:, 0].long()
        counts = torch.bincount(batch_idx, minlength=batch_size)
        n = int(counts.max())  # 每步一次 host 同步，相对 640² 前反向可忽略（实测 <0.2 ms）

        out = torch.zeros(batch_size, n, ne - 1, device=self.device)
        offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
        offsets.scatter_add_(0, batch_idx + 1, torch.ones_like(batch_idx))
        offsets = offsets.cumsum(0)
        # `offsets[batch_idx]` 是「一维张量 + 一维索引」，实测必崩，改 index_select
        within_idx = torch.arange(nl, device=self.device) - offsets.index_select(0, batch_idx)

        # 等价于 out[batch_idx, within_idx] = targets[:, 1:]
        flat = batch_idx * n + within_idx
        out.view(-1, ne - 1).index_copy_(0, flat, targets[:, 1:].contiguous())

        # 切片赋值在 XPU 上可用，但改走 out-of-place + cat 更稳（避免对非连续 view 做 mul_）
        return torch.cat((out[..., :1], xywh2xyxy(out[..., 1:5] * scale_tensor)), dim=2)

    v8DetectionLoss.preprocess = preprocess
    v8DetectionLoss._xpu_stock_preprocess = original
    PATCHED.append("v8DetectionLoss.preprocess")


def _patch_bbox_loss() -> None:
    """BboxLoss 里 4 处 `t[fg_mask]`（tuple 形式的布尔高级索引）→ 展平 index_select。"""
    from ultralytics.utils.loss import BboxLoss
    from ultralytics.utils.metrics import bbox_iou
    from ultralytics.utils.tal import bbox2dist
    import torch.nn.functional as F

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz,
        stride,
    ):
        na = fg_mask.shape[-1]
        b_idx, a_idx = fg_mask.nonzero(as_tuple=True)
        flat = b_idx * na + a_idx

        def sel(t: torch.Tensor) -> torch.Tensor:
            return _select_rows3d(t, flat, na)

        weight = sel(target_scores).sum(-1, keepdim=True)
        iou = bbox_iou(sel(pred_bboxes), sel(target_bboxes), xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(sel(pred_dist).reshape(-1, self.dfl_loss.reg_max), sel(target_ltrb)) * weight
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pd_ = pred_dist * stride
            pd_[..., 0::2] /= imgsz[1]
            pd_[..., 1::2] /= imgsz[0]
            loss_dfl = F.l1_loss(sel(pd_), sel(target_ltrb), reduction="none").mean(-1, keepdim=True) * weight

        return loss_iou, loss_dfl.sum() / target_scores_sum

    BboxLoss.forward = forward
    PATCHED.append("BboxLoss.forward")


def _patch_assigner() -> None:
    """TaskAlignedAssigner 里 4 处高级索引 → index_select / gather。

    对应原文（ultralytics/utils/tal.py）：
      get_box_metrics: pd_scores[i0, i2, gt_labels[i0, i1, 0]]  → 3 维多下标
      pair_overlaps  : gt_bboxes[indices[:2]] / pd_bboxes[i0, i2]
      get_targets    : gt_labels.flatten()[target_gt_idx]        → 1 维 + 1 维索引（实测必崩）
                       gt_bboxes.view(-1, 4)[target_gt_idx]
    """
    from ultralytics.utils.tal import TaskAlignedAssigner

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, **extra):
        na = pd_bboxes.shape[-2]
        n_max = gt_labels.shape[1]
        mask_gt = mask_gt.bool()
        indices = mask_gt.nonzero(as_tuple=True)  # 本身安全
        b_idx, g_idx, a_idx = indices

        labels = gt_labels.reshape(-1).index_select(0, b_idx * n_max + g_idx).long()
        ps = pd_scores.reshape(-1, pd_scores.shape[-1]).index_select(0, b_idx * na + a_idx)
        bbox_scores = ps.gather(1, labels.clamp(min=0).view(-1, 1)).view(-1)

        overlap_values = self.pair_overlaps(indices, gt_bboxes, pd_bboxes, **extra)
        align_values = bbox_scores.pow(self.alpha) * overlap_values.pow(self.beta)

        flat = (indices[0] * self.n_max_boxes + indices[1]) * na + indices[2]
        overlaps = overlap_values.new_zeros(mask_gt.numel()).scatter_(0, flat, overlap_values).view_as(mask_gt)
        align_metric = align_values.new_zeros(mask_gt.numel()).scatter_(0, flat, align_values).view_as(mask_gt)
        return align_metric, overlaps

    def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, **extra):
        b_idx, g_idx, a_idx = indices
        n_max = gt_bboxes.shape[1]
        na = pd_bboxes.shape[-2]
        gt = gt_bboxes.reshape(-1, gt_bboxes.shape[-1]).index_select(0, b_idx * n_max + g_idx)
        pd = pd_bboxes.reshape(-1, pd_bboxes.shape[-1]).index_select(0, b_idx * na + a_idx)
        return self.iou_calculation(gt, pd)

    def get_targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask):
        batch_ind = torch.arange(end=self.bs, dtype=torch.int64, device=gt_labels.device)[..., None]
        target_gt_idx = target_gt_idx + batch_ind * self.n_max_boxes
        flat_idx = target_gt_idx.reshape(-1)

        target_labels = gt_labels.reshape(-1).long().index_select(0, flat_idx).view(target_gt_idx.shape)
        target_bboxes = (
            gt_bboxes.reshape(-1, gt_bboxes.shape[-1])
            .index_select(0, flat_idx)
            .view(*target_gt_idx.shape, gt_bboxes.shape[-1])
        )

        target_labels.clamp_(0)

        target_scores = torch.zeros(
            (target_labels.shape[0], target_labels.shape[1], self.num_classes),
            dtype=torch.int8,
            device=target_labels.device,
        )
        target_scores.scatter_(2, target_labels.unsqueeze(-1), 1)
        target_scores = target_scores * (fg_mask[:, :, None] > 0)
        return target_labels, target_bboxes, target_scores

    TaskAlignedAssigner.get_box_metrics = get_box_metrics
    TaskAlignedAssigner.pair_overlaps = pair_overlaps
    TaskAlignedAssigner.get_targets = get_targets
    PATCHED.extend(["TaskAlignedAssigner.get_box_metrics", "TaskAlignedAssigner.pair_overlaps",
                    "TaskAlignedAssigner.get_targets"])


def _patch_assigned_targets() -> None:
    """`get_assigned_targets_and_loss` 里 `imgsz[[1, 0, 1, 0]]` 是「一维张量 + 列表下标」，
    实测必崩（列表会被转成一维 long 张量）。改成 flip+repeat，等价且只用安全算子。

    正文与上游 8.4.215 逐行一致，只改这一处表达式。
    """
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.tal import make_anchors

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        # >>> 原实现：imgsz[[1, 0, 1, 0]]  ← XPU 崩
        targets = self.preprocess(
            targets.to(self.device), batch_size, scale_tensor=imgsz.flip(0).repeat(2)
        )
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )

    v8DetectionLoss.get_assigned_targets_and_loss = get_assigned_targets_and_loss
    PATCHED.append("v8DetectionLoss.get_assigned_targets_and_loss")


def _patch_validate_on_cpu() -> None:
    """训练在 XPU，验证临时搬回 CPU。

    为什么不让验证也走 XPU：验证链（NMS、指标匹配）里有大量 `x[bool_mask]` /
    `x[long_idx]` 取子集，实测在 Arc 上直接崩，且这些属于推理侧代码，
    改它等于重写上游 NMS。验证是轻活（400 张 ~30 s），搬到 CPU 一次解决，
    也保证 mAP 与 CPU 上一致。权重拷贝来回 ~10 MB，可忽略。
    """
    from ultralytics.engine.trainer import BaseTrainer

    original = BaseTrainer.validate

    def validate(self):
        dev = getattr(self, "device", None)
        if dev is None or torch.device(dev).type != "xpu":
            return original(self)

        ema = getattr(self, "ema", None)
        ema_model = getattr(ema, "ema", None) if ema is not None else None
        moved = []
        # 验证器会用 trainer.loss_items 当累加初值（torch.zeros_like），那两个张量在 XPU 上，
        # 与 CPU 上的批次损失混算会报 device mismatch。临时换成 CPU 副本，结束后还原。
        loss_items = getattr(self, "loss_items", None)
        try:
            self.device = torch.device("cpu")
            if loss_items is not None:
                self.loss_items = {k: v.detach().cpu() for k, v in loss_items.items()}
            if ema_model is not None:
                ema_model.to("cpu")
                moved.append(ema_model)
            self.model.to("cpu")
            moved.append(self.model)
            return original(self)
        finally:
            for m in moved:
                m.to(dev)
            self.device = dev
            if loss_items is not None:
                self.loss_items = loss_items

    BaseTrainer.validate = validate

    # 训练结束后的 final_eval 走的是 model.val() 分支（trainer=None），
    # 设备取自 validator.args.device，同样要临时切到 CPU。
    original_final = BaseTrainer.final_eval

    def final_eval(self):
        dev = getattr(self, "device", None)
        if dev is None or torch.device(dev).type != "xpu":
            return original_final(self)
        saved_args = getattr(self.args, "device", None)
        saved_val_args = getattr(self.validator.args, "device", None)
        saved_val_dev = getattr(self.validator, "device", None)
        try:
            self.args.device = "cpu"
            self.validator.args.device = "cpu"
            self.validator.device = torch.device("cpu")
            return original_final(self)
        finally:
            self.args.device = saved_args
            self.validator.args.device = saved_val_args
            self.validator.device = saved_val_dev

    BaseTrainer.final_eval = final_eval
    PATCHED.extend(["BaseTrainer.validate(→CPU)", "BaseTrainer.final_eval(→CPU)"])


def apply(verbose: bool = True, validate_on_cpu: bool = True) -> bool:
    """打上全部补丁。返回是否成功；失败不吞异常细节。"""
    global _APPLIED
    if _APPLIED:
        return True
    _patch_preprocess()
    _patch_bbox_loss()
    _patch_assigner()
    _patch_assigned_targets()
    if validate_on_cpu:
        _patch_validate_on_cpu()
    _APPLIED = True
    if verbose:
        print("[ultralytics_xpu_patch] 已替换：" + "、".join(PATCHED))
    return True
