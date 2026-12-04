"""模型：timm 骨干 + 线性投影，输出就是嵌入向量。

骨干由 `model.arch` 指定（默认 `mobilenetv4_conv_small`）。`num_classes=0` 拿到池化后的特征，
维度是 768/1024 之类，**不在同一个特征空间里**，所以接一层 `Linear(dim → 512)` 并从头训；
骨干本身就是 512 维时用恒等映射。因此输出始终是 `[N,512]`。

要点：
  - 输入归一化跟预训练一致（取 timm 的 `get_pretrained_cfg`）
  - 输出 512 维，L2 归一化
  - ArcFace 类原型只在训练期存在，导出时丢弃
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EMBED_DIM = 512          # 输出维度，不随骨干变


def default_arch() -> str:
    """当前配置里的骨干名。"""
    from src.classify.config import section

    return str(section("model").get("arch", "mobilenetv4_conv_small"))


class EquipEncoder(nn.Module):
    """timm 骨干 +（需要时）线性投影，输出 512 维 L2 嵌入。"""

    def __init__(self, pretrained: bool = True, arch: str | None = None,
                 head_norm: bool | None = None):
        super().__init__()
        self.arch = arch or default_arch()
        if head_norm is None:
            from src.classify.config import section

            head_norm = bool(section("model").get("head_norm", False))

        import timm

        self.trunk = timm.create_model(self.arch, pretrained=pretrained, num_classes=0)
        # 归一化必须跟预训练一致（取 timm 的 pretrained cfg），喂错了不报错、只会静默变差。
        cfg = timm.get_pretrained_cfg(self.arch)
        mean = torch.tensor(cfg.mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(cfg.std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("in_mean", mean, persistent=False)
        self.register_buffer("in_std", std, persistent=False)
        # timm 的 `num_features` 对部分模型不准（mobilenetv4 报 960，池化输出是 1280），跑一遍量真的。
        # 临时切 eval 再跑，否则 1×1 特征图会让 BN 报"每通道样本不足"。
        was_training = self.trunk.training
        self.trunk.eval()
        with torch.no_grad():
            self.trunk_dim = int(self.trunk((torch.zeros(2, 3, 256, 256)
                                             - self.in_mean) / self.in_std).shape[-1])
        self.trunk.train(was_training)
        # head_norm：投影层前是否先做 LayerNorm。骨干池化特征的模长很大，直接过随机
        # Linear 再 L2 归一化，方向几乎全被那个共同分量吃掉；LN 把尺度拉平。
        self.proj_norm = (nn.LayerNorm(self.trunk_dim) if head_norm else nn.Identity())
        self.proj = (nn.Identity() if self.trunk_dim == EMBED_DIM
                     else nn.Linear(self.trunk_dim, EMBED_DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,256,256) float32 RGB in [0,1] -> (B,512) L2 归一化。"""
        return F.normalize(self.proj(self.proj_norm(self.features(x))), dim=-1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """骨干原始特征（不投影、不归一化）。不训练用它，避免随机投影干扰。"""
        return self.trunk((x - self.in_mean) / self.in_std)


def set_bn_eval(model: nn.Module) -> int:
    """把所有权重/统计量的 BatchNorm 切到 eval 模式，返回命中个数。"""
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                          nn.SyncBatchNorm)):
            m.eval()
            n += 1
    return n


@torch.no_grad()
def recalibrate_bn(model: nn.Module, batches, passes: int = 3) -> int:
    """在 eval 计算图上重估 BN 的 running mean/var，返回 BN 层数。

    训练期 BN 跟着退化后的图跑，统计量停在训练域；验证/部署的库图是清晰图。
    这里在 eval 图上按校准集重估一次，把统计量拉回部署域。

    必须在 eval 图上做：训练时是多分支、推理时折叠成单分支，两者不是同一张图。
    """
    mods = [m for m in model.modules()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    if not mods:
        return 0

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device

    def make_hook():
        def hook(module, inputs, output):
            x = inputs[0]
            d = x.transpose(0, 1).reshape(x.size(1), -1)
            module.running_mean.copy_(d.mean(1))
            module.running_var.copy_(d.var(1, unbiased=False))
        return hook

    handles = [m.register_forward_hook(make_hook()) for m in mods]
    try:
        for _ in range(passes):
            for x in batches:
                model(x.to(dev) if isinstance(x, torch.Tensor) else x)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    return len(mods)


class EMA:
    """参数滑动平均（指数移动平均）。

    只平均参数，不动 BN 的 running stats（它本身就是滑动平均）。
    开头用 warmup 形式（decay 逐步升到目标值），避免把随机初始化的权重带进来。
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: int = 500):
        self.decay = decay
        self.warmup = warmup
        self.n = 0
        self.shadow = {k: v.detach().clone()
                       for k, v in model.named_parameters() if v.requires_grad}

    def _d(self) -> float:
        self.n += 1
        if self.n <= self.warmup:
            return min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        return self.decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self._d()
        for k, v in model.named_parameters():
            s = self.shadow.get(k)
            if s is not None and v.requires_grad:
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> dict:
        """把平均权重灌进模型，返回原权重的备份（验证完要还原继续训练）。"""
        backup = {}
        with torch.no_grad():
            for k, v in model.named_parameters():
                s = self.shadow.get(k)
                if s is not None and v.requires_grad:
                    backup[k] = v.detach().clone()
                    v.copy_(s)
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict) -> None:
        for k, v in model.named_parameters():
            if k in backup:
                v.copy_(backup[k])

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}


class ArcFace(nn.Module):
    """CosFace/ArcFace 风格的角度边际分类器。"""

    def __init__(self, embed_dim: int, num_classes: int, s: float = 30.0, m: float = 0.2):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, embed_dim) * 0.01)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos = F.linear(z, F.normalize(self.weight, dim=-1)).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos)
        target = theta.gather(1, labels.view(-1, 1)).squeeze(1)
        theta_m = torch.where(
            target + self.m < torch.pi,
            target + self.m,
            torch.pi - torch.tensor(1e-4, device=z.device),
        )
        onehot = F.one_hot(labels, cos.size(1)).bool()
        logits = torch.where(onehot, torch.cos(theta_m).unsqueeze(1), cos)
        return F.cross_entropy(self.s * logits, labels)


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """有监督对比损失：同 id 为正，异类为负。"""
    sim = (z @ z.t()) / tau
    n = z.size(0)
    mask = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = sim.masked_fill(mask, -1e4)

    pos_mask = labels.view(-1, 1).eq(labels.view(1, -1)) & ~mask

    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(1)                 # int64 (B,)
    valid = pos_cnt > 0
    if valid.to(torch.float32).sum() == 0:
        return torch.zeros((), device=z.device, requires_grad=True)

    # 不用布尔索引 pos_cnt[valid]：torch 2.15.0+xpu 的 aten::masked_select
    # 内核在 Level Zero 上直接崩进程（0xC0000005），改用 where 掩掉无效行。
    w = pos_mask.to(z.dtype)                  # (B,B) 0/1
    denom = pos_cnt.to(z.dtype).clamp(min=1)  # 无效行置 0 后不参与平均，除 1 防 NaN
    per_row = (w * log_prob).sum(1) / denom   # (B,)
    per_row = per_row * valid.to(z.dtype)
    n_valid = valid.to(z.dtype).sum()
    return -(per_row.sum() / n_valid)
