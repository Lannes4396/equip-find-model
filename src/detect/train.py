"""训练 YOLO26 检测器（型号由 `model.name` 决定，默认 yolo26n）。

合成数据不写盘：训练时由 `src/detect/synth/dataset.py` 在 DataLoader 里现场渲染整页并
切块，真值框由渲染器直接给出（像素级精确）。写文件只会换来 IO、几万个小文件，以及
"改了合成参数却忘了重生成"的事故。

不用真实数据微调：真实集标签来自网页标注，拿它微调等于对着一份自动标注拟合，
既循环论证（真实截图是唯一独立的检验），又把合成链的问题藏起来；样本量也不够。
真实截图只用于测试（量 synth→real gap）和人工核对合成像不像，入口是
`src/detect/evaluate.py --data`。

训练循环自己写而不用 ultralytics 的 Trainer：后者依赖磁盘上的 YOLODataset，这里只需要
模型 + v8DetectionLoss + EMA + cos LR；损失函数仍用 ultralytics 的（并吃
`src/detect/ultralytics_xpu_patch.py` 的补丁），所以数值没变。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_CONFIG = ROOT / "configs" / "detect.yaml"

# 命令行 --flag -> 拍平后的配置键（配置里分节，命令行不分）
_CLI = {
    "init": "init",
    "model": "name",
    "device": "device",
    "epochs": "epochs",
    "imgsz": "imgsz",
    "batch": "batch",
    "workers": "workers",
    "lr": "lr",
    "box": "box",
    "cls": "cls",
    "dfl": "dfl",
    "patience": "patience",
    "out": "out",
    "steps": "steps",
    "save-period": "save_period",
    "sched": "sched",
    "eval-every": "every",
    "eval-pages": "pages",
    "conf": "conf",
    "iou": "iou",
    "native-ratio": "native_ratio",
    "degrade-rounds-min": "degrade_rounds_min",
    "degrade-rounds-max": "degrade_rounds_max",
    "degrade-shrink": "degrade_shrink",
    "degrade-q-min": "degrade_q_min",
    "degrade-q-max": "degrade_q_max",
    "render-scale-min": "render_scale_min",
    "render-scale-max": "render_scale_max",
    "scene-p": "scene_p",
    "p-empty-page": "p_empty_page",
    "seed": "seed",
}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="训练 YOLO 装备格检测器（数据训练时在线合成）")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    # 任意配置项都可以临时覆盖
    for flag, dest in _CLI.items():
        ap.add_argument(f"--{flag}", dest=dest, default=None)
    ap.add_argument("--neg-slot-p", dest="neg_slot_p", type=float, default=None)
    ap.add_argument("--real-eval", dest="real_eval", action="store_true", default=None)
    ap.add_argument("--no-real-eval", dest="real_eval", action="store_false")
    ap.add_argument("--xpu-patch", dest="xpu_patch", action="store_true", default=None)
    ap.add_argument("--no-xpu-patch", dest="xpu_patch", action="store_false")
    return ap.parse_args()


def _load_config(path: Path, overrides: dict) -> dict:
    """整份 YAML 拍平成一层的 dict，再用命令行覆盖。

    分节（model / data / train / eval）只是给读的人分类；real_eval 例外，
    训练里按字典取，所以不拍平。
    """
    if not path.exists():
        raise SystemExit(f"找不到配置文件：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg: dict = {}
    for k, v in raw.items():
        if isinstance(v, dict) and k != "real_eval":
            cfg.update(v)
        else:
            cfg[k] = v
    for k, v in overrides.items():
        if v is None:
            continue
        if k == "real_eval":
            cfg["real_eval"]["enable"] = bool(v)       # --real-eval 只扳开关，不动 testset
        else:
            cfg[k] = v
    return cfg


# ---------------------------------------------------------------- 模型 / 优化器
MIN_CKPT_BYTES = 1_000_000                              # 小于这个数的 .pt 视为没下完


def _assets(cfg: dict) -> tuple[Path, str]:
    """`model.name` -> (COCO 预训练起点路径, 随机初始化的网络定义)。"""
    name = str(cfg.get("name") or "yolo26n").strip()
    return ROOT / "third_party" / "weights" / f"{name}.pt", f"{name}.yaml"


def _download_start(dest: Path) -> Path:
    """缺 COCO 起点时从 ultralytics 发布页取一次，落到 dest。

    只在这一处联网，且只在文件不存在（或明显没下完）时触发：取到之后所有运行都读本地文件。
    """
    from ultralytics.utils.downloads import attempt_download_asset

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():                                   # 没下完的残留：留着只会让下载器直接返回它
        print(f"[train] {dest} 不完整（{dest.stat().st_size} 字节），删掉重下")
        dest.unlink()
    print(f"[train] 本地没有可用的 {dest.name}，从 ultralytics 发布页下载一次 -> {dest}")
    try:
        got = Path(attempt_download_asset(str(dest)))
    except Exception as e:                              # 断网 / 被墙 / 磁盘满
        raise SystemExit(
            f"下载起点权重失败：{e}\n"
            f"  · 联网时重跑本命令即可；离线请把 {dest.name} 放到 {dest}\n"
            f"  · 续训自己的权重：init: train/detect/last.pt"
        )
    if not got.exists() or got.stat().st_size < MIN_CKPT_BYTES:
        raise SystemExit(f"下载结果不可用：{got}（文件缺失或过小，删掉重试）")
    return got


def _resolve_ckpt(cfg: dict, out: Path) -> Path | None:
    """把 `init` 解析成一个**存在的**绝对路径；`init: random` 返回 None。

      · `pretrained`：COCO 起点，本地没有就自动从 ultralytics 发布页取一次（只此一处联网），
        缓存到 `third_party/weights/`，之后离线运行。
      · `last`：`<train.out>/last.pt`，必须已存在。
      · 其它值：续训自己的 ckpt，必须已在磁盘上——下载一个"训练中途权重"没有意义，
        只会把不相干的实验接上去。
    """
    raw = str(cfg.get("init") or "pretrained").strip()
    if raw == "random":
        return None

    if raw == "last":
        p = Path(out) / "last.pt"
        if not p.exists():
            raise SystemExit(f"init: last，但 {p} 不存在")
        return p

    if raw == "pretrained":
        dest, _yaml = _assets(cfg)
        if dest.exists() and dest.stat().st_size >= MIN_CKPT_BYTES:
            return dest
        return _download_start(dest)

    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / raw if (ROOT / raw).exists() else Path.cwd() / raw
    if p.exists():
        return p
    raise SystemExit(
        f"找不到权重：{raw}\n"
        f"  · 续训请指向已存在的 ckpt，如 init: train/detect/last.pt\n"
        f"  · 随机初始化：init: random；COCO 起点：init: pretrained（缺失会自动下载）"
    )


def _resolve_device(name: str | None):
    """配置里的 device -> 可用的 torch.device，规则见 `src/device.py`。"""
    from src.device import resolve

    return resolve(name)


def _build_model(cfg: dict, seed: int, out: Path):
    """按 `init` 建模型：`random` 取 ultralytics 自带的 `yolo26n.yaml` 按 seed 随机初始化，
    其余来源走 `_resolve_ckpt`。

    源 nc 与目标 nc 不同时用**源 ckpt 自带的网络定义**重建同构模型，再用 ultralytics 的
    `BaseModel.load()` 逐张量迁移：它对 nc 变化会按源宽度重建检测头的分类分支再裁，
    等价于"保留 backbone"。

    单类：只框槽（装备格 / 空装备槽 / 非装备槽都算 cls 0），槽里的内容交给分类。
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel

    names = {0: "slot"}
    nc = len(names)

    path = _resolve_ckpt(cfg, out)
    start_yaml = _assets(cfg)[1]
    if path is None:
        import torch

        torch.manual_seed(seed)                    # 随机初始化必须可复现
        model = DetectionModel(start_yaml, nc=nc, ch=3, verbose=False)
        print(f"[train] 随机初始化 {start_yaml}（seed={seed}，不含预训练权重）")
    else:
        from ultralytics import YOLO

        src = YOLO(str(path)).model            # 读 ckpt（.pt 里的模型对象，已带权重）
        src_nc = int(src.model[-1].nc)
        if src_nc == nc:
            model, how = src, f"nc 相同（{nc}），直接续训"
        else:
            model = DetectionModel(src.yaml, nc=nc, ch=3, verbose=False)
            dst, sd = model.state_dict(), src.float().state_dict()
            n_ok = sum(1 for k, v in sd.items() if k in dst and dst[k].shape == v.shape)
            model.load(src, verbose=False)
            how = (f"源 nc={src_nc} → 目标 nc={nc}；{n_ok}/{len(sd)} 个张量形状一致已迁移"
                   f"（检测头按 nc={nc} 重建，其余来自 COCO 预训练）")
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        kind = "预训练权重" if str(cfg.get("init") or "pretrained") == "pretrained" else "续训权重"
        print(f"[train] {kind} {shown}")
        print(f"        {how}")

    model.names = names
    for p in model.parameters():
        p.requires_grad = True              # ultralytics 读 ckpt 时把梯度关掉了，续训要自己打开
    gains = {k: float(cfg[k]) for k in ("box", "cls", "dfl") if k in cfg}
    model.args = get_cfg(overrides=gains or {"box": 7.5, "cls": 0.5, "dfl": 1.5})
    return model


def _build_optimizer(model, lr: float, momentum: float, decay: float, name: str = "AdamW"):
    """三组参数：带 weight decay 的权重 / 归一化层 / bias（后两组不衰减）。

    与 ultralytics 的 build_optimizer 一致：AdamW 的 momentum 走 betas[0]。
    """
    import torch
    from torch import nn

    groups = [
        {"params": [], "weight_decay": decay},
        {"params": [], "weight_decay": 0.0},
        {"params": [], "weight_decay": 0.0},
    ]
    norms = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    for mod_name, mod in model.named_modules():
        for p_name, p in mod.named_parameters(recurse=False):
            full = f"{mod_name}.{p_name}" if mod_name else p_name
            idx = 2 if "bias" in full else (1 if isinstance(mod, norms) or "logit_scale" in full else 0)
            groups[idx]["params"].append(p)

    name = str(name).lower()
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=(momentum, 0.999))
    return torch.optim.AdamW(groups, lr=lr, betas=(momentum, 0.999))


def _lr_at(step: int, total: int, base_lr: float, warmup_steps: int, lrf: float,
           warmup_bias_lr: float) -> float:
    """线性 warmup + 余弦退火（与 ultralytics 一致）。"""
    if step < warmup_steps:
        f = step / max(warmup_steps, 1)
        return max(warmup_bias_lr, base_lr * f) if warmup_bias_lr else base_lr * f
    f = (step - warmup_steps) / max(total - warmup_steps, 1)
    return lrf * base_lr + (base_lr - lrf * base_lr) * 0.5 * (1 + math.cos(math.pi * f))


def _save(model, path: Path, cfg: dict, epoch: int | None, best: float | None) -> None:
    """按 ultralytics 的 ckpt 结构存盘，这样 YOLO(path) / export_onnx.py 都能直接吃。"""
    import torch
    import ultralytics

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.float(),
            "train_args": {k: v for k, v in cfg.items() if not isinstance(v, dict)},
            "epoch": epoch,
            "best_fitness": best,
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "version": ultralytics.__version__,
        },
        path,
    )


# ---------------------------------------------------------------- 合成模式
class _Tee:
    """把 stdout 同时写进 run 目录的 train.log（逐行 flush，崩了也不丢最后几步）。"""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()

    def isatty(self) -> bool:
        return False


def _worker_init(_) -> None:
    """合成是单线程 numpy/PIL 的活：worker 里放开线程数只会和别的 worker 抢核（20 核上实测慢 2 倍）。"""
    import torch

    torch.set_num_threads(1)


def train_synth(cfg: dict, config_path: Path | None = None) -> None:
    import torch
    from torch.utils.data import DataLoader
    from ultralytics.utils.torch_utils import ModelEMA

    from src.detect.evaluate import error_summary, eval_files_model, eval_synth, real_eval_ready
    from src.detect.synth.dataset import IMGSZ, SynthPageDataset, collate

    if int(cfg.get("imgsz", IMGSZ)) != IMGSZ:
        raise SystemExit(f"imgsz 必须 {IMGSZ}（切块与推理共用这个值）")

    out = ROOT / str(cfg.get("out") or "train/detect")
    # 权重直接落在输出目录：README 的默认路径就是 train/detect/best.pt。
    wdir = out
    wdir.mkdir(parents=True, exist_ok=True)

    # 训练日志和权重一起写：同时写 stdout 和 out/train.log，追加写，续训不会覆盖。
    # （work/ 按约定可随时删，日志留在那里会丢）
    log_fh = (out / "train.log").open("a", encoding="utf-8")
    log_fh.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')} 新一次训练 =====\n")
    log_fh.flush()
    _prev_stdout = sys.stdout
    sys.stdout = _Tee(_prev_stdout, log_fh)
    if config_path is not None:
        print(f"[train] 配置 {config_path}")

    dev, note = _resolve_device(cfg.get("device"))
    if note:
        print(f"[train] {note}")
    print(f"[train] device {dev.type}")

    if cfg.get("xpu_patch") and dev.type == "xpu":
        from src.detect import ultralytics_xpu_patch

        ultralytics_xpu_patch.apply()

    seed = int(cfg.get("seed", 2026))
    model = _build_model(cfg, seed, out)
    model.to(dev).train()
    nc = int(model.model[-1].nc)
    print(f"[train] 模型参数 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
          f"（nc={nc}：{', '.join(model.names.values())}）")

    batch = int(cfg.get("batch", 16))
    epochs = int(cfg.get("epochs", 150))
    # 合成样本是现渲染的、无限，所以没有"数据集大小"：这里配的是 epoch 的长度（step 数）。
    steps = max(1, int(cfg.get("steps", 50)))
    ds = SynthPageDataset(
        steps * batch,
        seed=seed,
        native_ratio=float(cfg.get("native_ratio", 0.0)),
        render_scale=(float(cfg.get("render_scale_min", 0.6)),
                      float(cfg.get("render_scale_max", 2.0))),
        degrade_rounds=(int(cfg.get("degrade_rounds_min", 1)),
                        int(cfg.get("degrade_rounds_max", 3))),
        degrade_shrink=float(cfg.get("degrade_shrink", 0.45)),
        degrade_q=(int(cfg.get("degrade_q_min", 62)), int(cfg.get("degrade_q_max", 94))),
        p_empty_page=float(cfg.get("p_empty_page", 0.08)),
        p_scene=float(cfg.get("scene_p", 0.0) or 0.0),
        scene_names=tuple(cfg.get("scene_names") or ()),
        neg_slot_p=float(cfg.get("neg_slot_p", 0.15)),
        train=True,
    )
    workers = int(cfg.get("workers", 4))
    loader = DataLoader(
        ds, batch_size=batch, shuffle=True, num_workers=workers,
        collate_fn=collate, drop_last=True, persistent_workers=workers > 0,
        worker_init_fn=_worker_init if workers > 0 else None,
    )
    print(f"[train] 在线合成：{steps} step/epoch × {batch} = {len(ds)} 段/epoch；"
          f"imgsz {IMGSZ}；device {dev.type}")

    base_lr = float(cfg.get("lr", 0.002))
    lrf = float(cfg.get("lrf", 0.01))
    sched = str(cfg.get("sched", "cosine"))
    opt = _build_optimizer(model, base_lr, float(cfg.get("momentum", 0.937)),
                           float(cfg.get("weight_decay", 0.0005)),
                           str(cfg.get("optimizer", "AdamW")))
    total = steps * epochs
    warmup = int(steps * float(cfg.get("warmup_epochs", 3.0)))
    ema = ModelEMA(model)
    accumulate = max(round(float(cfg.get("nbs", 64)) / batch), 1)

    eval_every = int(cfg.get("every", 10))
    eval_pages = int(cfg.get("pages", 40))
    save_period = int(cfg.get("save_period", 5))
    best: tuple[float, float] = (-1.0, -1e9)      # (整体召回, -误检/图)
    stop = 0
    patience = int(cfg.get("patience", 40))

    # ---- 真实数据测试：开关 + 必须真的有标注才跑（real_eval: {enable, testset}）
    _rc = cfg["real_eval"]
    real_on = bool(_rc.get("enable"))
    real_dir = ROOT / str(_rc.get("testset") or "data/test")
    if not real_on:
        print("[train] 真实截图测试：未启用（real_eval.enable: false）")
    else:
        ok, why = real_eval_ready(real_dir)
        if ok:
            print(f"[train] 真实截图测试：已启用（{why}，目录 {real_dir.name}）")
        else:
            print(f"[train] 真实截图测试：已启用但无法运行：{why}")
            real_on = False
    real_every = eval_every      # 与合成验证同节奏

    for epoch in range(epochs):
        t0 = time.time()
        tot: dict[str, float] = {}
        nstep = 0
        for i, raw in enumerate(loader):
            step = epoch * steps + i
            lr = (base_lr if sched == "none" else _lr_at(
                step, total, base_lr, warmup, lrf, float(cfg.get("warmup_bias_lr", 0.0))))
            for g in opt.param_groups:
                g["lr"] = lr

            batch_d = {k: v.to(dev, non_blocking=True) for k, v in raw.items()}
            loss_vec, items = model.loss(batch_d)          # 已乘 batch（与 ultralytics 一致）
            loss = loss_vec.sum()
            loss.backward()
            if (i + 1) % accumulate == 0 or i == steps - 1:
                if float(cfg.get("clip_grad", 10.0)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["clip_grad"]))
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)

            # 分项名由损失函数给（yolo26n 是 box/cls/l1，没有 dfl）。items 已是每图均值，
            # 直接打；再除 batch 会把三项都缩小 16 倍（l1 本来就只有 1e-4 量级）。
            for k, v in items.items():
                tot[k] = tot.get(k, 0.0) + float(v)
            nstep += 1
            if i % 20 == 0 or i == steps - 1:
                parts = " ".join(f"{k}={float(v):.3g}" for k, v in items.items())
                print(f"  e{epoch} s{i:>4}/{steps} lr={lr:.5f} {parts}")

        parts = " ".join(f"{k}={v / max(nstep, 1):.3g}" for k, v in tot.items())
        print(f"epoch {epoch}: {parts}  用时 {time.time()-t0:.1f}s")

        if save_period > 0 and (epoch + 1) % save_period == 0:
            _save(ema.ema, wdir / f"epoch{epoch+1}.pt", cfg, epoch, best[0])
        _save(ema.ema, wdir / "last.pt", cfg, epoch, best[0])

        if eval_every and (epoch + 1) % eval_every == 0:
            res = eval_synth(ema.ema, eval_pages, dev, conf=float(cfg.get("conf", 0.8)),
                             iou=float(cfg.get("iou", 0.5)), seed=seed + 7,
                             p_scene=float(cfg.get("scene_p", 0.0) or 0.0),
                             render_scale=(float(cfg.get("render_scale_min", 0.6)),
                                           float(cfg.get("render_scale_max", 2.0))),
                             native_ratio=float(cfg.get("native_ratio", 0.0)),
                             degrade_rounds=(int(cfg.get("degrade_rounds_min", 1)),
                                             int(cfg.get("degrade_rounds_max", 3))),
                             degrade_shrink=float(cfg.get("degrade_shrink", 0.45)),
                             degrade_q=(int(cfg.get("degrade_q_min", 62)),
                                        int(cfg.get("degrade_q_max", 94))),
                             neg_slot_p=float(cfg.get("neg_slot_p", 0.15)),
                             log=None)
            print(f"  [验证] {res['images']} 页 recall={res['recall']:.4f} "
                  f"误检/图={res['false_per_image']} 分档={ {k: v['recall'] for k, v in res['by_size'].items()} }")
            if nc > 1:
                print("  [验证] 按类 " + "  ".join(
                    f"cls{c}={v['recall']:.4f}(n={v['n']},误检/图={v['false_per_image']})"
                    for c, v in res["by_class"].items()))

            # 真实截图（有标注才跑）：synth→real gap
            if real_on and real_every and (epoch + 1) % real_every == 0:
                rres = eval_files_model(ema.ema, real_dir,
                                        conf=float(cfg.get("conf", 0.8)),
                                        iou=float(cfg.get("iou", 0.5)),
                                        errors_path=out / "real_errors.jsonl",
                                        extra={"epoch": epoch})
                print(f"  [真实] {rres['images']} 页 recall={rres['recall']:.4f} "
                      f"误检/图={rres['false_per_image']} 框/图={rres['det_per_image']} "
                      f"分档={ {k: v['recall'] for k, v in rres['by_size'].items()} }")
                if len(rres["by_class"]) > 1:
                    print("  [真实] 按类 " + "  ".join(
                        f"cls{c}={v['recall']:.4f}(n={v['n']},误检/图={v['false_per_image']})"
                        for c, v in rres["by_class"].items()))
                err_path = out / "real_errors.jsonl"
                print(f"         {error_summary(rres['errors']) or '无漏检/误检'}")
                if "containers" in rres:
                    cc_ = rres["containers"]
                    print(f"  [真实] 容器一致性：{cc_['n']} 个容器，其中 {cc_['ok4'] * 100:.0f}% 恰好含 4 格，"
                          f"格子被容器覆盖 {cc_['cells_covered'] * 100:.0f}%")
                # 每页最多挑 2 条，避免前 10 条全挤在同一张图上；完整明细在 jsonl
                shown: dict[str, int] = {}
                for e in rres["errors"]:
                    if shown.get(e["page"], 0) >= 2:
                        continue
                    shown[e["page"]] = shown.get(e["page"], 0) + 1
                    print(f"           {e['kind']:<5} {e['page']} cls{e['cls']} "
                          f"size={e['size'][0]:.0f}x{e['size'][1]:.0f} box={e['box']}")
                    if sum(shown.values()) >= 10:
                        break
                rest = len(rres["errors"]) - sum(shown.values())
                if rest > 0:
                    print(f"           …其余 {rest} 条见 {err_path.relative_to(ROOT)}")
                with (out / "real_eval.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"epoch": epoch,
                                         "synth_recall": res["recall"],
                                         "synth_fpi": res["false_per_image"],
                                         "real": {k: v for k, v in rres.items()
                                                  if k != "errors"}},
                                        ensure_ascii=False) + "\n")

            ema.ema.train()
            # 选点用 (整体召回, -误检/图)：召回先贴顶，之后只有误检还能分高低。
            # 只按召回选会把 best.pt 钉在"第一个 1.000 的 epoch"（往往还没退火完）。
            fitness = (res["recall"], -res["false_per_image"])
            if fitness > best:
                best = fitness
                _save(ema.ema, wdir / "best.pt", cfg, epoch, best[0])
                print(f"  [验证] 新最优（recall={fitness[0]:.4f} 误检/图={-fitness[1]:.2f}），已存 best.pt")
                stop = 0
            else:
                stop += 1
                if stop >= patience:
                    print("[train] 早停")
                    break

    print(f"[train] 完成：{out}")
    sys.stdout = _prev_stdout          # 恢复正常 stdout 后关文件，避免尾部日志丢失
    log_fh.close()


def main() -> None:
    args = _parse_args()
    overrides = {k: getattr(args, k) for k in vars(args)
                 if k != "config" and not k.startswith("_")}
    cfg = _load_config(args.config, overrides)
    train_synth(cfg, args.config)      # 配置路径交给 train_synth 打印，才能进 run 目录的日志


if __name__ == "__main__":
    main()
