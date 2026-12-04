"""分类训练入口：合成数据在线做数据增强，ArcFace + SupCon，按 batch 个类 × 2 视图组 batch。

  - 每步取 batch 个类，每类固定 2 个视图（张量 batch = batch × 2）
  - 损失 = ArcFace + supcon_w × SupCon
  - 硬负样本（HARD_PAIRS）显式塞进同一 batch
  - 每若干 epoch 用训练集自身类别，跑「清晰图像 + 增强查询」验证
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.classify import untrained                            # noqa: E402
from src.classify.config import (cfg_hash, describe as _cfg_desc, device as _device,  # noqa: E402
                                 pick_device, section as _section, train_dir)
from src.classify.dataset import SPLIT_PATH, USE_SPLIT, build_datasets, SIZE     # noqa: E402
from src.classify.eval import (calibration_tensors, evaluate,                     # noqa: E402
                               format_real_report, format_report, load_real_cells,
                               load_samples, protocol,
                               real_cells_ready as _real_cells_ready, eval_real_cells)
from src.classify.model import (EMBED_DIM, EMA, ArcFace, EquipEncoder,          # noqa: E402
                                recalibrate_bn, set_bn_eval, supcon_loss)

OUT = train_dir("classify")       # configs/classify.yaml 的 train.out
OUT.mkdir(parents=True, exist_ok=True)

HARD_PAIRS = [(161, 6), (102, 103), (152, 153), (153, 154), (60, 207)]
K = 2                       # 每类视图数（正样本对）：SupCon 靠它，固定 2


def git_rev() -> str:
    """当前 commit（读 .git 而不是调 git，避免起子进程）。"""
    try:
        head = (ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = ROOT / ".git" / head[5:].strip()
            return ref.read_text(encoding="utf-8").strip()[:12]
        return head[:12]
    except Exception:
        return "unknown"


def split_sha() -> str:
    return hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()[:12] if SPLIT_PATH.exists() else "missing"


class RunLog:
    """结构化指标：metrics.jsonl（一行一条，epoch 级）+ run_meta.json（一次性）。"""

    def __init__(self, out: Path, meta: dict):
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        # 同一个 out 目录重复实验会覆盖 last.pt，所以按时间戳另存一份 meta 副本
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.meta_path = out / "run_meta.json"
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                             default=str), encoding="utf-8")
        (out / f"run_meta_{stamp}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        self.jsonl = out / "metrics.jsonl"
        self.stamp = stamp

    def write(self, row: dict) -> None:
        row = {"run": self.stamp, **row}
        with self.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


class WithIds:
    """包装数据集，暴露 classes 与样本 id 列表，支持按 class 组 batch。"""

    def __init__(self, ds):
        self.ds = ds
        self.samples_ids = [s["index"] for s in ds.samples]
        self.classes = sorted(set(self.samples_ids))

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, key):
        return self.ds[key]              # key 可以是 (行号, 视图号)：同一类的两个视图


def collate(batch):
    xs = torch.from_numpy(np.stack([b[0] for b in batch]))
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return xs, ys


def main() -> None:
    cfg = _section("train")
    print(f"config: {_cfg_desc()}")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=cfg.get("epochs", 2),
                    help="epoch 数（默认 %(default)s）")
    ap.add_argument("--steps", type=int, default=cfg.get("steps", 30),
                    help="每 epoch 的 step 数（默认 %(default)s）")
    # batch = 每步取多少种类别的图；每类固定 K 个视图，实际张量是 batch × K
    ap.add_argument("--batch", type=int, default=cfg.get("batch", 32),
                    help=f"每步取多少种类别的图（每类 {K} 个视图，默认 %(default)s）")
    ap.add_argument("--lr", type=float, default=cfg.get("lr", 3e-4),
                    help="投影头学习率，主干为其 1/10（默认 %(default)s）")
    ap.add_argument("--m", type=float, default=cfg.get("arc_margin", 0.2),
                    help="ArcFace margin（默认 %(default)s）")
    ap.add_argument("--s", type=float, default=cfg.get("arc_scale", 30.0),
                    help="ArcFace 尺度 s（默认 %(default)s）")
    ap.add_argument("--supcon-w", type=float, default=cfg.get("supcon_w", 0.5),
                    help="SupCon 权重（默认 %(default)s）")
    ap.add_argument("--tau", type=float, default=cfg.get("supcon_tau", 0.07),
                    help="SupCon 温度 τ（默认 %(default)s）")
    ap.add_argument("--wd", type=float, default=cfg.get("weight_decay", 1e-4),
                    help="AdamW weight_decay（默认 %(default)s）")
    ap.add_argument("--lrf", type=float, default=float(cfg.get("lrf", 0.05)),
                    help="余弦退火的终点 = lr × lrf，默认 %(default)s")
    ap.add_argument("--sched", default=str(cfg.get("sched", "cosine")),
                    choices=["none", "cosine"],
                    help="学习率调度：none = 固定 lr / cosine = 按 epoch 余弦退火到 5%% lr")
    ap.add_argument("--clip", type=float, default=float(cfg.get("clip_grad", 0.0)),
                    help="梯度范数裁剪（0 = 不裁）")
    ap.add_argument("--device", default=_device())
    ap.add_argument("--eval-every", type=int, default=_section("eval").get("every", 1),
                    help="每 N 个 epoch 在验证集上评一次，0 关闭")
    ap.add_argument("--eval-limit", type=int, default=_section("eval").get("limit", 0),
                    help="验证只用前 N 类（调试用）")
    ap.add_argument("--freeze-bn", dest="freeze_bn", action="store_true",
                    default=bool(cfg.get("freeze_bn", False)),
                    help="训练时冻结 BN 统计量（仅作对照）")
    ap.add_argument("--no-freeze-bn", dest="freeze_bn", action="store_false",
                    help="允许训练数据更新 BN 统计量（默认）")
    ap.add_argument("--bn-calib", dest="bn_calib", action="store_true",
                    default=bool(cfg.get("bn_calib", False)),
                    help="验证前在部署域重估 BN 统计量")
    ap.add_argument("--unfreeze", default=str(cfg.get("unfreeze", "all")),
                    choices=["none", "all"],
                    help="none = 骨干全冻（导出等于预训练权重，只作对照）/ all = 全开（默认）。"
                         "timm 骨干没有 stage 分组，没有中间档")
    ap.add_argument("--head-norm", dest="head_norm", action="store_true",
                    default=bool(_section("model").get("head_norm", False)),
                    help="投影层前先做 LayerNorm")
    ap.add_argument("--no-head-norm", dest="head_norm", action="store_false",
                    help="投影层前不做 LayerNorm")
    ap.add_argument("--arch", default=str(_section("model").get("arch", "mobilenetv4_conv_small")),
                    help="timm 骨干名，默认 %(default)s")
    ap.add_argument("--trunk-lr", type=float, default=float(cfg.get("trunk_lr", 1e-5)),
                    help="主干学习率，默认 %(default)s")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="输出目录（默认 %(default)s）；换目录跑实验不会覆盖已有文件")
    ap.add_argument("--seed", type=int, default=int(cfg.get("seed", 0)),
                    help="随机初始化用的种子（init: random 时生效），默认 %(default)s")
    ap.add_argument("--init", default=str(_section("model").get("init", "pretrained")),
                    help="pretrained = 官方预训练起点 / random = 按 seed 随机初始化 / "
                         "last = 接着 <out>/last.pt / 其它值 = 续训该 ckpt 路径")
    ap.add_argument("--ema-decay", type=float, default=float(cfg.get("ema_decay", 0.0)),
                    help="参数滑动平均的衰减系数；0 = 关（默认）")
    args = ap.parse_args()

    bs = int(args.batch)
    if bs < 1:
        raise SystemExit(f"batch 必须 ≥ 1，现在是 {bs}")
    P = bs
    print(f"batch：{P} 类 × {K} 视图 = {P * K} 张/步")

    dev, note = pick_device(args.device)
    if note:
        print(f"  [device] {note}")
    print(f"device: {dev}")

    tr_ds, va_ds = build_datasets()
    train = WithIds(tr_ds)
    val = WithIds(va_ds)
    print(f"train classes {len(train.classes)}  samples {len(train)}")
    print(f"val   classes {len(val.classes)}  samples {len(val)}")
    if not USE_SPLIT:
        print("全量训练（data.use_split=false）：所有类都进训练集，没有留出类；"
              "下面的验证/真实集数字只反映拟合，不用来选点，取最后一轮")

    # 类别到全局 index 的映射（ArcFace 输出维度）
    all_ids = sorted({*train.samples_ids, *val.samples_ids})
    id2cls = {i: k for k, i in enumerate(all_ids)}
    num_classes = len(all_ids)

    # ---- 初始化来源：`model.init` 一个值决定（见 configs/classify.yaml）
    start_epoch = 0
    resume_state = None
    resume_path: Path | None = None
    init = str(args.init or "pretrained").strip()
    if init == "last":
        if (args.out / "last.pt").exists():
            resume_path = args.out / "last.pt"
        else:
            print(f"init: last，但 {args.out / 'last.pt'} 不存在，改用官方预训练权重，从第 0 轮开始")
    elif init not in ("pretrained", "random"):
        resume_path = Path(init)
        if not resume_path.exists():
            raise SystemExit(f"init 指向的权重不存在：{init}")

    if resume_path is not None:
        resume_state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if resume_state.get("id2cls"):
            id2cls = {int(k): int(v) for k, v in resume_state["id2cls"].items()}
            # 类别数变了（库里新加了类）：老映射保持原编号，新类接在末尾——
            # 已有行的含义不变，只有新行是冷启动
            for i in all_ids:
                if i not in id2cls:
                    id2cls[i] = len(id2cls)
            num_classes = len(id2cls)
        if resume_state.get("arch"):
            if args.arch != resume_state["arch"]:
                print(f"  续训：骨干以权重文件为准（{resume_state['arch']}），忽略 --arch {args.arch}")
            args.arch = resume_state["arch"]
        if resume_state.get("head_norm") is not None:
            args.head_norm = bool(resume_state["head_norm"])
        start_epoch = int(resume_state.get("epoch", -1)) + 1
        print(f"续训：{resume_path} 已完成 {start_epoch} 轮，目标 {args.epochs} 轮")

    # 验证集素材（由 eval.py 自己渲染，不复用训练数据集）
    val_samples = load_samples(str(_section("eval").get("split", "val")))
    if args.eval_limit:
        val_samples = val_samples[: args.eval_limit]

    # ---- 来源：开跑就把"我是谁"写进文件（ckpt / run_meta 里都带一份）
    proto = protocol(split=str(_section("eval").get("split", "val")),
                     n_query=len(val_samples))
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv[1:],
        "config_file": _cfg_desc(),
        "cfg_sha": cfg_hash(),
        "split_sha": split_sha(),
        "protocol_hash": None,          # 下面补齐（依赖 eval.protocol_hash）
        "git": git_rev(),
        "device": str(dev),
        "torch": str(torch.__version__),
        "arch": args.arch,
        "classes": {"train": len(train.classes), "val": len(val.classes),
                    "arcface": num_classes, "use_split": USE_SPLIT},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "protocol": proto,
    }
    from src.classify.eval import protocol_hash as _ph   # noqa: E402

    meta["protocol_hash"] = _ph(proto)
    # 归一化成纯 JSON 类型：checkpoint 里塞了非基础类型会让 torch.load(weights_only=True) 直接失败
    meta = json.loads(json.dumps(meta, ensure_ascii=False, default=str))
    run = RunLog(args.out, meta)
    print(f"来源：cfg {meta['cfg_sha']} / split {meta['split_sha']} / git {meta['git']}"
          f" / 设置 {meta['protocol_hash']} → {args.out}")

    # ---- 不训练：达标线 = 预训练视觉塔原样输出（同一设置），每个 eval 点判一次达标
    # 全量训练时验证类是训练过的，不训练没有意义，不算
    if USE_SPLIT:
        base = untrained.load_or_compute(dev, val_samples)
        print("  " + untrained.describe(base))
    else:
        base = {}
    # 三种来源：续训权重（马上被覆盖，不必下载预训练）／官方预训练／按 seed 随机初始化
    if resume_state is not None:
        model = EquipEncoder(pretrained=False, arch=args.arch,
                             head_norm=args.head_norm).to(dev)
        init_desc = f"续训（{resume_path.name}）"
    elif init == "random":
        torch.manual_seed(args.seed)          # 随机初始化必须可复现
        model = EquipEncoder(pretrained=False, arch=args.arch,
                             head_norm=args.head_norm).to(dev)
        init_desc = f"随机初始化（seed={args.seed}）"
    else:
        model = EquipEncoder(pretrained=True, arch=args.arch,
                             head_norm=args.head_norm).to(dev)
        init_desc = "官方预训练权重"
    head = ArcFace(EMBED_DIM, num_classes, s=args.s, m=args.m).to(dev)
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        if resume_state.get("head"):
            want, got = head.weight.shape[0], resume_state["head"]["weight"].shape[0]
            if want != got:
                print(f"  续训：ArcFace 头 {got} → {want} 类，跳过头权重（新类从零学）")
            else:
                head.load_state_dict(resume_state["head"])
        print(f"  续训：模型/头已复原（ArcFace {num_classes} 类）")
    print(f"骨干 {model.arch}：特征 {model.trunk_dim} 维 → 嵌入 {EMBED_DIM} 维"
          f"（{'恒等，无投影' if model.trunk_dim == EMBED_DIM else '带一层线性投影'}）"
          f"，{init_desc}")

    # ---- 哪些层可训
    # timm 骨干没有 stage 命名，只能整体开或整体冻。
    groups: dict[str, list] = {}
    if args.unfreeze != "none":
        groups["trunk"] = list(model.trunk.parameters())
    # 投影层（非 512 维骨干才存在）是从零训的新层，跟 ArcFace 头放在同一组：
    # 冻成随机矩阵时主干会去迁就那个随机映射。
    head_params = (list(model.proj_norm.parameters())
                   + list(model.proj.parameters()) + list(head.parameters()))

    trainable = [p for g in groups.values() for p in g] + head_params
    frozen = [p for p in model.parameters() if not any(p is q for q in trainable)]
    for p in frozen:
        p.requires_grad_(False)
    n_t = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
    print(f"可训 {n_t/1e6:.2f}M / 全部 {n_all/1e6:.2f}M（unfreeze={args.unfreeze}，"
          f"主干 lr={args.trunk_lr:g}，头 lr={args.lr:g}）")
    if not groups:
        print("  注意：主干全冻，导出后的编码器与预训练权重完全相同（训练只影响 ArcFace 头，"
              "训完即丢）——这种设置只能当对照。")

    def make_opt() -> torch.optim.Optimizer:
        """优化器工厂：非有限损失要退回时重建一份全新状态（Adam 的 m/v 一旦进 NaN 就洗不回来）。"""
        pg = [{"params": g, "lr": args.trunk_lr} for g in groups.values() if g]
        pg.append({"params": head_params, "lr": args.lr})
        return torch.optim.AdamW(pg, weight_decay=args.wd)

    def make_sched(o: torch.optim.Optimizer):
        if args.sched != "cosine":
            return None
        # 按 epoch 退火到 5% lr。短预算下固定 lr 就够，长预算（200 epoch 量级）
        # 里后半程仍然满 lr 会把投影头一直抖，这是唯一需要调度的情形。
        # 续训时用**剩余轮数**当 T_max（warm restart）：不假装接着旧曲线的位置，
        # 免得改过 --epochs 之后 lr 落在一个说不清的地方。
        span = max(1, args.epochs - start_epoch)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            o, T_max=span, eta_min=args.lr * args.lrf)

    opt = make_opt()
    if resume_state is not None and resume_state.get("optim"):
        try:
            opt.load_state_dict(resume_state["optim"])
            print("  续训：优化器状态已复原（Adam m/v）")
        except Exception as e:                          # 结构变了就重建优化器
            print(f"  续训：优化器状态没能复原（{type(e).__name__}），按新优化器继续")
    sched = make_sched(opt)
    if sched is not None:
        print(f"lr 调度：cosine，剩余 {max(1, args.epochs - start_epoch)} epoch 内 "
              f"{args.lr:g} → {args.lr * args.lrf:g}")

    pos = {c: i for i, c in enumerate(train.samples_ids)}
    hard = [(a, b) for a, b in HARD_PAIRS
            if a in train.classes and b in train.classes]
    print(f"hard pairs 可用: {len(hard)} / {len(HARD_PAIRS)}")

    # 验证集素材（由 eval.py 自己渲染，不复用训练数据集）
    if args.eval_every:
        print(f"验证：每 {args.eval_every} epoch 一次，{len(val_samples)} 类")

    # ---- 真实截图对比：配置里的开关 + 必须真的有标注结果才跑
    real_cfg = _section("real_eval")
    real_every = int(real_cfg.get("every", 0) or 0) or args.eval_every
    real_cells: list[dict] = []
    if bool(real_cfg.get("enable", False)):
        ready, why, ts_dir = _real_cells_ready()
        if ready:
            real_cells = load_real_cells(ts_dir)
            print(f"  [真实截图] 已启用：{why}，每 {real_every or '-'} epoch 对比一次"
                  f"（{ts_dir.name}）")
        else:
            print(f"  [真实截图] 已启用但无法运行：{why}")
    else:
        print("  [真实截图] 未启用（real_eval.enable=false）")

    best = {"epoch": -1, "B": {"top1": -1.0, "top5": 0.0}}
    rng = random.Random(0)
    nan_events = 0
    ema = EMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        print(f"参数滑动平均：decay {args.ema_decay:g}（验证与保存都用平均权重）")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        if args.freeze_bn or args.unfreeze != "all":
            # 冻结主干时必须连 BN 一起冻：BN 是 buffer 不是 parameter，
            # requires_grad_(False) 管不住它，running stats 照样会被训练图带着漂
            set_bn_eval(model)          # train() 会重新打开 BN，每轮都要压回去
        t0 = time.time()
        tot, tot_a, tot_c, n = 0.0, 0.0, 0.0, 0
        # 每 epoch 起点存一份可训参数副本：非有限损失会污染 Adam 的 m/v，
        # 退回 + 重建优化器才能救回这一轮。
        snap = [p.detach().clone() for p in trainable]
        crashed = False

        for step in range(args.steps):
            if step % 5 == 0 and hard:
                picked = list(rng.choice(hard))
                pool = [c for c in train.classes if c not in picked]
                picked += rng.sample(pool, max(0, P - len(picked)))
            else:
                picked = rng.sample(train.classes, P)

            # (行号, 视图号)：同一类的 K 个视图，icon_size=both 时一视图 512、一视图 131
            keys = [(pos[c], view) for c in picked for view in range(K)]
            xs, ys = collate([train[key] for key in keys])
            xs, ys = xs.to(dev), ys.to(dev)

            labels = torch.tensor([id2cls[int(y)] for y in ys], device=dev)

            z = model(xs)
            l_arc = head(z, labels)
            l_sup = supcon_loss(z, ys, tau=args.tau)
            loss = l_arc + args.supcon_w * l_sup

            if not torch.isfinite(loss):
                # 这一步的梯度已经不可用：退回 epoch 起点、重建优化器、弃掉本轮剩余 step
                crashed = True
                nan_events += 1
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p, s in zip(trainable, snap):
                        p.copy_(s)
                opt = make_opt()
                sched = make_sched(opt)
                print(f"  [NaN] epoch {epoch} step {step} 损失非有限：已退回本轮起点并重建优化器"
                      f"（累计 {nan_events} 次）")
                break

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], args.clip)
            opt.step()
            if ema is not None:
                ema.update(model)

            tot += loss.item(); tot_a += l_arc.item(); tot_c += l_sup.item(); n += 1
            if step % 10 == 0 or step == args.steps - 1:
                print(f"  e{epoch} s{step:>3}/{args.steps} "
                      f"loss={loss.item():.4f} arc={l_arc.item():.4f} sup={l_sup.item():.4f}")

        dt = time.time() - t0
        if crashed:
            run.write({"kind": "epoch+nan", "epoch": epoch, "sec": round(dt, 1),
                       "loss": None, "nan_events": nan_events})
            if nan_events >= 3:
                # 退回三次仍不收敛就中止，不再继续烧机器
                print(f"连续 {nan_events} 次非有限损失，训练中止；"
                      f"best.pt 仍是 epoch {best['epoch']}（B top-1 {best['B']['top1']:.4f}）")
                raise SystemExit(3)
            continue

        nan_events = 0          # 正常跑完一轮就清零计数：只对"连续"坍塌中止
        print(f"epoch {epoch}: mean loss={tot/n:.4f} arc={tot_a/n:.4f} "
              f"sup={tot_c/n:.4f}  用时 {dt:.1f}s")

        if sched is not None:
            sched.step()

        # 诊断：只判断"有没有在学"，不是判断依据（所用设置见 train_set_top1）
        acc = train_set_top1(model, train, dev, n_classes=min(50, len(train.classes)))
        print(f"  [诊断] 训练集 top-1 = {acc:.4f}（不作判断依据）")

        row = {"kind": "epoch", "epoch": epoch, "loss": round(tot / n, 4),
               "arc": round(tot_a / n, 4), "sup": round(tot_c / n, 4),
               "sec": round(dt, 1), "train_top1": round(acc, 4),
               "lr": round(opt.param_groups[-1]["lr"], 8)}

        # 判断依据：验证集的 A/B 两档检索 + 与不训练对比
        if args.eval_every and (epoch + 1) % args.eval_every == 0:
            if args.bn_calib:
                # 训练图的统计量会把 BN 拽到另一个域，验证前按部署域重估
                n_bn = recalibrate_bn(model, calibration_tensors(val_samples, n=64))
                print(f"  [BN] 重估 {n_bn} 层统计量")
            # 验证、存盘都用平均权重：指标对着存下来的量
            _backup = ema.copy_to(model) if ema is not None else None
            model.eval()                     # FastViT 含 BatchNorm，必须切 eval
            res = evaluate(model, val_samples, dev)
            print(format_report(res, f"  [验证集] epoch {epoch}"))
            print(untrained.format_compare(res, base))
            ok = untrained.reached(res, base)
            row.update({"kind": "epoch+val", "A": res["A"], "B": res["B"],
                        "neg": res["neg"],
                        "untrained_B": (base.get("untrained") or {}).get(
                            "B", {}).get("top1"),
                        "reached_untrained": ok})

            # 真实截图（有标注才跑）：与标注核对
            if real_cells and real_every and (epoch + 1) % real_every == 0:
                rr = eval_real_cells(model, real_cells, dev,
                                     errors_path=args.out / f"errors_real_ep{epoch:03d}.jsonl")
                print(format_real_report(rr))
                row.update({"real_n": rr["n"], "real_top1": rr["top1"],
                            "real_top5": rr["top5"]})
            # 全量训练时验证类是训练过的，不拿它选点
            if USE_SPLIT and res["B"]["top1"] > best["B"]["top1"] + 1e-12:
                best = {"epoch": epoch, "A": res["A"], "B": res["B"]}
                torch.save({"model": model.state_dict(), "id2cls": id2cls,
                            "embed_dim": EMBED_DIM, "arch": model.arch,
                            "head_norm": args.head_norm, "epoch": epoch,
                            "head": head.state_dict(),
                            "meta": {**meta, "best": best}},
                           args.out / "best.pt")
                print(f"  ↑ 新最优（B top-1 {res['B']['top1']:.4f}），已存 best.pt")
            # 每个验证点都落一份 last.pt：它就是 init: last 的入口（带 head 与优化器状态）。
            torch.save({"model": model.state_dict(), "id2cls": id2cls,
                        "embed_dim": EMBED_DIM, "arch": model.arch,
                        "head_norm": args.head_norm, "epoch": epoch,
                        "head": head.state_dict(), "optim": opt.state_dict(),
                        "meta": {**meta, "epoch": epoch, "best": best,
                                 "checkpointed": time.strftime("%Y-%m-%d %H:%M:%S")}},
                       args.out / "last.pt")
            if ema is not None:
                ema.restore(model, _backup)      # 验证完把训练权重换回来
            model.train()

        run.write(row)

    if args.bn_calib:
        # 保存前再校准一次：最后几个 epoch 可能没跑到验证
        recalibrate_bn(model, calibration_tensors(val_samples, n=64))

    if ema is not None:
        ema.copy_to(model)          # 存盘的是平均权重
    if not USE_SPLIT:               # 没有留出类可比较：存最后一轮
        best = {"epoch": args.epochs - 1, "full_data": True}
    ckpt = {"model": model.state_dict(), "id2cls": id2cls, "embed_dim": EMBED_DIM,
            "arch": model.arch, "head_norm": args.head_norm,
            "epoch": args.epochs - 1,
            "head": head.state_dict(),
            "optim": opt.state_dict(),
            "meta": {**meta, "epoch": args.epochs - 1, "best": best,
                     "ema_decay": args.ema_decay,
                     "finished": time.strftime("%Y-%m-%d %H:%M:%S")}}
    torch.save(ckpt, args.out / "last.pt")
    print(f"saved {args.out / 'last.pt'}")
    if not USE_SPLIT:
        torch.save(ckpt, args.out / "best.pt")
        print(f"saved {args.out / 'best.pt'}（全量训练：与 last.pt 相同）")
    print(f"指标：{run.jsonl}（结构化，一行一条）+ {run.meta_path}（来源信息）")
    print(f"要继续训练：--init last --out {args.out} --epochs <更大的轮数>")


@torch.no_grad()
def train_set_top1(model, ds, dev, n_classes: int = 50, seed: int = 0) -> float:
    """训练集自身类别的 top-1，只用来判断"有没有在学"。

    **与验证集用的设置不同**，数字不可当判断依据：
      - 库是清晰图（合成到 48px、不退化），背景同样是表内 rarity，但贴图走训练流程
        （原图缓存、一次缩放），不是"库图一次缩放到 256"
      - 查询走训练时的数据增强，用未播种的全局 RNG，同一份权重每次略有波动
      - 只算 top-1，没有 top-5，也没有 A/B 两档
    正式验证见 src/classify/eval.py。
    """
    model.eval()
    rng = random.Random(seed)
    classes = rng.sample(ds.classes, min(n_classes, len(ds.classes)))
    pos = {c: i for i, c in enumerate(ds.samples_ids)}

    # 库：临时关掉数据增强取清晰图
    bank = []
    orig = ds.ds.train
    ds.ds.train = False
    for c in classes:
        x, _ = ds[pos[c]]
        bank.append(x)
    ds.ds.train = orig

    # 查询：开回数据增强，即"清晰库 + 增强查询"
    qry, truth = [], []
    for c in classes:
        x, _ = ds[pos[c]]
        qry.append(x)
        truth.append(c)

    b = torch.from_numpy(np.stack(bank)).to(dev)
    q = torch.from_numpy(np.stack(qry)).to(dev)
    sim = model(q) @ model(b).t()          # 模型输出已是 L2 归一化
    pred = sim.argmax(1).cpu().numpy()
    hit = (np.array(classes)[pred] == np.array(truth)).mean()
    model.train()
    return float(hit)


if __name__ == "__main__":
    main()


