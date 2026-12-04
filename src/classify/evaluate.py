"""验证：在指定划分上算检索指标，并与不训练的结果对比。

用法：
    # 不训练（预训练权重，512 维）
    python src/classify/evaluate.py --untrained

    # 训好的权重
    python src/classify/evaluate.py --ckpt train/classify/last.pt

    # 先小规模试跑
    python src/classify/evaluate.py --untrained --limit 20

这些设置（split / seed / 贴图）默认取自 configs/classify.yaml，CLI 可覆盖。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch                                   # noqa: E402
import torch.nn.functional as F                # noqa: E402

from src.classify import untrained                          # noqa: E402
from src.classify.config import (describe as _cfg_desc, device as _device,  # noqa: E402
                                 pick_device, section as _section, train_dir)
from src.classify.eval import (eval_real_cells, evaluate, format_real_report,   # noqa: E402
                               format_report, load_real_cells, load_samples, protocol,
                               real_cells_ready)
from src.classify.model import EquipEncoder              # noqa: E402
from src.classify.export import ckpt_meta, load_model    # noqa: E402

_EV = _section("eval")


def report_real(encode, dev, title: str = "") -> dict:
    """在真实截图上评一遍（库由当前编码器现算）。

    额外按"这类装备在不在训练集里"拆两档，问的是两件事：
      seen   训练过的装备 → 真实格子：合成训练到底迁移得怎么样；
      unseen 没训过的装备 → 真实格子：开集泛化（线上"新装备只入库不重训"就是这个场景）。
    标注已人工核对过，但仍以“与标注一致”为准，不是绝对真值。
    """
    ready, why, ts_dir = real_cells_ready()
    if not ready:
        print(f"[真实截图] 无法运行：{why}")
        return {}
    cells = load_real_cells(ts_dir)
    err_path = train_dir("classify") / "errors_real.jsonl"
    rr = eval_real_cells(encode, cells, dev, log=print, errors_path=err_path)
    print()
    print(format_real_report(rr, title or "  [真实截图]"))
    split = json.loads((ROOT / "data" / "library" / "split.json").read_text(encoding="utf-8"))
    train_ids = set(split["train"])
    for tag, name in (("seen", "训练类（合成→真实）"), ("unseen", "验证类（开集）")):
        subset = [c for c in cells if (c["index"] in train_ids) == (tag == "seen")]
        if not subset:
            continue
        r = eval_real_cells(encode, subset, dev)
        print(f"    {name}: n={r['n']} 类={r['classes']} "
              f"top-1 {r['top1']:.4f}  top-5 {r['top5']:.4f}")
    return rr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="训练权重；不传且不带 --untrained 时报错")
    ap.add_argument("--untrained", action="store_true", help="用预训练视觉塔原样验证，不加载训练权重")
    ap.add_argument("--split", default=str(_EV.get("split", "val")), choices=["val", "train"])
    ap.add_argument("--limit", type=int, default=0, help="只验证前 N 类，调试用")
    ap.add_argument("--device", default=_device())
    ap.add_argument("--seed", type=int, default=int(_EV.get("seed", 0)))
    ap.add_argument("--no-compare", action="store_true", help="不跑与不训练的对比（省时间）")
    ap.add_argument("--real-cells", action="store_true",
                    help="在测试集（data/test，real_eval.testset）上加跑一遍，用 cells_gt.json 的标注")
    args = ap.parse_args()

    if not args.untrained and not args.ckpt:
        raise SystemExit("要么给 --ckpt，要么用 --untrained 跑不训练的结果")

    dev, note = pick_device(args.device)
    if note:
        print(f"[device] {note}")
    proto = protocol(split=args.split, seed=args.seed)
    print(f"device: {dev}")
    print(f"config: {_cfg_desc()}   配置 hash {proto['cfg_sha']}")
    print(f"设置: split={proto['split']} seed={proto['seed']} "
          f"候选库={proto['n_gallery']} 类 划分哈希={proto['split_sha']}")

    samples = load_samples(args.split)
    if args.limit:
        samples = samples[: args.limit]
    print(f"split={args.split}  类数={len(samples)}")

    if args.untrained:
        model = EquipEncoder(pretrained=True).to(dev).eval()

        # 不训练不接投影头：用骨干原始特征，避免随机初始化的 proj 污染
        def encode(x: torch.Tensor) -> torch.Tensor:
            return F.normalize(model.features(x), dim=-1)

        title = f"不训练（{model.arch} 骨干特征，未训练）"
    else:
        # 骨干以 ckpt 里记的 arch 为准，不看当前配置
        model = load_model(args.ckpt, dev=dev)

        def encode(x: torch.Tensor) -> torch.Tensor:
            return model(x)

        meta = ckpt_meta(args.ckpt).get("ckpt_meta") or {}
        title = f"权重 {args.ckpt}"
        if meta:
            print(f"权重来源: cfg {meta.get('cfg_sha')} / split {meta.get('split_sha')} / "
                  f"git {meta.get('git')} / epoch {meta.get('epoch')}")

    res = evaluate(encode, samples, dev, seed=args.seed)
    print()
    print(format_report(res, title))

    if not args.no_compare and not args.untrained:
        base = untrained.load_or_compute(dev, samples, log=lambda m: None)
        print(untrained.format_compare(res, base))
    elif args.untrained and not args.no_compare:
        base = untrained.load_or_compute(dev, samples, log=lambda m: None)
        z = (base or {}).get("untrained")
        if z:
            same = (abs(z["B"]["top1"] - res["B"]["top1"]) < 1e-6
                    and abs(z["A"]["top1"] - res["A"]["top1"]) < 1e-6)
            msg = ("一致 [OK]" if same
                   else "不一致 [MISMATCH]（设置变了，删 train/classify/untrained.json 重算）")
            print(f"  与缓存的不训练结果{msg}")

    if args.real_cells:
        report_real(encode, dev, title=f"  [真实截图] {'不训练' if args.untrained else args.ckpt}")


if __name__ == "__main__":
    main()

