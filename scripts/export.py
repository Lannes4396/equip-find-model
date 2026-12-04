#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产出 `out/` 下的全部文件：检测 ONNX、分类 ONNX、库向量。

    python scripts/export.py                    # 三样都做
    python scripts/export.py --detect           # 只导 detect.onnx
    python scripts/export.py --classify         # 只导 classify.onnx
    python scripts/export.py --bin              # 只导库；classify.onnx 缺失或与权重不一致时先重导

输出（`--output` 目录下）：
    detect.onnx
        检测接口 [1,3,640,640] -> [1,4+C,8400]（RGB、/255、无 objectness；C 为类别数），内部 fp16
    classify.onnx
        分类接口 [N,3,256,256] -> [N,512]（已 L2，动态 batch）
    embedded.bin
        全部类的库向量（装备 + 空槽 -1 + 非装备槽 -2），由 `classify.onnx` 算，与它同代；
        bin 头里写着 `onnx_sha256` 与每行的 index，部署时 bin 与 onnx 分开上传，
        靠这个字段核对两者是不是同一次导出的
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classify.config import train_weights                                   # noqa: E402
from src.classify.export import (EMBED_DIM, build_library, export_onnx,  # noqa: E402
                                 file_sha, fold, lineage, load_model,
                                 onnx_encoder, read_metadata)

DETECT_W = train_weights("detect")
CLASSIFY_W = train_weights("classify")


def export_classifier(ckpt: Path, out_dir: Path) -> Path:
    """分类：折叠 → 导 ONNX（带来源信息）。输出 `out_dir/classify.onnx`。"""
    from src.classify.eval import protocol, protocol_hash

    print("[classify] 1) 加载权重")
    model = load_model(ckpt, dev="cpu")
    print(f"   参数 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    print("[classify] 2) 结构重参数化")
    folded = fold(model)

    proto = protocol()
    meta = lineage(ckpt)
    meta["protocol_hash"] = protocol_hash(proto)

    onnx_path = Path(out_dir) / "classify.onnx"
    export_onnx(folded, onnx_path, metadata=meta)
    print(f"[classify] 3) {onnx_path}  {onnx_path.stat().st_size / 2**20:.1f}MB  "
          f"sha {file_sha(onnx_path)}")
    return onnx_path


def build_bank(onnx_path: Path, out_dir: Path) -> None:
    """用 `classify.onnx` 算库向量：embedded.bin（头部带 onnx sha 与每行的 index）。"""
    print("[bin] 用 classify.onnx 建库")
    encode = onnx_encoder(onnx_path)
    # 头部取自 onnx 自己的 metadata：bin 描述的就是这一个 onnx，不从 ckpt 侧重算
    meta = read_metadata(onnx_path)
    head = {"onnx_sha256": file_sha(onnx_path, 64),
            "onnx_created": meta.get("created"),
            "bin_created": time.strftime("%Y-%m-%d %H:%M:%S"),
            **{k: meta.get(k) for k in ("ckpt", "ckpt_sha", "ckpt_epoch",
                                        "cfg_sha", "split_sha", "protocol_hash")}}
    n = build_library(encode, out_dir / "embedded.bin", header=head)
    print(f"   onnx sha256 {head['onnx_sha256']}")
    print(f"   {n} 行 × {EMBED_DIM} 维 → embedded.bin")


def ensure_classifier(ckpt: Path, out_dir: Path) -> Path:
    """只导库时用它拿 onnx：已有且与当前权重对得上就复用，否则先导一遍。"""
    onnx_path = Path(out_dir) / "classify.onnx"
    if onnx_path.exists():
        got = read_metadata(onnx_path).get("ckpt_sha")
        if got == file_sha(ckpt):
            print(f"[classify] 复用 {onnx_path.name}（ckpt {got}）")
            return onnx_path
        print(f"[classify] {onnx_path.name} 与当前权重不一致，重新导出")
    return export_classifier(ckpt, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="产出 out/ 下的检测 ONNX / 分类 ONNX / 库向量")
    ap.add_argument("--output", "-o", type=Path, default=ROOT / "out",
                    help="输出目录（默认 %(default)s）")
    ap.add_argument("-D", "--detectModel", type=Path, default=DETECT_W,
                    help="检测权重（默认 %(default)s）")
    ap.add_argument("-C", "--classifyModel", type=Path, default=CLASSIFY_W,
                    help="分类权重（默认 %(default)s）")
    ap.add_argument("--detect", action="store_true", help="只导检测 ONNX")
    ap.add_argument("--classify", action="store_true", help="只导分类 ONNX")
    ap.add_argument("--bin", action="store_true", help="只导库向量（classify.onnx 缺失或不一致时先重导）")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    only = args.detect or args.classify or args.bin
    want_detect = args.detect or not only
    want_classify = args.classify or not only
    want_bin = args.bin or not only

    if want_detect:
        if not args.detectModel.exists():
            raise SystemExit(f"找不到检测权重 {args.detectModel}（-D 指定）")
        from src.detect.export_onnx import export_detector

        export_detector(args.detectModel, out)

    ckpt = Path(args.classifyModel)
    if want_classify or want_bin:
        if not ckpt.exists():
            raise SystemExit(f"找不到分类权重 {ckpt}（-C 指定）")

    onnx_path = export_classifier(ckpt, out) if want_classify else (
        ensure_classifier(ckpt, out) if want_bin else None)

    if want_bin:
        build_bank(onnx_path, out)

    print(f"\n完成：{out}")


if __name__ == "__main__":
    main()
