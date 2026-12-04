"""导出 ONNX 供网页侧消费。

接口：

    输入  images   float32 [1,3,640,640]   RGB, /255, NCHW
    输出  output0  float32 [1,4+C,8400]    cx,cy,w,h + 各类分数（无 objectness）

内部权重 fp16（9.4MB → 5.0MB），输入输出仍是 float32，网页侧不用改。代价是轮廓小
（30px 上下）的格子分数会往下飘一点，conf 卡在 0.8 附近时可能漏几个。

输出写到 `out/`（与分类侧同一个输出目录）：`detect.onnx`。

用法
----
    python scripts/export.py --output out                       # 统一入口（推荐）
    python src/detect/export_onnx.py --weights train/detect/best.pt --out out
"""
from __future__ import annotations

import argparse
import contextlib
import io
import logging
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "out"      # 与分类侧共用的输出目录（网页侧只取这一处）
DEFAULT_WEIGHTS = ROOT / "train" / "detect" / "best.pt"
OPSET = 17
IMG_SIZE = 640


def _to_fp16(path: Path) -> None:
    """就地转 fp16，IO 保持 float32（网页侧照旧喂 float32 图）。"""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(path))
    onnx.save(convert_float_to_float16(model, keep_io_types=True), str(path))


def export_detector(weights: Path | str, out_dir: Path, *, imgsz: int = IMG_SIZE,
                    opset: int = OPSET, dynamic: bool = False) -> Path:
    """导出检测 ONNX 到 `out_dir/detect.onnx`（内部 fp16，IO float32）。"""
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[detect] 加载权重并导出 ONNX")
    model = YOLO(str(weights))
    # ultralytics 自己的导出日志（结构表、opset、onnxslim）与结果无关，这里收起；出错照旧抛出
    logger = logging.getLogger("ultralytics")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exported = model.export(
                format="onnx",
                imgsz=imgsz,
                opset=opset,
                simplify=True,
                dynamic=dynamic,
                # 不传 nms：
                #   YOLO26 双头里，默认导出走 one-to-many 头 → (1, 4+nc, 8400)，
                #   与 YOLO 系列的 [1,4+C,8400] 同构（无 objectness，cx,cy,w,h 在前），NMS 在 JS 侧自己做。
                #   若传 nms=False 会得到 one-to-one 无 NMS 头 → (1,300,6)，接口不符。
            )
    finally:
        logger.setLevel(level)

    dst = out_dir / "detect.onnx"
    shutil.copy2(Path(exported), dst)
    _to_fp16(dst)
    print(f"   已简化并转 fp16：{dst.name}  {dst.stat().st_size / 2**20:.1f}MB")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="导出检测 ONNX")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=IMG_SIZE)
    ap.add_argument("--opset", type=int, default=OPSET)
    ap.add_argument("--dynamic", action="store_true", help="动态 batch（网页不需要，默认关）")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    export_detector(args.weights, args.out, imgsz=args.imgsz, opset=args.opset,
                    dynamic=args.dynamic)


if __name__ == "__main__":
    main()
