"""导出：ONNX 图像编码器 + 库向量。

ONNX opset 17，导出前必须 eval + reparameterize_model。

`scripts/export.py` 一次写到 `out/`：
    classify.onnx            输入 (N,3,256,256) float32 RGB [0,1]，输出 (N,512) 已 L2 归一化
                             内部权重 fp16（IO 仍是 float32），体积 12.6MB → 6.3MB，
                             嵌入与 fp32 的差在 1e-5 级，检索结果不变
    embedded.bin             全部类的库向量（装备 + 空槽 -1 + 非装备槽 -2），
                             float16 小端，行主序 [N,512]，自带头部

  - 库向量由导出后的 `classify.onnx` 算（`onnx_encoder`），不经过 torch，这两个文件才严格一致；
  - 第 i 行是哪个类写在 bin 头部的 `indices[i]` 里（index < 0 即非装备），部署侧只靠它查类别；
  - `embedded.bin` 头里还写着 `onnx_sha256` 与行数/维度：部署时把 bin 和 onnx 分别上传，靠这一个
    字段核对两者是不是同一次导出的，不需要额外的清单文件。

`embedded.bin` 布局（小端）：

    0   magic        4 字节  b"EQB1"
    4   header_len   uint32  头部 JSON 的字节数（已补齐到 4 的倍数）
    8   header       JSON    rows / dim / indices / dtype / onnx_sha256 / onnx_created / ckpt_sha / …
    8+len  data       float16  rows×dim 行主序

"""
from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from src.classify.config import cfg_hash, section as _section
from src.classify.eval import bg_pool, gallery_samples, load_samples, protocol, render_library
from src.classify.model import EMBED_DIM, EquipEncoder

ROOT = Path(__file__).resolve().parents[2]
# 导出参数取自 configs/classify.yaml 的 export 段
OPSET = int(_section("export").get("opset", 17))
BANK_MAGIC = b"EQB1"               # embedded.bin 头：magic + uint32 头长 + JSON 头
BANK_DTYPE = np.dtype("<f2")       # 库向量按 fp16 存：体积减半，行自余弦 0.9999999


def file_sha(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def ckpt_meta(ckpt: Path | str | None) -> dict:
    """从 checkpoint 里取出训练侧写下的来源（老权重没有 meta，返回占位）。"""
    if not ckpt:
        return {"ckpt_sha": "none", "ckpt_meta": None}
    try:
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        meta = state.get("meta") or {}
        return {"ckpt_sha": file_sha(Path(ckpt)), "ckpt_meta": meta}
    except Exception:
        return {"ckpt_sha": file_sha(Path(ckpt)), "ckpt_meta": None}


def lineage(ckpt: Path | str | None) -> dict:
    """导出文件的来源信息：ckpt 内容 sha + 配置/划分/设置 hash。写进 ONNX metadata 与 bin 头。"""
    cm = ckpt_meta(ckpt)
    proto = protocol()
    shown = "none"
    if ckpt:
        try:                                   # 仓库内路径按相对路径记，别把本机目录写进导出文件
            shown = Path(ckpt).resolve().relative_to(ROOT).as_posix()
        except Exception:
            shown = Path(ckpt).name
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt": shown,
        "ckpt_sha": cm["ckpt_sha"],
        "ckpt_epoch": (cm["ckpt_meta"] or {}).get("epoch"),
        "cfg_sha": cfg_hash(),
        "split_sha": proto["split_sha"],
        "protocol_hash": None,          # 由调用方补（依赖 eval 的 protocol_hash）
        "embed_dim": EMBED_DIM,
        "opset": OPSET,
    }


def load_model(ckpt: Path | str | None, dev="cpu") -> EquipEncoder:
    """加载权重并切 eval。ckpt 为 None 时只用预训练（导出前先验证流程用）。

    骨干以 **ckpt 里记的 arch 为准**，不看当前配置：否则换过 `model.arch` 之后再导旧权重，
    会静默地往错的网络里灌 state_dict。
    """
    arch = None
    head_norm = None
    if ckpt:
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        arch = state.get("arch")
        head_norm = state.get("head_norm")
        if head_norm is None:
            # 老 ckpt 没记 head_norm：直接从权重里认（有 proj_norm.* 就是带 LN 的）
            head_norm = any(k.startswith("proj_norm.") for k in state["model"])
        model = EquipEncoder(pretrained=False, arch=arch, head_norm=head_norm)
        model.load_state_dict(state["model"])
    else:
        model = EquipEncoder(pretrained=True, arch=arch, head_norm=head_norm)
    return model.to(dev).eval()


def fold(model: EquipEncoder) -> torch.nn.Module:
    """结构重参数化：把训练期的多分支折成单分支，推理更快且可导出。

    deepcopy 之后对所有带 `.reparameterize()` 的模块调用它。timm 的 fastvit 这类能直接折；
    mobilenetv4 没有可折模块，就是原样副本，行为不变。
    """
    import copy

    folded = copy.deepcopy(model)
    for module in folded.modules():
        fn = getattr(module, "reparameterize", None)
        if callable(fn):
            fn()
    return folded.to(next(model.parameters()).device).eval()


def _to_fp16(path: Path) -> None:
    """就地转 fp16，IO 保持 float32（网页侧照旧喂 float32 图）。"""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(path))
    onnx.save(convert_float_to_float16(model, keep_io_types=True), str(path))


def export_onnx(module: torch.nn.Module, path: Path, dynamic_batch: bool = True,
                metadata: dict | None = None) -> None:
    """导出 fp16 ONNX 并写入 metadata_props（来源信息）；metadata 为 None 时不写。

    占位输入用 `rand`（[0,1] 真输入域），不用 `randn`：模型只见过 [0,1] 的图，
    域外输入会让某些层出现大幅值，fp32 精度问题会被放大成假的"不一致"。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, 256, 256)
    torch.onnx.export(
        module,
        dummy,
        str(path),
        opset_version=OPSET,
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes=({"image": {0: "batch"}, "embedding": {0: "batch"}}
                      if dynamic_batch else None),
        do_constant_folding=True,
        dynamo=False,
    )
    _to_fp16(path)
    if metadata:
        _write_metadata(path, metadata)


def _write_metadata(path: Path, metadata: dict) -> None:
    """把来源写进 ONNX 的 metadata_props（onnx 包已随 onnxruntime 装好）。"""
    import onnx

    model = onnx.load(str(path))
    keep = {k: ("" if v is None else str(v)) for k, v in metadata.items()}
    existing = {p.key for p in model.metadata_props}
    for k, v in keep.items():
        if k in existing:
            for p in model.metadata_props:
                if p.key == k:
                    p.value = v
        else:
            entry = model.metadata_props.add()
            entry.key, entry.value = k, v
    onnx.save(model, str(path))


def read_metadata(path: Path) -> dict:
    """读回 ONNX metadata_props（核对来源用）。"""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return {p.key: p.value for p in model.metadata_props}


def onnx_encoder(onnx_path: Path | str):
    """用 onnxruntime 跑 `classify.onnx`：numpy (N,3,256,256) float32 -> (N,512) float32。

    库向量必须由导出的 onnx 算：torch 与 onnx 的前向有 1e-7 级差异，没必要留在库里。
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    def encode(x: np.ndarray) -> np.ndarray:
        y = sess.run([out_name], {in_name: np.asarray(x, dtype=np.float32)})[0]
        return np.asarray(y, dtype=np.float32)

    return encode


def write_bank(mat: np.ndarray, path: Path, header: dict) -> None:
    """写 embedded.bin：magic + 头长度(uint32) + JSON 头（补齐 4 字节）+ float16 矩阵。"""
    head = {**header, "rows": int(mat.shape[0]), "dim": int(mat.shape[1]),
            "dtype": "float16", "byteorder": "little", "layout": "row-major"}
    idx = head.get("indices")
    if idx is not None and (len(idx) != head["rows"] or len(set(idx)) != len(idx)):
        raise SystemExit(f"indices 与矩阵行数对不上（{len(idx)} vs {head['rows']}）或有重复")
    raw = json.dumps(head, ensure_ascii=False, sort_keys=True).encode("utf-8")
    raw += b" " * ((-len(raw)) % 4)
    with Path(path).open("wb") as fh:
        fh.write(BANK_MAGIC)
        fh.write(struct.pack("<I", len(raw)))
        fh.write(raw)
        fh.write(np.ascontiguousarray(mat, dtype=BANK_DTYPE).tobytes())


def read_bank(path: Path) -> tuple[dict, np.ndarray]:
    """读 embedded.bin，返回 (头, float32 矩阵)。"""
    raw = Path(path).read_bytes()
    if raw[:4] != BANK_MAGIC:
        raise SystemExit(f"{path} 不是库文件（开头是 {raw[:4]!r}）")
    (n,) = struct.unpack("<I", raw[4:8])
    header = json.loads(raw[8:8 + n].decode("utf-8"))
    dt = {"float16": "<f2", "float32": "<f4"}.get(header.get("dtype", "float16"))
    if dt is None:
        raise SystemExit(f"{path} 头里的 dtype 不认识：{header.get('dtype')!r}")
    mat = np.frombuffer(raw[8 + n:], dtype=np.dtype(dt)).reshape(header["rows"], header["dim"])
    return header, mat.astype(np.float32)


def build_library(encode, out_bin: Path, batch: int = 16,
                  log=print, header: dict | None = None) -> int:
    """用 encode 现算全量库向量，写 embedded.bin（带头部）。

    encode: 一批 (N,3,256,256) float32 -> (N,512) float32。
    header: 写进 bin 头部的来源信息，至少要带 onnx_sha256，部署时靠它核对 bin 与 onnx。
            每行的图鉴 id 由本函数写进头部的 `indices`（装备为正 index，空槽 -1、非装备槽 -2），
            读的人不必再靠行号对齐任何清单。
    """
    samples = gallery_samples()
    bgs = bg_pool()

    log(f"  库：{len(samples)} 类，按验证用的设置渲染（图标 + 真实 rarity 背景 / 整格图案，一次缩放）")

    rows: list[np.ndarray] = []
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        x = np.stack([render_library(s, bgs) for s in chunk])
        rows.append(encode(x))

    mat = np.concatenate(rows).astype(np.float32)
    assert mat.shape == (len(samples), EMBED_DIM), mat.shape
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"库向量未归一化：{norms.min()}~{norms.max()}"

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    write_bank(mat, out_bin, {**dict(header or {}), "indices": [int(s["index"]) for s in samples]})
    return len(samples)
