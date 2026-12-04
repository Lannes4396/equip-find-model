"""计算检索指标

Latent Space 嵌入向量   真实 rarity 背景 + 图标，仅一次缩放到 256，不做数据增强
    查询A 增强图 + 随机背景
    查询B 增强图 + 真实 rarity 背景
    指标  每档 top-1 / top-5，并报去重后覆盖的类别数

查询A 的"随机背景"是**诊断**：训练与库都按表内 rarity 取背景，A 档刻意把背景换掉，
用来看编码器对背景的依赖有多强，不代表真实输入分布。

这里不复用数据集类：训练流程是"合成后立即随机退化"，验证要求库图是清晰图。
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.classify.config import cfg_hash, section as _section
from src.classify.dataset import (CELL, NON_EQUIP_SAMPLES, SPLIT_PATH, composite,
                                  degrade, degrade_params, gallery_samples,
                                  icon_candidates, library_samples,
                                  load_cell_icon, reframe, slot_cell, to_tensor,
                                  ui_overlay, P_REFRAME as D_P_REFRAME)

ROOT = Path(__file__).resolve().parents[2]
_EV = _section("eval")
_DATA = _section("data")
SPLIT = str(_EV.get("split", "val"))                 # 验证用哪个划分
SEED = int(_EV.get("seed", 0))                       # 查询数据增强种子
# 查询渲染的目标尺度必须来自配置，否则改了 data.src_* 验证分布却不动
TARGET_SCALE = (int(_DATA.get("src_min", 30)), int(_DATA.get("src_max", 60)))
N_NEG_QUERY = 16                                     # 每个非装备类各渲染多少张查询

RARITY = [1, 2, 3, 4, 5, 6]
# 合成画布取贴图原生尺寸，保证「库」只经历一次缩放到 256


def protocol(split: str | None = None, seed: int | None = None,
             n_query: int | None = None) -> dict:
    """本次验证的完整设置。写进 ckpt / run_meta / 报告，保证数字可复现、可比较。

    候选库固定是全部类（装备 + 空槽 / 非装备槽，开集，与部署同构）。
    n_query: 实际参与验证的类数（调试时会被截断），必须进 hash，否则缓存会串。
    aug: 查询图退化强度的取值。查询走 `dataset.degrade()`，强度来自训练配置的 `aug` 段，
         所以它也是设置的一部分：不进 hash 就会出现"hash 没变、考题换了"。
    """
    ids = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    n_q = int(n_query or len(ids[split or SPLIT]))
    aug = degrade_params()
    return {
        "split": split or SPLIT,
        "seed": SEED if seed is None else int(seed),
        "target_scale": list(TARGET_SCALE),
        "n_query_classes": n_q,
        "n_gallery": len(gallery_samples()),
        "n_neg_query": N_NEG_QUERY,
        "cfg_sha": cfg_hash(),
        "split_sha": hashlib.sha256(
            SPLIT_PATH.read_bytes()).hexdigest()[:12],
        "aug": aug,
        "aug_sha": hashlib.sha256(
            json.dumps(aug, sort_keys=True).encode()).hexdigest()[:12],
    }


def protocol_hash(p: dict | None = None) -> str:
    """设置 hash：其中任何一项变了（贴图/seed/划分/查询退化强度），缓存与对比就必须失效。"""
    p = p or protocol()
    keep = ("split", "seed", "target_scale", "n_query_classes",
            "n_gallery", "n_neg_query", "split_sha", "aug_sha")
    blob = json.dumps({k: p[k] for k in keep}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def bg_pool() -> dict[int, np.ndarray]:
    """6 张星级背景（真实游戏资源），按星级索引。"""
    from src.classify.dataset import backgrounds
    return dict(backgrounds())


def load_samples(split: str = "val") -> list[dict]:
    ids = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))[split]
    by_id = {s["index"]: s for s in library_samples()}
    return [by_id[i] for i in ids]


def _icon(sample: dict) -> np.ndarray:
    """验证/建库贴图：512 图标按固定 data.icon_scale_lib 贴到 126 格子尺寸。"""
    rel = sample.get("icon")
    if not rel:
        raise KeyError(f"样本 index={sample.get('index')} 缺 icon 路径")
    return load_cell_icon(ROOT / rel)


def _query_icon(sample: dict) -> np.ndarray:
    """查询图贴图：源按 data.icon_size 取（both 固定用 512），边长与库一致。"""
    cands = icon_candidates(sample["index"])
    return load_cell_icon(cands[0] if cands else ROOT / sample["icon"])


def render_library(sample: dict, bgs: dict[int, np.ndarray]) -> np.ndarray:
    """库：按贴图原生尺寸合成 -> 一次缩放到 256。不做任何数据增强。

    非装备类没有图标与底图，库图就是那张整格图案。
    """
    if sample["index"] < 0:
        return to_tensor(slot_cell(sample["index"], CELL))
    icon = _icon(sample)
    canvas = composite(icon, bgs[sample["rarity"]], icon.shape[0])
    return to_tensor(canvas)


def render_slot_query(index: int, seed: int) -> np.ndarray:
    """非装备类的查询图：同一套退化与框边，但没有背景可换，所以只有一张。"""
    rng = random.Random(seed)
    target = rng.randint(*TARGET_SCALE)
    deg_seed = rng.randrange(1 << 30)
    fr_seed = rng.randrange(1 << 30)
    img = slot_cell(index, target)
    if D_P_REFRAME:
        img = reframe(img, random.Random(fr_seed))
    return to_tensor(degrade(img, random.Random(deg_seed)))


def render_query_pair(sample: dict, bgs: dict[int, np.ndarray], seed: int,
                      pool_rarities: list[int] | None = None):
    """返回 (A, B)：同一套增强、同一变换序列，只有背景不同。

    增强参数（目标尺度、退化开关与数值）由 seed 唯一决定；
    两档分别用同种子的独立 RNG 走同一条代码路径，因此变换完全一致。
    """
    rng = random.Random(seed)
    icon = _query_icon(sample)
    target = rng.randint(*TARGET_SCALE)                 # 小尺寸渲染（尺度来自 data.src_*）

    rarities = pool_rarities or RARITY
    bg_a = bgs[rng.choice(rarities)]                   # A：随机背景
    bg_b = bgs[sample["rarity"]]                       # B：真实 rarity 背景

    deg_seed = rng.randrange(1 << 30)
    fr_seed = rng.randrange(1 << 30)
    ov_seed = rng.randrange(1 << 30)
    img_a = composite(icon, bg_a, target)
    img_b = composite(icon, bg_b, target)
    # 详情UI在截图那一刻就压上去了，两档必须叠同一层、同一个位置
    img_a = ui_overlay(img_a, random.Random(ov_seed))
    img_b = ui_overlay(img_b, random.Random(ov_seed))
    if D_P_REFRAME:
        # 框边/比例两档用同一个种子，保证只差背景这一项
        img_a = reframe(img_a, random.Random(fr_seed))
        img_b = reframe(img_b, random.Random(fr_seed))
    img_a = degrade(img_a, random.Random(deg_seed))
    img_b = degrade(img_b, random.Random(deg_seed))
    return to_tensor(img_a), to_tensor(img_b)


def _batch(arrays: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(arrays))


@torch.no_grad()
def evaluate(encode, samples: list[dict], dev, seed: int | None = None,
             batch: int = 32, log=print, split: str | None = None) -> dict:
    """跑完整验证。encode: Tensor(B,3,256,256) -> (B,D) 已 L2 归一化。

    候选库固定是全部类（装备 + 空槽 / 非装备槽），查询是 `samples`（开集检索，
    与部署同构："这件装备会不会被认成库里别的装备"）。非装备类各另渲染 N_NEG_QUERY 张，
    判据是能不能落回自己那一行。
    """
    proto = protocol(split=split, seed=seed, n_query=len(samples))
    seed = proto["seed"]
    bgs = bg_pool()
    bank_samples = gallery_samples()

    log(f"  构建库：{len(bank_samples)} 类（图标 + 真实 rarity 背景 / 整格图案）")
    bank_ids = [s["index"] for s in bank_samples]
    bank_np: list[np.ndarray] = []
    for i, s in enumerate(bank_samples):
        bank_np.append(render_library(s, bgs))
        if (i + 1) % 50 == 0:
            log(f"    {i + 1}/{len(bank_samples)}")

    log(f"  渲染查询：A(随机背景) / B(真实背景) 各 {len(samples)} 张")
    qa_np: list[np.ndarray] = []
    qb_np: list[np.ndarray] = []
    truth: list[int] = []
    for s in samples:
        a, b = render_query_pair(s, bgs, seed * 1_000_003 + s["index"])
        qa_np.append(a)
        qb_np.append(b)
        truth.append(s["index"])

    neg_np = []
    for j, s in enumerate(NON_EQUIP_SAMPLES):
        arrs = [render_slot_query(s["index"], seed * 1_000_003 - 1000 * (j + 1) + k)
                for k in range(N_NEG_QUERY)]
        neg_np.append((s, arrs))

    def enc_all(arrs: list[np.ndarray]) -> torch.Tensor:
        outs = []
        for i in range(0, len(arrs), batch):
            chunk = _batch(arrs[i:i + batch]).to(dev)
            outs.append(encode(chunk).float().cpu())
        return torch.cat(outs, 0)

    log("  编码库与查询 ...")
    zb = enc_all(bank_np)
    za = enc_all(qa_np)
    zbq = enc_all(qb_np)
    zneg = [(s, enc_all(arrs)) for s, arrs in neg_np]

    bank_id_arr = np.array(bank_ids)
    truth_arr = np.array(truth)

    def metrics(zq: torch.Tensor) -> dict:
        sim = zq @ zb.t()
        order = sim.argsort(dim=1, descending=True).numpy()
        hit1 = (bank_id_arr[order[:, 0]] == truth_arr).mean()
        hit5 = np.array([
            truth_arr[i] in bank_id_arr[order[i, :5]] for i in range(len(truth_arr))
        ]).mean()
        return {"top1": float(hit1), "top5": float(hit5)}

    neg = {}
    for s, zq in zneg:
        pred = bank_id_arr[(zq @ zb.t()).argsort(dim=1, descending=True)[:, 0].numpy()]
        neg[s["name"]] = {"n": int(len(zq)), "top1": float((pred == s["index"]).mean())}

    res = {"n": len(samples), "classes": len(set(truth)),
           "A": metrics(za), "B": metrics(zbq), "neg": neg, "protocol": proto}
    return res


def calibration_tensors(samples: list[dict], n: int = 64, seed: int = 0,
                        batch: int = 16) -> list[torch.Tensor]:
    """部署域校准集：一半清晰库图、一半退化查询，供 BN 重估统计量用。"""
    bgs = bg_pool()
    clean, query = [], []
    for s in samples[:n]:
        clean.append(render_library(s, bgs))
        query.append(render_query_pair(s, bgs, seed * 1_000_003 + s["index"])[0])
    for s in NON_EQUIP_SAMPLES:
        clean.append(render_library(s, bgs))
        query.append(render_slot_query(s["index"], seed * 1_000_003 + s["index"]))
    arrs = clean + query
    return [_batch(arrs[i:i + batch]) for i in range(0, len(arrs), batch)]


def format_report(res: dict, title: str = "") -> str:
    lines = []
    if title:
        lines.append(title)
    p = res.get("protocol") or {}
    scope = (f"，候选库 {p.get('n_gallery')} 类、seed {p.get('seed')}") if p else ""
    lines.append(f"  库/查询 {res['n']} 张，覆盖 {res['classes']} 类{scope}")
    for tag, name in (("A", "随机背景"), ("B", "真实 rarity 背景")):
        m = res[tag]
        lines.append(f"  {tag}（{name}）  top-1 {m['top1']:.4f}   top-5 {m['top5']:.4f}")
    if res.get("neg"):
        parts = "   ".join(f"{k} {v['top1']:.4f}（{v['n']} 张）"
                            for k, v in res["neg"].items())
        lines.append(f"  N（非装备）      {parts}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 真实截图（有标注才跑）
# 标注来自网页导出的 `cells_gt.json`：records 里 index 是图鉴 id。
# 这里只负责"有标注就读、没有就跳过"；index 在当前库里找不到就直接报错，不静默算错。
def real_cells_ready(testset_dir: str | Path | None = None) -> tuple[bool, str, Path]:
    """检查有没有可用的标注结果。返回 (ok, 说明, 目录)。

    开了开关但没标注时**不能报错**，也不能假装跑过——只说明原因然后跳过。
    """
    cfg = _section("real_eval")
    p = Path(testset_dir or cfg.get("testset") or ROOT / "data" / "test")
    if not p.is_absolute():
        p = ROOT / p
    gt = p / "cells_gt.json"
    if not gt.exists():
        return False, f"没有标注结果（缺 {gt}），跳过", p
    recs = load_real_cells(p)
    if not recs:
        return False, f"{gt.name} 里没有记录，跳过", p
    return True, f"{len(recs)} 张 / {len({r['index'] for r in recs})} 类", p


def load_real_cells(testset_dir: str | Path) -> list[dict]:
    """读 `cells_gt.json`：records 里 index 是图鉴 id、crop 是格子图。

    文件里的 `row` 不读：库位置按 index 在**当前库**里现查，所以换过装备表也不必重导测试集。
    负类（-1 / -2）也在库里，位置取自 `gallery_samples()`，与建库的行序一致。
    """
    p = Path(testset_dir)
    data = json.loads((p / "cells_gt.json").read_text(encoding="utf-8"))
    lib = gallery_samples()
    pos_of = {s["index"]: i for i, s in enumerate(lib)}
    out: list[dict] = []
    for i, r in enumerate(data["records"]):
        index = r["index"]
        pos = pos_of.get(index)
        if pos is None:
            raise SystemExit(f"{p / 'cells_gt.json'} 第 {i} 条 index={index} 不在当前库里"
                             f"（装备表里没有它，或缺图标）")
        crop = p / r["crop"]
        if not crop.exists():
            raise SystemExit(f"{p / 'cells_gt.json'} 第 {i} 条缺裁剪图：{crop}")
        out.append({"index": index, "pos": pos, "name": lib[pos]["name"], "page": r["page"],
                    "crop": r["crop"], "rarity": lib[pos].get("rarity"), "_crop": str(crop)})
    return out


def _cell_tensor(path: str | Path) -> np.ndarray:
    """格子图 -> (3,256,256) /255 RGB，与训练侧 `to_tensor` 同一做法（直接拉伸）。"""
    import cv2

    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"读不出图片：{path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return to_tensor(img)


@torch.no_grad()
def eval_real_cells(encode, cells: list[dict], dev, topk: int = 5, batch: int = 16,
                    log=None, errors_path: str | Path | None = None) -> dict:
    """用**当前编码器**在真实截图上算 top-1/top-5（判据 = 命中同一个 index）。

    库由当前编码器现场算（行序 == `gallery_samples()` == `embedded.bin` 的行序），
    与导出后网页上跑的是同一个函数，只差 torch 与 onnx 的 1e-7。

    errors_path：给了就把**认错的格子**逐条写进这个 jsonl——页图名、裁剪文件名、
    真值/误判的 index 与名字、两个相似度。复核时按 `page` 打开原图、按 `crop` 找那一格。
    """
    bgs = bg_pool()
    lib_samples = gallery_samples()
    if log:
        log(f"  构建库：{len(lib_samples)} 类（真实截图测试用）")
    lib_arr = [render_library(s, bgs) for s in lib_samples]
    zl = _encode_arrays(encode, lib_arr, dev, batch)
    zl /= np.linalg.norm(zl, axis=1, keepdims=True) + 1e-12

    q_arr = [_cell_tensor(c["_crop"]) for c in cells]
    zq = _encode_arrays(encode, q_arr, dev, batch)
    zq /= np.linalg.norm(zq, axis=1, keepdims=True) + 1e-12

    pos = np.array([int(c["pos"]) for c in cells])
    sims = zq @ zl.T
    order = np.argsort(-sims, axis=1)
    hit1 = order[:, 0] == pos
    hit5 = np.array([pos[i] in order[i, :topk] for i in range(len(pos))])

    if errors_path:
        p = Path(errors_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        n_bad = 0
        with p.open("w", encoding="utf-8") as fh:
            for i, c in enumerate(cells):
                if hit1[i]:
                    continue
                n_bad += 1
                rec = {
                    "page": c["page"],                      # 原图（整页截图）文件名
                    "crop": c["crop"],                      # 该格在页内的裁剪文件名
                    "index": int(c["index"]),
                    "name": c["name"],
                    "pred_index": int(lib_samples[int(order[i, 0])]["index"]),
                    "pred_name": lib_samples[int(order[i, 0])]["name"],
                    "score_pred": round(float(sims[i, order[i, 0]]), 4),
                    "score_true": round(float(sims[i, int(c["pos"])]), 4),
                    "rarity": c.get("rarity"),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if log:
            log(f"  认错 {n_bad} 个，清单写到 {p}（按 page 打开原图、按 crop 找那一格）")

    by_rarity: dict[str, list[int]] = {}
    for i, c in enumerate(cells):
        key = str(c.get("rarity") or "?")
        by_rarity.setdefault(key, [0, 0])
        by_rarity[key][1] += 1
        by_rarity[key][0] += int(hit1[i])
    return {
        "n": len(cells),
        "classes": int(len(set(pos.tolist()))),
        "gallery_rows": len(lib_samples),
        "top1": round(float(hit1.mean()), 4),
        "top5": round(float(hit5.mean()), 4),
        "by_rarity": {k: {"top1": round(v[0] / v[1], 4), "n": v[1]}
                      for k, v in sorted(by_rarity.items())},
        "gt_source": "标注（人工核对）",
    }


def _encode_arrays(encode, arrs: list[np.ndarray], dev, batch: int = 16) -> np.ndarray:
    outs = []
    for i in range(0, len(arrs), batch):
        x = _batch(arrs[i:i + batch]).to(dev)
        outs.append(encode(x).float().cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def format_real_report(res: dict, title: str = "  [真实截图]") -> str:
    lines = [f"{title} {res['n']} 张 / {res['classes']} 类："
             f"top-1 {res['top1']:.4f}   top-5 {res['top5']:.4f}"
             f"（库 {res['gallery_rows']} 行，GT {res['gt_source']}）"]
    parts = [f"{r}星 {v['top1']:.2f}(n={v['n']})" for r, v in res["by_rarity"].items()]
    if parts:
        lines.append("    " + "  ".join(parts))
    return "\n".join(lines)
