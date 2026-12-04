"""测场景底图里"容器面板"的精确边框（OpenCV：Sobel 投影 + 逐行取左边界）。

训练用的容器框取的是**4 个格子的并集**（`scene.py:_union`），不是这个面板；
本脚本只用来核对面板的实际边界（离线测量/对照，不写进 scene.json）。

用法：
    python scripts/measure_scene_container.py                       # 默认测 scene4
    python scripts/measure_scene_container.py --search 1220,800,2150,1075
    python scripts/measure_scene_container.py --image data/scene/scene1/base.jpg --search ...

--search 是"粗测窗口"（x0,y0,x1,y1，整页像素），脚本只在这个窗口附近细化四条边：
  右/上/下：窗口内 |Sobel| 投影里"强度 ≥ 0.5×峰值的最外侧一条"；
  左边是斜边：逐行取第一段"比页面背景亮"的像素，得到 x_left(y)，bbox 取其中最左的一行。
输出 bbox、宽高、下/右边距、斜边端点与斜率，并检查 scene.json 里的 slot 是否都在框内。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / "data" / "scene" / "scene4" / "base.jpg"
DEFAULT_SEARCH = (1220, 800, 2150, 1075)


def _peak(profile: np.ndarray, lo: int) -> int:
    """profile 里最大值的绝对坐标。"""
    return int(np.argmax(profile) + lo)


def _outer(profile: np.ndarray, lo: int, frac: float, first: bool) -> int:
    """profile 里强度 ≥ frac·max 的最外侧位置（first=True 取最小坐标，否则取最大）。"""
    strong = np.where(profile >= frac * profile.max())[0]
    return lo + int(strong[0] if first else strong[-1])


def _left_edge_row(row: np.ndarray, lo: int, hi: int) -> int | None:
    """一行的左边界：从 lo 往右找第一段"持续比背景亮"的像素（面板地板比页面背景亮）。"""
    bg = float(np.median(row[lo:lo + 30]))
    floor = float(np.median(row[1300:1330]))
    if floor - bg < 8:                       # 这一行面板地板与背景分不开，跳过
        return None
    thr = 0.5 * (bg + floor)
    seg = np.convolve(row[lo:hi].astype(np.float32), np.ones(9) / 9, mode="valid")
    hit = np.where(seg >= thr)[0]
    if not len(hit):
        return None
    return lo + int(hit[0]) + 4              # 卷积窗口中心


def measure(image: Path, search: tuple[int, int, int, int]) -> dict:
    img = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"读不到 {image}")
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))

    sx0, sy0, sx1, sy1 = search
    x_right = _outer(gx[sy0:sy1, sx1 - 80:sx1 + 30].sum(0), sx1 - 80, 0.5, first=False)
    y_top = _outer(gy[sy0 - 60:sy0 + 40, sx0:sx1].sum(1), sy0 - 60, 0.5, first=True)
    y_bot = _outer(gy[sy1 - 80:sy1 + 12, sx0:sx1].sum(1), sy1 - 80, 0.5, first=False)

    # 左边是斜边：逐行取"第一段比背景亮"的位置（只用 1200..1345，避开槽位自身的边）
    lo, hi = sx0 - 20, min(sx0 + 125, 1345)
    rows, x_left = [], []
    for y in range(y_top + 3, y_bot - 2):
        x = _left_edge_row(blur[y], lo, hi)
        if x is not None:
            rows.append(y)
            x_left.append(x)
    rows = np.array(rows, np.float32)
    x_left = np.array(x_left, np.float32)
    keep = np.abs(x_left - np.median(x_left)) <= 25          # 去掉被内部结构带偏的行
    slope, intercept = np.polyfit(rows[keep], x_left[keep], 1)
    x_left_at = lambda y: float(intercept + slope * y)        # noqa: E731
    x0 = int(round(min(x_left_at(y_top), x_left_at(y_bot), x_left[keep].min())))

    samples = []
    for y in (y_top + 10, (y_top + y_bot) // 2, y_bot - 10):
        gx_row = gx[y, lo:hi]
        samples.append({"y": int(y), "x_bright": _left_edge_row(blur[y], lo, hi),
                        "x_gradient": lo + int(np.argmax(gx_row))})

    return {
        "image": str(image.relative_to(ROOT)) if image.is_relative_to(ROOT) else str(image),
        "page": [W, H],
        "box": [x0, y_top, int(x_right - x0), int(y_bot - y_top)],
        "margins": {"bottom": H - int(y_bot), "right": W - int(x_right)},
        "slant": {
            "x_left_at_top": round(x_left_at(y_top), 1),
            "x_left_at_bottom": round(x_left_at(y_bot), 1),
            "slope_px_per_row": round(float(slope), 4),
            "angle_deg": round(float(np.degrees(np.arctan(abs(slope)))), 2),
            "x_left_p10": float(np.percentile(x_left[keep], 10)),
            "x_left_p90": float(np.percentile(x_left[keep], 90)),
        },
        "left_edge_samples": samples,
        "rows_used": int(keep.sum()),
    }


def check_slots(spec_path: Path, box: list[int]) -> list[str]:
    """scene.json 里所有 slot 是否都落在容器框内。"""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    x0, y0, w, h = box
    bad = []
    for r in spec.get("regions", []):
        if r["kind"] != "slot":
            continue
        sx, sy, sw, sh = r["box"]
        inside = (x0 <= sx and y0 <= sy and sx + sw <= x0 + w and sy + sh <= y0 + h)
        if not inside:
            bad.append(f"slot {r['box']} 超出容器 {box}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="测场景底图里容器面板的精确边框")
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--search", default=",".join(str(v) for v in DEFAULT_SEARCH),
                    help="粗测窗口 x0,y0,x1,y1（整页像素）")
    args = ap.parse_args()

    search = tuple(int(v) for v in args.search.split(","))
    res = measure(args.image, search)
    print(json.dumps(res, ensure_ascii=False, indent=1))

    spec_path = args.image.parent / "scene.json"
    if spec_path.exists():
        bad = check_slots(spec_path, res["box"])
        print("槽位都在面板框内" if not bad else "\n".join(bad))


if __name__ == "__main__":
    main()
