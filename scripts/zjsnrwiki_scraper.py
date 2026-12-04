#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓装备库：装备表 + 512px 图标（数据集构建的第一步）。

    python scripts/zjsnrwiki_scraper.py              # 表 + 图标，写 data/library/
    python scripts/zjsnrwiki_scraper.py --only table # 只抓表
    python scripts/zjsnrwiki_scraper.py --only icons # 只抓图标（增量，已有的跳过）

表源：舰R百科的 Lua 模块 «模块:数据库/装备?action=raw»
    index 装备 ID（0 = 游戏内不可见，丢弃）  rarity 星级 1~6   type 类别编号
图标：CDN 上的原图 `Equip_L_<id>.png`（512×512，含透明通道）。
      百科不提供 131px 缩略图（那是 404），仓库里也只有 512 这一种尺寸。

输出：
    data/library/equip.json        可见装备表
    data/library/icons512/Equip_L_<id>.png  每件装备一张 512×512 图标（保持 CDN 原名，可重抓，不入库）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CDN = "https://0v0.zjsnrwiki.com"
DEFAULT_LUA_URL = ("https://www.zjsnrwiki.com/wiki/"
                   "%E6%A8%A1%E5%9D%97:%E6%95%B0%E6%8D%AE%E5%BA%93/%E8%A3%85%E5%A4%87?action=raw")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) jr_scraper/1.0"


# ---------------------------------------------------------------- 解析 Lua
def parse_lua(text: str) -> list[dict]:
    """从 «模块:数据库/装备» 源码里提取所有 equipts['名']={...} 条目。"""
    rows: list[dict] = []
    block = re.compile(r"equipts\[\s*'([^']+)'\s*\]\s*=\s*\{(.*?)\}", re.S)
    for m in block.finditer(text):
        name, body = m.group(1), m.group(2)

        def field(key: str) -> str | None:
            mm = re.search(key + r"\s*=\s*([^,\n]+)", body)
            return mm.group(1).strip() if mm else None

        def quoted(key: str) -> str:
            mm = re.search(key + r"\s*=\s*'([^']*)'", body)
            return mm.group(1) if mm else ""

        idx = field("index")
        if idx is None:
            continue
        try:
            index = int(float(idx))
        except ValueError:
            continue

        def num(key: str) -> int | None:
            v = field(key)
            try:
                return int(float(v)) if v else None
            except ValueError:
                return None

        rows.append({
            "index": index,
            "name": name,
            "rarity": num("rarity"),
            "type": num("type"),
            "desc": quoted("desc"),
            "desc2": quoted("desc2"),
        })
    return rows


# ---------------------------------------------------------------- 网络
def normalize_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    path = urllib.parse.quote(parts.path, safe="/%")
    query = urllib.parse.quote(parts.query, safe="=&%?+/")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, query, parts.fragment))


def fetch(url: str, timeout: int = 30, referer: str | None = None) -> bytes:
    req = urllib.request.Request(
        normalize_url(url),
        headers={"User-Agent": UA, "Referer": referer or (CDN + "/")},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def icon_name(index: int) -> str:
    """CDN 上的文件名；存到本地时保持同名，别改。"""
    return f"Equip_L_{index}.png"


def icon_url(index: int) -> str:
    fn = icon_name(index)
    h = hashlib.md5(fn.encode("utf-8")).hexdigest()
    return f"{CDN}/images/{h[0]}/{h[0:2]}/{fn}"


def download_icon(index: int, out: Path, force: bool, retries: int = 3) -> str:
    """返回 'ok' / 'skip' / 'miss'。"""
    dest = out / icon_name(index)
    if dest.exists() and not force:
        return "skip"
    for attempt in range(retries):
        try:
            data = fetch(icon_url(index))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
            continue
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            dest.write_bytes(data)
            return "ok"
        return "miss"                       # 200 但不是 PNG（多半是占位页）
    return "miss"


# ---------------------------------------------------------------- 写文件
def clean(rows: list[dict]) -> list[dict]:
    seen: dict[int, dict] = {}
    dup: list[int] = []
    for r in rows:
        if r["index"] < 1:
            continue
        if r["index"] in seen:
            dup.append(r["index"])
            continue
        seen[r["index"]] = r
    if dup:
        print(f"[warn] 重复 index {len(dup)} 条，保留第一条：{sorted(set(dup))[:8]}")
    return [seen[i] for i in sorted(seen)]


def write_json(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_source(src: str) -> str:
    if src.startswith(("http://", "https://")):
        print(f"[lua] 抓取：{src}")
        try:
            raw = fetch(src, referer="https://www.zjsnrwiki.com/")
        except Exception as e:
            raise SystemExit(f"抓取失败（多半被 WAF 拦成 403）：{e}\n"
                             f"  · 用浏览器另存该 ?action=raw 页面为 equip.lua，再 --lua equip.lua")
        for enc in ("utf-8", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            text = raw.decode("utf-8", "ignore")
        if "equipts" not in text:
            raise SystemExit("抓到的不是 Lua 源码（多半是 WAF 的 403/登录页），改用 --lua 本地文件")
        return text
    return Path(src).read_text(encoding="utf-8")


def grab_table(rows: list[dict], data: Path) -> None:
    out = data / "library" / "equip.json"
    write_json(out, rows)
    no_rarity = [r["index"] for r in rows if r["rarity"] is None]
    no_type = [r["index"] for r in rows if r["type"] is None]
    print(f"[table] {len(rows)} 条可见装备（index {rows[0]['index']}~{rows[-1]['index']}）-> {out}")
    if no_rarity:
        print(f"[warn] 缺 rarity：{len(no_rarity)} 条 {no_rarity[:8]}")
    if no_type:
        print(f"[warn] 缺 type：{len(no_type)} 条 {no_type[:8]}")


def grab_icons(rows: list[dict], data: Path, force: bool, workers: int) -> None:
    out = data / "library" / "icons512"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["index"] for r in rows]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda i: (i, download_icon(i, out, force)), ids))
    ok = [i for i, s in results if s == "ok"]
    skip = [i for i, s in results if s == "skip"]
    miss = [i for i, s in results if s == "miss"]
    print(f"[icons] 下载 {len(ok)}，已存在 {len(skip)}，缺失 {len(miss)}"
          f"（{time.time() - t0:.0f}s）-> {out}")
    if miss:
        print(f"[warn] 缺失 id：{miss[:20]}{' …' if len(miss) > 20 else ''}")


def main() -> None:
    ap = argparse.ArgumentParser(description="抓装备表 + 512 图标 -> data/library/")
    ap.add_argument("--data", type=Path, default=DATA, help="数据集根目录（默认仓库下的 data/）")
    ap.add_argument("--lua", default=DEFAULT_LUA_URL, help="表源：URL 或本地 .lua")
    ap.add_argument("--only", choices=["table", "icons"], default=None)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的图标")
    ap.add_argument("--workers", type=int, default=6, help="并发下载数")
    args = ap.parse_args()

    rows = clean(parse_lua(load_source(args.lua)))
    if not rows:
        raise SystemExit("未解析到任何装备条目")

    if args.only != "icons":
        grab_table(rows, args.data)
    if args.only != "table":
        grab_icons(rows, args.data, args.force, args.workers)


if __name__ == "__main__":
    sys.exit(main())
