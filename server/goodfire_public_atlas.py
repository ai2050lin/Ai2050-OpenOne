"""Read-only local access to the imported Goodfire Qwen3.6 semantic atlas."""
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from tools.import_goodfire_atlas import ATLAS, DATA as LOCAL_DATA, VERSION, detail_id

DATA = Path(os.environ.get("AI2050_GOODFIRE_DATA_DIR") or LOCAL_DATA).resolve()
RAW = DATA / "raw"

router = APIRouter(prefix="/api/goodfire-atlas", tags=["Goodfire public atlas"])
MAP = RAW / ATLAS / "map"
DATABASE = DATA / "atlas.sqlite"
MODEL = "Qwen3.6-35B-A3B"
SLOTS = 40 * 256 * 512 * 2
PAGE_SIZE = 24


def connect():
    try:
        return sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise HTTPException(503, "图谱数据库不可读，请在本机完成 Goodfire 数据导入。") from exc


@router.get("/status")
def status():
    available = DATABASE.is_file() and (MAP / "overview.bin").is_file()
    return {"schema": "goodfire_public_atlas.v1", "available": available,
            "model": MODEL, "release": VERSION}


def read_asset(path):
    try:
        return path.read_bytes()
    except OSError as exc:
        raise HTTPException(503, "本机缺少对应的 Goodfire 源文件，请恢复此版本的数据。") from exc


@lru_cache(maxsize=36)
def point_file(path):
    data = read_asset(path)
    n, = struct.unpack_from("<I", data)
    if len(data) != 4 + n * 10:
        raise HTTPException(503, "地图分片长度与源索引不一致。")
    return (np.frombuffer(data, "<u4", n, 4 + 4*n), np.frombuffer(data, "<u2", n, 4),
            np.frombuffer(data, "<u2", n, 4 + 2*n))


@lru_cache(maxsize=1)
def map_meta():
    return json.loads(read_asset(MAP / "meta.json"))


@router.get("/structure")
@lru_cache(maxsize=1)
def structure():
    """Every labelled pole in this verified release has one entry in the detailed map cells."""
    counts = np.zeros(40 * 256, dtype=np.int64)
    for cell in map_meta()["cells"]:
        ids, _, _ = point_file(MAP / "cells" / f"c{cell}.bin")
        counts += np.bincount(ids >> 10, minlength=counts.size)
    with closing(connect()) as db:
        cards = np.array([r[0] for r in db.execute("SELECT pid FROM investigations")], dtype=np.int64)
    card_counts = np.bincount(cards >> 10, minlength=counts.size)
    if counts.sum() != map_meta()["n"] or counts.max() > 1024:
        raise HTTPException(503, "公开图谱的覆盖计数与快照不一致。")
    return {"model": MODEL, "release": VERSION, "layers": 40, "experts_per_layer": 256,
            "neurons_per_expert": 512, "labelled": counts.reshape(40, 256).tolist(),
            "cards": card_counts.reshape(40, 256).tolist()}


@router.get("/structure/{layer}/{expert}")
def expert_structure(layer: int, expert: int):
    if not (0 <= layer < 40 and 0 <= expert < 256):
        raise HTTPException(422, "层号范围 0–39，专家号范围 0–255。")
    start = (layer << 18) | (expert << 10)
    with closing(connect()) as db:
        info = db.execute("SELECT e.label,e.summary,f.name FROM experts e JOIN families f ON f.id=e.family "
                          "WHERE layer=? AND expert=?", (layer, expert)).fetchone()
        rows = db.execute("SELECT p.pid, coalesce(length(p.label),0)>0, i.pid IS NOT NULL FROM poles p "
                          "LEFT JOIN investigations i ON i.pid=p.pid WHERE p.pid BETWEEN ? AND ? ORDER BY p.pid",
                          (start, start+1023)).fetchall()
    if not info or len(rows) != 1024 or any(pid != start+j for j, (pid, _, _) in enumerate(rows)):
        raise HTTPException(503, "此专家的原生极记录不完整。")
    return {"release": VERSION, "layer": layer, "expert": expert, "pid_base": start,
            "label": info[0], "summary": info[1], "family": info[2],
            "pole_flags": [label | (card << 1) for _, label, card in rows]}


@router.get("/map")
def map_window(x: int = Query(0, ge=0, le=65535), y: int = Query(0, ge=0, le=65535),
               span: int = Query(65536, ge=256, le=65536)):
    if x + span > 65536 or y + span > 65536:
        raise HTTPException(422, "地图窗口超出边界。")
    tiled = span <= 8192
    files = [MAP / "overview.bin"]
    if tiled:
        cells = map_meta()["cells"]
        files = [MAP / "cells" / f"c{i}_{j}.bin" for i in range(x//2048, (x+span-1)//2048+1)
                 for j in range(y//2048, (y+span-1)//2048+1) if f"{i}_{j}" in cells]

    def in_window(path):
        pid, xs, ys = point_file(path)
        if span == 65536:
            return pid, xs, ys
        # int32 upper bounds avoid uint16 overflow at 65536.
        mask = (xs >= x) & (xs <= x + span - 1) & (ys >= y) & (ys <= y + span - 1)
        return pid[mask], xs[mask], ys[mask]

    chunks = [in_window(path) for path in files]
    count = sum(len(pids) for pids, _, _ in chunks)
    stride = max(1, (count + 13999) // 14000)
    points, start = [], 0
    for pids, xs, ys in chunks:
        sample = slice((-start) % stride, None, stride)
        points.extend(np.column_stack((pids[sample], xs[sample], ys[sample])).tolist())
        start += len(pids)
    cards = np.column_stack(in_window(MAP / "deep-public-v1.bin")).tolist()
    return {"points": points, "cards": cards, "source": "cells" if tiled else "overview", "count": count}


@lru_cache(maxsize=12)
def search_bucket(number):
    data = read_asset(RAW / ATLAS / "search" / f"b{number}.bin")
    size, = struct.unpack_from("<I", data)
    return json.loads(data[4:4+size]), memoryview(data)[4+size:]


def postings(word):
    key = 2166136261
    for byte in word.encode("utf-8"):
        key = ((key ^ byte) * 16777619) & 0xffffffff
    header, payload = search_bucket(key % 1024)
    entry = header.get(word)
    if entry is None:
        return np.empty(0, dtype=np.uint32)
    count, offset, length = entry
    if offset < 0:  # Goodfire omits postings for very common terms.
        return None
    result = np.empty(count, dtype=np.uint32)
    pid = delta = shift = index = 0
    for byte in payload[offset:offset+length]:
        delta |= (byte & 127) << shift
        if byte & 128:
            shift += 7
        else:
            pid += delta
            result[index] = pid
            index += 1
            shift = delta = 0
    if index != count or shift:
        raise HTTPException(503, "标签索引不完整，请复核本地快照。")
    return result


SUMMARY = """SELECT p.pid,p.label,p.xq,p.yq,i.pid IS NOT NULL
             FROM poles p LEFT JOIN investigations i ON i.pid=p.pid WHERE """


@router.get("/search")
def search(q: str = Query("", max_length=140), layer: int | None = Query(None, ge=0, le=39),
           expert: int | None = Query(None, ge=0, le=255), after: int = Query(-1, ge=-1, lt=SLOTS),
           focus: Annotated[int | None, Query(ge=0, lt=40*256)] = None):
    words = list(dict.fromkeys(re.findall(r"\w+", q.lower())))
    if q and (not words or len(words) > 10 or any(len(w) < 2 for w in words)):
        raise HTTPException(422, "请输入 1 至 10 个标签关键词，每词至少两个字符。")
    if expert is not None and layer is None:
        raise HTTPException(422, "请先指定层号。")
    if not words and layer is None:
        raise HTTPException(422, "请输入标签关键词或层号。")
    lo = (layer or 0) << 18
    hi = lo + (1 << 18) if layer is not None else SLOTS
    if expert is not None:
        lo += expert << 10
        hi = lo + 1024
    ids = None
    common = []
    for word in words:
        hits = postings(word)
        if hits is None:
            common.append(re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.I))
            continue
        hits = hits[hits.searchsorted(lo):hits.searchsorted(hi)]
        ids = hits if ids is None else np.intersect1d(ids, hits, assume_unique=True)
        if not len(ids):
            return {"items": [], "next": None, "total": 0, "map_sample": []}
    total = len(ids) if ids is not None and not common else None
    if not words:
        total = hi - lo
    structure_hits = None
    if focus is not None and words and total is not None and ids is not None:
        layer_hits = ids[(ids >> 18) == (focus >> 8)]
        structure_hits = {"focus": focus, "layers": np.bincount(ids >> 18, minlength=40).tolist(),
                          "experts": np.bincount((layer_hits >> 10) & 255, minlength=256).tolist(),
                          "poles": (layer_hits[(layer_hits >> 10) == focus] & 1023).tolist()}
    sample_ids = []
    if words and total and ids is not None:
        # Cover the entire matching index, including later layers omitted from the first result page.
        take = np.linspace(0, total - 1, num=min(480,total), dtype=int)
        sample_ids = ids[take].tolist()
    lo = max(lo, after + 1)
    if ids is not None:
        ids = ids[ids.searchsorted(lo):]
    # Bound the work of a request even for combinations of unindexed common terms.
    end = min(hi, lo + 8192)
    if ids is None:
        candidates = range(lo, end)
        more = end < hi
    else:
        candidates = ids[:8192].tolist()
        more = len(ids) > len(candidates)
    items = []
    with closing(connect()) as db:
        sample = []
        if sample_ids:
            markers = ",".join("?" for _ in sample_ids)
            sample = db.execute(f"SELECT pid,xq,yq FROM poles WHERE pid IN ({markers}) AND xq IS NOT NULL",
                                sample_ids).fetchall()
        for start in range(0, len(candidates), 256):
            group = candidates[start:start+256]
            sql = SUMMARY + "p.pid IN (" + ",".join("?" for _ in group) + ") ORDER BY p.pid"
            for pid, label, xq, yq, card in db.execute(sql, group):
                if all(term.search(label or "") for term in common):
                    if len(items) == PAGE_SIZE:
                        return {"items": items, "next": items[-1]["pid"], "total": total, "map_sample": sample,
                                "structure_hits": structure_hits}
                    items.append({"pid": pid, "label": label, "xq": xq, "yq": yq, "card": bool(card)})
    return {"items": items, "next": candidates[-1] if more and len(candidates) else None,
            "total": total, "map_sample": sample, "structure_hits": structure_hits}


@router.get("/neurons/{layer}/{expert}/{neuron}")
def neuron_record(layer: int, expert: int, neuron: int):
    if not (0 <= layer < 40 and 0 <= expert < 256 and 0 <= neuron < 512):
        raise HTTPException(422, "原生编号范围为层 0–39、专家 0–255、神经元 0–511。")
    first = (layer << 18) + (expert << 10) + 2 * neuron
    with closing(connect()) as db:
        rows = db.execute("""
            SELECT p.pid,p.label,p.tags,p.xq,p.yq,r.name,i.atlas_label,i.pid IS NOT NULL
            FROM poles p LEFT JOIN regions r ON r.level='fine' AND r.id=p.fine_region
            LEFT JOIN investigations i ON i.pid=p.pid WHERE p.pid BETWEEN ? AND ? ORDER BY p.pid
        """, (first, first+1)).fetchall()
    if len(rows) != 2:
        raise HTTPException(404, "未找到完整的神经元记录。")
    return {"layer": layer, "expert": expert, "neuron": neuron, "poles": [
        {"pid": p, "label": label, "tags": json.loads(tags), "xq": x, "yq": y, "region": region,
         "card": bool(card), "card_title": title} for p, label, tags, x, y, region, title, card in rows]}


@router.get("/cards/{pid}")
def research_card(pid: int, full: bool = False):
    if not 0 <= pid < SLOTS:
        raise HTTPException(422, "极编号超出范围。")
    with closing(connect()) as db:
        if db.execute("SELECT 1 FROM investigations WHERE pid=?", (pid,)).fetchone() is None:
            raise HTTPException(404, "此极没有公开深度研究卡。")
    name = detail_id(pid)
    source = read_asset(RAW / "ns11_pages/data" / f"{name}.json")
    raw = json.loads(source)
    if raw.get("pid") != name:
        raise HTTPException(503, "研究卡与请求的原生编号不一致。")
    if full:
        return Response(content=source, media_type="application/json")
    explanation = raw.get("explain") or {}
    return {"id": name, "title": explanation.get("headline") or raw.get("atlas_label"),
            "summary": explanation.get("summary") or raw.get("pick"), "report": raw.get("report"),
            "category": raw.get("cat_public"), "open_question": explanation.get("open"),
            "source": "https://www.goodfire.com/research/public_neuron_atlas?n=" +
                      name.split("__")[0] + "&pole=" + raw["pole"] + "&tab=overview"}
