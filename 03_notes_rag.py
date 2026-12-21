#!/usr/bin/env python3
"""03 真语料 RAG 入库与检索：把 Obsidian 笔记切块入 seekdb，混合检索回证据。

命令：
    .venv/bin/python 03_notes_rag.py ingest --limit 60
    .venv/bin/python 03_notes_rag.py search "双目相机 标定" -k 8
    .venv/bin/python 03_notes_rag.py search "固件烧录" --mode keyword
    .venv/bin/python 03_notes_rag.py stats
    .venv/bin/python 03_notes_rag.py clear

设计要点：
- 按 md 标题分节，再按段落切 900 字窗口（重叠 120 字），避免把整篇笔记压成一个向量。
- id = sha1(相对路径|标题|序号)，重复 ingest 是 upsert，不会产生重复数据。
- 入库时丢掉代码块，只索引自然语言；代码里有价值的话请写在正文注释里。
- 默认用 all-MiniLM-L6-v2（384 维）。中文可用但余量小，见 02 的诊断数字；
  生产环境应换 Qwen/BGE-M3（改 --ef 或直接改代码里的 embedding_function）。
"""

import argparse
import hashlib
import os
import re
import sys
import time
from collections import Counter

from common import ensure_collection, open_client
from pyseekdb import DefaultEmbeddingFunction

DIM = 384
COLLECTION = "notes"
DEFAULT_SOURCE = os.environ.get("NOTES_DIR", "./notes")
MAX_CHARS = 900
OVERLAP = 120


def strip_frontmatter(text: str) -> str:
    return re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)


def strip_code(text: str) -> str:
    return re.sub(r"```.*?```", "\n[代码块已略]\n", text, flags=re.S)


def iter_md(root: str, limit: int):
    n = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in sorted(filenames):
            if not fn.endswith(".md"):
                continue
            path = os.path.join(dirpath, fn)
            if os.path.getsize(path) > 300_000:
                continue
            yield path
            n += 1
            if limit and n >= limit:
                return


def chunk_file(path: str, root: str) -> list[dict]:
    raw = open(path, encoding="utf-8", errors="ignore").read()
    text = strip_code(strip_frontmatter(raw))
    rel = os.path.relpath(path, root)
    title_match = re.search(r"^#\s+(.+)$", text, flags=re.M)
    title = title_match.group(1).strip() if title_match else os.path.splitext(os.path.basename(path))[0]
    mtime = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))

    rows = []
    for sec_i, section in enumerate(re.split(r"\n(?=#{1,3}\s)", text)):
        section = section.strip()
        if not section:
            continue
        head = re.match(r"#{1,3}\s+(.+)", section)
        heading = head.group(1).strip() if head else title
        paras = [p.strip() for p in section.split("\n\n") if p.strip()]
        cur = ""
        for p in paras:
            if len(cur) + len(p) + 2 <= MAX_CHARS:
                cur = (cur + "\n\n" + p).strip()
                continue
            if cur:
                rows.append((heading, cur))
            while len(p) > MAX_CHARS:
                rows.append((heading, p[:MAX_CHARS]))
                p = p[MAX_CHARS - OVERLAP:]
            cur = p
        if cur:
            rows.append((heading, cur))

    out = []
    for i, (heading, content) in enumerate(rows):
        if len(content) < 30:
            continue
        cid = hashlib.sha1(f"{rel}|{heading}|{i}".encode("utf-8")).hexdigest()[:20]
        out.append({
            "id": cid,
            "document": f"{title} / {heading}\n{content}",
            "metadata": {"path": rel, "title": title, "heading": heading, "mtime": mtime, "sec": sec_i},
        })
    return out


def get_collection(reset: bool = False):
    ef = DefaultEmbeddingFunction()
    client = open_client("rag", reset=reset)
    return ensure_collection(client, COLLECTION, DIM, embedding_function=ef, distance="cosine", reset=reset)


def cmd_ingest(args) -> None:
    if not os.path.isdir(args.source):
        sys.exit(f"目录不存在: {args.source}")
    coll = get_collection()
    t0 = time.time()
    seen: set[str] = set()
    batch: list[dict] = []
    n_files = n_chunks = 0

    def flush():
        nonlocal n_chunks
        if not batch:
            return
        coll.upsert(
            ids=[r["id"] for r in batch],
            documents=[r["document"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
        )
        n_chunks += len(batch)
        print(f"  已入库 {n_chunks} 块（{time.time() - t0:.1f}s）", flush=True)
        batch.clear()

    for path in iter_md(args.source, args.limit):
        n_files += 1
        for row in chunk_file(path, args.source):
            seen.add(row["id"])
            batch.append(row)
            if len(batch) >= args.batch:
                flush()
    flush()
    coll.refresh_index()

    print(f"\n完成：文件 {n_files} 个，切块 {n_chunks} 块，耗时 {time.time() - t0:.1f}s，库内总数 {coll.count()}")

    if args.prune and args.limit != 0:
        sys.exit("拒绝执行：--prune 会删掉本次未见的块，必须配合 --limit 0（全量）使用。")

    if args.prune:
        existing = []
        offset = 0
        while True:
            page = coll.get(limit=1000, offset=offset, include=[])
            ids = page["ids"]
            if not ids:
                break
            existing.extend(ids)
            offset += len(ids)
        stale = [i for i in existing if i not in seen]
        if stale:
            for i in range(0, len(stale), 500):
                coll.delete(ids=stale[i:i + 500])
            coll.refresh_index()
        print(f"prune：删除陈旧块 {len(stale)} 个")


def cmd_search(args) -> None:
    coll = get_collection()
    k = args.k
    include = ["documents", "metadatas"]

    if args.mode == "vector":
        res = coll.query(query_texts=[args.query], n_results=k, include=include)
    elif args.mode == "keyword":
        res = coll.hybrid_search(
            query={"where_document": {"$contains": args.query}, "n_results": k * 3},
            knn=None, n_results=k, include=include,
        )
    else:
        res = coll.hybrid_search(
            query={"where_document": {"$contains": args.query}, "n_results": k * 3},
            knn={"query_texts": [args.query], "n_results": k * 3},
            rank={"rrf": {}}, n_results=k, include=include,
        )

    ids = res["ids"][0]
    if not ids:
        print("没有命中。试试 --mode vector，或换一个更具体的词。")
        return
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    scores = res.get("distances", [[]])[0]

    print(f"模式={args.mode}  命中 {len(ids)} 条")
    for rank, (cid, doc, meta) in enumerate(zip(ids, docs, metas), 1):
        score = scores[rank - 1] if rank - 1 < len(scores) else None
        snippet = re.sub(r"\s+", " ", doc)[:160]
        print(f"\n{rank}. score={score if score is None else round(float(score), 4)}  {meta['path']}  §{meta['heading']}")
        print(f"   {snippet}")


def cmd_stats(args) -> None:
    coll = get_collection()
    total = coll.count()
    paths = Counter()
    offset = 0
    while True:
        page = coll.get(limit=1000, offset=offset, include=["metadatas"])
        if not page["ids"]:
            break
        for m in page["metadatas"]:
            paths[m.get("path", "?")] += 1
        offset += len(page["ids"])
    print(f"总块数: {total}  覆盖文件: {len(paths)}")
    for p, c in paths.most_common(10):
        print(f"  {c:4d}  {p}")


def cmd_clear(args) -> None:
    client = open_client("rag")
    if client.has_collection(COLLECTION):
        client.delete_collection(COLLECTION)
    print("已删除 notes 集合")


def main() -> None:
    ap = argparse.ArgumentParser(description="Obsidian 笔记 RAG（pyseekdb）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="导入/增量更新笔记")
    p.add_argument("--source", default=DEFAULT_SOURCE)
    p.add_argument("--limit", type=int, default=60, help="最多处理多少个 md 文件，0=全部")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--prune", action="store_true", help="删除本次未见的旧块（仅全量导入时用）")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("search", help="检索")
    p.add_argument("query")
    p.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    p.add_argument("-k", type=int, default=8)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("stats", help="看库内规模")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("clear", help="清空 notes 集合")
    p.set_defaults(func=cmd_clear)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
