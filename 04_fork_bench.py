#!/usr/bin/env python3
"""04 fork 实验分支 + 规模压测。

A 段：fork 一个集合，在副本上改数据，验证原集合逐条不变。这是做 A/B、
      换切分策略、换 embedding 模型时最省事的快照手段。

B 段：写入 N 条 384 维随机向量，测插入吞吐与查询 P50/P95/P99。
      注意：库在 /mnt/c（9p 文件系统）上，写入会比真实服务器慢，报告里只看相对量。

运行：
    .venv/bin/python 04_fork_bench.py --n 3000 --queries 100
"""

import argparse
import json
import os
import time

import numpy as np

from common import ensure_collection, open_client

DIM = 384


def fork_demo(client) -> dict:
    coll = ensure_collection(client, "fork_demo", 4, distance="l2", reset=True)
    if client.has_collection("fork_demo_v2"):
        client.delete_collection("fork_demo_v2")

    coll.add(
        ids=["a", "b", "c", "d", "e"],
        embeddings=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0]],
        documents=["alpha", "bravo", "charlie", "delta", "echo"],
        metadatas=[{"v": 1} for _ in range(5)],
    )
    coll.refresh_index()

    v2 = coll.fork("fork_demo_v2")
    v2.upsert(ids=["a"], embeddings=[[1, 0, 0, 0]], documents=["alpha v2"], metadatas=[{"v": 2}])
    v2.upsert(ids=["f"], embeddings=[[0.5, 0.5, 0, 0]], documents=["foxtrot"], metadatas=[{"v": 2}])

    original = coll.get(ids=["a"])["documents"][0]
    forked = v2.get(ids=["a"])["documents"][0]
    ok = original == "alpha" and forked == "alpha v2" and coll.count() == 5 and v2.count() == 6
    print(f"[{'PASS' if ok else 'FAIL'}] fork 隔离：原库 a={original!r} 副本 a={forked!r}，count 5/6")
    print(f"       原库: {coll.peek(10)['ids']}")
    print(f"       副本: {v2.peek(10)['ids']}")

    client.delete_collection("fork_demo_v2")
    return {"ok": ok, "original_count": coll.count(), "fork_count": 6}


def pct(xs: list[float], p: float) -> float:
    return float(np.percentile(xs, p))


def bench(client, n: int, queries: int) -> dict:
    coll = ensure_collection(client, "bench_vectors", DIM, distance="l2", reset=True)
    rng = np.random.default_rng(42)
    data = rng.normal(size=(n, DIM)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)

    t0 = time.time()
    batch = 500
    for i in range(0, n, batch):
        part = data[i:i + batch]
        coll.add(
            ids=[f"v{j}" for j in range(i, i + len(part))],
            embeddings=part.tolist(),
            metadatas=[{"bucket": j % 10} for j in range(i, i + len(part))],
        )
        print(f"  写入 {min(i + batch, n)}/{n}  {time.time() - t0:.1f}s", flush=True)
    insert_sec = time.time() - t0
    coll.refresh_index()
    refresh_sec = time.time() - t0 - insert_sec

    results = {}
    for k in (5, 20):
        lat = []
        for _ in range(queries):
            q = rng.normal(size=DIM).astype(np.float32)
            q /= np.linalg.norm(q)
            t = time.perf_counter()
            r = coll.query(query_embeddings=[q.tolist()], n_results=k)
            lat.append((time.perf_counter() - t) * 1000)
            assert len(r["ids"][0]) == k
        results[k] = {
            "p50_ms": round(pct(lat, 50), 3),
            "p95_ms": round(pct(lat, 95), 3),
            "p99_ms": round(pct(lat, 99), 3),
        }
        print(f"  k={k}: p50={results[k]['p50_ms']}ms p95={results[k]['p95_ms']}ms p99={results[k]['p99_ms']}ms")

    # 带元数据过滤的查询，验证 filter 注入 KNN 后仍然可用
    lat = []
    for _ in range(queries):
        q = rng.normal(size=DIM).astype(np.float32)
        q /= np.linalg.norm(q)
        t = time.perf_counter()
        coll.query(query_embeddings=[q.tolist()], n_results=10, where={"bucket": {"$in": [1, 2, 3]}})
        lat.append((time.perf_counter() - t) * 1000)
    results["filtered_k10"] = {"p50_ms": round(pct(lat, 50), 3), "p95_ms": round(pct(lat, 95), 3)}

    summary = {
        "n": n,
        "dim": DIM,
        "insert_sec": round(insert_sec, 2),
        "insert_rows_per_sec": round(n / insert_sec, 1),
        "refresh_sec": round(refresh_sec, 2),
        "query": results,
    }
    print(f"\n插入 {n} 条耗时 {insert_sec:.1f}s（{n / insert_sec:.1f} 行/秒），索引刷新 {refresh_sec:.1f}s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="压测写入条数")
    ap.add_argument("--queries", type=int, default=100)
    args = ap.parse_args()

    client = open_client("lab", reset=True)
    print("== A. fork 分支 ==")
    fork = fork_demo(client)
    print("\n== B. 压测 ==")
    bench_result = bench(client, args.n, args.queries)

    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "04_bench.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"fork": fork, "bench": bench_result}, f, ensure_ascii=False, indent=2)
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
