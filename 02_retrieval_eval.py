#!/usr/bin/env python3
"""02 三路检索评测：24 篇技术短文、12 个问题，真算 Recall@3 和 MRR。

三路：
    V = 纯向量 query()
    K = 纯全文 hybrid_search(query=..., knn=None)
    H = 混合检索 hybrid_search(query=..., knn=..., rank={"rrf": {}})

运行：
    .venv/bin/python 02_retrieval_eval.py

结果同时写入 results/02_eval.json，方便你改语料后对比。
"""

import json
import math
import os
import time

from common import ensure_collection, open_client, top_ids
from pyseekdb import DefaultEmbeddingFunction

DIM = 384

CORPUS = {
    "b01": "Lithium nickel manganese cobalt oxide cells store more energy than lithium iron phosphate, but they degrade faster at high temperature.",
    "b02": "A battery management system estimates state of charge by combining coulomb counting with open circuit voltage measurements.",
    "b03": "Thermal runaway begins when a short circuit heats a cell above 150 Celsius, and propagation to neighbouring cells can ignite the whole pack.",
    "b04": "Fast charging above 2C accelerates lithium plating on the graphite anode and shortens cycle life.",
    "b05": "The solid electrolyte interphase forms on the anode during the first charge and protects the electrolyte from further decomposition.",
    "b06": "Prismatic cells are stacked into modules with aluminium cooling plates that carry glycol coolant.",
    "r01": "A quadruped robot uses inverse kinematics to place each foot at a desired position relative to its torso.",
    "r02": "Model predictive control keeps a quadruped balanced on uneven terrain by planning ground reaction forces a few hundred milliseconds ahead.",
    "r03": "Visual inertial odometry fuses camera features with IMU preintegration to estimate robot pose in real time.",
    "r04": "A lidar odometry pipeline registers consecutive point clouds with ICP and feeds the result into a pose graph.",
    "r05": "Whole body control coordinates arm and base motions so that a mobile manipulator can grasp a moving object.",
    "r06": "Series elastic actuators place a spring between motor and joint, making contact tasks safer and more forgiving.",
    "s01": "A standard cell library defines the area, delay, and power of logic gates used during synthesis.",
    "s02": "Multiple patterning lets fabs print features smaller than the wavelength of deep ultraviolet lithography.",
    "s03": "Chiplet packaging connects small dies through a silicon interposer with high bandwidth and low latency.",
    "s04": "The RISC-V vector extension provides variable length SIMD instructions for machine learning and signal processing.",
    "s05": "Static timing analysis checks setup and hold constraints across every path in a placed and routed design.",
    "s06": "Direct to chip liquid cooling removes heat from server accelerators that dissipate more than 700 watts.",
    "v01": "A B tree index keeps keys sorted so range scans and point lookups both run in logarithmic time.",
    "v02": "HNSW builds a hierarchical proximity graph, and the ef_search parameter trades recall against query latency.",
    "v03": "Product quantization compresses vectors into short codes so that billions of embeddings fit in memory.",
    "v04": "Write ahead logging guarantees durability by appending every mutation before the page is flushed.",
    "v05": "Snapshot isolation lets readers see a consistent version of the database without blocking writers.",
    "v06": "Reciprocal rank fusion merges two ranked lists by summing one over a constant plus each rank.",
}

# type, 问题, 全文腿用的关键词, 期望文档
QUERIES = [
    ("keyword", "thermal runaway propagation", "propagation", "b03"),
    ("keyword", "RISC-V vector extension", "RISC-V", "s04"),
    ("keyword", "HNSW ef_search parameter", "ef_search", "v02"),
    ("keyword", "quadruped gait controller", "quadruped", "r02"),
    ("keyword", "solid electrolyte interphase", "interphase", "b05"),
    ("keyword", "liquid cooling server accelerators", "liquid", "s06"),
    ("paraphrase", "why do electric car batteries catch fire", "battery", "b03"),
    ("paraphrase", "how do robots keep their balance on rough ground", "robot", "r02"),
    ("paraphrase", "shrinking transistors without extreme ultraviolet light", "transistor", "s02"),
    ("paraphrase", "finding similar paragraphs without checking every one", "similar", "v02"),
    ("paraphrase", "cooling server racks with liquid", "cooling", "s06"),
    ("paraphrase", "what makes a database index fast at scale", "index", "v01"),
]

K = 5


def rank_of(ids: list[str], target: str) -> int:
    return ids.index(target) + 1 if target in ids else 0


def run() -> dict:
    ef = DefaultEmbeddingFunction()
    client = open_client("eval", reset=True)
    coll = ensure_collection(client, "papers", DIM, embedding_function=ef, distance="cosine", reset=True)

    ids = list(CORPUS)
    coll.add(ids=ids, documents=[CORPUS[i] for i in ids], metadatas=[{"topic": i[0]} for i in ids])
    coll.refresh_index()

    rows = []
    t0 = time.time()
    for qtype, query, kw, target in QUERIES:
        vec = top_ids(coll.query(query_texts=[query], n_results=K))
        kwd = top_ids(coll.hybrid_search(
            query={"where_document": {"$contains": kw}, "n_results": 20},
            knn=None, n_results=K,
        ))
        hyb = top_ids(coll.hybrid_search(
            query={"where_document": {"$contains": kw}, "n_results": 20},
            knn={"query_texts": [query], "n_results": 20},
            rank={"rrf": {}}, n_results=K,
        ))

        rv, rk, rh = rank_of(vec, target), rank_of(kwd, target), rank_of(hyb, target)
        rows.append({"type": qtype, "query": query, "kw": kw, "target": target,
                     "rank": {"V": rv, "K": rk, "H": rh}})

        mark = lambda r: "✓" if 1 <= r <= 3 else "·"  # noqa: E731
        fmt = lambda r: f"{r:>2d}" if r else " -"  # noqa: E731
        print(f"{qtype:10s} {query:52s} V:{fmt(rv)}{mark(rv)}  K:{fmt(rk)}{mark(rk)}  H:{fmt(rh)}{mark(rh)}")

    def hit3(rs, m):
        return sum(1 for r in rows if 1 <= r["rank"][m] <= 3) / len(rows)

    def mrr(rs, m):
        return sum(1.0 / r["rank"][m] for r in rows if r["rank"][m]) / len(rows)

    print("\n汇总（12 题）")
    for m in ("V", "K", "H"):
        print(f"  {m}: Recall@3={hit3(rows, m):.3f}  MRR={mrr(rows, m):.3f}")

    print("\n按问题类型拆开")
    for qtype in ("keyword", "paraphrase"):
        sub = [r for r in rows if r["type"] == qtype]
        for m in ("V", "K", "H"):
            h = sum(1 for r in sub if 1 <= r["rank"][m] <= 3) / len(sub)
            print(f"  {qtype:10s} {m}: Recall@3={h:.3f}")

    # 中文余量诊断：同一个模型，中文 vs 英文的相似度差距
    def cos(a, b):
        return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

    zh_docs = ["深圳的PCB电路板制造商", "杭州机器人创业公司", "上海芯片设计公司", "深圳激光雷达供应商"]
    zh_q = "深圳的电路板工厂"
    zv, qz = ef(zh_docs), ef([zh_q])[0]
    en_q = ef(["PCB factory in Shenzhen"])[0]
    en_docs = ["Shenzhen PCB manufacturer with 20 years experience",
               "Hangzhou robotics startup building quadruped robots",
               "Shanghai chip design house focused on RISC-V",
               "Shenzhen lidar supplier for autonomous driving"]
    ev = ef(en_docs)
    zh_cos = [cos(qz, v) for v in zv]
    en_cos = [cos(en_q, v) for v in ev]
    print("\n中文/英文 语义余量诊断（all-MiniLM-L6-v2）")
    for d, c in zip(zh_docs, zh_cos):
        print(f"  ZH cos={c:.3f}  {d}")
    for d, c in zip(en_docs, en_cos):
        print(f"  EN cos={c:.3f}  {d}")
    print(f"  ZH 正确项领先错误项: {zh_cos[0] - max(zh_cos[1:]):+.3f}")
    print(f"  EN 正确项领先错误项: {en_cos[0] - max(en_cos[1:]):+.3f}")

    result = {
        "elapsed_sec": round(time.time() - t0, 2),
        "queries": rows,
        "recall3": {m: round(hit3(rows, m), 4) for m in ("V", "K", "H")},
        "mrr": {m: round(mrr(rows, m), 4) for m in ("V", "K", "H")},
        "by_type": {
            t: {m: round(sum(1 for r in rows if r["type"] == t and 1 <= r["rank"][m] <= 3)
                         / max(1, sum(1 for r in rows if r["type"] == t)), 4) for m in ("V", "K", "H")}
            for t in ("keyword", "paraphrase")
        },
        "zh_margin": {"cos": [round(c, 4) for c in zh_cos],
                      "lead": round(zh_cos[0] - max(zh_cos[1:]), 4)},
        "en_margin": {"cos": [round(c, 4) for c in en_cos],
                      "lead": round(en_cos[0] - max(en_cos[1:]), 4)},
    }
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "02_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {out}")
    return result


if __name__ == "__main__":
    run()
