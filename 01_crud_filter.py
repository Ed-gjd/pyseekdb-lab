#!/usr/bin/env python3
"""01 CRUD 与过滤：8 家公司，显式 4 维向量，把写操作和过滤语法全部走一遍。

运行：
    .venv/bin/python 01_crud_filter.py

为什么用显式向量而不是文本 embedding：
这一课只验证"数据库行为"，不验证"语义质量"。显式向量让距离可手算、结果可预测，
出问题时能一眼区分是数据问题还是模型问题。
"""

import sys

from common import ensure_collection, open_client, top_ids

DIM = 4
# id, 文档, 元数据, 向量
ROWS = [
    ("c1", "深圳市华强电路板有限公司，小批量 PCB 打样", {"city": "深圳", "industry": "pcb", "priority": 92, "tags": ["PCB", "小批量"], "founded": 2008}, [1.0, 0.0, 0.0, 0.0]),
    ("c2", "深圳捷兴多层板厂，专注工控板", {"city": "深圳", "industry": "pcb", "priority": 85, "tags": ["PCB", "工控"], "founded": 2012}, [0.95, 0.05, 0.0, 0.0]),
    ("c3", "杭州云深处四足机器人整机厂", {"city": "杭州", "industry": "robotics", "priority": 88, "tags": ["四足", "整机"], "founded": 2016}, [0.0, 1.0, 0.0, 0.0]),
    ("c4", "杭州机器人关节模组供应商", {"city": "杭州", "industry": "robotics", "priority": 76, "tags": ["关节", "模组"], "founded": 2019}, [0.05, 0.95, 0.0, 0.0]),
    ("c5", "上海芯片设计服务公司，RISC-V 方向", {"city": "上海", "industry": "chip", "priority": 95, "tags": ["芯片", "RISC-V"], "founded": 2015}, [0.0, 0.0, 1.0, 0.0]),
    ("c6", "深圳车载激光雷达供应商", {"city": "深圳", "industry": "lidar", "priority": 90, "tags": ["激光雷达", "车规"], "founded": 2014}, [0.0, 0.0, 0.0, 1.0]),
    ("c7", "苏州工业激光雷达扫描仪厂商", {"city": "苏州", "industry": "lidar", "priority": 68, "tags": ["激光雷达", "工业"], "founded": 2011}, [0.1, 0.0, 0.0, 0.9]),
    ("c8", "东莞精密模具与注塑厂", {"city": "东莞", "industry": "mold", "priority": 72, "tags": ["模具", "注塑"], "founded": 2005}, [0.5, 0.5, 0.0, 0.0]),
]

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -> {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def main() -> None:
    client = open_client("demo", reset=True)
    coll = ensure_collection(client, "companies", DIM, distance="l2", reset=True)

    ids = [r[0] for r in ROWS]
    docs = [r[1] for r in ROWS]
    metas = [r[2] for r in ROWS]
    embs = [r[3] for r in ROWS]

    # ---------- 写 ----------
    coll.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
    coll.refresh_index()
    check("add 批量写入 8 条", coll.count() == 8, f"count={coll.count()}")

    # ---------- 读 + 语义排序 ----------
    r = coll.query(query_embeddings=[[1.0, 0.0, 0.0, 0.0]], n_results=2)
    check("query 最近邻顺序", top_ids(r) == ["c1", "c2"], f"got={top_ids(r)}")
    print("     distances:", r["distances"][0])

    # ---------- 元数据过滤 ----------
    def filtered(where: dict, n: int = 10) -> list[str]:
        return top_ids(coll.query(query_embeddings=[[1.0, 0.0, 0.0, 0.0]], n_results=n, where=where))

    check("等值过滤 city=深圳", set(filtered({"city": "深圳"})) == {"c1", "c2", "c6"}, f"{filtered({'city': '深圳'})}")
    check("$in 城市", set(filtered({"city": {"$in": ["杭州", "上海"]}})) == {"c3", "c4", "c5"}, f"{filtered({'city': {'$in': ['杭州', '上海']}})}")
    check("$gte 优先级", set(filtered({"priority": {"$gte": 90}})) == {"c1", "c5", "c6"}, f"{filtered({'priority': {'$gte': 90}})}")
    check("$and 组合", set(filtered({"$and": [{"city": "深圳"}, {"industry": "pcb"}]})) == {"c1", "c2"}, f"{filtered({'$and': [{'city': '深圳'}, {'industry': 'pcb'}]})}")
    check("$or 组合", set(filtered({"$or": [{"city": "上海"}, {"industry": "lidar"}]})) == {"c5", "c6", "c7"}, "上海或激光雷达")
    check("数组字段 $in", set(filtered({"tags": {"$in": ["激光雷达"]}})) == {"c6", "c7"}, "tags 含激光雷达")

    # ---------- 全文（IK 中文分词） ----------
    r = coll.query(query_embeddings=[[1.0, 0.0, 0.0, 0.0]], n_results=10, where_document={"$contains": "激光雷达"})
    check("全文检索 $contains=激光雷达", set(top_ids(r)) == {"c6", "c7"}, f"{top_ids(r)}")

    r = coll.query(
        query_embeddings=[[1.0, 0.0, 0.0, 0.0]], n_results=10,
        where={"city": "深圳"}, where_document={"$contains": "激光雷达"},
    )
    check("元数据 + 全文 双重过滤", top_ids(r) == ["c6"], f"{top_ids(r)}")

    # ---------- 分页 ----------
    page = coll.get(limit=3, offset=2, include=["documents"])
    check("get 分页 offset=2", page["ids"] == ["c3", "c4", "c5"], f"{page['ids']}")

    # ---------- 更新 ----------
    coll.update(ids=["c1"], metadatas={"city": "深圳", "industry": "pcb", "priority": 99, "tags": ["PCB", "小批量"], "founded": 2008})
    m = coll.get(ids=["c1"])["metadatas"][0]
    check("update 改元数据", m["priority"] == 99, f"priority={m['priority']}")

    # ---------- upsert ----------
    coll.upsert(
        ids=["c1"], embeddings=[[1.0, 0.0, 0.0, 0.0]],
        documents=["深圳市华强电路板有限公司，已通过 IATF16949 车规认证"],
        metadatas=[{"city": "深圳", "industry": "pcb", "priority": 100, "tags": ["PCB", "车规"], "founded": 2008}],
    )
    doc1 = coll.get(ids=["c1"])["documents"][0]
    check("upsert 覆盖已有 id，条数不变", coll.count() == 8 and "IATF16949" in doc1, f"count={coll.count()}")

    coll.upsert(
        ids=["c9"], embeddings=[[0.5, 0.5, 0.0, 0.0]],
        documents=["佛山压铸厂"], metadatas=[{"city": "佛山", "industry": "die_cast", "priority": 60, "tags": ["压铸"]}],
    )
    check("upsert 新 id 插入", coll.count() == 9, f"count={coll.count()}")

    # ---------- 删除 ----------
    coll.delete(ids=["c9"])
    check("按 id 删除", coll.count() == 8, f"count={coll.count()}")

    coll.delete(where={"city": "杭州"})
    check("按条件删除 city=杭州", coll.count() == 6 and not coll.get(where={"city": "杭州"})["ids"], f"count={coll.count()}")

    print("peek:", coll.peek(3)["ids"])

    print("\n" + ("全部通过" if not FAILS else f"失败 {len(FAILS)} 项: {FAILS}"))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
