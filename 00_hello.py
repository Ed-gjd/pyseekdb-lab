from common import ensure_collection, open_client
from pyseekdb import DefaultEmbeddingFunction

ef = DefaultEmbeddingFunction()
client = open_client("hello", reset=True)
coll = ensure_collection(client, "suppliers", 384, embedding_function=ef, distance="cosine", reset=True)

coll.add(
    ids=["s1", "s2", "s3", "s4"],
    documents=[
        "深圳华强电路板厂，做小批量 PCB 打样",
        "深圳激光雷达公司，做车载扫描仪",
        "杭州机器人公司，做四足机器人",
        "上海芯片设计公司，做 RISC-V",
    ],
    metadatas=[
        {"city": "深圳", "industry": "PCB"},
        {"city": "深圳", "industry": "激光雷达"},
        {"city": "杭州", "industry": "机器人"},
        {"city": "上海", "industry": "芯片"},
    ],
)
coll.refresh_index()
print("库里一共", coll.count(), "张卡片\n")

for q in ["给汽车做线路板的工厂", "激光雷达"]:
    print("=" * 50)
    print("问题：", q)
    v = coll.query(query_texts=[q], n_results=2)
    print("  按意思找：", v["ids"][0], "距离", [round(x, 3) for x in v["distances"][0]])
    print("            ", [d[:14] for d in v["documents"][0]])
    k = coll.hybrid_search(query={"where_document": {"$contains": q}, "n_results": 10}, knn=None, n_results=2)
    print("  按字面找：", k["ids"][0], [d[:14] for d in k["documents"][0]])
    h = coll.hybrid_search(
        query={"where_document": {"$contains": q}, "n_results": 10},
        knn={"query_texts": [q], "n_results": 10},
        rank={"rrf": {}}, n_results=2,
    )
    print("  两路混合：", h["ids"][0], [d[:14] for d in h["documents"][0]])

print("\n" + "=" * 50)
print("带标签筛选：只看深圳的")
r = coll.query(query_texts=["做硬件的公司"], n_results=5, where={"city": "深圳"})
print("  结果：", r["ids"][0], [m["city"] + "/" + m["industry"] for m in r["metadatas"][0]])
