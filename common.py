"""公共工具：建库、建集合。

踩过的坑（实测）：
1. 嵌入式模式下 Client(database="xxx") 不会自动建库，必须先 AdminClient.create_database。
2. get_or_create_collection() 不给参数时默认挂 384 维 DefaultEmbeddingFunction，
   此时塞自定义维度的显式向量会报 1210。要自定义维度必须显式传 Schema。
"""

import os

import pyseekdb
from pyseekdb import (
    FulltextIndexConfig,
    HNSWConfiguration,
    Schema,
    VectorIndexConfig,
)

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
# 实测：嵌入式 seekdb 在 /mnt/c（9p/drvfs）上 open 失败（code=-1），
# 必须放在 WSL 原生文件系统（ext4）。代码可以留在 /mnt/c，库文件不行。
# 可用环境变量 SEEKDB_LAB_DB 覆盖。
DATA_DIR = os.path.expanduser("~/pyseekdb-data")
DB_PATH = os.environ.get("SEEKDB_LAB_DB", os.path.join(DATA_DIR, "seekdb.db"))


def open_client(database: str, reset: bool = False, db_path: str = DB_PATH):
    """打开（必要时创建）一个 database，返回 Client。"""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    admin = pyseekdb.AdminClient(path=db_path)
    names = {db.name for db in admin.list_databases()}

    if reset and database in names:
        admin.delete_database(database)
        names.discard(database)
    if database not in names:
        admin.create_database(database)

    return pyseekdb.Client(path=db_path, database=database)


def ensure_collection(
    client,
    name: str,
    dimension: int,
    embedding_function=None,
    distance: str = "l2",
    analyzer: str = "ik",
    reset: bool = False,
):
    """建集合；已存在则直接取回。显式给 Schema，避免默认 384 维的 surprise。"""
    if reset and client.has_collection(name):
        client.delete_collection(name)
    if client.has_collection(name):
        return client.get_collection(name, embedding_function)

    schema = Schema(
        vector_index=VectorIndexConfig(
            hnsw=HNSWConfiguration(dimension=dimension, distance=distance),
            embedding_function=embedding_function,
        ),
        fulltext_index=FulltextIndexConfig(analyzer=analyzer),
    )
    return client.create_collection(name, schema=schema)


def top_ids(result) -> list[str]:
    """query/hybrid_search 的返回都是 list-of-list，取第一组。"""
    return result["ids"][0]
