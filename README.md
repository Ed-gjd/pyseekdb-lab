# pyseekdb 实验台

用一个本地嵌入式 seekdb，把"文字变向量、按意思找、按字面找、两路混合"完整跑一遍。

## 环境

- WSL Ubuntu 24.04 / Python 3.12
- pyseekdb 1.4.0.post1 + pylibseekdb 1.4.0.post2
- 默认 embedding：all-MiniLM-L6-v2（384 维，本地 ONNX，87MB）

## 路径

```text
代码：  ~/pyseekdb-lab/
库文件：~/pyseekdb-data/seekdb.db
```

库文件必须在 WSL 原生盘：实测嵌入式 seekdb 在 `/mnt/c`（9p）上 `seekdb_open failed: code=-1`。
可用环境变量 `SEEKDB_LAB_DB` 改库路径。

## 脚本

```text
00_hello.py           4 张卡片的最小例子：语义 / 字面 / 混合 / 标签筛选
01_crud_filter.py     8 家公司：CRUD、6 种过滤、中文全文、分页、16 项断言
02_retrieval_eval.py  24 篇语料、12 题：Recall@3、MRR、中英语义余量
03_notes_rag.py       Obsidian 笔记切块入库 + 检索（未实测）
04_fork_bench.py      fork 隔离 + 3000 条压测（未实测）
common.py             建库、建集合、Schema 封装
```

## 运行

```bash
cd ~/pyseekdb-lab
.venv/bin/python 00_hello.py
.venv/bin/python 01_crud_filter.py
.venv/bin/python 02_retrieval_eval.py
.venv/bin/python 03_notes_rag.py ingest --limit 60
.venv/bin/python 03_notes_rag.py search "双目相机 标定" -k 8
.venv/bin/python 04_fork_bench.py --n 3000 --queries 100
```

`02` 会把结果写进 `results/02_eval.json`，`04` 写 `results/04_bench.json`。

## 已实测结论

- `01`：16 项断言全 PASS。
- `02`：V Recall@3=0.917 / MRR=0.854；K 0.667 / 0.583；H 0.917 / 0.757。
  **混合没有超过纯向量**：两路都出现的文档会累积 RRF 分数，只在一路拿第一的会被挤掉。
- 中文余量 +0.265 vs 英文 +0.360（默认模型以英文语料训练）。

## 坑（都实测过）

1. 嵌入式不会自动建库，先 `AdminClient.create_database`。
2. `get_or_create_collection()` 默认 384 维；自定义维度必须显式 `Schema`。
3. `use_namespace=True` 仅 LakeBase，嵌入式报错。
4. 库文件不能放 `/mnt/c`（9p）。
5. wheel 没有注册 `pyseekdb` 命令，CLI 用 `from pyseekdb.cli.main import main` 调。
6. `add` 后要 `refresh_index()` 才能被文本/混合检索看到。

更完整的原理、DDL、SQL、模型档案见项目文档。
