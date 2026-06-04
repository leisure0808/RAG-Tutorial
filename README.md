# RAG Tutorial: FAISS + BM25 + RRF Hybrid Search

基于 Ollama 的本地 RAG 系统，实现向量检索 + BM25 关键词检索 + RRF 融合。

## 特性

- 完全本地运行，无需 API Key
- FAISS 向量检索（语义搜索）
- BM25 关键词检索（精确匹配）
- RRF 倒数排名融合算法
- 使用 Ollama + DeepSeek-R1 + nomic-embed-text

## 安装依赖

```bash
cd rag-tutorial
uv venv
uv pip install -r requirements.txt
```

或者使用 pyproject.toml：

```bash
uv sync
```

## 运行

```bash
# 激活虚拟环境
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# 运行
python main.py
```

## 项目结构

```
rag-tutorial/
├── main.py              # 主程序
├── pyproject.toml       # 依赖配置
├── data/
│   └── knowledge_base.txt  # 知识库
├── faiss_index/         # FAISS 索引（自动生成）
└── bm25_index.pkl       # BM25 索引（自动生成）
```

## 示例问题

- 什么是 RAG？
- RRF 算法是如何工作的？
- 混合检索有什么优势？
- 如何部署 Ollama 模型？
