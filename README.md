# RAG-Tutorial: 本地 RAG 系统

基于 Ollama 的本地 RAG（检索增强生成）系统，实现 FAISS 向量检索 + BM25 关键词检索 + RRF 融合，完全离线运行，无需 API Key。

## 功能特性

- **混合检索**：FAISS 语义搜索 + BM25 关键词匹配 + RRF 倒数排名融合
- **本地运行**：基于 Ollama，数据不出本机，无需联网
- **中文支持**：BM25 使用 jieba 分词，优化中文检索效果
- **多格式文档**：支持 TXT、Markdown、PDF 文件
- **Web 界面**：Flask 聊天界面，支持流式响应、暗黑模式
- **文档管理**：上传/删除文档，拖拽上传
- **对话记忆**：多轮对话上下文记忆，最多保留 5 轮历史
- **聊天历史**：自动保存聊天记录，支持导出 Markdown

## 技术栈

| 组件 | 说明 |
|------|------|
| LLM | DeepSeek-R1:1.5b（通过 Ollama） |
| Embedding | nomic-embed-text（通过 Ollama） |
| 向量检索 | FAISS |
| 关键词检索 | BM25 + jieba 中文分词 |
| 融合算法 | RRF（Reciprocal Rank Fusion） |
| Web 框架 | Flask + SSE 流式响应 |
| 文档处理 | LangChain + PyPDF |

## 前置条件

1. **Python 3.10+**
2. **Ollama** 已安装并运行

```bash
# 安装 Ollama 后拉取模型
ollama pull deepseek-r1:1.5b
ollama pull nomic-embed-text
```

## 安装

```bash
git clone https://github.com/leisure0808/RAG-Tutorial.git
cd RAG-Tutorial

# 创建虚拟环境并安装依赖
uv venv
uv pip install -r requirements.txt

# 或者使用 pyproject.toml
uv sync
```

## 使用

### 命令行模式

```bash
# 激活虚拟环境
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux/macOS

# 交互式问答
python main.py

# 单次查询
python main.py -q "什么是RAG？"

# 重建索引
python main.py --rebuild
```

### Web 界面

```bash
python app.py
```

访问 http://localhost:5000 即可使用聊天界面。

**Web 界面功能：**
- 流式响应，实时显示生成内容
- 暗黑/明亮模式切换
- 左侧面板：文档管理与上传（支持拖拽）
- 右侧面板：聊天历史与导出
- 清空对话自动重置上下文

## 添加知识库文档

将文件放入 `data/` 目录，支持以下格式：

- `.txt` 纯文本
- `.md` Markdown
- `.pdf` PDF 文档

也可以通过 Web 界面上传文档（最大 50MB）。

添加文档后需要重建索引：

```bash
python main.py --rebuild
```

或在 Web 界面点击"重建索引"按钮。

## 检索参数

系统当前使用"全面检索"模式参数：

| 参数 | 值 | 说明 |
|------|-----|------|
| RETRIEVE_K | 10 | 各检索器返回结果数 |
| FUSION_K | 7 | RRF 融合后返回结果数 |
| RRF_K | 100 | RRF 算法平滑常数 |

可在 `main.py` 顶部调整这些参数。

## 项目结构

```
RAG-Tutorial/
├── main.py                 # 核心检索管线（CLI）
├── app.py                  # Flask Web 服务器
├── static/
│   └── index.html          # 聊天界面
├── data/                   # 知识库文档目录
├── faiss_index/            # FAISS 索引（自动生成）
├── bm25_index.pkl          # BM25 索引（自动生成）
├── requirements.txt        # Python 依赖
├── pyproject.toml          # 项目配置
└── README.md
```

## 示例问题

- 什么是 RAG？它有什么优势？
- RRF 算法是如何工作的？
- FAISS 和 BM25 分别适合什么场景？
- 如何部署 Ollama 模型？
- 混合检索相比单一检索有什么优势？

## License

MIT
