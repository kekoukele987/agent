# RAG-Agent 项目需求文档

## 项目概述
从零构建一套本地可运行的 **文档问答智能体（RAG Agent）**，基于 LlamaIndex 框架，
支持本地 TXT 文档加载 → 语义分块 → 向量检索 → 大模型推理 → 对话问答。

---

## 技术选型与约束

| 层次         | 技术选型                                | 说明                           |
| ------------ | --------------------------------------- | ------------------------------ |
| 编程语言     | Python 3.10                             | 稳定版本，生态兼容性最佳       |
| Agent 框架   | LlamaIndex (>=0.10.0)                   | 成熟的 RAG 框架，封装检索+问答 |
| Embedding    | FastEmbed + BGE-small-zh-v1.5           | 本地离线，无需 API Key         |
| 大模型推理   | DeepSeek Chat API (deepseek-chat)       | 性价比高，中文能力强           |
| 向量数据库   | LlamaIndex 内置 SimpleVectorStore       | 轻量，无需额外部署             |
| 环境管理     | python-dotenv                           | .env 文件统一管理密钥和路径    |

---

## 功能需求

### 1. 文档加载与语义分块
- 支持加载本地 `.txt` 文件
- 使用 LlamaIndex `SimpleDirectoryReader` 加载文档
- 语义分块：`SentenceSplitter` 按句子边界分割，chunk_size=512，chunk_overlap=128
- 保留原文元数据（文件名、页码）

### 2. 本地向量存储
- 使用 FastEmbed 的 `BAAI/bge-small-zh-v1.5` 模型做本地 Embedding
- 向量存储使用 LlamaIndex `VectorStoreIndex`
- 持久化到本地 `storage/vector_store/` 目录
- 支持增量索引（新文档追加，已有文档跳过）

### 3. DeepSeek LLM 封装
- 封装 DeepSeek Chat API 为 LlamaIndex 兼容接口
- 支持流式输出
- 统一错误处理与重试机制
- 通过 `.env` 管理 API Key

### 4. RAG Agent 主逻辑
- 检索增强生成（Retrieve → Rerank → Generate）
- 支持对话记忆（ChatMemoryBuffer），保留最近 N 轮对话
- 支持追问与上下文理解
- 输出带来源引用

### 5. 启动入口 Demo
- 命令行交互式对话界面
- 启动时自动初始化索引
- 支持 `/clear` 清空对话历史
- 支持 `/exit` 退出

---

## 项目目录结构

```
rag-agent/
├── .env.example              # 环境变量模板（提交到 Git）
├── .env                      # 实际环境变量（不提交）
├── .gitignore                # Git 忽略规则
├── requirements.txt          # 全部依赖清单
├── README.md                 # 项目说明
├── REQS.md                   # 本需求文档
│
├── src/                      # 源代码目录
│   ├── __init__.py
│   ├── config.py             # 配置管理：读取 .env，统一配置入口
│   ├── document_loader.py    # 文档加载 + 语义分块模块
│   ├── vector_store.py       # 本地向量存储模块（Embedding + 索引 + 持久化）
│   ├── llm_wrapper.py        # DeepSeek Chat API 封装（LlamaIndex Custom LLM）
│   ├── rag_agent.py          # RAG Agent 主逻辑（检索 + 问答 + 对话记忆）
│   └── memory.py             # 对话记忆管理器
│
├── data/
│   └── documents/            # 存放待索引的 .txt 文档
│
├── storage/
│   └── vector_store/         # 向量索引持久化目录
│
├── scripts/
│   └── run_demo.py           # 启动入口 Demo（命令行交互）
│
└── tests/                    # 单元测试目录
    └── __init__.py
```

---

## 开发阶段规划

| 阶段 | 内容                                         | 输出文件                         |
| ---- | -------------------------------------------- | -------------------------------- |
| 1    | 项目目录结构 + 依赖清单                      | 全部目录 + requirements.txt      |
| 2    | 环境配置模块 (.env + config.py)              | src/config.py                    |
| 3    | 文档加载 & 语义分块模块                      | src/document_loader.py           |
| 4    | 本地向量存储模块                             | src/vector_store.py              |
| 5    | DeepSeek LLM 封装模块                        | src/llm_wrapper.py               |
| 6    | 对话记忆管理模块                             | src/memory.py                    |
| 7    | RAG Agent 主逻辑                             | src/rag_agent.py                 |
| 8    | 启动入口 Demo                                | scripts/run_demo.py              |

---

## 运行环境要求

- Python 3.10+
- 操作系统：Windows / Linux / macOS
- 网络：需要访问 api.deepseek.com（大模型推理）
- 磁盘：约 1GB（Embedding 模型首次下载约 400MB）
