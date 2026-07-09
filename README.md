# RAG-Agent：本地文档问答智能体

基于 **LlamaIndex** + **DeepSeek Chat API** + **FastEmbed (BGE-small-zh)** 的轻量级 RAG 文档问答系统。

## 快速开始

### 1. 创建虚拟环境（推荐）
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置环境变量
```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
```

### 4. 放入文档
将你的 `.txt` 文档放入 `data/documents/` 目录。

### 5. 启动 Demo
```bash
python scripts/run_demo.py
```

## 项目结构
详见 [REQS.md](./REQS.md)

## 技术栈
| 组件     | 技术                        |
| -------- | --------------------------- |
| 框架     | LlamaIndex 0.10             |
| Embedding| FastEmbed + BGE-small-zh    |
| 大模型   | DeepSeek Chat API           |
| 向量存储 | LlamaIndex SimpleVectorStore|

## License
MIT
