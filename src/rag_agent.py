"""
=============================================================================
RAG Agent 主逻辑模块 (rag_agent.py)
=============================================================================
功能：
  1. 编排完整 RAG 流程：检索 → 重排 → 生成
  2. 集成文档加载、向量检索、LLM 推理、对话记忆四大模块
  3. 构建结构化 Prompt（系统指令 + 对话历史 + 参考资料 + 用户问题）
  4. 支持多轮对话追问（基于 ConversationMemory）
  5. 输出带来源引用的答案

使用方式：
  from src.rag_agent import RAGAgent

  agent = RAGAgent()
  answer = agent.query("什么是RAG?")
  print(answer.text)       # 回答正文
  print(answer.sources)    # 来源引用列表
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import settings
from src.llm_wrapper import get_llm, setup_llm
from src.vector_store import VectorStoreManager
from src.document_loader import DocumentLoader
from src.memory import ConversationMemory


# ---------------------------------------------------------------------------
# 1. 数据结构
# ---------------------------------------------------------------------------
@dataclass
class SourceInfo:
    """单条来源引用信息"""
    source_file: str                     # 来源文件名
    score: float                         # 相似度分数
    snippet: str                         # 片段预览（截取前 N 字符）
    chunk_index: Optional[int] = None    # 片段在源文档中的序号


@dataclass
class Answer:
    """RAG 问答结果"""
    text: str                            # 回答正文
    sources: list = field(default_factory=list)  # list[SourceInfo]

    def format(self, show_sources: bool = True) -> str:
        """格式化为可读字符串（含来源引用），供 Demo 打印。"""
        lines = [self.text]
        if show_sources and self.sources:
            lines.append("")
            lines.append("--- 参考来源 ---")
            for i, s in enumerate(self.sources, 1):
                lines.append(f"[{i}] {s.source_file} (相似度 {s.score:.3f})")
                lines.append(f"    {s.snippet}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. 默认系统提示词
# ---------------------------------------------------------------------------
DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手，请严格依据【参考资料】回答问题。\n"
    "要求：\n"
    "  1. 只使用参考资料中的信息作答，不要编造或引入外部知识；\n"
    "  2. 若参考资料不足以回答，请明确回答「根据现有资料无法回答」；\n"
    "  3. 回答应简洁、准确，使用中文；\n"
    "  4. 在回答末尾标注引用的来源编号，例如 [1][2]。"
)


# ---------------------------------------------------------------------------
# 2.5 查询改写提示词（指代消解）
# ---------------------------------------------------------------------------
QUERY_REWRITE_PROMPT = (
    "请根据【对话历史】，把【当前问题】改写成一个可以脱离历史、独立理解的检索查询，"
    "用于从知识库检索相关文档。\n"
    "规则：\n"
    "  1. 将「它 / 这个 / 那个 / 该 / 其」等指代词替换为对话历史中具体指代的对象；\n"
    "  2. 只输出改写后的查询文本，不要输出解释、引号或任何多余内容；\n"
    "  3. 若问题本身已足够明确，原样输出即可。\n\n"
    "【对话历史】\n{history}\n\n"
    "【当前问题】\n{question}\n\n"
    "改写后的查询："
)


# ---------------------------------------------------------------------------
# 3. RAG Agent 主类
# ---------------------------------------------------------------------------
class RAGAgent:
    """
    RAG 问答智能体：把「文档加载 → 向量检索 → 对话记忆 → LLM 生成」串成一条链路。

    典型生命周期：
      agent = RAGAgent()               # 初始化（自动加载/构建索引）
      ans = agent.query("什么是RAG?")  # 单轮问答
      ans = agent.query("它有什么优点?") # 多轮追问（自动带上历史）
      agent.clear_history()            # 清空对话历史
    """

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        force_rebuild: bool = False,
    ):
        """
        初始化 RAG Agent。

        Args:
            system_prompt: 自定义系统指令，默认使用 DEFAULT_SYSTEM_PROMPT
            force_rebuild: 是否强制重新加载文档并重建索引
        """
        # --- 1. LLM：创建实例并注入 LlamaIndex 全局配置 ---
        setup_llm()
        self._llm = get_llm()

        # --- 2. 文档加载（增量检测：有变更返回新 chunks，无变更返回空）---
        self._loader = DocumentLoader()
        documents = self._loader.load(force_reload=force_rebuild)

        # --- 3. 向量索引：有新文档则重建，否则从磁盘加载 ---
        self._store = VectorStoreManager()
        self._index = self._store.build_or_load_index(documents)
        self._ready = self._index is not None

        # --- 4. 对话记忆 ---
        self._memory = ConversationMemory()
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

        # --- 5. 打印就绪状态 ---
        if self._ready:
            stats = self._store.get_index_stats()
            print(f"[RAG] Agent 就绪: {stats.get('total_chunks', '?')} 个文档片段")
        else:
            print("[RAG] [WARN] 索引未就绪：请将 .txt 文档放入 "
                  f"{settings.documents_dir} 后重新初始化")

    # ------------------------------------------------------------------
    # 3.1 核心问答入口
    # ------------------------------------------------------------------
    def query(self, question: str, stream: bool = False) -> Answer:
        """
        发起一次问答（自动查询改写 + 检索 + 生成 + 记录对话记忆）。

        Args:
            question: 用户提问
            stream:   是否流式输出（逐 token 打印）

        Returns:
            Answer: 包含回答正文与来源引用的结果对象
        """
        if not question or not question.strip():
            return Answer("（问题为空）")

        question = question.strip()

        # --- 1. 查询改写：有历史时把指代词（它/这个等）替换为具体对象 ---
        retrieval_query = (
            self._rewrite_query(question) if self._ready else question
        )

        # --- 2. 检索 Top-K 相关片段（用改写后的独立查询）---
        nodes = self._store.retrieve(retrieval_query) if self._ready else []
        sources = self._to_sources(nodes)

        # --- 3. 构建结构化 Prompt ---
        context = self._format_context(nodes)
        prompt = self._build_prompt(question, context)

        # --- 4. 生成回答 ---
        answer_text = self._generate(prompt, stream=stream)

        # --- 5. 记录对话记忆（支撑下一轮追问）---
        self._memory.add_user_message(question)
        self._memory.add_assistant_message(answer_text)

        return Answer(text=answer_text, sources=sources)

    # ------------------------------------------------------------------
    # 3.2 查询改写（指代消解）
    # ------------------------------------------------------------------
    def _rewrite_query(self, question: str) -> str:
        """
        把带指代词的追问改写成可独立检索的查询。

        有对话历史时，调用 LLM 把「它有什么优点？」改写为「RAG有什么优点？」；
        无历史时直接返回原问题，不额外调用 LLM。
        """
        history = self._memory.get_context()
        if not history:
            return question

        prompt = QUERY_REWRITE_PROMPT.format(history=history, question=question)
        try:
            resp = self._llm.complete(prompt)
            rewritten = (resp.text or "").strip()
            # 清理模型可能额外输出的引号 / 空白
            rewritten = rewritten.strip("\"'“”‘’").strip()
            if not rewritten:
                return question
            if settings.verbose:
                print(f"[RAG] 查询改写: 「{question}」 → 「{rewritten}」")
            return rewritten
        except Exception as e:
            print(f"[RAG] 查询改写失败，回退到原问题: {e}")
            return question

    # ------------------------------------------------------------------
    # 3.3 LLM 生成（同步 / 流式）
    # ------------------------------------------------------------------
    def _generate(self, prompt: str, stream: bool = False) -> str:
        """
        调用 LLM 生成回答，失败时返回错误提示而非抛出异常。
        """
        try:
            if stream:
                pieces: list[str] = []
                for chunk in self._llm.stream_complete(prompt):
                    delta = chunk.delta or ""
                    pieces.append(delta)
                    print(delta, end="", flush=True)
                print()  # 流式结束补一个换行
                return "".join(pieces).strip()

            resp = self._llm.complete(prompt)
            return (resp.text or "").strip()

        except Exception as e:
            msg = f"[RAG] LLM 调用失败: {e}"
            print(msg)
            return msg

    # ------------------------------------------------------------------
    # 3.4 Prompt 构建
    # ------------------------------------------------------------------
    def _build_prompt(self, question: str, context: str) -> str:
        """
        组装最终发给 LLM 的 prompt：
          系统指令 + 对话历史 + 参考资料 + 用户问题
        """
        parts: list[str] = [self._system_prompt]

        history = self._memory.get_context()
        if history:
            parts.append(history)

        parts.append(f"【参考资料】\n{context}")
        parts.append(f"【用户问题】\n{question}")

        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # 3.5 检索结果 → 上下文文本
    # ------------------------------------------------------------------
    @staticmethod
    def _format_context(nodes) -> str:
        """把检索到的节点格式化为带编号的上下文文本。"""
        if not nodes:
            return "（未检索到相关参考资料）"

        blocks: list[str] = []
        for i, node in enumerate(nodes, 1):
            src = node.metadata.get("source_file", "未知")
            text = (node.text or "").strip()
            blocks.append(f"[{i}] 来源: {src}\n{text}")

        return "\n\n".join(blocks)

    # ------------------------------------------------------------------
    # 3.6 检索结果 → 来源引用列表
    # ------------------------------------------------------------------
    @staticmethod
    def _to_sources(nodes) -> list[SourceInfo]:
        """把检索到的节点转换为来源引用对象列表。"""
        return [
            SourceInfo(
                source_file=n.metadata.get("source_file", "未知"),
                score=round(n.score or 0.0, 4),
                snippet=(n.text or "").strip()[:120],
                chunk_index=n.metadata.get("chunk_index"),
            )
            for n in nodes
        ]

    # ------------------------------------------------------------------
    # 3.7 对话控制与状态
    # ------------------------------------------------------------------
    def clear_history(self) -> None:
        """清空对话历史（对应 Demo 的 /clear）。"""
        self._memory.clear()

    @property
    def is_ready(self) -> bool:
        """索引是否就绪。"""
        return self._ready

    def get_stats(self) -> dict:
        """返回索引与记忆的统计信息，便于调试。"""
        return {
            "index": self._store.get_index_stats(),
            "memory": self._memory.get_stats(),
        }


# ---------------------------------------------------------------------------
# 4. 模块自测入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    模块自测：验证「检索 → 生成 → 多轮追问」全流程。
    运行方式: python src/rag_agent.py
    """
    print("\n" + "=" * 60)
    print("  RAG Agent - 模块自测")
    print("=" * 60 + "\n")

    agent = RAGAgent()

    if not agent.is_ready:
        print("\n[自测] 索引未就绪，请先在 data/documents/ 放入 .txt 文档后重试")
        exit(1)

    # --- 测试 1: 单轮问答 ---
    print("[测试1] 单轮问答")
    print("-" * 40)
    ans1 = agent.query("什么是RAG?")
    print(ans1.format())

    # --- 测试 2: 多轮追问（指代消解，依赖对话记忆）---
    print("\n[测试2] 多轮追问（指代消解）")
    print("-" * 40)
    ans2 = agent.query("它有什么优点？")
    print(ans2.format())

    # --- 测试 3: 清空历史 ---
    print("\n[测试3] 清空对话历史")
    print("-" * 40)
    agent.clear_history()
    print("  已清空，记忆状态:", agent.get_stats()["memory"])

    print("\n" + "=" * 60)
    print("  RAG Agent 自测完成")
    print("=" * 60)
