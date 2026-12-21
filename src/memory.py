"""
=============================================================================
对话记忆管理模块 (memory.py)
=============================================================================
功能：
  1. 基于 LlamaIndex ChatMemoryBuffer 管理多轮对话历史
  2. 自动按 token 数截断旧消息（令牌预算管理）
  3. 支持获取格式化的历史上下文、追加消息、清空重置
  4. 为 RAG Agent 提供对话上下文，支撑追问和指代消解

使用方式：
  from src.memory import ConversationMemory

  memory = ConversationMemory()
  memory.add_user_message("什么是RAG?")
  memory.add_assistant_message("RAG是检索增强生成...")
  history = memory.get_context()  # 获取对话上下文
  memory.clear()                  # 清空历史
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import settings

# LlamaIndex 对话记忆核心
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.llms import ChatMessage, MessageRole


# ---------------------------------------------------------------------------
# 1. 对话记忆管理器
# ---------------------------------------------------------------------------
class ConversationMemory:
    """
    对话记忆管理器：封装 ChatMemoryBuffer，提供便捷的消息管理接口。

    核心特性：
      - 令牌预算管理：总 token 数超出限制时自动丢弃最旧消息
      - 轮次限制：可配置保留最近 N 轮对话
      - 历史格式化：输出可直接注入 LLM prompt 的上下文字符串
      - 线程安全：所有操作基于 ChatMemoryBuffer 内部锁

    消息结构：
      每条消息包含 role（user / assistant / system）和 content（文本内容）。
      存储在 ChatMemoryBuffer 内部，按照时间顺序排列。
    """

    def __init__(
        self,
        max_tokens: Optional[int] = None,
        max_history_rounds: Optional[int] = None,
    ):
        """
        初始化对话记忆。

        Args:
            max_tokens:         历史消息总 token 上限，超出则截断旧消息。
                                默认从 settings.max_chat_tokens 读取。
            max_history_rounds: 保留最近 N 轮对话（1 轮 = user + assistant）。
                                默认从 settings.max_chat_history 读取。
        """
        self.max_tokens = max_tokens or settings.max_chat_tokens
        self.max_history_rounds = max_history_rounds or settings.max_chat_history

        # 创建 LlamaIndex 内置的记忆缓冲区
        # token_limit: LlamaIndex 内部用 tokenizer 估算 token 数，
        #              超出限制时自动移除最旧的 message
        self._buffer = ChatMemoryBuffer(
            token_limit=self.max_tokens,
            # 不在这里设置 chat_store / chat_store_key，
            # 后续如需持久化记忆可扩展
        )

        # 轮次计数器（一轮 = user + assistant 各一条）
        self._round_count = 0

        print(f"[记忆] 对话记忆初始化完成")
        print(f"  Token 上限      : {self.max_tokens}")
        print(f"  轮次上限        : {self.max_history_rounds}")

    # ------------------------------------------------------------------
    # 2. 消息追加
    # ------------------------------------------------------------------
    def add_user_message(self, content: str) -> None:
        """
        追加一条用户消息到对话历史。

        Args:
            content: 用户的提问文本
        """
        if not content.strip():
            return

        msg = ChatMessage(role=MessageRole.USER, content=content.strip())
        self._buffer.put(msg)

        if settings.verbose:
            preview = content[:60].replace("\n", " ")
            print(f"[记忆] 追加 USER: {preview}...")

    def add_assistant_message(self, content: str) -> None:
        """
        追加一条助手（AI）回复到对话历史。

        Args:
            content: AI 的回答文本
        """
        if not content.strip():
            return

        msg = ChatMessage(role=MessageRole.ASSISTANT, content=content.strip())
        self._buffer.put(msg)

        # 每完成一轮（user + assistant），计数器 +1
        self._round_count += 1

        # 如果轮次超限，裁剪最旧的轮次
        self._trim_by_rounds()

        if settings.verbose:
            preview = content[:60].replace("\n", " ")
            print(f"[记忆] 追加 ASSISTANT: {preview}...")
            stats = self.get_stats()
            print(f"[记忆] 当前状态: {stats['total_messages']} 条消息, "
                  f"{stats['estimated_tokens']} tokens")

    def add_system_message(self, content: str) -> None:
        """
        追加一条系统消息（通常用于设定 AI 角色或行为约束）。

        Args:
            content: 系统指令文本
        """
        if not content.strip():
            return

        msg = ChatMessage(role=MessageRole.SYSTEM, content=content.strip())
        self._buffer.put(msg)

        if settings.verbose:
            preview = content[:60].replace("\n", " ")
            print(f"[记忆] 追加 SYSTEM: {preview}...")

    # ------------------------------------------------------------------
    # 3. 获取对话上下文
    # ------------------------------------------------------------------
    def get_context(self) -> str:
        """
        获取格式化的对话历史字符串，用于注入 LLM prompt。

        输出格式:
          --- 对话历史 ---
          User: 什么是RAG?
          Assistant: RAG是检索增强生成技术...
          User: 它有什么优点?
          Assistant: RAG可以减少幻觉...
          --- 结束 ---

        Returns:
            str: 格式化的对话历史文本。无历史时返回空字符串。
        """
        messages = self._buffer.get()

        if not messages:
            return ""

        lines = ["--- 对话历史 ---"]
        for msg in messages:
            role_label = self._role_to_label(msg.role)
            lines.append(f"{role_label}: {msg.content}")
        lines.append("--- 结束 ---")

        return "\n".join(lines)

    def get_messages(self) -> list[ChatMessage]:
        """
        获取原始消息列表（ChatMessage 对象列表）。

        Returns:
            list[ChatMessage]: 对话消息列表
        """
        return self._buffer.get()

    def get_last_n_messages(self, n: int) -> list[ChatMessage]:
        """
        获取最近 N 条消息。

        Args:
            n: 消息数量

        Returns:
            list[ChatMessage]: 最近 N 条消息
        """
        all_msgs = self._buffer.get()
        return all_msgs[-n:] if len(all_msgs) > n else all_msgs

    # ------------------------------------------------------------------
    # 4. 轮次裁剪
    # ------------------------------------------------------------------
    def _trim_by_rounds(self) -> None:
        """
        按轮次限制裁剪历史消息。

        如果当前轮次超过 max_history_rounds，从缓冲区头部移除最旧的消息。
        每轮 = 1 user + 1 assistant = 2 条消息。
        """
        if self.max_history_rounds <= 0:
            return

        all_msgs = self._buffer.get()
        total_msgs = len(all_msgs)

        # 目标：保留最近 max_history_rounds 轮
        # 实际要保留的消息数 = max_history_rounds * 2
        max_msgs = self.max_history_rounds * 2

        if total_msgs > max_msgs:
            # 裁剪：重建缓冲区，只保留最近的消息
            keep_msgs = all_msgs[-max_msgs:]
            self._buffer.reset()
            for msg in keep_msgs:
                self._buffer.put(msg)
            self._round_count = self.max_history_rounds

            if settings.verbose:
                print(f"[记忆] 轮次裁剪: {total_msgs} → {max_msgs} 条消息"
                      f" ({self.max_history_rounds} 轮)")

    # ------------------------------------------------------------------
    # 5. 清空
    # ------------------------------------------------------------------
    def clear(self) -> None:
        """清空全部对话历史。"""
        self._buffer.reset()
        self._round_count = 0
        print("[记忆] 对话历史已清空")

    # ------------------------------------------------------------------
    # 6. 统计
    # ------------------------------------------------------------------
    def get_stats(self) -> dict:
        """
        获取记忆状态统计。

        Returns:
            dict: 包含消息数、轮次、token 估算等统计信息
        """
        messages = self._buffer.get()
        total_chars = sum(len(m.content) for m in messages)

        # 粗略估算 token 数（中文约 1.5 字符/token，英文约 4 字符/token）
        # 这里用保守估计：2 字符 ≈ 1 token
        estimated_tokens = total_chars // 2

        return {
            "total_messages": len(messages),
            "total_rounds": self._round_count,
            "max_rounds": self.max_history_rounds,
            "total_chars": total_chars,
            "estimated_tokens": estimated_tokens,
            "token_limit": self.max_tokens,
            "usage_pct": (f"{estimated_tokens / self.max_tokens * 100:.1f}%"
                          if self.max_tokens > 0 else "N/A"),
        }

    # ------------------------------------------------------------------
    # 7. 上下文窗口构建（供 RAG Agent 使用）
    # ------------------------------------------------------------------
    def build_prompt_context(
        self,
        current_query: str,
        include_system: bool = False,
    ) -> str:
        """
        构建完整的 prompt 上下文：对话历史 + 当前问题。

        这是 RAG Agent 在发给 LLM 前调用的主要方法，
        将历史对话和当前查询组装为结构化 prompt。

        Args:
            current_query:  用户当前提问
            include_system: 是否包含系统消息

        Returns:
            str: 完整的上下文字符串
        """
        parts: list[str] = []

        # 1. 系统消息
        if include_system:
            sys_msgs = [
                m for m in self._buffer.get()
                if m.role == MessageRole.SYSTEM
            ]
            for msg in sys_msgs:
                parts.append(f"系统: {msg.content}")

        # 2. 对话历史
        history = self.get_context()
        if history:
            parts.append(history)

        # 3. 当前问题
        parts.append(f"当前问题: {current_query}")

        return "\n\n".join(parts)

    @property
    def is_empty(self) -> bool:
        """是否没有任何对话历史"""
        return len(self._buffer.get()) == 0

    # ------------------------------------------------------------------
    # 8. 辅助方法
    # ------------------------------------------------------------------
    @staticmethod
    def _role_to_label(role: MessageRole) -> str:
        """将 MessageRole 枚举转为中文标签"""
        mapping = {
            MessageRole.USER: "User",
            MessageRole.ASSISTANT: "Assistant",
            MessageRole.SYSTEM: "System",
        }
        return mapping.get(role, str(role))


# ---------------------------------------------------------------------------
# 9. 模块自测入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    模块自测：模拟多轮对话，验证消息追加、截断、上下文构建。
    运行方式: python src/memory.py
    """
    print("\n" + "=" * 60)
    print("  对话记忆管理 - 模块自测")
    print("=" * 60 + "\n")

    # --- 初始化 ---
    memory = ConversationMemory(max_tokens=500, max_history_rounds=3)

    # --- 模拟多轮对话 ---
    print("[测试1] 追加消息")
    print("-" * 40)

    conversations = [
        ("什么是向量数据库?", "向量数据库是一种专门用于存储和检索高维向量的数据库系统。"),
        ("它和传统数据库有什么区别?", "传统数据库处理结构化数据，向量数据库专门优化了相似度搜索。"),
        ("有哪些常见的向量数据库?", "常见的有Chroma、Milvus、Pinecone、Weaviate等。"),
        ("如何选择合适的向量数据库?", "需要考虑数据规模、性能需求、部署方式和预算等因素。"),
    ]

    for user_msg, assistant_msg in conversations:
        memory.add_user_message(user_msg)
        memory.add_assistant_message(assistant_msg)

    # --- 统计 ---
    print(f"\n[测试2] 状态统计")
    print("-" * 40)
    stats = memory.get_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # --- 上下文输出 ---
    print(f"\n[测试3] 对话上下文")
    print("-" * 40)
    context = memory.get_context()
    print(context)

    # --- Prompt 构建 ---
    print(f"\n[测试4] Prompt 上下文构建")
    print("-" * 40)
    prompt_ctx = memory.build_prompt_context("它们的价格如何?")
    print(prompt_ctx)

    # --- 清空 ---
    print(f"\n[测试5] 清空记忆")
    print("-" * 40)
    memory.clear()
    print(f"  is_empty: {memory.is_empty}")
    print(f"  清空后上下文: '{memory.get_context()}'")

    print("\n" + "=" * 60)
    print("  模块自测完成")
    print("=" * 60)
