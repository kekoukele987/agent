"""
=============================================================================
本地向量存储模块 (vector_store.py)
=============================================================================
功能：
  1. 使用 FastEmbed + BGE-small-zh-v1.5 做本地离线 Embedding
  2. 基于 LlamaIndex VectorStoreIndex 构建向量索引
  3. 索引持久化到本地磁盘（storage/vector_store/）
  4. 支持增量索引：已有索引从磁盘加载，新文档追加合并
  5. 提供 Retriever 检索器供 Agent 调用

使用方式：
  from src.vector_store import VectorStoreManager
  vsm = VectorStoreManager()
  index = vsm.build_or_load_index(documents)   # 自动判断构建/加载/合并
  retriever = vsm.get_retriever()              # 获取检索器
  nodes = retriever.retrieve("什么是RAG?")       # 检索相关片段
=============================================================================
"""

import os
import sys
from pathlib import Path
from typing import Optional

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import settings

# LlamaIndex 核心
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Document,
    StorageContext,
    load_index_from_storage,
    Settings as LlamaSettings,
)
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle
from llama_index.core.vector_stores import SimpleVectorStore

# FastEmbed 本地 Embedding
from llama_index.embeddings.fastembed import FastEmbedEmbedding


# ---------------------------------------------------------------------------
# 1. 向量存储管理器
# ---------------------------------------------------------------------------
class VectorStoreManager:
    """
    向量存储管理器：封装 Embedding 模型初始化、索引构建、持久化、检索。

    核心流程：
      首次运行: 文档 → FastEmbed 向量化 → VectorStoreIndex → 持久化到磁盘
      后续运行: 从磁盘加载索引 → 新文档追加合并 → 更新持久化
      纯查询:   从磁盘加载索引 → 获取 Retriever → 检索
    """

    def __init__(self):
        """初始化向量存储管理器"""
        # --- 持久化目录 ---
        self._persist_dir = str(settings.vector_store_dir)
        self._persist_dir_path = settings.vector_store_dir

        # --- 初始化 Embedding 模型（全局单例，整个 LlamaIndex 复用） ---
        # 将 FastEmbed 设为 LlamaIndex 全局默认 Embedding
        # 这样后续所有 VectorStoreIndex 都会自动使用它
        self._embed_model = FastEmbedEmbedding(
            model_name=settings.embedding_model,
            # batch_size: 批量编码的文本数
            batch_size=settings.embedding_batch_size,
            # device: "cpu" | "cuda" — 用 CPU 保证兼容性
            device=settings.embedding_device,
            # max_length: 单个文本最大 token 数，超过截断
            max_length=512,
            # threads: 并行线程数
            threads=4,
            # cache_dir: 模型下载缓存目录
            cache_dir=str(settings.project_root / "storage" / "models"),
        )

        # 将 Embedding 模型注入 LlamaIndex 全局配置
        # 之后所有 VectorStoreIndex / IngestionPipeline 都会自动使用
        LlamaSettings.embed_model = self._embed_model

        # 设置 chunk_size / chunk_overlap 全局默认值
        LlamaSettings.chunk_size = settings.chunk_size
        LlamaSettings.chunk_overlap = settings.chunk_overlap

        # --- 内部状态 ---
        self._index: Optional[VectorStoreIndex] = None
        self._retriever: Optional[BaseRetriever] = None

        print(f"[向量存储] 初始化完成")
        print(f"  Embedding模型  : {settings.embedding_model}")
        print(f"  计算设备        : {settings.embedding_device}")
        print(f"  持久化目录      : {self._persist_dir}")
        print(f"  全局分块大小    : {settings.chunk_size}")

    # ------------------------------------------------------------------
    # 2. 检查是否有已持久化的索引
    # ------------------------------------------------------------------
    def has_existing_index(self) -> bool:
        """
        检查持久化目录中是否已有向量索引数据。
        判断依据：目录下存在 docstore.json（LlamaIndex 持久化的标志文件）
        """
        docstore = self._persist_dir_path / "docstore.json"
        return docstore.exists()

    # ------------------------------------------------------------------
    # 3. 构建新索引（从文档列表）
    # ------------------------------------------------------------------
    def build_index(
        self,
        documents: list[Document],
        show_progress: bool = True,
    ) -> VectorStoreIndex:
        """
        从 Document 列表构建全新的向量索引并持久化。

        流程：
          1. 遍历每个 Document → Embedding 模型向量化 → 存入向量库
          2. 构建 VectorStoreIndex（包含 docstore、index_store、vector_store）
          3. 持久化到磁盘

        Args:
            documents:    已分块的 Document 列表（来自 DocumentLoader）
            show_progress: 是否显示进度条

        Returns:
            VectorStoreIndex: 构建好的索引对象
        """
        if not documents:
            raise ValueError("[向量存储] 文档列表为空，无法构建索引")

        print(f"[向量存储] 开始构建索引，共 {len(documents)} 个文档片段...")

        # VectorStoreIndex.from_documents() 内部自动：
        #   1. 用 LlamaSettings.embed_model 对每个 doc 做向量化
        #   2. 创建 SimpleVectorStore 存入向量
        #   3. 构建倒排索引
        self._index = VectorStoreIndex.from_documents(
            documents,
            show_progress=show_progress,
            # 不在此处设置 transformations ——
            # 文档已在 DocumentLoader 中分块完毕，无需二次分块
            transformations=[],  # 空列表 = 跳过内置分块管道
        )

        # 持久化
        self._persist()
        print(f"[向量存储] 索引构建完成，已持久化到 {self._persist_dir}")

        return self._index

    # ------------------------------------------------------------------
    # 4. 从磁盘加载已有索引
    # ------------------------------------------------------------------
    def load_index(self) -> Optional[VectorStoreIndex]:
        """
        从磁盘加载之前持久化的向量索引。

        Returns:
            VectorStoreIndex 或 None（如果磁盘无索引数据）
        """
        if not self.has_existing_index():
            print("[向量存储] [WARN] 磁盘无索引数据，请先 build_index()")
            return None

        print(f"[向量存储] 从磁盘加载索引: {self._persist_dir}")

        # 重建 StorageContext（包含向量存储、文档存储等）
        storage_context = StorageContext.from_defaults(
            persist_dir=self._persist_dir
        )

        # 从存储加载索引 —— 此时 Embedding 模型已通过 LlamaSettings 全局注入
        try:
            self._index = load_index_from_storage(
                storage_context,
                # 不传 embed_model，使用 LlamaSettings.embed_model 全局默认
            )
            print(f"[向量存储] [OK] 索引加载成功")
            return self._index

        except Exception as e:
            print(f"[向量存储] [ERR] 索引加载失败: {e}")
            print(f"[向量存储] 可能原因：Embedding 模型变更 / 版本不兼容"
                  f" → 请删除 {self._persist_dir} 目录后重新构建")
            return None

    # ------------------------------------------------------------------
    # 5. 智能构建/加载（主入口）
    # ------------------------------------------------------------------
    def build_or_load_index(
        self,
        documents: Optional[list[Document]] = None,
    ) -> Optional[VectorStoreIndex]:
        """
        智能决策：加载已有索引 还是 构建新索引。

        决策逻辑：
          ┌─ force_rebuild_index=True ──→ 强制重新构建
          ├─ 有新文档（documents 非空）──→ 重新构建
          ├─ 磁盘无索引 ────────────────→ 重新构建
          └─ 磁盘有索引 + 无新文档 ──────→ 从磁盘加载

        Args:
            documents: 新加载的文档列表（可能为空 = 无新文档）

        Returns:
            VectorStoreIndex 或 None
        """
        has_new_docs = documents is not None and len(documents) > 0
        has_stored_index = self.has_existing_index()

        # 场景1: 强制重建
        if settings.force_rebuild_index:
            print("[向量存储] 强制重建模式：将重新构建索引")
            if not has_new_docs:
                print("[向量存储] [WARN] 无新文档，将清空索引。"
                      "如不需要重建，请设置 FORCE_REBUILD_INDEX=false")
            return self.build_index(documents or [])

        # 场景2: 有文档变更 → 全量重建。
        # 注意：documents 应由 DocumentLoader 保证为「完整集合」
        # （变更时全量重载），因此这里重建不会丢失未变更文件。
        if has_new_docs:
            print(f"[向量存储] 检测到文档变更，使用 {len(documents)} 个片段重建索引")
            return self.build_index(documents)

        # 场景3: 无新文档，但磁盘有索引 → 直接加载
        if has_stored_index:
            print("[向量存储] 无新文档，从磁盘加载已有索引")
            return self.load_index()

        # 场景4: 无新文档 + 磁盘无索引 → 空状态
        print("[向量存储] [WARN] 没有文档也没有已有索引，请先加载文档")
        return None

    # ------------------------------------------------------------------
    # 6. 持久化
    # ------------------------------------------------------------------
    def _persist(self) -> None:
        """
        将当前索引持久化到磁盘。

        持久化内容：
          - docstore.json      文档存储（原始文本 + 元数据）
          - index_store.json   索引存储
          - vector_store.json  向量存储（JSON格式，小规模可用）
          - graph_store.json   图存储（如有）
          - default__vector_store.json  新版本格式
        """
        if self._index is None:
            print("[向量存储] [WARN] 索引为空，跳过持久化")
            return

        # 确保目录存在
        self._persist_dir_path.mkdir(parents=True, exist_ok=True)

        # 执行持久化
        self._index.storage_context.persist(
            persist_dir=self._persist_dir
        )

        if settings.verbose:
            # 列出持久化文件
            files = list(self._persist_dir_path.glob("*"))
            file_info = ", ".join(f.name for f in files)
            print(f"[向量存储] 持久化文件: {file_info}")

    # ------------------------------------------------------------------
    # 7. 获取检索器
    # ------------------------------------------------------------------
    def get_retriever(self) -> BaseRetriever:
        """
        获取向量检索器。

        检索器配置：
          - similarity_top_k: 返回最相似的 K 个文档片段
          - 检索模式: default（相似度检索）或 mmr（多样性检索）

        Returns:
            BaseRetriever: LlamaIndex 检索器对象

        Raises:
            RuntimeError: 索引未初始化时抛出
        """
        if self._index is None:
            raise RuntimeError(
                "[向量存储] 索引未初始化，请先调用 build_or_load_index()"
            )

        # 从索引创建检索器
        self._retriever = self._index.as_retriever(
            similarity_top_k=settings.top_k,
            # 检索模式:
            #   "default" → 纯相似度排序
            #   "mmr"     → 最大边际相关性（结果更多样）
            vector_store_query_mode=settings.retrieval_mode,
            # MMR 模式下的多样性系数（0=纯相似度, 1=纯多样性）
            similarity_cutoff=settings.similarity_threshold,
        )

        print(f"[向量存储] 检索器就绪: top_k={settings.top_k}, "
              f"mode={settings.retrieval_mode}, "
              f"threshold={settings.similarity_threshold}")

        return self._retriever

    # ------------------------------------------------------------------
    # 8. 便捷检索方法
    # ------------------------------------------------------------------
    def retrieve(self, query: str) -> list:
        """
        便捷检索方法：输入自然语言查询，返回最相关的文档节点。

        Args:
            query: 用户查询文本

        Returns:
            list[NodeWithScore]: 带相似度分数的文档节点列表
        """
        retriever = self.get_retriever()
        nodes = retriever.retrieve(query)

        if settings.verbose:
            print(f"\n[向量存储] 检索 '{query[:50]}...' → {len(nodes)} 个结果:")
            for i, node in enumerate(nodes):
                source = node.metadata.get("source_file", "?")
                score = node.score or 0.0
                # 截取内容前 80 字符作为预览
                preview = node.text[:80].replace("\n", " ")
                print(f"  [{i+1}] score={score:.4f} | {source}")
                print(f"      {preview}...")

        return nodes

    # ------------------------------------------------------------------
    # 9. 索引统计
    # ------------------------------------------------------------------
    def get_index_stats(self) -> dict:
        """
        获取当前索引的统计信息。

        Returns:
            dict: 包含文档数、chunk数等统计信息
        """
        if self._index is None:
            return {"status": "未初始化"}

        try:
            # 从 docstore 获取文档数量
            docstore = self._index.docstore
            total_docs = len(docstore.docs) if docstore else 0

            return {
                "status": "已就绪",
                "persist_dir": self._persist_dir,
                "total_chunks": total_docs,
                "embedding_model": settings.embedding_model,
                "embedding_dim": 512,  # BGE-small-zh-v1.5 输出维度
            }
        except Exception as e:
            return {"status": f"读取失败: {e}"}


# ---------------------------------------------------------------------------
# 10. 便捷函数：一行获取检索器（完整流程）
# ---------------------------------------------------------------------------
def create_vector_store(
    documents: Optional[list[Document]] = None,
) -> VectorStoreManager:
    """
    便捷工厂函数：创建并初始化 VectorStoreManager。

    封装了 "加载文档 → 构建/加载索引 → 返回管理器" 的完整流程。

    Args:
        documents: 可选的文档列表，有则构建索引，无则从磁盘加载

    Returns:
        初始化完成的 VectorStoreManager 实例

    使用示例:
        from src.document_loader import load_documents
        from src.vector_store import create_vector_store

        docs = load_documents()
        vsm = create_vector_store(docs)
        results = vsm.retrieve("什么是Embedding?")
    """
    vsm = VectorStoreManager()
    vsm.build_or_load_index(documents)
    return vsm


# ---------------------------------------------------------------------------
# 11. 模块自测入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    模块自测：验证 Embedding + 索引构建 + 持久化 + 检索全流程。
    运行方式: python src/vector_store.py
    """
    print("\n" + "=" * 60)
    print("  向量存储模块 - 全流程自测")
    print("=" * 60 + "\n")

    # --- Step 1: 加载文档 ---
    from src.document_loader import DocumentLoader

    loader = DocumentLoader()
    documents = loader.load(force_reload=True)

    if not documents:
        print("\n[自测] 跳过：没有文档可索引。"
              "请将 .txt 文件放入 data/documents/ 后重试")
        exit(0)

    print(f"\n[自测] Step 1: 文档加载完成 → {len(documents)} 个片段")

    # --- Step 2: 构建/加载向量索引 ---
    vsm = VectorStoreManager()

    # 强制重建以测试完整流程
    settings.force_rebuild_index = True
    index = vsm.build_or_load_index(documents)
    # 恢复设置
    settings.force_rebuild_index = False

    if index is None:
        print("[自测] 索引构建失败")
        exit(1)

    print(f"\n[自测] Step 2: 索引就绪 → {vsm.get_index_stats()}")

    # --- Step 3: 检索测试 ---
    print(f"\n[自测] Step 3: 检索测试")
    print("-" * 40)

    test_queries = [
        "什么是RAG?",
        "Embedding模型有什么作用?",
        "DeepSeek是什么?",
    ]

    for query in test_queries:
        print(f"\n查询: {query}")
        results = vsm.retrieve(query)
        if results:
            top = results[0]
            print(f"  Top-1: score={top.score:.4f} | {top.metadata.get('source_file', '?')}")
        else:
            print(f"  无结果")

    # --- Step 4: 持久化验证 ---
    print(f"\n[自测] Step 4: 持久化验证")
    docstore = settings.vector_store_dir / "docstore.json"
    if docstore.exists():
        size_kb = docstore.stat().st_size / 1024
        print(f"  [OK] docstore.json 存在 ({size_kb:.1f} KB)")
    else:
        print(f"  [ERR] docstore.json 不存在！")

    print("\n" + "=" * 60)
    print("  向量存储模块自测完成")
    print("=" * 60)
