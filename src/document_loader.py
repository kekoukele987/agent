"""
=============================================================================
文档加载与语义分块模块 (document_loader.py)
=============================================================================
功能：
  1. 从 documents_dir 加载所有 .txt 文件
  2. 利用 LlamaIndex SimpleDirectoryReader 读取文档
  3. 利用 SentenceSplitter 做语义分块（按句子边界切分）
  4. 保留源文件名、chunk 序号等元数据
  5. 返回 LlamaIndex Document 对象列表，可直接喂给 VectorStoreIndex

使用方式：
  from src.document_loader import DocumentLoader
  loader = DocumentLoader()
  documents = loader.load()           # 加载 + 分块
  print(f"共 {len(documents)} 个文档片段")
=============================================================================
"""

import os
import sys
import hashlib
import json
from pathlib import Path
from typing import Optional

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import settings

# LlamaIndex 导入
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, TextNode


# ---------------------------------------------------------------------------
# 1. 文档加载器类
# ---------------------------------------------------------------------------
class DocumentLoader:
    """
    文档加载器：从本地目录读取 .txt 文件，执行语义分块。

    特性：
      - 递归扫描 documents_dir 下所有 .txt 文件
      - 使用 SentenceSplitter 按句子边界智能切分
      - 保留源文件路径、文件名、chunk 序号等元数据
      - 支持增量加载（缓存文件哈希，跳过未变更的文档）
    """

    def __init__(
        self,
        documents_dir: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """
        初始化文档加载器。

        Args:
            documents_dir: 文档目录路径，默认从 settings.documents_dir 读取
            chunk_size:    分块大小（token 数），默认从 settings.chunk_size 读取
            chunk_overlap: 相邻块重叠 token 数，默认从 settings.chunk_overlap 读取
        """
        self.documents_dir = documents_dir or settings.documents_dir
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # 缓存文件：记录已处理文件的哈希，用于增量加载
        self._cache_dir = settings.vector_store_dir / ".cache"
        self._hash_cache_path = self._cache_dir / "file_hashes.json"

        # 确保缓存目录存在
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if settings.verbose:
            print(f"[文档加载] 初始化完成")
            print(f"  - 文档目录: {self.documents_dir}")
            print(f"  - 分块大小: {self.chunk_size}")
            print(f"  - 重叠大小: {self.chunk_overlap}")

    # ------------------------------------------------------------------
    # 2. 文件哈希计算（用于增量加载判定）
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        """
        计算文件的 MD5 哈希值（仅读取前 64KB + 文件大小，
        足够判断文件是否变更，速度比全量 MD5 快很多）。
        """
        file_size = file_path.stat().st_size
        hasher = hashlib.md5()
        hasher.update(str(file_size).encode())  # 文件大小参与哈希

        with open(file_path, "rb") as f:
            # 读取前 64KB
            chunk = f.read(64 * 1024)
            hasher.update(chunk)
            # 如果文件 > 128KB，再读中间一段
            if file_size > 128 * 1024:
                f.seek(file_size // 2)
                mid_chunk = f.read(16 * 1024)
                hasher.update(mid_chunk)

        return hasher.hexdigest()

    # ------------------------------------------------------------------
    # 3. 哈希缓存管理
    # ------------------------------------------------------------------
    def _load_hash_cache(self) -> dict[str, str]:
        """从磁盘加载文件哈希缓存"""
        if self._hash_cache_path.exists():
            try:
                with open(self._hash_cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                print("[文档加载] [WARN] 哈希缓存文件损坏，将重建缓存")
        return {}

    def _save_hash_cache(self, cache: dict[str, str]) -> None:
        """将文件哈希缓存写入磁盘"""
        with open(self._hash_cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # 4. 核心方法：加载文档
    # ------------------------------------------------------------------
    def load(
        self,
        force_reload: bool = False,
        file_extensions: Optional[list[str]] = None,
    ) -> list[Document]:
        """
        加载并分块 documents_dir 下的所有文档。

        Args:
            force_reload:   是否强制重新加载所有文件（忽略哈希缓存）
            file_extensions: 要加载的文件扩展名列表，默认 [".txt"]

        Returns:
            list[Document]: 分块后的 Document 列表。
                            有变更时返回【全部文件】的分块；无变更时返回空列表。
        """
        if file_extensions is None:
            file_extensions = [".txt"]

        # --- 检查目录是否存在 ---
        if not self.documents_dir.exists():
            print(f"[文档加载] [ERR] 文档目录不存在: {self.documents_dir}")
            print(f"[文档加载] 请将 .txt 文件放入 {self.documents_dir} 后重试")
            return []

        # --- 扫描匹配文件 ---
        all_files: list[Path] = []
        for ext in file_extensions:
            all_files.extend(self.documents_dir.rglob(f"*{ext}"))
        all_files = sorted(set(all_files))  # 去重 + 排序

        if not all_files:
            print(f"[文档加载] [WARN] 在 {self.documents_dir} 中未找到任何"
                  f" {' / '.join(file_extensions)} 文件")
            return []

        print(f"[文档加载] 发现 {len(all_files)} 个待处理文件:")

        # --- 增量加载判断 ---
        old_hash_cache = self._load_hash_cache()
        new_hash_cache: dict[str, str] = {}
        files_to_load: list[Path] = []
        skipped_count = 0

        for fp in all_files:
            file_key = str(fp.relative_to(self.documents_dir))
            file_hash = self._compute_file_hash(fp)
            new_hash_cache[file_key] = file_hash

            if force_reload or settings.force_rebuild_index:
                files_to_load.append(fp)
                print(f"  [RELOAD] {fp.name}")
            elif file_key in old_hash_cache and old_hash_cache[file_key] == file_hash:
                # 哈希未变 → 跳过
                skipped_count += 1
                if settings.verbose:
                    print(f"  [SKIP] {fp.name} (未变更)")
            else:
                files_to_load.append(fp)
                print(f"  [NEW]  {fp.name}")

        if skipped_count > 0:
            print(f"[文档加载] 跳过 {skipped_count} 个未变更文件")

        if not files_to_load:
            print("[文档加载] 所有文件均未变更，无需重新加载")
            # 无变更时返回空列表，由 VectorStore 层加载已有索引
            return []

        # --- 增量修复：检测到变更时全量重载 ---
        # 原实现只重载「变更文件」，导致 VectorStore 用部分 chunks 覆盖整个索引，
        # 未变更文件的片段会被丢弃（增量合并丢数据 bug）。
        # 这里改为：只要有任何变更，就重载全部文件，保证重建后的索引完整。
        # 代价是重新分块所有文件；本机规模小（几十个片段），可忽略。
        files_to_load = all_files
        print(f"[文档加载] 检测到变更，全量重载 {len(all_files)} 个文件以保证索引完整")

        # --- 逐个文件加载（LlamaIndex SimpleDirectoryReader） ---
        all_documents: list[Document] = []

        for fp in files_to_load:
            try:
                # SimpleDirectoryReader 的 input_files 参数可指定具体文件
                reader = SimpleDirectoryReader(
                    input_files=[str(fp)],
                    file_metadata=lambda fname: {
                        "source_file": Path(fname).name,  # 文件名
                        "source_path": str(Path(fname).resolve()),  # 完整路径
                    },
                )
                docs = reader.load_data()
                all_documents.extend(docs)
                if settings.verbose:
                    print(f"  [OK] 已加载: {fp.name} ({len(docs)} 个文档对象)")

            except Exception as e:
                print(f"  [ERR] 加载失败 {fp.name}: {e}")
                continue

        if not all_documents:
            print("[文档加载] [ERR] 没有成功加载任何文档")
            return []

        print(f"[文档加载] 原始文档加载完成，共 {len(all_documents)} 个文档对象")

        # --- 语义分块 ---
        chunks = self._split_documents(all_documents)

        # --- 保存更新后的哈希缓存 ---
        self._save_hash_cache(new_hash_cache)

        return chunks

    # ------------------------------------------------------------------
    # 5. 语义分块
    # ------------------------------------------------------------------
    def _split_documents(self, documents: list[Document]) -> list[Document]:
        """
        使用 SentenceSplitter 对文档做语义分块。

        分块策略：
          - 优先在句子边界（。！？\n）处切分
          - 尽量填满 chunk_size，但不在句子中间截断
          - 相邻块之间保留 chunk_overlap 重叠

        Args:
            documents: 原始文档列表

        Returns:
            list[Document]: 分块后的文档列表，每个元素是一个语义片段
        """
        # 初始化 SentenceSplitter
        # - chunk_size: 每个块的目标 token 数
        # - chunk_overlap: 相邻块重叠 token 数
        # - separator: 中文分句分隔符（LlamaIndex 内置支持中文标点）
        splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            # 显式指定中文分句分隔符（LlamaIndex 默认也包含了这些）
            paragraph_separator="\n\n",
            secondary_chunking_regex=r"[。！？!?\n]+",
            include_metadata=True,  # 保留源文档元数据
            include_prev_next_rel=True,  # 记录前/后 chunk 关系
        )

        # 执行分块
        nodes: list[BaseNode] = splitter.get_nodes_from_documents(documents)

        # 将 Nodes 转回 Documents（保留所有元数据 + 新增 chunk 元数据）
        chunks: list[Document] = []
        for i, node in enumerate(nodes):
            # 构建 chunk 级元数据
            chunk_meta = {
                # 从原有元数据继承
                **node.metadata,
                # 新增 chunk 元数据
                "chunk_index": i,
                "chunk_id": node.node_id,
                "chunk_char_count": len(node.text),
            }
            # 创建新 Document
            chunk_doc = Document(
                text=node.text,
                metadata=chunk_meta,
                doc_id=node.node_id,
            )
            chunks.append(chunk_doc)

        print(f"[文档加载] 语义分块完成: {len(documents)} 个文档"
              f" → {len(chunks)} 个语义片段")
        print(f"[文档加载] 平均每块 {self._avg_chunk_size(chunks):.0f} 字符")

        return chunks

    # ------------------------------------------------------------------
    # 6. 统计工具
    # ------------------------------------------------------------------
    @staticmethod
    def _avg_chunk_size(chunks: list[Document]) -> float:
        """计算平均块大小（字符数）"""
        if not chunks:
            return 0.0
        total = sum(len(c.text) for c in chunks)
        return total / len(chunks)

    def get_chunk_info(self, chunks: list[Document]) -> str:
        """
        返回分块统计信息，便于调试。

        Args:
            chunks: 分块后的文档列表

        Returns:
            格式化的统计字符串
        """
        if not chunks:
            return "无文档块"

        sizes = [len(c.text) for c in chunks]
        source_files = set(
            c.metadata.get("source_file", "未知") for c in chunks
        )

        lines = [
            f"  总块数        : {len(chunks)}",
            f"  来源文件数    : {len(source_files)}",
            f"  最小块大小    : {min(sizes)} 字符",
            f"  最大块大小    : {max(sizes)} 字符",
            f"  平均块大小    : {self._avg_chunk_size(chunks):.0f} 字符",
            f"  来源文件列表  :",
        ]
        for sf in sorted(source_files):
            count = sum(
                1 for c in chunks
                if c.metadata.get("source_file") == sf
            )
            lines.append(f"    - {sf} ({count} 块)")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. 便捷函数 —— 一行加载
# ---------------------------------------------------------------------------
def load_documents(
    force_reload: bool = False,
) -> list[Document]:
    """
    便捷函数：一行加载 + 分块所有文档。
    供外部模块快速调用，无需手动创建 DocumentLoader 实例。

    Args:
        force_reload: 是否强制重新加载

    Returns:
        list[Document]: 分块后的文档列表
    """
    loader = DocumentLoader()
    return loader.load(force_reload=force_reload)


# ---------------------------------------------------------------------------
# 8. 模块自测入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    模块自测：直接运行此文件可验证文档加载与分块功能。
    运行方式: python src/document_loader.py
    """
    print("\n" + "=" * 60)
    print("  文档加载与语义分块 - 模块自测")
    print("=" * 60 + "\n")

    loader = DocumentLoader()

    # 加载文档
    chunks = loader.load(force_reload=True)

    if chunks:
        # 输出统计信息
        print("\n" + loader.get_chunk_info(chunks))

        # 输出前 7 个 chunk 的预览
        preview_count = min(7, len(chunks))
        print(f"\n--- 前 {preview_count} 个块的内容预览 ---\n")
        for i in range(preview_count):
            c = chunks[i]
            source = c.metadata.get("source_file", "未知")
            # 截取前 200 字符做预览
            preview = c.text[:200].replace("\n", "\\n")
            print(f"[块 {i}] 来源: {source}")
            print(f"  长度: {len(c.text)} 字符")
            print(f"  内容: {preview}...")
            print()
    else:
        print("\n提示: 请将 .txt 文件放入 data/documents/ 目录后重试")


"""
- `SimpleDirectoryReader` 加载 .txt → `SentenceSplitter` 按句子边界分块

- 关注增量加载机制（MD5 哈希缓存，避免重复处理）


"""