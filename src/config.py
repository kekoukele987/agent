"""
=============================================================================
环境配置管理模块 (config.py)
=============================================================================
功能：
  1. 自动定位项目根目录
  2. 加载 .env 环境变量
  3. 将所有配置项统一封装为 Settings 数据类
  4. 自动校验必填项、类型转换、路径标准化
  5. 全局单例，项目任意位置 import 即可使用

使用方式：
  from src.config import settings
  print(settings.deepseek_api_key)  # 读取环境变量
=============================================================================
"""

import os
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# 0. 修复 Windows 控制台编码问题（GBK → UTF-8）
#    确保中文和特殊字符能正常输出
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    # 将标准输出/标准错误重配置为 UTF-8 编码
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # 设置环境变量，让子进程也使用 UTF-8
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ---------------------------------------------------------------------------
# 1. 将项目根目录加入 sys.path，确保 src 内部可以相互 import
# ---------------------------------------------------------------------------
# 策略：从本文件位置向上找两级（src/config.py → rag-agent/）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 2. 定义 ASCII 状态标记（避免 emoji 在 Windows GBK 下报错）
# ---------------------------------------------------------------------------
_TAG = "[配置]"
_TAG_OK = "[OK]"
_TAG_WARN = "[WARN]"
_TAG_ERR = "[ERR]"
_TAG_DIR = "[DIR]"


# ---------------------------------------------------------------------------
# 3. 尝试加载 .env 文件
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv

    # 优先在项目根目录查找 .env
    _env_path = _PROJECT_ROOT / ".env"
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path, override=False)
        print(f"{_TAG} {_TAG_OK} 已加载环境变量文件: {_env_path}")
    else:
        # 尝试从当前工作目录加载
        _cwd_env = Path.cwd() / ".env"
        if _cwd_env.exists():
            load_dotenv(dotenv_path=_cwd_env, override=False)
            print(f"{_TAG} {_TAG_OK} 已加载环境变量文件: {_cwd_env}")
        else:
            print(f"{_TAG} {_TAG_WARN} 未找到 .env 文件，将使用默认值或系统环境变量")
            load_dotenv()  # 仅加载系统环境变量
except ImportError:
    print(f"{_TAG} {_TAG_ERR} python-dotenv 未安装，请执行: pip install python-dotenv")
    raise


# ---------------------------------------------------------------------------
# 4. 辅助函数：从环境变量安全读取 + 类型转换 + 默认值
# ---------------------------------------------------------------------------
def _get_str(key: str, default: str = "") -> str:
    """读取字符串类型环境变量"""
    return os.getenv(key, default).strip()


def _get_int(key: str, default: int) -> int:
    """读取整数类型环境变量（带校验）"""
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"{_TAG} {_TAG_WARN} {key}={raw} 不是有效整数，已使用默认值 {default}")
        return default


def _get_float(key: str, default: float) -> float:
    """读取浮点数类型环境变量（带校验）"""
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"{_TAG} {_TAG_WARN} {key}={raw} 不是有效浮点数，已使用默认值 {default}")
        return default


def _get_bool(key: str, default: bool = False) -> bool:
    """读取布尔类型环境变量（支持 true/false/1/0/yes/no）"""
    raw = os.getenv(key, "").strip().lower()
    if not raw:
        return default
    return raw in ("true", "1", "yes", "y", "on")


def _resolve_path(raw: str, default: str = "") -> Path:
    """
    将相对路径转为基于项目根目录的绝对路径。
    如果 raw 本身就是绝对路径，则不做转换。
    """
    if not raw:
        raw = default
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    # 相对路径 -> 基于项目根目录解析
    return (_PROJECT_ROOT / path).resolve()


# ---------------------------------------------------------------------------
# 5. 配置数据类 —— 全局统一配置入口
# ---------------------------------------------------------------------------
@dataclass
class Settings:
    """
    全局配置单例。

    所有配置项均为只读、类型明确、路径已标准化。
    模块无需再关心 .env 的细节，直接 `settings.xxx` 取值即可。
    """

    # ======================== DeepSeek LLM 配置 ========================
    deepseek_api_key: str = field(
        default_factory=lambda: _get_str("DEEPSEEK_API_KEY", "")
    )
    deepseek_base_url: str = field(
        default_factory=lambda: _get_str(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        )
    )
    deepseek_model: str = field(
        default_factory=lambda: _get_str("DEEPSEEK_MODEL", "deepseek-chat")
    )
    # LLM 服务提供方: "deepseek"（云端）| "ollama"（本地）
    llm_provider: str = field(
        default_factory=lambda: _get_str("LLM_PROVIDER", "deepseek").lower()
    )

    # ======================== Ollama 本地模型配置 ========================
    # Ollama 服务地址（OpenAI 兼容接口）
    ollama_base_url: str = field(
        default_factory=lambda: _get_str(
            "OLLAMA_BASE_URL", "http://localhost:11434/v1"
        )
    )
    # 本地模型名称（需先用 `ollama pull <name>` 拉取）
    ollama_model: str = field(
        default_factory=lambda: _get_str("OLLAMA_MODEL", "deepseek-coder-v2:16b")
    )
    # LLM 推理温度（0~2，越低越确定）
    llm_temperature: float = field(
        default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.1)
    )
    # LLM 最大输出 token 数
    llm_max_tokens: int = field(
        default_factory=lambda: _get_int("LLM_MAX_TOKENS", 2048)
    )

    # ======================== Embedding 模型配置 ========================
    embedding_model: str = field(
        default_factory=lambda: _get_str(
            "EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        )
    )
    # Embedding 计算设备: "cpu" | "cuda" | "auto"
    embedding_device: str = field(
        default_factory=lambda: _get_str("EMBEDDING_DEVICE", "cpu")
    )
    # Embedding 批处理大小
    embedding_batch_size: int = field(
        default_factory=lambda: _get_int("EMBEDDING_BATCH_SIZE", 8)
    )

    # ======================== 文档路径配置 ========================
    documents_dir: Path = field(
        default_factory=lambda: _resolve_path(
            _get_str("DOCUMENTS_DIR", ""), default="./data/documents"
        )
    )

    # ======================== 向量存储配置 ========================
    vector_store_dir: Path = field(
        default_factory=lambda: _resolve_path(
            _get_str("VECTOR_STORE_DIR", ""), default="./storage/vector_store"
        )
    )

    # ======================== 语义分块配置 ========================
    chunk_size: int = field(
        default_factory=lambda: _get_int("CHUNK_SIZE", 512)
    )
    chunk_overlap: int = field(
        default_factory=lambda: _get_int("CHUNK_OVERLAP", 128)
    )

    # ======================== 对话记忆配置 ========================
    max_chat_history: int = field(
        default_factory=lambda: _get_int("MAX_CHAT_HISTORY", 10)
    )
    max_chat_tokens: int = field(
        default_factory=lambda: _get_int("MAX_CHAT_TOKENS", 3000)
    )

    # ======================== 检索配置 ========================
    top_k: int = field(
        default_factory=lambda: _get_int("TOP_K", 4)
    )
    similarity_threshold: float = field(
        default_factory=lambda: _get_float("SIMILARITY_THRESHOLD", 0.3)
    )
    # 检索模式: "default" | "mmr"（最大边际相关性，多样性检索）
    retrieval_mode: str = field(
        default_factory=lambda: _get_str("RETRIEVAL_MODE", "default")
    )

    # ======================== 系统配置 ========================
    # 是否输出详细日志
    verbose: bool = field(
        default_factory=lambda: _get_bool("VERBOSE", True)
    )
    # 是否强制重建索引（忽略已有持久化数据）
    force_rebuild_index: bool = field(
        default_factory=lambda: _get_bool("FORCE_REBUILD_INDEX", False)
    )

    # ======================== 只读属性：项目根目录 ========================
    @property
    def project_root(self) -> Path:
        """项目根目录（只读）"""
        return _PROJECT_ROOT

    @property
    def source_dir(self) -> Path:
        """src 源码目录（只读）"""
        return _PROJECT_ROOT / "src"

    # ======================== 配置校验 ========================
    def validate(self) -> list[str]:
        """
        校验必填配置项，返回错误列表。
        空列表表示全部通过。
        """
        errors: list[str] = []

        # 校验 API Key（仅 deepseek 提供方需要；ollama 本地服务无需认证）
        if self.llm_provider == "deepseek":
            api_key = self.deepseek_api_key
            if not api_key or "your-" in api_key.lower():
                errors.append(
                    "[ERR] DEEPSEEK_API_KEY 未设置或仍为占位值，"
                    "请在 .env 文件中填入真实的 API Key"
                )

        # 校验文档目录
        if not self.documents_dir.exists():
            errors.append(
                f"[WARN] 文档目录不存在: {self.documents_dir} "
                "（将在首次使用时自动创建）"
            )

        # 校验分块参数
        if self.chunk_overlap >= self.chunk_size:
            errors.append(
                f"[ERR] CHUNK_OVERLAP ({self.chunk_overlap}) 不能"
                f" >= CHUNK_SIZE ({self.chunk_size})"
            )

        # 校验 top_k
        if self.top_k < 1:
            errors.append(f"[ERR] TOP_K ({self.top_k}) 必须 >= 1")

        # 校验相似度阈值
        if not 0 <= self.similarity_threshold <= 1:
            errors.append(
                f"[ERR] SIMILARITY_THRESHOLD ({self.similarity_threshold})"
                " 必须在 0~1 之间"
            )

        return errors

    def ensure_dirs(self) -> None:
        """确保必要的目录存在（文档目录、向量存储目录等）"""
        for dir_path in [self.documents_dir, self.vector_store_dir]:
            if not dir_path.exists():
                dir_path.mkdir(parents=True, exist_ok=True)
                if self.verbose:
                    print(f"{_TAG} {_TAG_DIR} 已创建目录: {dir_path}")

    def summary(self) -> str:
        """
        返回当前配置摘要（隐藏敏感信息），方便调试时快速确认配置。
        """
        # API Key 脱敏处理
        key = self.deepseek_api_key
        masked_key = key[:6] + "****" + key[-4:] if len(key) > 10 else "***"

        lines = [
            "=" * 60,
            "  当前配置摘要",
            "=" * 60,
            f"  项目根目录        : {self.project_root}",
            f"  LLM Provider      : {self.llm_provider}",
            f"  DeepSeek API Key  : {masked_key}",
            f"  DeepSeek Base URL : {self.deepseek_base_url}",
            f"  DeepSeek Model    : {self.deepseek_model}",
            f"  Ollama Base URL   : {self.ollama_base_url}",
            f"  Ollama Model      : {self.ollama_model}",
            f"  LLM Temperature   : {self.llm_temperature}",
            f"  LLM Max Tokens    : {self.llm_max_tokens}",
            f"  Embedding Model   : {self.embedding_model}",
            f"  Embedding Device  : {self.embedding_device}",
            f"  文档目录          : {self.documents_dir}",
            f"  向量存储目录      : {self.vector_store_dir}",
            f"  分块大小 / 重叠   : {self.chunk_size} / {self.chunk_overlap}",
            f"  Top-K 检索数量    : {self.top_k}",
            f"  相似度阈值        : {self.similarity_threshold}",
            f"  检索模式          : {self.retrieval_mode}",
            f"  对话记忆轮数      : {self.max_chat_history}",
            f"  对话记忆Token上限 : {self.max_chat_tokens}",
            f"  Verbose 详细日志  : {self.verbose}",
            f"  强制重建索引      : {self.force_rebuild_index}",
            "=" * 60,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. 全局单例 —— 模块导入即创建，全局唯一
# ---------------------------------------------------------------------------
settings = Settings()

# 模块导入时自动校验 + 创建目录（非阻断式 —— 仅警告，不阻止程序启动）
_errors = settings.validate()
for _err in _errors:
    print(f"{_TAG} {_err}")

# 自动创建缺失目录
settings.ensure_dirs()

if settings.verbose:
    print(settings.summary())


# ---------------------------------------------------------------------------
# 7. 便捷导出
# ---------------------------------------------------------------------------
__all__ = ["settings", "Settings"]
