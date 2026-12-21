"""
=============================================================================
LLM 封装模块 (llm_wrapper.py) —— 支持云端 DeepSeek / 本地 Ollama
=============================================================================
功能：
  1. 将 LLM 封装为 LlamaIndex 兼容的接口
  2. 支持两种服务提供方（由 .env 中 LLM_PROVIDER 控制）：
       - deepseek : 云端 DeepSeek Chat API（需联网 + API Key）
       - ollama   : 本地 Ollama 服务（无需联网，模型已在本地）
  3. 支持流式输出（streaming=True）
  4. 注入 LlamaIndex 全局配置，所有模块自动共用
  5. 内置重试机制 + 异常处理

原理：
  两者均与 OpenAI API 接口格式兼容，但新版 openai SDK 会校验模型名。
  因此统一使用 OpenAILike（来自 llama-index-llms-openai-like），
  该类专为第三方 OpenAI 兼容 API 设计，跳过模型名验证。
  Ollama 自带 OpenAI 兼容接口（http://localhost:11434/v1）。

使用方式：
  from src.llm_wrapper import get_llm, setup_llm

  llm = get_llm()         # 获取 LLM 实例
  setup_llm()             # 注入全局配置

  response = llm.complete("什么是RAG?")
  print(response.text)
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional, Generator, Any

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import settings

# OpenAILike: 专为 OpenAI 兼容第三方 API 设计的 LLM 适配器
# 与 OpenAI 类的区别：不强制校验模型名，支持任意 base_url
from llama_index.llms.openai_like import OpenAILike

# 用于将 LLM 注入 LlamaIndex 全局配置
from llama_index.core import Settings as LlamaSettings


# ---------------------------------------------------------------------------
# 1. DeepSeek LLM 工厂函数
# ---------------------------------------------------------------------------
def create_deepseek_llm(
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: bool = False,
) -> OpenAILike:
    """
    创建 DeepSeek LLM 实例。

    使用 OpenAILike 类对接 DeepSeek API（兼容 OpenAI 接口格式）。
    调用链路: 用户代码 → LlamaIndex → OpenAILike → httpx → DeepSeek API

    Args:
        temperature: 温度参数 (0~2)，控制回答的随机性。
                     0.0 = 确定性强（适合事实问答），
                     1.0+ = 创造性高（适合写作）。
                     默认从 settings.llm_temperature 读取。
        max_tokens:  单次最大输出 token 数，默认从 settings 读取。
        streaming:   是否启用流式输出（逐 token 返回）。

    Returns:
        OpenAILike: LlamaIndex 兼容的 LLM 实例（实际调用 DeepSeek）
    """
    if temperature is None:
        temperature = settings.llm_temperature
    if max_tokens is None:
        max_tokens = settings.llm_max_tokens

    # 校验 API Key
    api_key = settings.deepseek_api_key
    if not api_key or "your-" in api_key.lower():
        raise ValueError(
            "[LLM] DEEPSEEK_API_KEY 未设置或仍为占位值。"
            "请在 .env 文件中填入真实的 API Key"
            "（从 https://platform.deepseek.com 获取）"
        )

    # 创建 OpenAILike 实例
    # 关键参数说明：
    #   - model: DeepSeek 模型名，不会被校验，直接传给 API
    #   - api_base: DeepSeek API 地址
    #   - api_key: 认证密钥
    #   - is_chat_model: True = 使用 /v1/chat/completions 端点
    #   - is_function_calling_model: 是否支持 function calling
    llm = OpenAILike(
        # --- 模型标识 ---
        model=settings.deepseek_model,       # "deepseek-chat"
        # --- API 连接 ---
        api_base=settings.deepseek_base_url, # "https://api.deepseek.com"
        api_key=api_key,
        # --- 端点类型 ---
        is_chat_model=True,                  # 使用 chat/completions 端点
        is_function_calling_model=False,     # deepseek-chat 不支持原生 FC
        # --- 生成参数 ---
        temperature=temperature,
        max_tokens=max_tokens,
        # --- 流式输出 ---
        streaming=streaming,
        # --- 超时与重试 ---
        timeout=60.0,
        max_retries=3,
        # --- 上下文窗口 ---
        context_window=65536,                # DeepSeek V3 上下文窗口
    )

    print(f"[LLM] DeepSeek LLM 实例创建完成")
    print(f"  模型            : {settings.deepseek_model}")
    print(f"  API 地址        : {settings.deepseek_base_url}")
    print(f"  Temperature     : {temperature}")
    print(f"  Max Tokens      : {max_tokens}")
    print(f"  流式输出        : {streaming}")

    return llm


# ---------------------------------------------------------------------------
# 1.5 Ollama 本地 LLM 工厂函数
# ---------------------------------------------------------------------------
def create_ollama_llm(
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: bool = False,
) -> OpenAILike:
    """
    创建 Ollama 本地 LLM 实例。

    复用 OpenAILike 对接 Ollama 自带的 OpenAI 兼容接口
    （默认 http://localhost:11434/v1），模型已在本地，无需联网。

    Args:
        temperature: 温度参数，默认从 settings.llm_temperature 读取。
        max_tokens:  单次最大输出 token 数，默认从 settings 读取。
        streaming:   是否启用流式输出。

    Returns:
        OpenAILike: LlamaIndex 兼容的 LLM 实例（实际调用本地 Ollama）
    """
    if temperature is None:
        temperature = settings.llm_temperature
    if max_tokens is None:
        max_tokens = settings.llm_max_tokens

    llm = OpenAILike(
        # --- 模型标识 ---
        model=settings.ollama_model,         # 例如 "deepseek-coder-v2:16b"
        # --- API 连接 ---
        api_base=settings.ollama_base_url,   # "http://localhost:11434/v1"
        api_key="ollama",                    # 本地服务无需认证，传任意非空值
        # --- 端点类型 ---
        is_chat_model=True,                  # 使用 chat/completions 端点
        is_function_calling_model=False,     # 本地模型默认不启用 FC
        # --- 生成参数 ---
        temperature=temperature,
        max_tokens=max_tokens,
        # --- 流式输出 ---
        streaming=streaming,
        # --- 超时与重试 ---
        timeout=300.0,                       # 本地模型首次加载到内存可能较慢
        max_retries=1,
        # --- 上下文窗口 ---
        context_window=32768,
    )

    print("[LLM] Ollama 本地 LLM 实例创建完成")
    print(f"  模型            : {settings.ollama_model}")
    print(f"  API 地址        : {settings.ollama_base_url}")
    print(f"  Temperature     : {temperature}")
    print(f"  Max Tokens      : {max_tokens}")
    print(f"  流式输出        : {streaming}")

    return llm


# ---------------------------------------------------------------------------
# 1.6 LLM 工厂分发函数：根据 LLM_PROVIDER 选择 DeepSeek / Ollama
# ---------------------------------------------------------------------------
def create_llm(
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: bool = False,
) -> OpenAILike:
    """
    统一的 LLM 工厂入口，根据 settings.llm_provider 分派到对应实现。
    """
    if settings.llm_provider == "ollama":
        return create_ollama_llm(
            temperature=temperature, max_tokens=max_tokens, streaming=streaming
        )
    return create_deepseek_llm(
        temperature=temperature, max_tokens=max_tokens, streaming=streaming
    )


# ---------------------------------------------------------------------------
# 2. 全局单例 + 懒加载
# ---------------------------------------------------------------------------
# 全局 LLM 实例（模块级别缓存）
_global_llm: Optional[OpenAILike] = None


def get_llm(
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    force_new: bool = False,
) -> OpenAILike:
    """
    获取 DeepSeek LLM 实例（懒加载 + 全局单例）。

    首次调用时创建实例并缓存，后续调用返回同一实例。
    如需临时覆盖参数，传 force_new=True。

    Args:
        temperature: 温度参数
        max_tokens:  最大输出 token
        force_new:   是否强制创建新实例（忽略缓存）

    Returns:
        OpenAILike: LLM 实例
    """
    global _global_llm

    if force_new or _global_llm is None:
        _global_llm = create_llm(
            temperature=temperature,
            max_tokens=max_tokens,
        )

    return _global_llm


# ---------------------------------------------------------------------------
# 3. 注入 LlamaIndex 全局配置
# ---------------------------------------------------------------------------
def setup_llm(
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> OpenAILike:
    """
    创建 LLM 并注入到 LlamaIndex 全局配置。

    调用此函数后，所有 LlamaIndex 组件（VectorStoreIndex、QueryEngine 等）
    都会自动使用此 LLM，无需手动传递。

    Args:
        temperature: 温度参数
        max_tokens:  最大输出 token

    Returns:
        OpenAILike: LLM 实例
    """
    llm = get_llm(temperature=temperature, max_tokens=max_tokens)

    # 注入全局配置 —— 此后所有 LlamaIndex 组件默认使用此 LLM
    LlamaSettings.llm = llm

    print("[LLM] 已将 LLM 注入 LlamaIndex 全局配置")
    return llm


# ---------------------------------------------------------------------------
# 4. 便捷函数：单次调用
# ---------------------------------------------------------------------------
def complete(
    prompt: str,
    system_prompt: Optional[str] = None,
    temperature: Optional[float] = None,
) -> str:
    """
    发送 prompt 到 DeepSeek，返回文本回答。

    封装了异常处理 + 常见错误诊断。

    Args:
        prompt:        用户提问文本
        system_prompt:  系统角色设定（可选）
        temperature:    温度覆盖（可选）

    Returns:
        str: LLM 生成的回答文本

    Raises:
        RuntimeError: 调用失败时抛出，附带排查建议
    """
    llm = get_llm(temperature=temperature)

    try:
        if system_prompt:
            # OpenAILike.complete() 接收单个字符串，
            # 有 system_prompt 时拼接到 prompt 前
            full_prompt = f"系统指令: {system_prompt}\n\n用户问题: {prompt}"
            response = llm.complete(full_prompt)
        else:
            response = llm.complete(prompt)

        return response.text.strip()

    except Exception as e:
        return _handle_api_error(e)


def complete_with_stream(
    prompt: str,
    system_prompt: Optional[str] = None,
) -> Generator[str, None, None]:
    """
    流式调用 DeepSeek：逐 token 返回生成内容。

    适合需要实时展示回答的场景（如命令行逐字打印）。

    Args:
        prompt:        用户提问文本
        system_prompt:  系统角色设定（可选）

    Yields:
        str: 每次返回一个增量文本片段

    使用示例:
        for chunk in complete_with_stream("介绍一下RAG"):
            print(chunk, end="", flush=True)
    """
    # 流式需新建实例
    llm = create_llm(streaming=True)

    try:
        if system_prompt:
            full_prompt = f"系统指令: {system_prompt}\n\n用户问题: {prompt}"
        else:
            full_prompt = prompt

        response_gen = llm.stream_complete(full_prompt)

        for chunk in response_gen:
            if chunk.delta:
                yield chunk.delta

    except Exception as e:
        print(_handle_api_error(e))
        return


# ---------------------------------------------------------------------------
# 5. 错误处理与诊断
# ---------------------------------------------------------------------------
def _handle_api_error(error: Exception) -> str:
    """
    统一处理 API 调用错误，输出诊断建议后抛出 RuntimeError。
    """
    error_str = str(error)

    # 根据错误特征给出排查建议
    if "401" in error_str or "Unauthorized" in error_str or "authentication" in error_str.lower():
        hint = "API Key 无效，请检查 .env 中的 DEEPSEEK_API_KEY"
    elif "402" in error_str or "Insufficient" in error_str or "balance" in error_str.lower():
        hint = "DeepSeek 账户余额不足，请前往 platform.deepseek.com 充值"
    elif "429" in error_str or "Rate" in error_str:
        hint = "请求频率过高，请稍后重试"
    elif "timeout" in error_str.lower() or "timed out" in error_str.lower():
        hint = "网络连接超时，请检查网络或代理设置"
    elif "Connection" in error_str:
        if settings.llm_provider == "ollama":
            hint = "无法连接到 Ollama 本地服务，请确认 ollama 已启动（默认端口 11434）"
        else:
            hint = "无法连接到 DeepSeek API，请检查网络"
    elif "model" in error_str.lower():
        model_name = (
            settings.ollama_model
            if settings.llm_provider == "ollama"
            else settings.deepseek_model
        )
        hint = f"模型名 '{model_name}' 不被支持，请检查模型配置"
    else:
        hint = "未知错误，请检查上方错误信息"

    msg = f"[LLM] DeepSeek API 调用失败: {error_str}\n  → {hint}"
    print(msg)
    raise RuntimeError(msg) from error


# ---------------------------------------------------------------------------
# 6. 命令行自测
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    模块自测：验证 DeepSeek API 连通性 + 流式输出。
    运行方式: python src/llm_wrapper.py
    """
    print("\n" + "=" * 60)
    print("  LLM 封装 - 模块自测")
    print("=" * 60 + "\n")

    # --- 测试 1: 基本连通性 ---
    print("[测试1] 基本连通性测试")
    print("-" * 40)

    try:
        response = complete(
            prompt="请用一句话介绍什么是c++虚函数。",
        )
        print(f"回答: {response}")
        print("[测试1] [OK] 通过\n")
    except Exception:
        print("[测试1] [FAIL]\n")

    # --- 测试 2: 带系统提示 ---
    print("[测试2] 带系统提示的调用")
    print("-" * 40)

    try:
        response = complete(
            prompt="gitee",
            system_prompt="你是一个技术专家，回答要简洁专业，不超过50字。",
        )
        print(f"回答: {response}")
        print("[测试2] [OK] 通过\n")
    except Exception:
        print("[测试2] [FAIL]\n")

    # --- 测试 3: 流式输出 ---
    print("[测试3] 流式输出测试")
    print("-" * 40)
    print("逐字输出: ", end="", flush=True)

    try:
        for chunk in complete_with_stream(
            prompt="用三句话介绍黑神话悟空。",
        ):
            print(chunk, end="", flush=True)
        print()
        print("[测试3] [OK] 通过\n")
    except Exception:
        print("[测试3] [FAIL]\n")

    print("=" * 60)
    print("  模块自测结束")
    print("=" * 60)


"""
本模块现已支持两种服务提供方：
  - deepseek : 云端 DeepSeek API（需联网）
  - ollama   : 本地 Ollama 服务（无需联网）
由 .env 中的 LLM_PROVIDER 控制，切换模型/地址无需改代码。
"""