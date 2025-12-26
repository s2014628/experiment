#!/usr/bin/env python3
"""
测试 LangchainLLMWrapper 是否正确保留 LLM 配置
"""
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper

# 创建 LLM 实例（模拟 kapo_r1_process_reward.py 中的配置）
llm = ChatOpenAI(
    model="qwen2.5-72b-instruct",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="test-key",
    temperature=0.0,
    request_timeout=5,
    max_retries=0,
    default_headers={
        "HTTP-Referer": "https://github.com/verl-project",
        "X-Title": "Verl-RL-Retrieval"
    }
)

print("=" * 60)
print("原始 LLM 配置:")
print("=" * 60)
print(f"  Model: {llm.model_name}")
print(f"  Base URL: {getattr(llm, 'base_url', 'N/A')}")
print(f"  API Key: {getattr(llm, 'openai_api_key', 'N/A')[:10] if hasattr(llm, 'openai_api_key') else 'N/A'}...")
print(f"  Timeout: {llm.request_timeout}")
print(f"  Max Retries: {llm.max_retries}")
print(f"  Temperature: {llm.temperature}")
print(f"  Headers: {getattr(llm, 'default_headers', 'N/A')}")

# 包装为 Ragas LLM
print("\n" + "=" * 60)
print("使用 LangchainLLMWrapper 包装后:")
print("=" * 60)
wrapper = LangchainLLMWrapper(llm)

# 检查 wrapper 是否保留了原始 LLM
print(f"  Wrapper type: {type(wrapper)}")
print(f"  Wrapper.llm type: {type(wrapper.llm)}")

# 检查是否可以直接访问原始 LLM 的属性
if hasattr(wrapper, 'llm'):
    wrapped_llm = wrapper.llm
    print(f"\n  包装后的 LLM 配置:")
    print(f"    Model: {getattr(wrapped_llm, 'model_name', 'N/A')}")
    print(f"    Base URL: {getattr(wrapped_llm, 'base_url', 'N/A')}")
    print(f"    API Key: {getattr(wrapped_llm, 'openai_api_key', 'N/A')[:10] if hasattr(wrapped_llm, 'openai_api_key') else 'N/A'}...")
    print(f"    Timeout: {getattr(wrapped_llm, 'request_timeout', 'N/A')}")
    print(f"    Max Retries: {getattr(wrapped_llm, 'max_retries', 'N/A')}")
    print(f"    Temperature: {getattr(wrapped_llm, 'temperature', 'N/A')}")
    print(f"    Headers: {getattr(wrapped_llm, 'default_headers', 'N/A')}")

# 检查 wrapper 是否有 invoke 方法（Ragas 会调用这个）
print(f"\n  Wrapper 方法:")
print(f"    Has invoke: {hasattr(wrapper, 'invoke')}")
print(f"    Has agenerate: {hasattr(wrapper, 'agenerate')}")

print("\n" + "=" * 60)
print("结论:")
print("=" * 60)
print("LangchainLLMWrapper 应该保留原始 LLM 的所有配置，")
print("因为它只是对 LangChain LLM 的简单包装。")
print("Ragas 会通过 wrapper 调用底层的 LLM，所以配置应该都能正确传递。")

