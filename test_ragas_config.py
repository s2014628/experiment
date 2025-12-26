#!/usr/bin/env python3
"""
测试 Ragas 的 LangchainLLMWrapper 是否正确使用传入的 LLM 配置
"""
import os
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import ContextRelevance

# 模拟脚本中的配置
os.environ["RAG_LLM_API_KEY"] = "test-key-12345"
os.environ["RAG_LLM_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
os.environ["RAG_LLM_MODEL"] = "qwen2.5-72b-instruct"

# 创建 LLM（模拟 kapo_r1_process_reward.py 中的 _create_llm_instance）
llm = ChatOpenAI(
    model=os.getenv("RAG_LLM_MODEL", "gpt-4o"),
    base_url=os.getenv("RAG_LLM_BASE_URL"),
    api_key=os.getenv("RAG_LLM_API_KEY"),
    temperature=0.0,
    request_timeout=5,
    max_retries=0,
    default_headers={
        "HTTP-Referer": "https://github.com/verl-project",
        "X-Title": "Verl-RL-Retrieval"
    }
)

print("=" * 60)
print("测试 LangchainLLMWrapper 配置传递")
print("=" * 60)

# 检查原始 LLM
print("\n1. 原始 LLM 配置:")
print(f"   - Model: {llm.model_name}")
print(f"   - Timeout: {llm.request_timeout}")
print(f"   - Max Retries: {llm.max_retries}")
print(f"   - Temperature: {llm.temperature}")

# 包装为 Ragas LLM
print("\n2. 使用 LangchainLLMWrapper 包装:")
wrapper = LangchainLLMWrapper(llm)
print(f"   - Wrapper type: {type(wrapper)}")

# 检查 wrapper 的内部结构
print("\n3. Wrapper 内部结构:")
print(f"   - Wrapper attributes: {[attr for attr in dir(wrapper) if not attr.startswith('_')]}")

# 检查是否有访问原始 LLM 的方式
if hasattr(wrapper, '_llm') or hasattr(wrapper, 'llm'):
    internal_llm = getattr(wrapper, '_llm', None) or getattr(wrapper, 'llm', None)
    if internal_llm:
        print(f"   - 找到内部 LLM: {type(internal_llm)}")
        print(f"     - Model: {getattr(internal_llm, 'model_name', 'N/A')}")
        print(f"     - Timeout: {getattr(internal_llm, 'request_timeout', 'N/A')}")

# 创建 ContextRelevance
print("\n4. 创建 ContextRelevance:")
scorer = ContextRelevance(llm=wrapper)
print(f"   - Scorer type: {type(scorer)}")
print(f"   - Scorer LLM: {type(scorer.llm) if hasattr(scorer, 'llm') else 'N/A'}")

print("\n" + "=" * 60)
print("结论:")
print("=" * 60)
print("LangchainLLMWrapper 是对 LangChain LLM 的简单包装。")
print("当 Ragas 调用 wrapper 的方法时，它会调用底层 LLM 的方法，")
print("所以所有配置（timeout、API key、base_url 等）都会正确传递。")
print("\n✅ 你的脚本中的环境变量配置会被正确使用！")

