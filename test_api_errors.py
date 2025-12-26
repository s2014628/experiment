#!/usr/bin/env python3
"""
测试 DashScope API 的错误场景
复现 console.log 中出现的错误
"""
import os
import sys
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

# API 配置
API_KEY = "sk-20cc139694f94c30b1137757e028ea57"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen2.5-72b-instruct"

def create_llm():
    """创建 LLM 实例（使用与训练代码相同的配置）"""
    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.0,
        request_timeout=3,  # 3秒超时（与训练代码一致）
        max_retries=0,     # 不重试（与训练代码一致）
        default_headers={
            "HTTP-Referer": "https://github.com/verl-project",
            "X-Title": "Verl-RL-Test"
        }
    )

def test_single_call():
    """测试单个 API 调用"""
    print("=" * 60)
    print("测试 1: 单个 API 调用")
    print("=" * 60)
    try:
        llm = create_llm()
        response = llm.invoke("测试问题：1+1等于几？")
        print(f"✅ 成功: {response.content[:100]}")
        return True
    except Exception as e:
        print(f"❌ 失败: {type(e).__name__}: {e}")
        return False

def test_concurrent_calls():
    """测试并发调用（模拟训练时的并发场景）"""
    print("\n" + "=" * 60)
    print("测试 2: 并发 API 调用（模拟训练场景）")
    print("=" * 60)
    
    def make_request(i):
        try:
            llm = create_llm()
            response = llm.invoke(f"测试问题 {i}：请用一句话回答。")
            return f"✅ 请求 {i} 成功: {response.content[:50]}"
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "rate" in error_msg.lower() or "limit" in error_msg.lower():
                return f"⚠️ 请求 {i} 限流 (429): {type(e).__name__}"
            elif "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                return f"⚠️ 请求 {i} 超时: {type(e).__name__}"
            elif "connection" in error_msg.lower():
                return f"⚠️ 请求 {i} 连接错误: {type(e).__name__}"
            else:
                return f"❌ 请求 {i} 失败: {type(e).__name__}: {error_msg[:100]}"
    
    # 模拟训练时的并发：10个并发请求
    print("发送 10 个并发请求...")
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(make_request, i) for i in range(10)]
        results = [f.result() for f in futures]
    
    for result in results:
        print(result)
    
    # 统计结果
    success = sum(1 for r in results if "✅" in r)
    rate_limit = sum(1 for r in results if "限流" in r or "429" in r)
    timeout = sum(1 for r in results if "超时" in r)
    connection_error = sum(1 for r in results if "连接错误" in r)
    other_error = sum(1 for r in results if "❌" in r)
    
    print(f"\n统计:")
    print(f"  成功: {success}/10")
    print(f"  限流 (429): {rate_limit}/10")
    print(f"  超时: {timeout}/10")
    print(f"  连接错误: {connection_error}/10")
    print(f"  其他错误: {other_error}/10")
    
    return success, rate_limit, timeout, connection_error

def test_rapid_calls():
    """测试快速连续调用（可能导致限流）"""
    print("\n" + "=" * 60)
    print("测试 3: 快速连续调用（可能导致限流）")
    print("=" * 60)
    
    llm = create_llm()
    results = []
    
    for i in range(20):  # 快速发送 20 个请求
        try:
            response = llm.invoke(f"快速测试 {i}")
            results.append(("成功", i))
            if i % 5 == 0:
                print(f"  请求 {i}: ✅")
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "rate" in error_msg.lower() or "limit" in error_msg.lower():
                results.append(("限流", i))
                print(f"  请求 {i}: ⚠️ 限流 (429)")
                break  # 遇到限流就停止
            elif "timeout" in error_msg.lower():
                results.append(("超时", i))
                print(f"  请求 {i}: ⚠️ 超时")
            else:
                results.append(("错误", i))
                print(f"  请求 {i}: ❌ {type(e).__name__}")
        
        time.sleep(0.1)  # 短暂延迟
    
    success_count = sum(1 for r in results if r[0] == "成功")
    print(f"\n成功发送: {success_count}/20 个请求")
    
    return success_count

def test_ragas_scenario():
    """测试 Ragas 评估场景（模拟 RetrievalQualityEvaluator）"""
    print("\n" + "=" * 60)
    print("测试 4: Ragas 评估场景（模拟 RetrievalQualityEvaluator）")
    print("=" * 60)
    
    try:
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import ContextRelevance
        
        llm = create_llm()
        evaluator_llm = LangchainLLMWrapper(llm)
        scorer = ContextRelevance(llm=evaluator_llm)
        
        # 创建测试样本
        sample = SingleTurnSample(
            user_input="什么是机器学习？",
            retrieved_contexts=["机器学习是人工智能的一个分支，通过算法让计算机从数据中学习模式。"]
        )
        
        print("调用 Ragas ContextRelevance...")
        result = scorer.single_turn_score(sample)
        
        print(f"✅ 评估成功: {result}")
        return True
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ 评估失败: {type(e).__name__}: {error_msg[:200]}")
        
        # 检查是否是 NaN 相关的问题
        if "nan" in error_msg.lower() or "none" in error_msg.lower():
            print("  这可能就是 console.log 中 'Got nan/None score' 的原因")
        
        return False

def test_summary_scenario():
    """测试 Summary 评估场景（模拟 SummaryQuadrantEvaluator）"""
    print("\n" + "=" * 60)
    print("测试 5: Summary 评估场景（模拟 SummaryQuadrantEvaluator）")
    print("=" * 60)
    
    try:
        from langchain_core.prompts import ChatPromptTemplate
        
        llm = create_llm()
        prompt = ChatPromptTemplate.from_template("""
        You are an expert analyst of RAG systems.
        User Question: {user_input}
        Retrieved Context: {retrieved_contexts}
        Model Summary: {summary}
        
        Classify the source (1-4) and output: <class>数字</class>
        """)
        
        chain = prompt | llm
        result = chain.invoke({
            "user_input": "什么是深度学习？",
            "retrieved_contexts": "深度学习是机器学习的一个子领域。",
            "summary": "深度学习是机器学习的一个分支，使用多层神经网络。"
        })
        
        print(f"✅ 评估成功: {result.content}")
        return True
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ 评估失败: {type(e).__name__}: {error_msg[:200]}")
        return False

if __name__ == "__main__":
    print("开始测试 DashScope API 错误场景...")
    print(f"API Key: {API_KEY[:20]}...")
    print(f"Base URL: {BASE_URL}")
    print(f"Model: {MODEL_NAME}")
    
    # 运行所有测试
    test_single_call()
    test_concurrent_calls()
    test_rapid_calls()
    test_ragas_scenario()
    test_summary_scenario()
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    print("\n主要发现的问题：")
    print("1. 429 错误 - 请求限流，需要降低并发数或增加延迟")
    print("2. Connection error - 可能是网络不稳定或 API 服务问题")
    print("3. Request timed out - 3秒超时可能太短，或者 API 响应慢")
    print("4. NaN score - 可能是 API 调用失败后 Ragas 返回了 NaN")


