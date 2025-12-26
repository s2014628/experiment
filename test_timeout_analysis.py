#!/usr/bin/env python3
"""
分析超时问题：测试不同超时设置和请求频率的影响
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

API_KEY = "sk-20cc139694f94c30b1137757e028ea57"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen2.5-72b-instruct"

def test_timeout_settings():
    """测试不同超时设置的影响"""
    print("=" * 60)
    print("测试不同超时设置的影响")
    print("=" * 60)
    
    timeout_values = [3, 5, 10, 15]
    
    for timeout in timeout_values:
        print(f"\n超时设置: {timeout} 秒")
        success = 0
        failed = 0
        
        for i in range(5):
            try:
                llm = ChatOpenAI(
                    model=MODEL_NAME,
                    base_url=BASE_URL,
                    api_key=API_KEY,
                    temperature=0.0,
                    request_timeout=timeout,
                    max_retries=0,
                    default_headers={
                        "HTTP-Referer": "https://github.com/verl-project",
                        "X-Title": "Verl-RL-Test"
                    }
                )
                start = time.time()
                response = llm.invoke("请用一句话回答：测试问题")
                elapsed = time.time() - start
                success += 1
                print(f"  请求 {i+1}: ✅ 成功 (耗时: {elapsed:.2f}s)")
            except Exception as e:
                failed += 1
                error_msg = str(e)
                if "timeout" in error_msg.lower():
                    print(f"  请求 {i+1}: ❌ 超时 ({timeout}s)")
                else:
                    print(f"  请求 {i+1}: ❌ {type(e).__name__}")
        
        print(f"  成功率: {success}/5 ({success*100/5:.0f}%)")

def test_request_frequency():
    """测试不同请求频率的影响"""
    print("\n" + "=" * 60)
    print("测试不同请求频率的影响（超时=3秒）")
    print("=" * 60)
    
    delays = [0, 0.1, 0.2, 0.5, 1.0]
    
    for delay in delays:
        print(f"\n请求间隔: {delay} 秒")
        llm = ChatOpenAI(
            model=MODEL_NAME,
            base_url=BASE_URL,
            api_key=API_KEY,
            temperature=0.0,
            request_timeout=3,
            max_retries=0,
            default_headers={
                "HTTP-Referer": "https://github.com/verl-project",
                "X-Title": "Verl-RL-Test"
            }
        )
        
        success = 0
        failed = 0
        
        for i in range(10):
            try:
                response = llm.invoke(f"测试问题 {i}")
                success += 1
                if i % 3 == 0:
                    print(f"  请求 {i+1}: ✅")
            except Exception as e:
                failed += 1
                error_msg = str(e)
                if "timeout" in error_msg.lower():
                    print(f"  请求 {i+1}: ❌ 超时")
                elif "429" in error_msg or "rate" in error_msg.lower():
                    print(f"  请求 {i+1}: ⚠️ 限流")
                    break
                else:
                    print(f"  请求 {i+1}: ❌ {type(e).__name__}")
            
            if delay > 0:
                time.sleep(delay)
        
        print(f"  成功率: {success}/10 ({success*100/10:.0f}%)")

def test_ragas_with_timeout():
    """测试 Ragas 在不同超时设置下的表现"""
    print("\n" + "=" * 60)
    print("测试 Ragas 评估在不同超时设置下的表现")
    print("=" * 60)
    
    try:
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import ContextRelevance
    except ImportError:
        print("❌ Ragas 未安装，跳过此测试")
        return
    
    timeout_values = [3, 5, 10]
    
    for timeout in timeout_values:
        print(f"\n超时设置: {timeout} 秒")
        try:
            llm = ChatOpenAI(
                model=MODEL_NAME,
                base_url=BASE_URL,
                api_key=API_KEY,
                temperature=0.0,
                request_timeout=timeout,
                max_retries=0,
                default_headers={
                    "HTTP-Referer": "https://github.com/verl-project",
                    "X-Title": "Verl-RL-Test"
                }
            )
            evaluator_llm = LangchainLLMWrapper(llm)
            scorer = ContextRelevance(llm=evaluator_llm)
            
            sample = SingleTurnSample(
                user_input="什么是机器学习？",
                retrieved_contexts=["机器学习是人工智能的一个分支，通过算法让计算机从数据中学习模式。"]
            )
            
            start = time.time()
            result = scorer.single_turn_score(sample)
            elapsed = time.time() - start
            
            print(f"  ✅ 成功: {result} (耗时: {elapsed:.2f}s)")
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower():
                print(f"  ❌ 超时 ({timeout}s)")
            else:
                print(f"  ❌ {type(e).__name__}: {error_msg[:100]}")

def test_summary_with_timeout():
    """测试 Summary 评估在不同超时设置下的表现"""
    print("\n" + "=" * 60)
    print("测试 Summary 评估在不同超时设置下的表现")
    print("=" * 60)
    
    from langchain_core.prompts import ChatPromptTemplate
    
    timeout_values = [3, 5, 10]
    
    for timeout in timeout_values:
        print(f"\n超时设置: {timeout} 秒")
        try:
            llm = ChatOpenAI(
                model=MODEL_NAME,
                base_url=BASE_URL,
                api_key=API_KEY,
                temperature=0.0,
                request_timeout=timeout,
                max_retries=0,
                default_headers={
                    "HTTP-Referer": "https://github.com/verl-project",
                    "X-Title": "Verl-RL-Test"
                }
            )
            
            prompt = ChatPromptTemplate.from_template("""
            You are an expert analyst of RAG systems.
            User Question: {user_input}
            Retrieved Context: {retrieved_contexts}
            Model Summary: {summary}
            
            Classify the source (1-4) and output: <class>数字</class>
            """)
            
            chain = prompt | llm
            
            start = time.time()
            result = chain.invoke({
                "user_input": "什么是深度学习？",
                "retrieved_contexts": "深度学习是机器学习的一个子领域。",
                "summary": "深度学习是机器学习的一个分支，使用多层神经网络。"
            })
            elapsed = time.time() - start
            
            print(f"  ✅ 成功: {result.content[:100]} (耗时: {elapsed:.2f}s)")
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower():
                print(f"  ❌ 超时 ({timeout}s)")
            else:
                print(f"  ❌ {type(e).__name__}: {error_msg[:100]}")

if __name__ == "__main__":
    print("开始分析超时问题...")
    print(f"API: {BASE_URL}")
    print(f"Model: {MODEL_NAME}\n")
    
    test_timeout_settings()
    test_request_frequency()
    test_ragas_with_timeout()
    test_summary_with_timeout()
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)
    print("\n建议：")
    print("1. 如果 3 秒超时导致太多失败，可以增加到 5-10 秒")
    print("2. 快速连续调用时，建议增加请求间隔（0.2-0.5秒）")
    print("3. 或者降低并发数（当前是 10，可以降到 5-8）")


