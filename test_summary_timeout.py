#!/usr/bin/env python3
"""
专门测试 Summary 评估的超时问题
"""
import os
import sys
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(override=True)

API_KEY = "sk-20cc139694f94c30b1137757e028ea57"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen2.5-72b-instruct"

# 使用与代码中完全相同的 prompt
PROMPT_TEMPLATE = """
You are an expert analyst of RAG (Retrieval-Augmented Generation) systems. 
Your task is to classify the source of information for the Model Summary.

Input Data (content may be in Chinese or English):
- User Question: {user_input}
- Retrieved Context: {retrieved_contexts}
- Model Summary: {summary}

Classification Categories:
1. **Integrated (Internal + External)**: Uses specific details from Context AND adds internal reasoning/knowledge.
2. **External Only**: Relies almost exclusively on Context (paraphrasing).
3. **Internal Only**: Ignores Context (or Context is useless) and uses pre-trained knowledge.
4. **Refusal / No Info**: States information is missing or refuses to answer.

Instructions:
1. Briefly analyze the relationship between the Context and the Summary.
2. Determine which category fits best.
3. Output the category number inside <class> tags.

Example Output:
Analysis: The summary mentions specific dates from the context but adds historical background not found in the text.
<class>1</class>
"""

def test_summary_timeout():
    """测试 Summary 评估在不同超时设置下的表现"""
    print("=" * 60)
    print("测试 Summary 评估的超时问题")
    print("=" * 60)
    
    timeout_values = [3, 5, 8, 10, 15]
    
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
            
            prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
            chain = prompt | llm
            
            start = time.time()
            result = chain.invoke({
                "user_input": "什么是深度学习？",
                "retrieved_contexts": "深度学习是机器学习的一个子领域，使用多层神经网络来学习数据的表示。",
                "summary": "深度学习是机器学习的一个分支，它使用多层神经网络来学习数据的表示，并在图像识别、自然语言处理等领域取得了突破性进展。"
            })
            elapsed = time.time() - start
            
            print(f"  ✅ 成功: {result.content[:150]}")
            print(f"  耗时: {elapsed:.2f}s")
            
            # 检查是否包含 <class> 标签
            if "<class>" in result.content:
                print(f"  ✅ 格式正确，包含 <class> 标签")
            else:
                print(f"  ⚠️ 格式可能不正确，未找到 <class> 标签")
                
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower():
                print(f"  ❌ 超时 ({timeout}s) - 需要更长的超时时间")
            elif "429" in error_msg or "rate" in error_msg.lower():
                print(f"  ⚠️ 限流 (429)")
            else:
                print(f"  ❌ {type(e).__name__}: {error_msg[:150]}")

def test_multiple_attempts():
    """多次尝试，看看是否稳定"""
    print("\n" + "=" * 60)
    print("多次尝试测试（超时=5秒）")
    print("=" * 60)
    
    llm = ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.0,
        request_timeout=5,  # 使用 5 秒超时
        max_retries=0,
        default_headers={
            "HTTP-Referer": "https://github.com/verl-project",
            "X-Title": "Verl-RL-Test"
        }
    )
    
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | llm
    
    success = 0
    failed = 0
    
    for i in range(10):
        try:
            start = time.time()
            result = chain.invoke({
                "user_input": "什么是机器学习？",
                "retrieved_contexts": "机器学习是人工智能的一个分支。",
                "summary": "机器学习是人工智能的一个分支，通过算法让计算机从数据中学习。"
            })
            elapsed = time.time() - start
            success += 1
            if i < 3:  # 只打印前3个的详细信息
                print(f"  尝试 {i+1}: ✅ 成功 (耗时: {elapsed:.2f}s)")
        except Exception as e:
            failed += 1
            error_msg = str(e)
            if "timeout" in error_msg.lower():
                print(f"  尝试 {i+1}: ❌ 超时")
            else:
                print(f"  尝试 {i+1}: ❌ {type(e).__name__}")
        
        time.sleep(0.2)  # 短暂延迟
    
    print(f"\n成功率: {success}/10 ({success*100/10:.0f}%)")

if __name__ == "__main__":
    test_summary_timeout()
    test_multiple_attempts()
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    print("\n结论：")
    print("- 如果 3 秒超时失败，建议增加到 5-8 秒")
    print("- Summary 评估的 prompt 较长，可能需要更多时间")
    print("- 可以考虑优化 prompt 长度，或者增加超时时间")


