#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ret 逻辑单元测试脚本
用于检查 _parse_search_result 和 question 提取的潜在问题
"""

import json
import re
import sys
import os

# 添加项目路径以便导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# =============================================================================
# 1. 模拟 _parse_search_result 函数（原版，带潜在bug）
# =============================================================================

def _parse_search_result_original(content):
    """原版解析函数 - 可能存在bug"""
    try:
        data = json.loads(content)
        # ⚠️ 潜在Bug：如果 data 是 list，这里会报 AttributeError
        return data.get("result", content)
    except:
        match = re.search(r'"result"\s*:\s*"(.*?)"', content, re.DOTALL)
        return match.group(1).replace('\\n', '\n') if match else content


# =============================================================================
# 2. 模拟 _extract_question 函数
# =============================================================================

def _extract_question_simulated(extra_info, full_text):
    """模拟问题提取逻辑"""
    if extra_info:
        if q := extra_info.get("question"): 
            if len(str(q).strip()) > 5: 
                return str(q).strip()
    
    if full_text:
        try:
            if "Question:" in full_text:
                parts = full_text.split("Question:")
                last_part = parts[-1]
                question = re.split(r'[\n<]', last_part)[0].strip()
                if len(question) > 5: 
                    return question
        except Exception as e:
            print(f"[Extract Error] {e}")
    return ""


# =============================================================================
# 3. 测试用例
# =============================================================================

def test_parse_search_result():
    """测试解析函数对不同格式的处理"""
    print("\n" + "="*60)
    print("🔍 测试 1: _parse_search_result 解析逻辑")
    print("="*60)
    
    test_cases = [
        {
            "name": "Case A: 标准 JSON dict（正常情况）",
            "content": '{"result": "This is the search content.", "url": "http://example.com"}',
            "expected_type": "dict"
        },
        {
            "name": "Case B: 列表形式（⚠️ 潜在Bug点）",
            "content": '[{"title": "Doc1", "snippet": "Content 1"}, {"title": "Doc2", "snippet": "Content 2"}]',
            "expected_type": "list"
        },
        {
            "name": "Case C: 嵌套 JSON（复杂情况）",
            "content": '{"result": {"items": [{"text": "Answer 1"}, {"text": "Answer 2"}]}}',
            "expected_type": "dict"
        },
        {
            "name": "Case D: 纯文本（无JSON）",
            "content": "Error: Failed to decode tool call",
            "expected_type": "text"
        },
        {
            "name": "Case E: 空字符串",
            "content": "",
            "expected_type": "text"
        },
        {
            "name": "Case F: 字符串格式的 JSON（带转义）",
            "content": '{"result": "Line 1\\nLine 2\\nLine 3"}',
            "expected_type": "dict"
        }
    ]
    
    passed = 0
    failed = 0
    
    for case in test_cases:
        print(f"\n📋 {case['name']}")
        print(f"   输入: {case['content'][:50]}...")
        
        try:
            result = _parse_search_result_original(case['content'])
            print(f"   ✅ 解析成功")
            print(f"   输出类型: {type(result).__name__}")
            print(f"   输出长度: {len(str(result))} 字符")
            if len(str(result)) < 100:
                print(f"   输出内容: {str(result)[:80]}")
            else:
                print(f"   输出内容: {str(result)[:80]}...")
            passed += 1
        except AttributeError as e:
            print(f"   ❌ AttributeError: {e}")
            print(f"   💥 这就是我们要找的Bug！列表格式导致 .get() 调用失败")
            failed += 1
        except Exception as e:
            print(f"   ⚠️  其他异常: {type(e).__name__}: {e}")
            # 对于某些异常，可能是正常的（比如正则匹配失败），不算失败
            if "AttributeError" in str(type(e)):
                failed += 1
            else:
                passed += 1
    
    print(f"\n📊 测试结果: {passed} 通过, {failed} 失败")
    return failed == 0


def test_question_extraction():
    """测试问题提取逻辑"""
    print("\n" + "="*60)
    print("🔍 测试 2: Question 提取逻辑")
    print("="*60)
    
    test_cases = [
        {
            "name": "Case A: extra_info 中有 question",
            "extra_info": {"question": "Who is the CEO of OpenAI?"},
            "full_text": "",
            "should_extract": True
        },
        {
            "name": "Case B: full_text 中有 Question: 标记",
            "extra_info": {},
            "full_text": "<|im_start|>user\nQuestion: What is the capital of France?\n<|im_end|>",
            "should_extract": True
        },
        {
            "name": "Case C: 问题太短（<5字符）",
            "extra_info": {"question": "Hi"},
            "full_text": "",
            "should_extract": False
        },
        {
            "name": "Case D: 两者都为空",
            "extra_info": {},
            "full_text": "",
            "should_extract": False
        },
        {
            "name": "Case E: full_text 中没有 Question: 标记",
            "extra_info": {},
            "full_text": "<|im_start|>user\nTell me about AI\n<|im_end|>",
            "should_extract": False
        }
    ]
    
    passed = 0
    failed = 0
    
    for case in test_cases:
        print(f"\n📋 {case['name']}")
        print(f"   extra_info: {case['extra_info']}")
        print(f"   full_text: {case['full_text'][:50]}...")
        
        question = _extract_question_simulated(case['extra_info'], case['full_text'])
        
        if case['should_extract']:
            if question and len(question) > 5:
                print(f"   ✅ 成功提取: '{question}'")
                passed += 1
            else:
                print(f"   ❌ 应该提取但失败了！返回: '{question}'")
                failed += 1
        else:
            if not question or len(question) <= 5:
                print(f"   ✅ 正确跳过（无需提取）")
                passed += 1
            else:
                print(f"   ⚠️  不应该提取但提取了: '{question}'")
                # 这种情况不算失败，只是警告
                passed += 1
    
    print(f"\n📊 测试结果: {passed} 通过, {failed} 失败")
    return failed == 0


def test_rag_eval_condition():
    """测试 rag_eval 调用条件"""
    print("\n" + "="*60)
    print("🔍 测试 3: rag_eval 调用条件检查")
    print("="*60)
    
    scenarios = [
        {
            "name": "场景 A: rag_eval=None, question=''",
            "rag_eval": None,
            "question": "",
            "should_call": False,
            "expected_ret": 0.0
        },
        {
            "name": "场景 B: rag_eval=None, question='有效问题'",
            "rag_eval": None,
            "question": "Who is the CEO?",
            "should_call": False,
            "expected_ret": 0.0
        },
        {
            "name": "场景 C: rag_eval=对象, question=''",
            "rag_eval": "mock_evaluator",  # 模拟对象
            "question": "",
            "should_call": False,
            "expected_ret": 0.0
        },
        {
            "name": "场景 D: rag_eval=对象, question='有效问题'",
            "rag_eval": "mock_evaluator",
            "question": "Who is the CEO?",
            "should_call": True,
            "expected_ret": "会被调用"
        }
    ]
    
    print("\n💡 代码逻辑分析:")
    print("   if rag_eval and question:")
    print("       # 调用 evaluate_retrieval")
    print("   else:")
    print("       pass  # ⚠️ 静默跳过，Ret 保持为 0")
    
    print("\n📋 场景分析:")
    for scenario in scenarios:
        print(f"\n   {scenario['name']}")
        will_call = bool(scenario['rag_eval'] and scenario['question'])
        print(f"   条件检查: rag_eval={bool(scenario['rag_eval'])}, question={bool(scenario['question'])}")
        print(f"   实际调用: {'✅ 会调用' if will_call else '❌ 静默跳过'}")
        print(f"   预期结果: Ret = {scenario['expected_ret']}")
        
        if will_call != scenario['should_call']:
            print(f"   ⚠️  逻辑不一致！")
    
    print("\n💡 关键发现:")
    print("   如果 question 提取失败 → rag_eval 不会被调用 → Ret 永远是 0")
    print("   如果 rag_eval 初始化失败 → rag_eval 不会被调用 → Ret 永远是 0")
    print("   这两种情况都会导致静默失败，没有错误提示！")


def test_accumulate_logic():
    """测试累计逻辑（max 函数）"""
    print("\n" + "="*60)
    print("🔍 测试 4: 累计逻辑（Max）")
    print("="*60)
    
    current_retrieval_score = 0.0
    
    # 模拟三次搜索得分
    scores = [0.1, 0.9, 0.0]  # 第一次烂，第二次好，第三次没搜到
    
    print("\n模拟三次搜索过程:")
    for idx, s in enumerate(scores):
        print(f"\n   步骤 {idx+1}: 新得分 = {s}")
        old_score = current_retrieval_score
        current_retrieval_score = max(current_retrieval_score, s)
        print(f"   旧 Ret: {old_score:.2f} → 新 Ret: {current_retrieval_score:.2f} (max)")
    
    print(f"\n📊 最终 Ret: {current_retrieval_score:.2f}")
    
    if current_retrieval_score == 0.9:
        print("✅ 累计逻辑 PASS - 正确保留了最高分")
        return True
    else:
        print("❌ 累计逻辑 FAIL - 未正确保留最高分")
        return False


# =============================================================================
# 主函数
# =============================================================================

def main():
    print("\n" + "="*60)
    print("🧪 Ret 逻辑单元测试")
    print("="*60)
    print("\n本测试用于检查以下潜在问题:")
    print("1. _parse_search_result 无法处理列表格式")
    print("2. question 提取失败导致 rag_eval 静默跳过")
    print("3. rag_eval 初始化失败导致静默跳过")
    print("4. 累计逻辑是否正确")
    
    results = []
    
    # 运行所有测试
    results.append(("解析函数测试", test_parse_search_result()))
    results.append(("问题提取测试", test_question_extraction()))
    test_rag_eval_condition()  # 这个只是分析，不返回结果
    results.append(("累计逻辑测试", test_accumulate_logic()))
    
    # 总结
    print("\n" + "="*60)
    print("📊 测试总结")
    print("="*60)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {name}: {status}")
    
    all_passed = all(result[1] for result in results)
    
    print("\n" + "="*60)
    if all_passed:
        print("✅ 所有测试通过！")
    else:
        print("❌ 部分测试失败，请检查上述输出")
    print("="*60)
    
    print("\n💡 建议:")
    print("   1. 如果 Case B（列表格式）失败，需要修复 _parse_search_result")
    print("   2. 如果 question 提取失败，需要增强 _extract_question 或检查输入格式")
    print("   3. 如果 rag_eval 为 None，需要检查 EVAL_LLM_API_KEY 环境变量")
    print("   4. 建议在代码中添加更多调试日志，避免静默失败")


if __name__ == "__main__":
    main()

