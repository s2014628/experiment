import re
import os
import sys
import json
import math
import ast  # ✅ [新增] 用于处理 Python 风格的字典字符串
import torch
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# =============================================================================
# 1. 辅助函数 (Helper Functions)
# =============================================================================

_EVAL_LLM_CACHE = None

def _init_evaluator_llm():
    """初始化评测用 LLM，带缓存和容错"""
    load_dotenv(override=True)
    api_key = os.getenv("EVAL_LLM_API_KEY")
    if not api_key:
        print("[CRITICAL] EVAL_LLM_API_KEY missing!")
        return None
    try:
        return ChatOpenAI(
            model=os.getenv("EVAL_LLM_MODEL_NAME", "gpt-4o"),
            base_url=os.getenv("EVAL_LLM_BASE_URL"),
            api_key=api_key,
            temperature=0.0,
            request_timeout=60, 
            max_retries=1
        )
    except Exception as e:
        print(f"[LLM Init Error] {e}")
        return None

def _get_evaluator_llm():
    global _EVAL_LLM_CACHE
    if _EVAL_LLM_CACHE is None:
        _EVAL_LLM_CACHE = _init_evaluator_llm()
    return _EVAL_LLM_CACHE

def _extract_question(extra_info, tokenizer, input_ids):
    """[增强版] 提取用户问题"""
    if extra_info:
        if q := extra_info.get("question"): 
            if len(str(q).strip()) > 5: return str(q).strip()
    
    if tokenizer is not None and input_ids is not None:
        try:
            full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
            if "Question:" in full_text:
                parts = full_text.split("Question:")
                last_part = parts[-1]
                question = re.split(r'[\n<]', last_part)[0].strip()
                if len(question) > 5: return question

            if len(input_ids) < 200: 
                 clean_text = re.sub(r'<\|.*?\|>', '', full_text).strip()
                 if len(clean_text) > 5: return clean_text

        except Exception as e:
            print(f"[Extract Error] {e}")
    return ""

def _map_span_to_token_indices(offsets, start_char, end_char):
    """将字符串偏移量映射为 Token 索引范围"""
    start_idx, end_idx = -1, -1
    for idx, (os, oe) in enumerate(offsets):
        if start_idx == -1 and os <= start_char < oe:
            start_idx = idx
        if os < end_char <= oe:
            end_idx = idx
    if start_idx != -1 and (end_idx == -1 or end_idx <= start_idx):
        end_idx = start_idx + 1
    return start_idx, end_idx

# ✅ [新增] 核心武器：宽容 JSON 解析器
def loose_json_parse(text):
    """
    [P0 终极增强版] 能够从垃圾堆里刨出 JSON
    """
    if not text: return None
    
    # 1. 预处理：去掉 Markdown 和首尾空白
    text = re.sub(r"```json\s*|\s*```", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```\s*", "", text).strip()
    
    # 2. 尝试标准解析 (最快)
    try: return json.loads(text)
    except: pass
    
    # 3. 尝试 Python eval (处理单引号)
    try: return ast.literal_eval(text)
    except: pass
    
    # 4. [新增] 暴力正则提取字典结构
    # 只要文本里有 {"name": ... } 这种结构，就强行抓出来
    try:
        # 寻找最外层的 {} 
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            candidate = match.group(1)
            # 尝试修复键名 (key: -> "key":)
            candidate = re.sub(r'(\w+):', r'"\1":', candidate)
            # 尝试修复单引号
            try: return ast.literal_eval(candidate)
            except: pass
            try: return json.loads(candidate)
            except: pass
    except: pass
    
    # 5. [新增] 针对 Search 工具的特化解析 (最后那一招)
    # 如果模型只写了 `query_list: ["xxx"]` 这种残缺体
    if "query_list" in text:
        try:
            # 抓取 query_list 后面的列表内容
            q_match = re.search(r'query_list["\']?\s*[:=]\s*(\[.*?\])', text, re.DOTALL)
            if q_match:
                q_list_str = q_match.group(1)
                q_list = ast.literal_eval(q_list_str)
                # 伪造一个标准的 tool call 返回
                return {"name": "search", "arguments": {"query_list": q_list}}
        except: pass

    return None

def _parse_search_result(content):
    """
    [P1修复 + 升级] 解析 tool_response，支持 List 和 脏数据
    """
    # 1. 先尝试宽容解析
    data = loose_json_parse(content)
    
    try:
        # 如果解析成功
        if data is not None:
            # 情况 A: 标准 Dict
            if isinstance(data, dict):
                return data.get("result") or data.get("snippet") or str(content)
            # 情况 B: List (转成字符串，防止报错)
            elif isinstance(data, list):
                # 尝试提取列表中的关键文本
                texts = []
                for item in data:
                    if isinstance(item, dict):
                        text = item.get("snippet") or item.get("text") or item.get("content") or str(item)
                        texts.append(text)
                    else:
                        texts.append(str(item))
                full_text = "\n".join(texts)
                return full_text[:2000] if len(full_text) > 2000 else full_text
            # 情况 C: 其他
            else:
                return str(data)

        # 如果解析失败，回退到正则提取
        raise ValueError("Parse failed")

    except Exception:
        # 正则兜底
        match = re.search(r'"result"\s*:\s*"(.*?)"', content, re.DOTALL)
        if match:
            return match.group(1).replace('\\n', '\n')
        return content[:500]

# =============================================================================
# 2. 主计算函数 (Main Logic)
# =============================================================================

def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    extra_info = extra_info or {}
    
    from verl.utils.reward_score.search_r1_like_qa_em import compute_score as compute_outcome
    from verl.utils.reward_score.summary_quality_score import SummaryQuadrantEvaluator
    from verl.utils.reward_score.search_quality_score import RetrievalQualityEvaluator

    eval_llm = _get_evaluator_llm()
    rag_eval = RetrievalQualityEvaluator(eval_llm) if eval_llm else None
    sum_eval = SummaryQuadrantEvaluator(eval_llm) if eval_llm else None
    
    tokenizer = kwargs.get('tokenizer')
    input_ids = kwargs.get('input_ids')
    
    question = _extract_question(extra_info, tokenizer, input_ids)
    
    # 计算 Outcome Score (确保外部函数支持 SubEM)
    outcome = compute_outcome(solution_str, ground_truth)
    if isinstance(outcome, dict):
        outcome_score = float(outcome.get("score", 0.0))
        f1_score = float(outcome.get("f1", 0.0))
        em_score = float(outcome.get("em", 0.0))
        subem_score = float(outcome.get("subem", 0.0))
    else:
        outcome_score = float(outcome)
        f1_score = outcome_score
        em_score = outcome_score
        subem_score = outcome_score
    
    print(f"[ProcessReward] Outcome Score: {outcome_score:.4f}")

    process_scores = []
    current_retrieval_score = 0.0
    current_contexts = []
    
    THRES_RET = 0.5
    THRES_KNOW = 0.6
    prior_mu = extra_info.get("prior_mu", 0.5)

    if tokenizer is not None and input_ids is not None:
        try:
            full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
            offsets = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)['offset_mapping']
            
            pattern = re.compile(r'(<(tool_call|tool_response|summary)>(.*?)</\2>)', re.DOTALL)
            
            for match in pattern.finditer(full_text):
                tag, content, span = match.group(2), match.group(3).strip(), match.span()
                s_idx, e_idx = _map_span_to_token_indices(offsets, *span)
                
                if s_idx == -1: continue 

                # === 状态机分支 ===
                
                # 1. Tool Call (发起搜索)
                if tag == 'tool_call':
                    current_retrieval_score = 0.0
                    current_contexts = []
                    
                    # ✅ [修改点] 使用宽容解析器验证 JSON
                    parsed_args = loose_json_parse(content)
                    
                    if parsed_args:
                        # 格式虽然可能不标准，但能解析，给奖励！
                        score_val = 0.1
                        # print(f"[JSON Pass] {content[:30]}...")
                    else:
                        # 彻底无法解析，不给分 (迫使模型改进)
                        score_val = 0.0
                        print(f"[JSON FAIL] {content[:50]}...")

                    process_scores.append({
                        "from_idx": s_idx, "to_idx": e_idx, "score_value": score_val, "token_type": "search"
                    })

                # 2. Tool Response (搜索结果)
                elif tag == 'tool_response':
                    if rag_eval and question:
                        try:
                            # A. 提取真实文本 (使用升级后的解析器)
                            actual_text = _parse_search_result(content)
                            
                            # B. 评估
                            val = rag_eval.evaluate_retrieval(
                                user_input=question, 
                                retrieved_contexts=[actual_text]
                            )
                            score = float(val) if val is not None else 0.0
                            if math.isnan(score): score = 0.0
                            
                            # C. [累计逻辑] 更新最高分
                            current_retrieval_score = max(current_retrieval_score, score)
                            current_contexts.append(actual_text)
                            
                            print(f"[ProcessReward] ToolResp: Score={score:.2f} | Max={current_retrieval_score:.2f}")
                            
                        except Exception as e:
                            print(f"[ToolResp Error] Eval failed: {e}")
                    else:
                        # 诊断日志
                        if not rag_eval:
                            print(f"[CRITICAL] rag_eval is None! Check EVAL_LLM_API_KEY.")
                        if not question:
                            print(f"[CRITICAL] Question is empty! Check extraction logic.")

                # 3. Summary (总结与推理 - KBPR逻辑)
                elif tag == 'summary':
                    final_score = 0.0
                    reason = "EvalFailed"
                    
                    if sum_eval:
                        try:
                            quad = sum_eval.evaluate_summary_quadrant(
                                user_input=question, 
                                retrieved_contexts=current_contexts, 
                                summary=content
                            )
                            
                            # 决策矩阵
                            is_ret_good = current_retrieval_score >= THRES_RET
                            is_know_good = prior_mu >= THRES_KNOW
                            
                            reason_prefix = f"Ret:{current_retrieval_score:.2f} Int:{prior_mu:.2f} Q:{quad}"
                            
                            # === 四象限逻辑 ===
                            if is_ret_good: # High Ret
                                if quad <= 2: 
                                    final_score = 1.0 
                                    reason = f"{reason_prefix} -> Good(Integrated/Reliance) [+1.0]"
                                else: 
                                    final_score = -0.5 
                                    reason = f"{reason_prefix} -> Bad(Ignored Good Doc) [-0.5]"
                            else: # Low Ret
                                if is_know_good: # High Int
                                    if quad == 3: 
                                        final_score = 1.0 
                                        reason = f"{reason_prefix} -> Good(Internal Know) [+1.0]"
                                    else: 
                                        final_score = -0.5 
                                        reason = f"{reason_prefix} -> Bad(Expert Failed) [-0.5]"
                                else: # Low Int
                                    if quad == 4: 
                                        final_score = 0.5 
                                        reason = f"{reason_prefix} -> Good(Refusal) [+0.5]"
                                    else: 
                                        final_score = -1.0 
                                        reason = f"{reason_prefix} -> Bad(Hallucination) [-1.0]"
                                
                        except Exception as e:
                            print(f"[Summary Error] {e}")
                            reason = f"Error: {e}"

                    process_scores.append({
                        "from_idx": s_idx, "to_idx": e_idx, "score_value": final_score, 
                        "token_type": "summary", "reason": reason
                    })
                    print(f"[ProcessReward] Summary: Score={final_score:.4f} | {reason}")

        except Exception as e:
            print(f"[Fatal Parse Error] {e}")

    return {
        "outcome_score": outcome_score,
        "process_scores": process_scores,
        "f1": f1_score,
        "em": em_score,
        "subem": subem_score
    }