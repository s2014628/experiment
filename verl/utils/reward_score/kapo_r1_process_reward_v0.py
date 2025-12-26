# verl/utils/reward_score/kapo_r1_process_reward.py
import re
import random
from typing import List, Tuple, Union, Optional, Dict, Any
import torch
from verl.utils.reward_score.search_r1_like_qa_em import compute_score as compute_outcome_score
import sys
import os

# -----------------------------------------------------------------------
# Import TokenRecognizer
# -----------------------------------------------------------------------
try:
    from .recognition import TokenRecognizer
except ImportError:
    # Attempt to add project root to path if import fails
    # This file is in verl/utils/reward_score/
    # We want to reach the parent of verl package
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming standard structure: root/verl/utils/reward_score
    # project_root should be 'root'
    project_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
    if project_root not in sys.path:
        sys.path.append(project_root)
    
    try:
        from verl.utils.reward_score.recognition import TokenRecognizer
    except ImportError:
        try:
            from .recognition import TokenRecognizer
        except ImportError:
            print("Warning: Could not import TokenRecognizer")
            TokenRecognizer = None

# -----------------------------------------------------------------------
# Helper: LLM Initializer
# -----------------------------------------------------------------------
def get_llm():
    try:
        from langchain_openai import ChatOpenAI
        from dotenv import load_dotenv
        load_dotenv()
        return ChatOpenAI(
            model=os.getenv("EVAL_LLM_MODEL_NAME", "gpt-4o"),
            base_url=os.getenv("EVAL_LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.getenv("EVAL_LLM_API_KEY"),
        )
    except Exception as e:
        print(f"Error initializing LLM: {e}")
        return None

# -----------------------------------------------------------------------
# Main Compute Score
# -----------------------------------------------------------------------
def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    reflect_reward=0.0,
    **kwargs
):
    """
    Compute process rewards and outcome reward.
    """
    extra_info = extra_info or {}
    process_scores = []

    # Outcome Reward
    outcome_result = compute_outcome_score(solution_str, ground_truth)
    if isinstance(outcome_result, dict):
        outcome_score = float(outcome_result.get("score", 0.0))
    else:
        outcome_score = float(outcome_result)

    tokenizer = kwargs.get('tokenizer')
    input_ids = kwargs.get('input_ids')

    # Pre-calculate tag lengths for content extraction if TokenRecognizer is available
    tool_start_len = 0
    tool_end_len = 0
    summary_start_len = 0
    summary_end_len = 0

    if TokenRecognizer and tokenizer:
        try:
            rec = TokenRecognizer(tokenizer)
            tool_start_len = len(rec._resolve_ids("<tool_call>"))
            tool_end_len = len(rec._resolve_ids("</tool_call>"))
            summary_start_len = len(rec._resolve_ids("<summary>"))
            summary_end_len = len(rec._resolve_ids("</summary>"))
        except Exception:
            pass

    if tokenizer is not None and input_ids is not None and TokenRecognizer is not None:
        try:
            recognizer = TokenRecognizer(tokenizer=tokenizer)
            
            # 1. Search Reward
            tool_intervals = recognizer.find_intervals(input_ids, "<tool_call>", "</tool_call>", include_boundaries=True)
            search_contents = [] 

            for start, end in tool_intervals:
                # Safety check for extraction
                s_idx = start + tool_start_len
                e_idx = end - tool_end_len
                if s_idx < e_idx:
                    content_ids = input_ids[s_idx:e_idx]
                    if hasattr(content_ids, 'tolist'): content_ids = content_ids.tolist()
                    content = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
                else:
                    content = ""
                
                search_contents.append(content)

                score_value = 0.0
                try:
                    from verl.utils.reward_score.search_quality_score import RetrievalQualityEvaluator
                    curr_llm = get_llm()
                    if curr_llm:
                        user_input = extra_info.get("question", "")
                        rag_evaluator = RetrievalQualityEvaluator(curr_llm)
                        evaluation_result = rag_evaluator.evaluate_retrieval(user_input, [content])
                        score_value = float(evaluation_result)
                except Exception as e:
                    print(f"Error evaluating r_search: {e}")

                process_scores.append({
                    "from_idx": start,
                    "to_idx": end - 1,
                    "score_value": score_value,
                    "token_type": "search"
                })

            # 2. Summary Reward
            summary_intervals = recognizer.find_intervals(input_ids, "<summary>", "</summary>", include_boundaries=True)
            for start, end in summary_intervals:
                s_idx = start + summary_start_len
                e_idx = end - summary_end_len
                if s_idx < e_idx:
                    content_ids = input_ids[s_idx:e_idx]
                    if hasattr(content_ids, 'tolist'): content_ids = content_ids.tolist()
                    summary_text = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
                else:
                    summary_text = ""

                score_value = 0.0
                try:
                    from verl.utils.reward_score.summary_quality_score import SummaryQualityEvaluator
                    curr_llm = get_llm()
                    if curr_llm:
                        user_input = extra_info.get("question", "")
                        context_str = "\n".join(search_contents) 
                        summary_evaluator = SummaryQualityEvaluator(curr_llm)
                        score_value = summary_evaluator.evaluate_summary(user_input, context_str, summary_text)
                except Exception as e:
                    print(f"Error evaluating r_summary: {e}")

                process_scores.append({
                    "from_idx": start,
                    "to_idx": end - 1,
                    "score_value": score_value,
                    "token_type": "summary"
                })

        except Exception as e:
             print(f"Error in TokenRecognizer logic: {e}")

    # Fallback Logic (Regex)
    # If process_scores is empty (TokenRecognizer failed or wasn't used), try Regex
    if not process_scores:
        # Regex for Summary
        for match in re.finditer(r"<summary>(.*?)</summary>", solution_str, re.DOTALL):
            start, end = match.span()
            summary_text = match.group(1).strip()
            score_value = 0.0
            try:
                from verl.utils.reward_score.summary_quality_score import SummaryQualityEvaluator
                curr_llm = get_llm()
                if curr_llm:
                    user_input = extra_info.get("question", "")
                    search_contents_fallback = [m.group(1).strip() for m in re.finditer(r"<tool_call>(.*?)</tool_call>", solution_str, re.DOTALL)]
                    context_str = "\n".join(search_contents_fallback)
                    summary_evaluator = SummaryQualityEvaluator(curr_llm)
                    score_value = summary_evaluator.evaluate_summary(user_input, context_str, summary_text)
            except Exception as e:
                print(f"Error evaluating r_summary (regex): {e}")
            process_scores.append({"from_idx": start, "to_idx": end - 1, "score_value": score_value, "token_type": "summary"})

        # Regex for Search
        for match in re.finditer(r"<tool_call>(.*?)</tool_call>", solution_str, re.DOTALL):
            start, end = match.span()
            content = match.group(1).strip()
            score_value = 0.0
            try:
                from verl.utils.reward_score.search_quality_score import RetrievalQualityEvaluator
                curr_llm = get_llm()
                if curr_llm:
                    user_input = extra_info.get("question", "")
                    rag_evaluator = RetrievalQualityEvaluator(curr_llm)
                    evaluation_result = rag_evaluator.evaluate_retrieval(user_input, [content])
                    score_value = float(evaluation_result)
            except Exception as e:
                print(f"Error evaluating tool_call (regex): {e}")
            process_scores.append({"from_idx": start, "to_idx": end - 1, "score_value": score_value, "token_type": "search"})

    return {
        "outcome_score": outcome_score,
        "process_scores": process_scores
    }
