# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/main/verl/utils/reward_score/qa_em.py

import random
import re
import string
import collections


def normalize_answer(s):
    """Standardize answer format with safety checks."""
    # [安全修复] 假如输入是 None 或者数字，先转成字符串，防止 AttributeError
    if s is None:
        return ""
    s = str(s)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    
    # [安全修复] 防止除以零
    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return 0.0
        
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
        
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    
    # [安全修复] 防止分母为 0
    if precision + recall == 0:
        return 0.0
        
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def em_check(prediction, golden_answers):
    # [安全修复] 统一处理为列表
    if not isinstance(golden_answers, list):
        golden_answers = [golden_answers]
        
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        if normalize_answer(golden_answer) == normalized_prediction:
            score = 1
            break
    return score


def subem_check(prediction, golden_answers):
    if not isinstance(golden_answers, list):
        golden_answers = [golden_answers]
        
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        if normalize_answer(golden_answer) in normalized_prediction:
            score = 1
            break
    return score


def f1_check(prediction, golden_answers):
    if not isinstance(golden_answers, list):
        golden_answers = [golden_answers]
    
    max_f1 = 0
    for golden_answer in golden_answers:
        score = f1_score(prediction, golden_answer)
        if score > max_f1:
            max_f1 = score
    return max_f1


def extract_solution(solution_str):
    """Extract the equation from the solution string."""
    if not solution_str:
        return None

    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)

    if len(matches) < 1:
        return None

    return matches[-1].group(1).strip()


def count_answer_tags(text):
    if not text:
        return 0, 0
    opening_tags = text.count("<answer>")
    closing_tags = text.count("</answer>")
    return opening_tags, closing_tags


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0, **kwargs):
    """The scoring function for exact match (EM) and Substring EM."""
    
    # [安全修复] 兜底处理 ground_truth 为 None 的情况
    if ground_truth is None:
        return {"score": 0.0, "f1": 0.0, "em": 0.0, "subem": 0.0}

    answer = extract_solution(solution_str=solution_str)
    open_count, close_count = count_answer_tags(solution_str)
    
    # 随机打印日志
    do_print = random.randint(1, 64) == 1
    
    # 获取 target，支持 dict 或 直接值
    try:
        if isinstance(ground_truth, dict):
            target = ground_truth.get("target", "")
        else:
            target = ground_truth
    except:
        target = str(ground_truth)

    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {target}")
        if answer is not None:
            print(f"Extracted answer: {answer}")
        else:
            print("Extracted answer: None!")

    if answer is None:
        return {
            "score": 0.0,
            "f1": 0.0,
            "em": 0.0,
            "subem": 0.0
        }
    else:
        # 1. 计算 F1 (保留作为参考)
        try:
            f1 = f1_check(answer, target)
        except Exception as e:
            print(f"[F1 Check Error] {e}")
            f1 = 0.0
        
        # 2. 计算 EM (保留作为参考)
        try:
            em = em_check(answer, target)
        except Exception as e:
            print(f"[EM Check Error] {e}")
            em = 0.0

        # 3. [关键修改] 计算 SubEM (包含匹配)
        # 只要 answer 里包含了 target，就是 1.0 分
        try:
            subem = subem_check(answer, target)
        except Exception as e:
            print(f"[SubEM Check Error] {e}")
            subem = 0.0
        
        # --- 核心打分逻辑修改 ---
        # 只要 SubEM 是 1 (包含了答案)，直接给满分。
        # 否则使用 F1 分数作为部分奖励。
        reward = float(max(f1, subem))
        
        # 格式惩罚 (如果标签乱用)
        if open_count > 10 or close_count > 10:
            reward = reward / 4
            
        return {
            "score": float(reward), # 这里现在是“包含即满分”了
            "f1": float(f1),
            "em": float(em),
            "subem": float(subem) # 记录一下方便看日志
        }
