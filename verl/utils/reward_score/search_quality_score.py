from typing import List
import math
from langchain_core.language_models import BaseLanguageModel
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import ContextRelevance

class RetrievalQualityEvaluator:
    def __init__(self, llm: BaseLanguageModel):
        # Ragas 内部默认就是使用英文 Prompt 进行评估的，
        # 所以这里不需要像 SummaryEvaluator 那样手写 Prompt。
        evaluator_llm = LangchainLLMWrapper(llm)
        self.scorer = ContextRelevance(llm=evaluator_llm)

    def evaluate_retrieval(self, user_input: str, retrieved_contexts: List[str]) -> float:
        """Context Relevance evaluates whether the retrieved_contexts (chunks or passages) are pertinent to the user_input. This is done via two independent "LLM-as-a-judge" prompt calls that each rate the relevance on a scale of 0, 1, or 2. The ratings are then converted to a [0,1] scale and averaged to produce the final score. Higher scores indicate that the contexts are more closely aligned with the user's query.

        0 → The retrieved contexts are not relevant to the user's query at all.

        1 → The contexts are partially relevant.

        2 → The contexts are completely relevant.

        Step 1: The LLM is prompted with two distinct templates (template_relevance1 and template_relevance2) to evaluate the relevance of the retrieved contexts concerning the user's query. Each prompt returns a relevance rating of 0, 1, or 2.

        Step 2: Each rating is normalized to a [0,1] scale by dividing by 2. If both ratings are valid, the final score is the average of these normalized values; if only one is valid, that score is used.
        """
        try:
            # 1. 快速检查：如果没检索到内容，直接给0分，省钱
            if not retrieved_contexts or all(not c.strip() for c in retrieved_contexts):
                return 0.0

            # 2. 构造数据
            sample = SingleTurnSample(user_input=user_input, retrieved_contexts=retrieved_contexts)
            
            # 3. 调用 Ragas 评分
            # 这里依赖传入 llm 的 request_timeout=5 设置
            # 如果超时或连接失败，这里会抛出异常，进入下面的 except
            result = self.scorer.single_turn_score(sample)
            
            # 4. 兼容性解析 (处理 float 或 dict 返回值)
            score = 0.0
            if isinstance(result, (float, int)):
                score = float(result)
            elif isinstance(result, dict):
                score = result.get('score', result.get('context_relevance', 0.0))
            else:
                try:
                    score = float(result)
                except:
                    score = 0.0

            # 5. 检查 NaN (关键步骤)
            if score is None or math.isnan(score):
                print(f"[RetrievalQualityEvaluator] Got nan/None score, returning 0.0")
                return 0.0
            
            return float(score)

        except Exception as e:
            # 6. 【熔断保护】
            # 网络超时、API错误、Ragas解析错误统统捕获
            # 返回 0.0，保证训练主进程不崩溃
            error_type = type(e).__name__
            error_msg = str(e)[:200] if str(e) else "Unknown error"
            # 只在特定错误时打印，避免日志过多
            if "timeout" in error_msg.lower() or "connection" in error_msg.lower():
                print(f"[RetrievalQualityEvaluator Error] {error_type}: {error_msg}")
            return 0.0
    
    async def evaluate_retrieval_async(self, user_input: str, retrieved_contexts: List[str]) -> float:
        """异步版本的 evaluate_retrieval，使用 run_in_executor 包装同步调用"""
        import asyncio
        loop = asyncio.get_event_loop()
        # 将同步调用包装为异步
        return await loop.run_in_executor(None, self.evaluate_retrieval, user_input, retrieved_contexts)