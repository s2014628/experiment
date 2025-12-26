import re
from typing import List
# 必须导入 BaseLanguageModel，防止报错
from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate

class SummaryQuadrantEvaluator:
    def __init__(self, llm: BaseLanguageModel):
        self.llm = llm
        
        # =================================================================
        # ✅ PROMPT 保持不变 (英文版 - 经过验证效果最好)
        # =================================================================
        self.prompt = ChatPromptTemplate.from_template("""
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
        """)

    def evaluate_summary_quadrant(self, user_input: str, retrieved_contexts: List[str], summary: str) -> int:
        """
        评估 Summary 利用文档的情况 (Quadrant 1-4)。
        
        注意：这里移除了 try-except 块。
        如果网络超时 (3秒熔断)，异常会直接抛出给外层的 compute_score 处理，
        从而正确地跳过该样本。
        """
        
        # 1. 上下文截断 (防止 Token 爆炸)
        full_context = "\n".join(retrieved_contexts)
        if len(full_context) > 10000:
            full_context = full_context[:10000] + "...(truncated)"
        
        context_text = full_context if full_context else "No valid context."

        # 2. 调用 LLM (依赖外层的 3秒超时设置)
        # 如果卡住，这里会直接抛出 TimeoutError，这是我们要的正确行为
        # 我们的 NaiveProcessRewardManager 会用线程池来并发运行这个同步调用
        chain = self.prompt | self.llm
        result = chain.invoke({
            "user_input": user_input,
            "retrieved_contexts": context_text,
            "summary": summary
        })
        
        content = result.content.strip()
        
        # 3. 解析结果 (双保险逻辑)
        # 优先找标准 XML 标签
        match = re.search(r'<class>\s*([1-4])\s*</class>', content)
        if match:
            return int(match.group(1))
        
        # 降级策略：找文本中最后出现的数字 1-4
        fallback_match = re.findall(r'[1-4]', content)
        if fallback_match:
            return int(fallback_match[-1])
        
        # 只有当 LLM 成功返回了内容，但内容里完全没数字时，才判为 4 (Refusal)
        return 4