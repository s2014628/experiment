# Connection Error 错误位置详解

## 错误消息来源

**错误消息**：`An error occurred: Connection error.. Skipping a sample by assigning it nan score.`

**来源位置**：Ragas 库内部
- **文件路径**：`/root/miniconda3/lib/python3.13/site-packages/ragas/metrics/_nv_metrics.py`
- **类**：`ContextRelevance` (在 Ragas 中实现)

## 调用链（完整路径）

```
1. kapo_r1_process_reward.py (异步版本)
   └─> 第 159 行（旧版本）或并行处理逻辑
       └─> rag_eval.evaluate_retrieval_async(...)
           └─> search_quality_score.py
               └─> 第 39 行：self.scorer.single_turn_score(sample)
                   └─> Ragas 库：ContextRelevance.single_turn_score()
                       └─> Ragas 内部：_nv_metrics.py
                           └─> 调用 LLM API（通过 LangChain）
                               └─> ❌ 发生 Connection error
                                   └─> Ragas 捕获异常
                                       └─> 打印 "An error occurred: Connection error..."
                                       └─> 返回 np.nan
```

## 具体代码位置

### 1. 你的代码调用点

**文件**：`/data/verl/verl/utils/reward_score/kapo_r1_process_reward.py`

在并行处理逻辑中（大约第 159 行附近）：
```python
# 并行执行所有 retrieval 评估
if retrieval_tasks:
    results = await asyncio.gather(*[t[0] for t in retrieval_tasks], return_exceptions=True)
    # ...
    task = rag_eval.evaluate_retrieval_async(user_input=question, retrieved_contexts=[actual_text])
```

### 2. 评估器调用点

**文件**：`/data/verl/verl/utils/reward_score/search_quality_score.py`

**第 39 行**：
```python
result = self.scorer.single_turn_score(sample)  # 这里调用 Ragas
```

### 3. Ragas 库内部（错误发生的地方）

**文件**：`/root/miniconda3/lib/python3.13/site-packages/ragas/metrics/_nv_metrics.py`

Ragas 库内部的代码大致如下：
```python
class ContextRelevance:
    def single_turn_score(self, sample):
        try:
            # 调用 LLM API 进行评估
            # 这里会调用 LangChain 的 ChatOpenAI.invoke()
            score = self._evaluate(sample)
            return score
        except Exception as e:
            # ⚠️ 这里打印错误消息
            print(f"An error occurred: {e}. Skipping a sample by assigning it nan score.")
            return np.nan  # 返回 NaN
```

## 错误发生的原因

1. **网络连接问题**：
   - API 服务器暂时不可用
   - 网络延迟或丢包
   - DNS 解析失败

2. **API 服务问题**：
   - DashScope API 服务临时故障
   - 服务器过载
   - 服务维护

3. **超时问题**：
   - 虽然设置了 5 秒超时，但在建立连接阶段就可能失败
   - 连接建立超时也会被捕获为 Connection error

4. **并发问题**：
   - 虽然使用了异步和并行，但如果并发数太高，可能导致连接池耗尽
   - 每个连接都需要时间建立，高并发时可能失败

## 错误处理流程

```
1. Ragas 调用 LangChain 的 ChatOpenAI.invoke()
   ↓
2. LangChain 尝试建立 HTTP 连接到 API 服务器
   ↓
3. ❌ 连接失败（Connection error）
   ↓
4. LangChain 抛出 ConnectionError 异常
   ↓
5. Ragas 捕获异常
   ↓
6. Ragas 打印 "An error occurred: Connection error..."
   ↓
7. Ragas 返回 np.nan
   ↓
8. search_quality_score.py 检测到 NaN
   ↓
9. 打印 "[RetrievalQualityEvaluator] Got nan/None score, returning 0.0"
   ↓
10. 返回 0.0（不会导致训练崩溃）
```

## 如何减少这个错误

### 1. 增加重试机制（在 Ragas 层面无法控制）

Ragas 库内部没有重试机制，但可以在你的代码层面添加：

```python
# 在 search_quality_score.py 中
async def evaluate_retrieval_async(self, user_input, retrieved_contexts):
    max_retries = 2
    for attempt in range(max_retries):
        try:
            return await loop.run_in_executor(None, self.evaluate_retrieval, user_input, retrieved_contexts)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(0.5 * (attempt + 1))  # 指数退避
```

### 2. 降低并发数

在 `naive_process.py` 中降低信号量：
```python
self._instance_semaphore = asyncio.Semaphore(5)  # 从 10 降到 5
```

### 3. 增加连接超时（在 LLM 初始化时）

虽然 `request_timeout=5` 已经设置，但连接建立阶段的超时可能更短。可以在 LangChain 层面配置。

### 4. 使用连接池

确保 HTTP 客户端使用连接池，避免频繁建立新连接。

## 总结

- **错误发生在**：Ragas 库内部调用 LLM API 时
- **具体位置**：`ragas/metrics/_nv_metrics.py` 的异常处理代码
- **触发点**：`search_quality_score.py:39` 调用 `self.scorer.single_turn_score(sample)`
- **根本原因**：网络连接失败（不是 API 限流，因为没有 429 错误）
- **处理方式**：代码已经正确处理，返回 0.0，不会导致训练崩溃
- **建议**：这是正常的网络波动，如果频率不高（<5%），可以接受

