# Copyright 2024 Bytedance Ltd. and/or its affiliates
# ... (Header Omitted)

import inspect
import asyncio
from typing import Any, Dict, List

from verl import DataProto
from verl.experimental.reward.reward_loop import register
from verl.workers.reward_manager.registry import register as register_worker 
from verl.experimental.reward.reward_loop.base import RewardLoopManagerBase

# ⚠️ 全局不要定义信号量，避免 Event Loop 冲突

@register_worker("naive_process")
@register("naive_process")
class NaiveProcessRewardManager(RewardLoopManagerBase):
    """
    RewardLoopManager with process / slice-based reward support.
    """

    def __init__(
        self,
        config=None,
        tokenizer=None,
        compute_score=None,
        reward_router_address=None,
        reward_model_tokenizer=None,
        num_examine=None,
        **kwargs,
    ):
        # 1. 懒加载 default_compute_score
        if compute_score is None:
            from verl.utils.reward_score import default_compute_score
            self.compute_score = default_compute_score
        else:
            self.compute_score = compute_score

        real_config = config
        real_tokenizer = tokenizer
        
        if num_examine is not None:
            if tokenizer is None and config is not None:
                real_tokenizer = config
                real_config = None
        
        super().__init__(real_config, real_tokenizer)
        
        self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer
        self.num_examine = num_examine
        
        # 初始化实例级信号量缓存
        self._instance_semaphore = None

    def __call__(self, data: DataProto, return_dict: bool = False):
        import asyncio
        import torch
        from collections import defaultdict
        
        # 2. 批量处理逻辑
        async def process_batch():
            # 创建本次批处理专用的信号量
            batch_sem = asyncio.Semaphore(10)
            tasks = []
            for i in range(len(data)):
                # 显式传入信号量
                tasks.append(self.run_single(data[i:i+1], semaphore=batch_sem))
            return await asyncio.gather(*tasks)

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        try:
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
                results = loop.run_until_complete(process_batch())
            else:
                results = loop.run_until_complete(process_batch())
        except Exception as e:
            print(f"[NaiveProcessRewardManager] Critical Error in batch process: {e}")
            results = []

        # 3. 结果聚合
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        response_length = data.batch['responses'].shape[-1]
        
        if not results:
             if return_dict:
                return {
                    "reward_tensor": reward_tensor,
                    "reward_extra_info": reward_extra_info,
                }
             else:
                return reward_tensor

        for i, res in enumerate(results):
            if not res: continue
            
            score = res.get('reward_score', 0.0)
            info = res.get('reward_extra_info', {})
            
            if 'attention_mask' in data.batch:
                attn_mask = data.batch['attention_mask'][i]
                valid_response_len = int(attn_mask[-response_length:].sum())
            else:
                valid_response_len = 0
            
            if valid_response_len > 0:
                reward_tensor[i, valid_response_len - 1] += score

            process_rewards = info.get('process_reward', [])
            for pr in process_rewards:
                start = pr.get('from_idx', 0)
                end = pr.get('to_idx', 0)
                val = pr.get('score_value', 0.0)
                
                start = max(0, min(start, valid_response_len - 1))
                end = max(0, min(end, valid_response_len - 1))
                
                if end >= start:
                    reward_tensor[i, end] += val

            for k, v in info.items():
                if k == 'process_reward' and isinstance(v, list):
                    import json
                    v = json.dumps(v)
                reward_extra_info[k].append(v)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor

    # ✅ [核心修复] 将 semaphore 设为可选参数，并实现自动补全
    async def run_single(self, data: DataProto, semaphore: asyncio.Semaphore = None) -> Dict[str, Any]:
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = int(data_item.batch["attention_mask"][-response_length:].sum())
        valid_response_ids = response_ids[:valid_response_length]

        data_source = data_item.non_tensor_batch["data_source"]
        ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        extra_info = data_item.non_tensor_batch.get("extra_info", {}).copy()
        
        tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
        if tool_extra_fields is not None:
            extra_info.update(tool_extra_fields.items())

        num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
        extra_info["num_turns"] = num_turns
        extra_info["rollout_reward_scores"] = rollout_reward_scores

        loop = asyncio.get_running_loop()
        response_str = await loop.run_in_executor(
            None, lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        )

        extra_reward_kwargs = (
            {
                "reward_router_address": self.reward_router_address,
                "reward_model_tokenizer": self.reward_model_tokenizer,
            }
            if self.reward_router_address is not None
            else {}
        )

        # -----------------------------------------------------------
        # ⚡️ 智能信号量管理
        # -----------------------------------------------------------
        # 如果外部没传信号量（比如框架调用），则使用实例内部缓存的信号量
        # 这样既兼容了接口，又保证了并发限制
        if semaphore is None:
            # 检查缓存是否有效且属于当前 Event Loop
            if (self._instance_semaphore is None or 
                self._instance_semaphore._loop is not loop):
                self._instance_semaphore = asyncio.Semaphore(5)  # 降低并发数从 10 到 5，减少连接错误
            semaphore = self._instance_semaphore

        async def _compute_with_semaphore():
            async with semaphore:  
                if self.is_async_reward_score:
                    return await self.compute_score(
                        data_source=data_source,
                        solution_str=response_str,
                        ground_truth=ground_truth,
                        extra_info=extra_info,
                        tokenizer=self.tokenizer,
                        total_len=valid_response_length,
                        input_ids=valid_response_ids,
                        **extra_reward_kwargs,
                    )
                else:
                    return await loop.run_in_executor(
                        None,
                        lambda: self.compute_score(
                            data_source=data_source,
                            solution_str=response_str,
                            ground_truth=ground_truth,
                            extra_info=extra_info,
                            tokenizer=self.tokenizer,
                            total_len=valid_response_length,
                            input_ids=valid_response_ids,
                            **extra_reward_kwargs,
                        ),
                    )
        
        try:
            result = await _compute_with_semaphore()
        except Exception as e:
            print(f"[NaiveProcessRewardManager] Unexpected error for single item: {e}")
            result = 0.0

        if isinstance(result, dict):
            outcome_reward = result.get("outcome_score", 0.0)
            process_reward = result.get("process_scores", [])
            
            reward_extra_info = {k: v for k, v in result.items() if k not in ["outcome_score", "process_scores"]}
            reward_extra_info["outcome_reward"] = outcome_reward
            reward_extra_info["process_reward"] = process_reward
        else:
            outcome_reward = float(result) if result is not None else 0.0
            process_reward = []
            reward_extra_info = {
                "outcome_reward": outcome_reward,
                "process_reward": process_reward,
            }
        
        return {
            "reward_score": outcome_reward,
            "reward_extra_info": reward_extra_info,
        }