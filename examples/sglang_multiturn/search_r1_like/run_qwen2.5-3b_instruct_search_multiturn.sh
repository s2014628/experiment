#!/bin/bash
set -x
ulimit -n 65535

# ========================================================================
# 1. 全局配置与清理
# ========================================================================

# 强力清理残留进程 (防止端口占用或显存锁死)
ray stop --force
pkill -f ray
pkill -f vllm

# 指定使用的 GPU 卡号 (1,2,3,4)
export CUDA_VISIBLE_DEVICES=1,2,3,4

# ========================================================================
# 2. LLM API 配置 (OpenRouter 双路配置)
# ========================================================================

# OpenRouter 接口地址
export OR_BASE_URL="https://openrouter.ai/api/v1"
# OpenRouter 上的 Qwen 72B 模型 ID
export OR_MODEL_NAME="qwen/qwen-2.5-72b-instruct"

# --- 🔑 配置第一路：用于检索评分 (RAG) ---
# 填入您的第一个 Key
export KEY_FOR_RAG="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"

export RAG_LLM_API_KEY="$KEY_FOR_RAG"
export RAG_LLM_BASE_URL="$OR_BASE_URL"
export RAG_LLM_MODEL="$OR_MODEL_NAME"

# --- 🔑 配置第二路：用于总结评分 (Summary) ---
# 填入您的第二个 Key (如果不分流，也可以填和上面一样的)
export KEY_FOR_SUMMARY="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"

export SUM_LLM_API_KEY="$KEY_FOR_SUMMARY"
export SUM_LLM_BASE_URL="$OR_BASE_URL"
export SUM_LLM_MODEL="$OR_MODEL_NAME"

# --- 兜底配置 (Eval) ---
# 随便指向其中一个即可，代码主要会用上面两个
export EVAL_LLM_API_KEY="$KEY_FOR_RAG"
export EVAL_LLM_BASE_URL="$OR_BASE_URL"
export EVAL_LLM_MODEL_NAME="$OR_MODEL_NAME"

# ========================================================================
# 3. Ray 运行时配置 (防止 OOM 和 报错)
# ========================================================================

# 禁用 Dashboard 以避免 grpcio 兼容性问题
export RAY_INCLUDE_DASHBOARD=0

# 配置 Ray 对象溢出路径 (防止内存不足时崩溃)
export RAY_OBJECT_SPILLING_CONFIG='{"type":"filesystem","params":{"directory_path":"/data/ray_spill"}}'

# 创建必要的临时目录并确权
mkdir -p /data/ray_temp
mkdir -p /data/ray_spill
chmod -R 777 /data/ray_temp /data/ray_spill

# ========================================================================
# 4. 路径定义
# ========================================================================

PROJECT_DIR="/data/verl"
CONFIG_PATH="$PROJECT_DIR/examples/sglang_multiturn/config"

# 数据集路径
TRAIN_DATA="/data/Search-R1/data/ASearcher/converted/train_standard_formatted_summary_with_priors_v5.parquet"
VAL_DATA="/data/Search-R1/data/ASearcher/converted/test_standard_hermes_with_priors_v5.parquet"

# 工具配置路径
TOOL_CONFIG="$CONFIG_PATH/tool_config/search_tool_config.yaml"

cd "$PROJECT_DIR"

# ========================================================================
# 5. 启动 PPO 训练 (GRPO 算法)
# ========================================================================

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='search_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=512 \
    data.val_batch_size=256 \
    data.max_prompt_length=10000 \
    data.max_response_length=6000 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.reward_fn_key=data_source \
    \
    +ray_kwargs.ray_init.object_store_memory=536870912 \
    +ray_kwargs.ray_init.num_cpus=20 \
    +ray_kwargs.ray_init.include_dashboard=False \
    +ray_kwargs.ray_init._temp_dir='/data/ray_temp' \
    +ray_kwargs.ray_init.runtime_env.env_vars.RAY_DEFAULT_WORKER_WORKING_DIR='/data/ray_temp' \
    \
    +ray_kwargs.ray_init.runtime_env.env_vars.EVAL_LLM_API_KEY="$EVAL_LLM_API_KEY" \
    +ray_kwargs.ray_init.runtime_env.env_vars.EVAL_LLM_MODEL_NAME="$EVAL_LLM_MODEL_NAME" \
    +ray_kwargs.ray_init.runtime_env.env_vars.EVAL_LLM_BASE_URL="$EVAL_LLM_BASE_URL" \
    +ray_kwargs.ray_init.runtime_env.env_vars.RAG_LLM_API_KEY="$RAG_LLM_API_KEY" \
    +ray_kwargs.ray_init.runtime_env.env_vars.RAG_LLM_BASE_URL="$RAG_LLM_BASE_URL" \
    +ray_kwargs.ray_init.runtime_env.env_vars.RAG_LLM_MODEL="$RAG_LLM_MODEL" \
    +ray_kwargs.ray_init.runtime_env.env_vars.SUM_LLM_API_KEY="$SUM_LLM_API_KEY" \
    +ray_kwargs.ray_init.runtime_env.env_vars.SUM_LLM_BASE_URL="$SUM_LLM_BASE_URL" \
    +ray_kwargs.ray_init.runtime_env.env_vars.SUM_LLM_MODEL="$SUM_LLM_MODEL" \
    \
    actor_rollout_ref.model.path=/data/model/Qwen2.5-3B-Instruct \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.max_model_len=17000 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8 \
    actor_rollout_ref.rollout.multi_stage_wake_up=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='search_r1_qwen_72b_official-1' \
    trainer.experiment_name='kbpo-3b-qwen-official-api' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=35 \
    trainer.test_freq=10 \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    trainer.total_training_steps=70 \
    \
    reward_model.reward_manager=naive_process \
    reward_model.enable=False \
    custom_reward_function.path="${PROJECT_DIR}/verl/utils/reward_score/kapo_r1_process_reward.py" \
    custom_reward_function.name="compute_score" \
    $@ 2>&1 | tee console.log