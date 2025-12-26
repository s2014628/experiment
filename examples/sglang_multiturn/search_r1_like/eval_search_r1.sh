set -x
ulimit -n 65535

# === 1. 环境配置 (参考你的训练脚本) ===
export CUDA_VISIBLE_DEVICES=1,2,3,4
export RAY_INCLUDE_DASHBOARD=0
export RAY_OBJECT_SPILLING_CONFIG='{"type":"filesystem","params":{"directory_path":"/data/ray_spill"}}'

mkdir -p /data/ray_temp
mkdir -p /data/ray_spill
chmod 777 /data/ray_temp /data/ray_spill

PROJECT_DIR="/data/verl"
CONFIG_PATH="$PROJECT_DIR/examples/sglang_multiturn/config"
cd "$PROJECT_DIR"

# === 2. 关键路径配置 ===
# 修改为你的测试集路径
TEST_DATA="/data/Search-R1/data/ASearcher/converted/test_standard_hermes.parquet"
# 修改为你刚刚 Merge 好的模型路径
MODEL_PATH="/data/verl/checkpoints/search_r1_qwen_72b_official/kbpo-3b-qwen-official-api/global_step_35/actor_merged"
# 工具配置
TOOL_CONFIG="$CONFIG_PATH/tool_config/search_tool_config.yaml"

# === 3. 启动评估 (Rollout) ===
# 使用 main_ppo 运行，但在配置中只进行 Rollout/Evaluation 而不进行 PPO 更新
# 或者使用专门的 rollout 逻辑，Verl 通常通过设置 train_batch_size=0 或 total_epochs=0 来只做验证，
# 但更常见的是直接复用训练脚本，只跑验证集，或者使用 test_freq 和 total_epochs=0。

# 这里我们使用一个小技巧：设置 total_epochs=0 并开启 val_before_train=True
# 这样它会先跑一次验证，然后因为 epoch=0 而直接退出。
# 也可以配置 trainer.test_only=True (如果有这个选项)

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='search_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=256 \
    data.val_batch_size=256 \
    data.max_prompt_length=4096 \
    data.max_response_length=3000 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.reward_fn_key=data_source \
    custom_reward_function.path='/data/verl/verl/utils/reward_score/search_r1_like_qa_em.py' \
    custom_reward_function.name='compute_score' \
    +ray_kwargs.ray_init.object_store_memory=536870912 \
    +ray_kwargs.ray_init.num_cpus=20 \
    +ray_kwargs.ray_init.include_dashboard=False \
    +ray_kwargs.ray_init._temp_dir='/data/ray_temp' \
    +ray_kwargs.ray_init.runtime_env.env_vars.RAY_DEFAULT_WORKER_WORKING_DIR='/data/ray_temp' \
    +ray_kwargs.ray_init.runtime_env.env_vars.EVAL_LLM_MODEL_NAME='qwen/qwen3-235b-a22b-2507' \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.max_model_len=15000 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
    actor_rollout_ref.rollout.multi_stage_wake_up=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name='search_r1_eval' \
    trainer.experiment_name='eval_qwen2.5-3b_search_r1' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=1 \
    data.train_files="$TEST_DATA" \
    data.val_files="$TEST_DATA"  \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    trainer.total_epochs=0 \
    trainer.val_before_train=True \
    $@

