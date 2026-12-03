#!/usr/bin/env bash
# Unified cloud GPU launcher for Stage 1 (SFT) & Stage 2 (GRPO) experiments using ms-swift 4.x.
# Run from repo root after preparing data with `--reasoning-mode fast`:
#   bash scripts/run_cloud_experiments.sh sft
#   bash scripts/run_cloud_experiments.sh merge_sft <checkpoint_dir>
#   bash scripts/run_cloud_experiments.sh zero_rl_binary
#   bash scripts/run_cloud_experiments.sh zero_rl_shaped
#   bash scripts/run_cloud_experiments.sh sft_grpo_binary
#   bash scripts/run_cloud_experiments.sh sft_grpo_shaped
set -euo pipefail

STAGE="${1:?Usage: $0 <sft|merge_sft|zero_rl_binary|zero_rl_shaped|sft_grpo_binary|sft_grpo_shaped>}"
BASE_MODEL="${BASE_MODEL:-/mnt/d/Research/runtime/models/Qwen2.5-VL-3B-Instruct}"
SFT_MERGED_MODEL="${SFT_MERGED_MODEL:-outputs/qwen25vl_3b_sft_merged}"
export MAX_PIXELS="${MAX_PIXELS:-1003520}"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

run_grpo() {
    local init_model="$1"
    local reward_func="$2"
    local out_dir="$3"

    swift rlhf \
        --rlhf_type grpo \
        --model "${init_model}" \
        --model_type qwen2_5_vl \
        --tuner_type lora \
        --torch_dtype bfloat16 \
        --dataset data/processed/guir1_rl_train_swift.jsonl \
        --val_dataset data/processed/guir1_rl_val_swift.jsonl \
        --external_plugins plugins/swift_gui_reward.py \
        --reward_funcs "${reward_func}" \
        --use_vllm true \
        --vllm_mode colocate \
        --vllm_gpu_memory_utilization 0.4 \
        --sleep_level 1 \
        --offload_model true \
        --offload_optimizer true \
        --gc_collect_after_offload true \
        --lora_rank 16 \
        --lora_alpha 32 \
        --target_modules all-linear \
        --max_length 2560 \
        --max_completion_length 128 \
        --num_train_epochs 2 \
        --per_device_train_batch_size 2 \
        --gradient_accumulation_steps 4 \
        --num_generations 8 \
        --temperature 0.9 \
        --learning_rate 1e-6 \
        --beta 0.04 \
        --logging_steps 5 \
        --eval_steps 50 \
        --save_steps 50 \
        --save_total_limit 2 \
        --log_completions true \
        --output_dir "${out_dir}"
}

case "${STAGE}" in
    sft)
        swift sft \
            --config configs/sft_qwen25vl_3b_lora.yaml \
            --model "${BASE_MODEL}"
        ;;
    merge_sft)
        ADAPTER_DIR="${2:?Usage: $0 merge_sft <sft_lora_checkpoint_dir>}"
        swift export \
            --model "${BASE_MODEL}" \
            --adapters "${ADAPTER_DIR}" \
            --merge_lora true \
            --output_dir "${SFT_MERGED_MODEL}"
        ;;
    zero_rl_binary)
        run_grpo "${BASE_MODEL}" "gui_binary" "outputs/grpo_zero_rl_binary"
        ;;
    zero_rl_shaped)
        run_grpo "${BASE_MODEL}" "gui_distance_shaped" "outputs/grpo_zero_rl_shaped"
        ;;
    sft_grpo_binary)
        run_grpo "${SFT_MERGED_MODEL}" "gui_binary" "outputs/grpo_sft_binary"
        ;;
    sft_grpo_shaped)
        run_grpo "${SFT_MERGED_MODEL}" "gui_distance_shaped" "outputs/grpo_sft_shaped"
        ;;
    *)
        echo "Unknown stage: ${STAGE}" >&2
        exit 1
        ;;
esac
