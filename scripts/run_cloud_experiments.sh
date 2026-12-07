#!/usr/bin/env bash
# Unified cloud GPU launcher for Stage 1 (SFT) & Stage 2 (GRPO) experiments using ms-swift 4.x.
# Supports VRAM_TIER=24g (default, safe for 1x 4090 24GB), 32g (4080S 32GB), or 48g (L40S / A6000):
#   VRAM_TIER=32g bash scripts/run_cloud_experiments.sh sft
#   VRAM_TIER=32g bash scripts/run_cloud_experiments.sh merge_sft <checkpoint_dir>
#   VRAM_TIER=32g bash scripts/run_cloud_experiments.sh zero_rl_shaped
#   VRAM_TIER=32g bash scripts/run_cloud_experiments.sh sft_grpo_shaped
# Optional overrides:
#   USE_VLLM=true|false (default: false; avoids vllm<->transformers version mismatch)
#   GRPO_MAX_STEPS=200  (default: 200; set -1 to run full num_train_epochs)
#   GRPO_EVAL_STRATEGY=no|steps (default: no)
set -euo pipefail

STAGE="${1:?Usage: $0 <sft|merge_sft|zero_rl_binary|zero_rl_shaped|sft_grpo_binary|sft_grpo_shaped>}"
VRAM_TIER="${VRAM_TIER:-24g}"
BASE_MODEL="${BASE_MODEL:-/workspace/runtime/models/Qwen2.5-VL-3B-Instruct}"
SFT_MERGED_MODEL="${SFT_MERGED_MODEL:-outputs/qwen25vl_3b_sft_merged}"
USE_VLLM="${USE_VLLM:-false}"
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-200}"
GRPO_EVAL_STRATEGY="${GRPO_EVAL_STRATEGY:-no}"
export MAX_PIXELS="${MAX_PIXELS:-1003520}"
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

case "${VRAM_TIER}" in
    24g)
        GRPO_BS="${GRPO_BS:-1}"
        GRPO_ACCUM="${GRPO_ACCUM:-8}"
        GRPO_NUM_GEN="${GRPO_NUM_GEN:-4}"
        VLLM_UTIL="${VLLM_UTIL:-0.35}"
        MAX_COMP_LEN="${MAX_COMP_LEN:-64}"
        ;;
    32g)
        GRPO_BS="${GRPO_BS:-2}"
        GRPO_ACCUM="${GRPO_ACCUM:-8}"
        GRPO_NUM_GEN="${GRPO_NUM_GEN:-4}"
        VLLM_UTIL="${VLLM_UTIL:-0.38}"
        MAX_COMP_LEN="${MAX_COMP_LEN:-64}"
        ;;
    48g)
        GRPO_BS="${GRPO_BS:-2}"
        GRPO_ACCUM="${GRPO_ACCUM:-8}"
        GRPO_NUM_GEN="${GRPO_NUM_GEN:-8}"
        VLLM_UTIL="${VLLM_UTIL:-0.40}"
        MAX_COMP_LEN="${MAX_COMP_LEN:-128}"
        ;;
    *)
        echo "Unsupported VRAM_TIER=${VRAM_TIER}. Use 24g, 32g, or 48g." >&2
        exit 1
        ;;
esac

run_grpo() {
    local init_model="$1"
    local reward_func="$2"
    local out_dir="$3"
    local -a vllm_flags=("--use_vllm" "${USE_VLLM}")
    if [[ "${USE_VLLM}" == "true" ]]; then
        vllm_flags+=(
            "--vllm_mode" "colocate"
            "--vllm_gpu_memory_utilization" "${VLLM_UTIL}"
            "--sleep_level" "1"
            "--offload_model" "true"
            "--offload_optimizer" "true"
        )
    fi
    local -a eval_flags=("--eval_strategy" "${GRPO_EVAL_STRATEGY}")
    if [[ "${GRPO_EVAL_STRATEGY}" != "no" ]]; then
        eval_flags+=("--eval_steps" "50")
    fi

    echo ">>> Launching GRPO (${reward_func}) [VRAM_TIER=${VRAM_TIER}, bs=${GRPO_BS}, G=${GRPO_NUM_GEN}, use_vllm=${USE_VLLM}, max_steps=${GRPO_MAX_STEPS}]"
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
        "${vllm_flags[@]}" \
        "${eval_flags[@]}" \
        --max_steps "${GRPO_MAX_STEPS}" \
        --lora_rank 16 \
        --lora_alpha 32 \
        --target_modules all-linear \
        --max_length 2560 \
        --max_completion_length "${MAX_COMP_LEN}" \
        --num_train_epochs 2 \
        --per_device_train_batch_size "${GRPO_BS}" \
        --per_device_eval_batch_size "${GRPO_NUM_GEN}" \
        --gradient_accumulation_steps "${GRPO_ACCUM}" \
        --num_generations "${GRPO_NUM_GEN}" \
        --temperature 0.9 \
        --learning_rate 1e-6 \
        --beta 0.04 \
        --logging_steps 5 \
        --save_steps 50 \
        --save_total_limit 2 \
        --log_completions true \
        --output_dir "${out_dir}"
}

case "${STAGE}" in
    sft)
        swift sft \
            --model "${BASE_MODEL}" \
            --model_type qwen2_5_vl \
            --tuner_type lora \
            --torch_dtype bfloat16 \
            --dataset data/processed/guir1_sft_train.jsonl \
            --val_dataset data/processed/guir1_sft_val.jsonl \
            --max_length 3072 \
            --num_train_epochs 2 \
            --per_device_train_batch_size 1 \
            --gradient_accumulation_steps 16 \
            --learning_rate 1e-4 \
            --warmup_ratio 0.05 \
            --lr_scheduler_type cosine \
            --lora_rank 16 \
            --lora_alpha 32 \
            --lora_dropout 0.05 \
            --target_modules all-linear \
            --gradient_checkpointing true \
            --logging_steps 10 \
            --eval_steps 50 \
            --save_steps 100 \
            --save_total_limit 2 \
            --output_dir outputs/qwen25vl_3b_gui_sft_fast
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
