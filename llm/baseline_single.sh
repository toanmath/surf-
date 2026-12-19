#!/bin/bash
# Finetune one baseline, resuming from the latest checkpoint.
# Usage: baseline_single.sh <model> <method>
#   model: llama2 | mistral7b | qwen14b | gemma3
#   method: lora | dora | mode | molex | control | moc   (control = moc with top-1 and alpha 1)
set -euo pipefail
LLM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$LLM_DIR"

MODEL="${1:?model required}"
METHOD="${2:?method required}"
GPU_IDS="${GPU_IDS:-0}"

case "$MODEL" in
    llama2)    BASE_MODEL="meta-llama/Llama-2-7b-hf";           BATCH_SIZE=16; MICRO_BATCH_SIZE=8; LORA_R=20; MODEL_PARALLEL=false ;;
    mistral7b) BASE_MODEL="mistralai/Mistral-7B-Instruct-v0.3"; BATCH_SIZE=16; MICRO_BATCH_SIZE=8; LORA_R=20; MODEL_PARALLEL=false ;;
    qwen14b)   BASE_MODEL="Qwen/Qwen2.5-14B-Instruct";          BATCH_SIZE=12; MICRO_BATCH_SIZE=6; LORA_R=18; MODEL_PARALLEL=true ;;
    gemma3)    BASE_MODEL="google/gemma-3-12b-it";              BATCH_SIZE=12; MICRO_BATCH_SIZE=6; LORA_R=18; MODEL_PARALLEL=true ;;
    *) echo "unknown model: $MODEL" >&2; exit 1 ;;
esac
BATCH_SIZE="${BATCH_SIZE_OVERRIDE:-$BATCH_SIZE}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE_OVERRIDE:-$MICRO_BATCH_SIZE}"
LORA_ALPHA=$((2 * LORA_R))
TARGET_MODULES="q_proj,v_proj,k_proj,up_proj,down_proj"

MOC_ARGS=(
    --moc_type both
    --moc_share_gate False
    --moc_gate_proj_dim 256
    --moc_top_k 1
    --moc_control_rank 32
    --moc_attn_control_rank 96
    --moc_gate_temperature_init 1.0
    --moc_balance_loss_weight 0.01
)

case "$METHOD" in
    lora|dora)
        METHOD_ARGS=(--lora_r $LORA_R --lora_alpha $LORA_ALPHA --lora_dropout 0.05 --target_modules "$TARGET_MODULES") ;;
    mode)
        METHOD_ARGS=(--mode_r 8 --mode_num_experts 2 --mode_scaling 1 --mode_dropout 0.05 --mode_target_modules "$TARGET_MODULES") ;;
    moc)
        METHOD_ARGS=("${MOC_ARGS[@]}" --moc_control_alpha 0.95) ;;
    control)
        METHOD_ARGS=("${MOC_ARGS[@]}" --moc_control_alpha 1.0) ;;
    molex)
        METHOD_ARGS=(
            --lora_r $LORA_R --lora_alpha $LORA_ALPHA --lora_dropout 0.05 --target_modules "$TARGET_MODULES"
            --moc_type both --moc_share_gate True --moc_gate_proj_dim 256 --moc_top_k 1
            --moc_control_rank 64 --moc_attn_control_rank 64 --moc_control_alpha 0.95
            --moc_gate_temperature_init 1.0 --moc_balance_loss_weight 0.01
            --molex_use_learn_weight False --molex_weight_main_init 0.95 --molex_weight_other_init 0.05
            --molex_use_load_balance True --molex_generation_mode full
        ) ;;
    *) echo "unknown method: $METHOD (expected lora|dora|mode|molex|control|moc)" >&2; exit 1 ;;
esac
# control runs the moc implementation
TRAIN_METHOD="$METHOD"
[ "$METHOD" = control ] && TRAIN_METHOD=moc

OUTPUT_ROOT="${OUTPUT_ROOT:-${LLM_DIR}/checkpoints}"
OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL}/${METHOD}"

RESUME_ARGS=()
LATEST_CKPT="$(ls -d "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
if [ -n "$LATEST_CKPT" ]; then
    echo "Resuming from checkpoint: $LATEST_CKPT"
    RESUME_ARGS=(--resume_from_checkpoint "$LATEST_CKPT")
fi

echo "[$MODEL] $METHOD on GPU(s) $GPU_IDS -> $OUTPUT_DIR (batch $BATCH_SIZE / micro $MICRO_BATCH_SIZE)"

export PYTHONBREAKPOINT=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CUDA_VISIBLE_DEVICES=$GPU_IDS python -u finetuning.py \
    --base_model "$BASE_MODEL" \
    --model_nickname "$MODEL" \
    --data_path "${LLM_DIR}/datasets/commonsense_170k.json" \
    --method "$TRAIN_METHOD" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size $BATCH_SIZE \
    --micro_batch_size $MICRO_BATCH_SIZE \
    --num_epochs 3 \
    --learning_rate 3e-4 \
    --max_seq_length 512 \
    --val_set_size 2000 \
    --eval_step 2000 \
    --save_step 2000 \
    --seed 0 \
    --use_model_parallel $MODEL_PARALLEL \
    --heartbeat_interval_sec 20 \
    "${METHOD_ARGS[@]}" \
    "${RESUME_ARGS[@]}"
