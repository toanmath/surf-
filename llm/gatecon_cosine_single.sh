#!/bin/bash
# Finetune and evaluate one cosine-grouped GateCon run, resuming from the latest checkpoint.
# Usage: gatecon_cosine_single.sh <model> <rank> <topk> <scheme> <threshold> [groups_json]
#   scheme: fixed | adaptive (top-k = min(rank, topk * group size)); env: GPU_IDS, LB_TYPE, INPUT_NORM, SKIP_EVAL
set -euo pipefail
LLM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$LLM_DIR"

MODEL="${1:?model required}"
RANK="${2:?rank required}"
TOPK="${3:?topk required}"
SCHEME="${4:?scheme required (fixed|adaptive)}"
THR="${5:?threshold required}"
GROUPS_JSON="${6:-}"

GPU_IDS="${GPU_IDS:-0}"
COS_SAMPLES="${COS_SAMPLES:-128}"
METHOD="gatecon"

NORM_FLAG=""
NORM_SUFFIX=""
case "${INPUT_NORM:-0}" in
    1|true|yes|on) NORM_FLAG="--gatecon_input_rmsnorm true"; NORM_SUFFIX="_norm" ;;
esac

LB_TYPE="${LB_TYPE:-none}"
LB_COEF="${LB_COEF:-0.01}"
LB_SUFFIX=""
case "$LB_TYPE" in
    none) LB_FLAG="--gatecon_lb_type none" ;;
    aux)  LB_FLAG="--gatecon_lb_type aux --gatecon_lb_coef $LB_COEF";  LB_SUFFIX="_lbaux${LB_COEF}" ;;
    free) LB_FLAG="--gatecon_lb_type free --gatecon_lb_coef $LB_COEF"; LB_SUFFIX="_lbfree${LB_COEF}" ;;
    *) echo "unknown LB_TYPE: $LB_TYPE (expected none|aux|free)" >&2; exit 1 ;;
esac

case "$SCHEME" in
    fixed)    PGSCALE="fixed" ;;
    adaptive) PGSCALE="proportional" ;;
    *) echo "unknown scheme: $SCHEME (expected fixed|adaptive)" >&2; exit 1 ;;
esac

case "$MODEL" in
    mistral7b) BASE_MODEL="mistralai/Mistral-7B-Instruct-v0.3"; BATCH_SIZE=16; MICRO_BATCH_SIZE=8; EVAL_BATCH=128 ;;
    llama2)    BASE_MODEL="meta-llama/Llama-2-7b-hf";           BATCH_SIZE=16; MICRO_BATCH_SIZE=8; EVAL_BATCH=128 ;;
    llama3)    BASE_MODEL="meta-llama/Meta-Llama-3-8B";         BATCH_SIZE=16; MICRO_BATCH_SIZE=8; EVAL_BATCH=128 ;;
    qwen14b)   BASE_MODEL="Qwen/Qwen2.5-14B-Instruct";          BATCH_SIZE=12; MICRO_BATCH_SIZE=6; EVAL_BATCH=64  ;;
    gemma3)    BASE_MODEL="google/gemma-3-12b-it";              BATCH_SIZE=12; MICRO_BATCH_SIZE=6; EVAL_BATCH=64  ;;
    *) echo "unknown model: $MODEL" >&2; exit 1 ;;
esac
BATCH_SIZE="${BATCH_SIZE_OVERRIDE:-$BATCH_SIZE}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE_OVERRIDE:-$MICRO_BATCH_SIZE}"

DATA_PATH="${LLM_DIR}/datasets/commonsense_170k.json"
TEST_DATA_PATH="${LLM_DIR}/datasets/data"
NUM_EPOCHS=3
LEARNING_RATE=3e-4
CUTOFF_LEN=512
VAL_SET_SIZE=2000
EVAL_STEP=2000
SAVE_STEP=2000
SEED=0

OUTPUT_ROOT="${OUTPUT_ROOT:-${LLM_DIR}/checkpoints}"
RUN_TAG="${METHOD}_cos${THR}_${SCHEME}_r${RANK}_top${TOPK}${NORM_SUFFIX}${LB_SUFFIX}"
OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL}/${RUN_TAG}"
RESULTS_DIR="${LLM_DIR}/results/${MODEL}_${RUN_TAG}"

RESUME_FLAG=""
LATEST_CKPT="$(ls -d "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
if [ -n "$LATEST_CKPT" ]; then
    echo "Resuming from checkpoint: $LATEST_CKPT"
    RESUME_FLAG="--resume_from_checkpoint ${LATEST_CKPT}"
fi

GROUPS_FLAG=""
if [ -n "$GROUPS_JSON" ]; then
    GROUPS_FLAG="--gatecon_cosine_groups_json $GROUPS_JSON"
fi

echo "[$MODEL] $RUN_TAG on GPU(s) $GPU_IDS -> $OUTPUT_DIR"
echo "  batch $BATCH_SIZE / micro $MICRO_BATCH_SIZE, eval batch $EVAL_BATCH, groups: ${GROUPS_JSON:-computed on base model}"

export PYTHONBREAKPOINT=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CUDA_VISIBLE_DEVICES=$GPU_IDS python -u finetuning.py \
    --base_model "$BASE_MODEL" \
    --model_nickname "$MODEL" \
    --data_path "$DATA_PATH" \
    --method "$METHOD" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size $BATCH_SIZE \
    --micro_batch_size $MICRO_BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --max_seq_length $CUTOFF_LEN \
    --val_set_size $VAL_SET_SIZE \
    --eval_step $EVAL_STEP \
    --save_step $SAVE_STEP \
    --seed $SEED \
    --control_alpha 1.0 \
    --control_dropout 0.0 \
    --control_target_layers all \
    --gatecon_rank $RANK \
    --gatecon_topk $TOPK \
    --gatecon_group_mode cosine \
    --gatecon_cosine_threshold $THR \
    --gatecon_cosine_samples $COS_SAMPLES \
    --gatecon_topk_per_group $PGSCALE \
    $LB_FLAG \
    $NORM_FLAG \
    --use_model_parallel true \
    --heartbeat_interval_sec 20 \
    $GROUPS_FLAG \
    $RESUME_FLAG

case "${SKIP_EVAL:-0}" in
    1|true|yes|on) echo "SKIP_EVAL set; done."; exit 0 ;;
esac

CUDA_VISIBLE_DEVICES=$GPU_IDS python -u evaluation.py \
    --base_model "$BASE_MODEL" \
    --adapter_path "$OUTPUT_DIR" \
    --method "$METHOD" \
    --test_data_path "$TEST_DATA_PATH" \
    --batch_size $EVAL_BATCH \
    --max_seq_length $CUTOFF_LEN \
    --seed $SEED \
    --output_dir "$RESULTS_DIR" \
    --name_log "${MODEL}_${RUN_TAG}"
