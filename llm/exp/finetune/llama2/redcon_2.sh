#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."   # run from llm/

# redcon_2 on llama2: one rank-128 residual-stream control per layer.
# Usage: [GPU_IDS=0] bash exp/finetune/llama2/redcon_2.sh

BASE_MODEL="meta-llama/Llama-2-7b-hf"
MODEL="llama2"
METHOD="redcon_2"
DATA_PATH="./datasets/commonsense_170k.json"

BATCH_SIZE=16
MICRO_BATCH_SIZE=8
NUM_EPOCHS=3
LEARNING_RATE=3e-4
CUTOFF_LEN=512
VAL_SET_SIZE=2000
EVAL_STEP=2000
SAVE_STEP=2000
SEED=0

GPU_IDS="${GPU_IDS:-0}"
OUTPUT_DIR="./checkpoints/${MODEL}/${METHOD}"

PYTHONBREAKPOINT=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU_IDS python finetuning.py \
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
    --seed $SEED
