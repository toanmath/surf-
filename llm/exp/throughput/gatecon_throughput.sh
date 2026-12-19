#!/bin/bash
set -euo pipefail

# Inference throughput of LoRA, RedCon and GateCon variants for one model on one GPU.
# Usage: [GPU_IDS=0] bash exp/throughput/gatecon_throughput.sh <base_model> <model_name>
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # run from llm/

BASE_MODEL="${1:?Usage: $0 <base_model> <model_name>}"
MODEL_NAME="${2:?Usage: $0 <base_model> <model_name>}"
GPU_IDS="${GPU_IDS:-0}"

DATA_PATH="./datasets/data"
N_SAMPLES=100
MAX_NEW_TOKENS=64
MAX_SEQ_LENGTH=512
BATCH_SIZES="1,2,4,8,16,32"
METHODS="lora,redcon_2,redcon_both,gatecon_r2048_top32,gatecon_r2048_top64,gatecon_r2048_top128"

CONTROL_RANK=128
CONTROL_ALPHA=0.95
LORA_R=128
LORA_ALPHA=256
LORA_DROPOUT=0.0

OUTPUT_JSON="./results/throughput_${MODEL_NAME}.json"
mkdir -p results

echo "========================================"
echo "GateCon Fair Throughput Benchmark (single process)"
echo "Model   : $BASE_MODEL"
echo "GPU     : $GPU_IDS"
echo "Methods : $METHODS"
echo "BatchSz : $BATCH_SIZES"
echo "Output  : $OUTPUT_JSON"
echo "========================================"

CUDA_VISIBLE_DEVICES=$GPU_IDS python -u inference_throughput.py \
    --base_model "$BASE_MODEL" \
    --data_path "$DATA_PATH" \
    --n_samples $N_SAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --max_seq_length $MAX_SEQ_LENGTH \
    --batch_sizes "$BATCH_SIZES" \
    --methods "$METHODS" \
    --output_json "$OUTPUT_JSON" \
    --merge_lora_at_inference True \
    --control_rank $CONTROL_RANK \
    --control_alpha $CONTROL_ALPHA \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT

echo ""
echo "Done: $OUTPUT_JSON"
