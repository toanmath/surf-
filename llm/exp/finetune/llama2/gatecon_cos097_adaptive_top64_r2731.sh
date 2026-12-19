#!/bin/bash
# GateCon on llama2: cosine threshold 0.97, adaptive top-k 64, rank 2731, no load balancing.
# Usage: [GPU_IDS=0] bash exp/finetune/llama2/gatecon_cos097_adaptive_top64_r2731.sh
set -euo pipefail
LLM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

MODEL=llama2
THR=0.97
GROUPS_JSON="${LLM_DIR}/figures/gatecon_routing/groups/${MODEL}_cos${THR}_groups.json"
[ -f "$GROUPS_JSON" ] || GROUPS_JSON=""   # fall back to computing the grouping on the base model

GPU_IDS="${GPU_IDS:-0}" bash "${LLM_DIR}/gatecon_cosine_single.sh" \
    "$MODEL" 2731 64 adaptive "$THR" "$GROUPS_JSON"
