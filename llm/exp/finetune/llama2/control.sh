#!/bin/bash
# Usage: [GPU_IDS=0] bash exp/finetune/llama2/control.sh
LLM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
GPU_IDS="${GPU_IDS:-0}" exec bash "${LLM_DIR}/baseline_single.sh" llama2 control
