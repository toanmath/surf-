<h1 align="center">
    Rethinking State-Control Dynamics for Unified and Efficient Transformer Adaptation (SURF)
</h1>

<div align="center">
  <img src="https://img.shields.io/badge/ICLR-2027%20Submission-8A2BE2?style=for-the-badge" alt="ICLR 2027 Submission">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face">
</div>

<p align="center">Official PyTorch implementation, submitted to ICLR 2027 (anonymous supplementary material).</p>

---

## Running GateCon and the baselines

**1. Environment.** From the `llm` folder, create a Python 3.10 environment and install the requirements:

```bash
cd llm
conda create -n surf python=3.10 -y && conda activate surf
pip install -r requirement.txt
```

**2. Run a setting.** Each model has one folder under `exp/finetune/`. Pick the script for the setting you want, for example GateCon on LLaMA-2:

```bash
bash exp/finetune/llama2/gatecon_cos097_adaptive_top64_r2731.sh
```

Each model folder (`llama2`, `mistral7b`, `qwen2.5_14b_instruct`, `gemma3_12b_instruct`) also has one script per baseline: `lora.sh`, `dora.sh`, `mode.sh`, `molex.sh`, `control.sh` and `moc.sh`. They share one recipe per model in `baseline_single.sh`; Control is MoC with top-1 routing and alpha = 1. For example, LoRA:

```bash
bash exp/finetune/llama2/lora.sh
```

Scripts can be launched from any directory. Use `GPU_IDS` to choose GPUs; the default is `0`, or `0,1` for the 12B/14B models:

```bash
GPU_IDS=1 bash exp/finetune/llama2/lora.sh
```

GateCon script names encode their setting. `gatecon_cos097_adaptive_top64_r2731` means cosine-grouping threshold 0.97, adaptive per-group top-k with base k = 64, and shared control rank R = 2731.

### Notes

- **Data.** The commonsense training set (`datasets/commonsense_170k.json`) and the test sets (`datasets/data/`) are included, so nothing needs to be downloaded.
- **Method code.** Every method lives in `llm/peft/tuners/<method>` (for example `gatecon/`, `lora/`, `moc/`, `mode/`, `control/`). The scripts run from `llm/`, so this local `peft` package takes precedence over the pip-installed one.
- **Layer grouping.** GateCon's cosine layer groups are precomputed in `figures/gatecon_routing/groups/`. If the JSON for a threshold is missing, the grouping is computed from the base model before training.
- **Evaluation.** Every 2000 steps, training evaluates on the 8 commonsense benchmarks (BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA) and appends the per-dataset and average accuracy to `benchmark_log.json` inside that setting's checkpoint folder (`checkpoints/<model>/<run>/`).
