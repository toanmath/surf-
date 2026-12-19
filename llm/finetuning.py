import json
import math
import os
import re
import sys
import inspect
import time
from typing import Dict, List, Optional, Union
from collections import defaultdict
from datetime import datetime

import fire
import torch
import transformers
from tqdm import tqdm
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
    GenerationConfig,
    LlamaTokenizer,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

try:
    from peft import (
        LoraConfig,
        get_peft_model,
        set_peft_model_state_dict,
        prepare_model_for_kbit_training,
    )
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft"))
    from peft import ControlConfig
    from peft.tuners.moc import MoCConfig
    from peft.tuners.mode import MoDEConfig
except ImportError as e:
    print(f"Warning: PEFT import error: {e}, trying alternate import path")
    try:
        sys.path.insert(0, os.path.join(os.getcwd(), "peft/src/"))
        from peft import (
            LoraConfig,
            get_peft_model,
            set_peft_model_state_dict,
            prepare_model_for_kbit_training,
        )
    except ImportError:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft"))
        from peft import (
            LoraConfig,
            get_peft_model,
            set_peft_model_state_dict,
            prepare_model_for_kbit_training,
        )

    try:
        from peft import ControlConfig
    except ImportError:
        pass

    try:
        from peft.tuners.moc import MoCConfig
    except ImportError:
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft", "tuners"))
            from moc import MoCConfig
        except ImportError:
            print("Warning: MoCConfig not available")

    try:
        from peft.tuners.mode import MoDEConfig
    except ImportError:
        print("Warning: MoDEConfig not available")

try:
    from flexlora import (
        SVDLinear,
        RankAllocator as FlexRankAllocator,
        compute_orth_regu,
    )
except ImportError as e:
    print(f"Warning: FlexLoRA import error: {e}")
    SVDLinear = None
    FlexRankAllocator = None
    compute_orth_regu = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LossLoggerCallback(TrainerCallback):
    def __init__(self, output_file):
        self.output_file = output_file
        os.makedirs(os.path.dirname(os.path.abspath(self.output_file)), exist_ok=True)
        with open(self.output_file, "w") as f:
            f.write("epoch\ttraining_loss\tvalidation_loss\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            training_loss = logs.get("loss", None)
            validation_loss = logs.get("eval_loss", None)
            epoch = logs.get("epoch", None)

            with open(self.output_file, "a") as f:
                f.write(f"{epoch}\t{training_loss}\t{validation_loss}\n")


class EarlyStopOnNaNCallback(TrainerCallback):
    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        logs = logs or {}
        train_loss = logs.get("loss", None)
        eval_loss = logs.get("eval_loss", None)

        if train_loss is not None and train_loss == 0:
            print("Stopping training: Train loss is 0.")
            control.should_training_stop = True

        if train_loss is not None and (math.isnan(train_loss) or math.isinf(train_loss)):
            print(f"Stopping training: Train loss is {train_loss}.")
            control.should_training_stop = True

        if eval_loss is not None and (math.isnan(eval_loss) or math.isinf(eval_loss)):
            print(f"Stopping training: Evaluation loss is {eval_loss}.")
            control.should_training_stop = True


class ProgressHeartbeatCallback(TrainerCallback):
    def __init__(self, interval_sec: int = 60):
        self.interval_sec = max(10, int(interval_sec))
        self._last_print_ts = 0.0

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self._last_print_ts = time.time()
        print(
            f"[heartbeat] training loop started | max_steps={state.max_steps} "
            f"| interval={self.interval_sec}s"
        )

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        now = time.time()
        if now - self._last_print_ts >= self.interval_sec:
            print(
                f"[heartbeat] step={state.global_step}/{state.max_steps} "
                f"| epoch={state.epoch}"
            )
            self._last_print_ts = now


class FlexLoRACallback(TrainerCallback):
    """Drives the FlexLoRA rank allocator and rebuilds the optimizer after resizes."""

    def __init__(self, rank_allocator):
        self.rank_allocator = rank_allocator
        self.trainer = None

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self.rank_allocator.set_total_step(state.max_steps)
        print(f"[FlexLoRA] total_step set to {state.max_steps}")

    def on_optimizer_step(self, args, state: TrainerState, control: TrainerControl,
                          model=None, optimizer=None, **kwargs):
        # the optimizer is not always passed to callbacks; fall back to the trainer
        if optimizer is None and self.trainer is not None:
            optimizer = self.trainer.optimizer
        if model is None and self.trainer is not None:
            model = self.trainer.model
        if model is None or optimizer is None:
            return
        _, mask_threshold = self.rank_allocator.update_and_mask(model, state.global_step)
        if mask_threshold:
            self._rebuild_optimizer_inplace(optimizer, model)

    def _rebuild_optimizer_inplace(self, optimizer, model):
        inner = getattr(optimizer, "optimizer", optimizer)
        trainable = [p for p in model.parameters() if p.requires_grad]
        trainable_ids = {id(p) for p in trainable}

        new_state = defaultdict(dict)
        for p, st in inner.state.items():
            if id(p) in trainable_ids:
                new_state[p] = st

        group_kwargs = {k: v for k, v in inner.param_groups[0].items() if k != "params"}
        inner.param_groups = [{"params": trainable, **group_kwargs}]
        inner.state = new_state


class BoolQEvalCallback(TrainerCallback):
    """Evaluate on multiple datasets after each eval_step and save best checkpoint."""

    def __init__(
        self,
        model,
        output_dir: str,
        base_model: str,
        method: str,
        tokenizer,
        test_data_path: Optional[str] = None,
        model_nickname: str = "model",
        eval_batch_size: int = 16,
        max_seq_length: int = 512,
        **kwargs,
    ):
        self.model = model
        self.output_dir = output_dir
        self.base_model = base_model
        self.method = method
        self.tokenizer = tokenizer
        if test_data_path:
            self.test_data_path = test_data_path
        else:
            self.test_data_path = os.path.join(os.path.dirname(__file__), "datasets", "data")
        self.model_nickname = model_nickname
        self.eval_batch_size = eval_batch_size
        self.max_seq_length = max_seq_length
        self.config = kwargs
        self.best_acc = 0.0
        self.best_checkpoint = None
        self.datasets = [
            "boolq",
            "piqa",
            "social_i_qa",
            "winogrande",
            "ARC-Challenge",
            "ARC-Easy",
            "openbookqa",
            "hellaswag",
        ]
        self.benchmark_history = []
        self.benchmark_log_path = os.path.join(output_dir, "benchmark_log.json")
        os.makedirs(self.output_dir, exist_ok=True)
        if os.path.exists(self.benchmark_log_path):
            try:
                with open(self.benchmark_log_path, "r") as f:
                    loaded_history = json.load(f)
                if isinstance(loaded_history, list):
                    self.benchmark_history = loaded_history
                    print(f"Loaded existing benchmark log with {len(self.benchmark_history)} entries")
            except Exception as e:
                print(f"Warning: failed to load existing benchmark log: {e}")

    def _extract_answer(self, dataset_name: str, sentence: str) -> str:
        """Extract answer from model output based on dataset type."""
        sentence = sentence.strip().lower()
        patterns = {
            "boolq": r"true|false",
            "piqa": r"solution1|solution2",
            "social_i_qa": r"answer1|answer2|answer3|answer4|answer5",
            "ARC-Challenge": r"answer1|answer2|answer3|answer4|answer5",
            "ARC-Easy": r"answer1|answer2|answer3|answer4|answer5",
            "openbookqa": r"answer1|answer2|answer3|answer4|answer5",
            "hellaswag": r"ending1|ending2|ending3|ending4",
            "winogrande": r"option1|option2",
        }

        if dataset_name in patterns:
            import re
            pred_answers = re.findall(patterns[dataset_name], sentence)
            return pred_answers[0] if pred_answers else ""
        return ""

    def _load_dataset(self, dataset_name: str) -> list:
        """Load dataset from JSON file."""
        file_path = os.path.join(self.test_data_path, dataset_name, "test.json")
        if not os.path.exists(file_path):
            print(f"Warning: Dataset not found: {file_path}")
            return []
        with open(file_path, "r") as f:
            data = json.load(f)
        return data

    def _create_batches(self, dataset: list, batch_size: int) -> list:
        """Create batches from dataset."""
        num_batch = (len(dataset) + batch_size - 1) // batch_size
        batches = []
        for i in range(num_batch):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(dataset))
            batches.append(dataset[start_idx:end_idx])
        return batches

    def _generate_prompt(self, instruction: str, input_text: str = "") -> str:
        """Generate prompt for model."""
        if input_text:
            prompt = f"Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"
        return prompt

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, metrics=None, **kwargs):
        if metrics is None:
            return

        current_step = state.global_step
        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-{current_step}")

        print(f"\n{'='*80}")
        print(f"Step {current_step}: Running evaluation on {len(self.datasets)} datasets...")
        print(f"{'='*80}")

        # re-enable kv cache for generation
        prev_use_cache = self.model.config.use_cache
        self.model.config.use_cache = True

        try:
            self.tokenizer.padding_side = "left"

            self.model.eval()

            model_dtype = next(self.model.parameters()).dtype
            device = next(self.model.parameters()).device
            device_type = device.type

            results_summary = {}

            for dataset_name in self.datasets:
                print(f"\n[{dataset_name.upper()}] Loading full dataset...")
                dataset = self._load_dataset(dataset_name)

                if not dataset:
                    print(f"Skipping {dataset_name}: dataset empty or not found")
                    results_summary[dataset_name] = {"accuracy": 0.0, "correct": 0, "total": 0}
                    continue

                total_samples = len(dataset)
                print(f"Total samples in {dataset_name}: {total_samples}")
                print(f"Evaluating on ALL {total_samples} samples (batch_size={self.eval_batch_size})...")
                batches = self._create_batches(dataset, self.eval_batch_size)

                correct = 0
                total = 0

                with torch.no_grad():
                    with torch.autocast(device_type=device_type, dtype=model_dtype):
                        for batch_idx, batch in enumerate(batches, 1):
                            prompts = [
                                self._generate_prompt(
                                    data.get("instruction", ""),
                                    data.get("input", "")
                                )
                                for data in batch
                            ]

                            inputs = self.tokenizer(
                                prompts,
                                return_tensors="pt",
                                padding=True,
                                truncation=True,
                                max_length=self.max_seq_length
                            )
                            input_ids = inputs["input_ids"].to(device)
                            attention_mask = inputs.get("attention_mask")
                            if attention_mask is not None:
                                attention_mask = attention_mask.to(device)

                            generation_mode = str(self.config.get("molex_generation_mode", "fast")).lower()
                            generation_use_cache = not (self.method == "molex" and generation_mode == "full")
                            sequences = self.model.generate(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                temperature=0.1,
                                top_p=0.75,
                                top_k=40,
                                num_beams=1,
                                do_sample=False,
                                use_cache=generation_use_cache,
                                pad_token_id=self.tokenizer.pad_token_id,
                                eos_token_id=self.tokenizer.eos_token_id,
                                max_new_tokens=32,
                            )

                            outputs = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)
                            outputs = [o.split("### Response:")[-1].strip() for o in outputs]

                            del inputs, input_ids, sequences
                            if attention_mask is not None:
                                del attention_mask
                            if device_type == "cuda":
                                torch.cuda.empty_cache()

                            for data, output in zip(batch, outputs):
                                label = data.get("answer", "").lower()
                                pred = self._extract_answer(dataset_name, output)
                                is_correct = label == pred
                                if is_correct:
                                    correct += 1
                                total += 1

                            if batch_idx % max(1, len(batches) // 10) == 0 or batch_idx == len(batches):
                                current_acc = correct / total if total > 0 else 0.0
                                print(f"  Batch {batch_idx}/{len(batches)} | Progress: {total}/{total_samples} | Current Accuracy: {current_acc:.2%}")

                accuracy = correct / total if total > 0 else 0.0
                results_summary[dataset_name] = {
                    "accuracy": accuracy,
                    "correct": correct,
                    "total": total,
                }
                print(f"\n  FINAL {dataset_name.upper()}: {accuracy:.2%} ({correct}/{total})")

                if device_type == "cuda":
                    torch.cuda.empty_cache()

            avg_accuracy = (
                sum(m["accuracy"] for m in results_summary.values()) / len(results_summary)
                if results_summary
                else 0.0
            )

            print(f"\n{'='*80}")
            print("EVALUATION SUMMARY")
            print(f"{'Dataset':<20} {'Accuracy':<15} {'Correct':<15}")
            print("-" * 70)
            for dataset_name, metrics_val in results_summary.items():
                print(f"{dataset_name:<20} {metrics_val['accuracy']:.2%}{'':>8} {metrics_val['correct']}/{metrics_val['total']}")
            print(f"{'Average':<20} {avg_accuracy:.2%}")
            print(f"{'='*80}\n")

            os.makedirs(checkpoint_dir, exist_ok=True)

            config_parts = [self.model_nickname, self.method]
            if self.method == "moc":
                moc_type = self.config.get("moc_type", "unknown")
                moc_attn_rank = self.config.get("moc_attn_control_rank", "unknown")
                moc_ctrl_rank = self.config.get("moc_control_rank", "unknown")
                config_parts.extend([str(moc_type), str(moc_attn_rank), str(moc_ctrl_rank)])
            elif self.method == "molex":
                lora_rank = self.config.get("lora_r", "unknown")
                lora_alpha = self.config.get("lora_alpha", "unknown")
                layers_to_use = self.config.get("molex_layers_to_use", "unknown")
                top_k = self.config.get("moc_top_k", "unknown")
                config_parts.extend([f"r{lora_rank}", f"a{lora_alpha}", f"layers{layers_to_use}", f"top{top_k}"])
            elif self.method == "control":
                ctrl_rank = self.config.get("control_rank", "unknown")
                config_parts.append(str(ctrl_rank))
            elif self.method == "lora" or self.method == "dora" or self.method == "qlora":
                lora_r = self.config.get("lora_r", "unknown")
                config_parts.append(str(lora_r))

            report_filename = "_".join(config_parts) + ".json"
            report_path = os.path.join(checkpoint_dir, report_filename)

            report_data = {
                "model_nickname": self.model_nickname,
                "method": self.method,
                "base_model": self.base_model,
            }

            for key, value in self.config.items():
                report_data[key] = value

            for dataset_name, metrics_val in results_summary.items():
                report_data[f"{dataset_name}_accuracy"] = metrics_val['accuracy']

            report_data["average_accuracy"] = avg_accuracy

            with open(report_path, "w") as f:
                json.dump(report_data, f, indent=2)
            print(f"Report saved to: {report_path}")

            print(f"\nBest Accuracy So Far: {self.best_acc:.4f}")
            if avg_accuracy > self.best_acc:
                self.best_acc = avg_accuracy
                self.best_checkpoint = checkpoint_dir
                print(f"✓ New best checkpoint: {self.best_checkpoint} (avg_acc={avg_accuracy:.4f})")

            benchmark_entry = {
                "step": current_step,
                "timestamp": datetime.now().isoformat(),
            }

            for dataset_name, metrics_val in results_summary.items():
                benchmark_entry[f"{dataset_name}_accuracy"] = metrics_val['accuracy']

            benchmark_entry["average_accuracy"] = avg_accuracy

            self.benchmark_history.append(benchmark_entry)

            with open(self.benchmark_log_path, "w") as f:
                json.dump(self.benchmark_history, f, indent=2)
            print(f"Benchmark log saved to: {self.benchmark_log_path}")

        except Exception as e:
            print(f"Error during evaluation: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.model.config.use_cache = prev_use_cache
            self.model.train()


def train(
    base_model: str = "",
    data_path: str = "./datasets/commonsense_170k.json",
    output_dir: str = "./checkpoints/llama_lora",
    method: str = "lora",
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    target_modules: str = "q_proj,v_proj,k_proj,up_proj,down_proj",
    # control
    control_rank: int = 64,
    control_alpha: float = 1.0,
    double_control: bool = False,
    double_control_rank: int = 64,
    control_dropout: float = 0.0,
    control_target_layers: str = "all",
    redcon_control_input_rmsnorm: bool = False,
    # gatecon
    gatecon_rank: int = 2688,
    # top-k gates per token, 0 = dense softmax
    gatecon_topk: int = 0,
    # share routing across blocks of this many consecutive layers
    gatecon_group_size: int = 1,
    # weight of the load-balancing aux loss (lb_type='aux')
    gatecon_lb_coef: float = 0.01,
    # 'aux', 'free' (routing-bias balancing) or 'none'
    gatecon_lb_type: str = "aux",
    # routing-bias update rate for lb_type='free'
    gatecon_bias_u: float = 1e-3,
    # 'consecutive', 'cka', 'allgram' or 'cosine'
    gatecon_group_mode: str = "consecutive",
    # number of clusters for group_mode='allgram'
    gatecon_group_k: int = 6,
    # cka distance threshold for group_mode='cka'
    gatecon_cka_threshold: float = 0.1,
    gatecon_cka_samples: int = 128,
    # adjacent-layer cosine threshold for group_mode='cosine'
    gatecon_cosine_threshold: float = 0.7,
    gatecon_cosine_samples: int = 128,
    # optional precomputed cosine grouping json
    gatecon_cosine_groups_json: str = "",
    # 'fixed', 'proportional' or 'sqrt' top-k scaling with group size
    gatecon_topk_per_group: str = "fixed",
    # rms-normalize the control input
    gatecon_input_rmsnorm: bool = False,
    # moc / molex
    moc_type: str = "both",
    moc_share_gate: bool = False,
    moc_gate_proj_dim: int = 256,
    moc_top_k: Optional[int] = None,
    moc_control_rank: int = 64,
    moc_attn_control_rank: Optional[int] = None,
    moc_control_alpha: float = 0.95,
    moc_gate_temperature_init: float = 1.0,
    moc_share_gate_embeddings: bool = False,
    moc_balance_loss_weight: float = 0.01,
    molex_use_learn_weight: bool = False,
    molex_weight_main_init: float = 0.95,
    molex_weight_other_init: float = 0.05,
    molex_expert_selection: str = "mode",
    molex_layers_to_use: int = -1,
    molex_use_load_balance: bool = False,
    molex_generation_mode: str = "fast",
    # flexlora
    flexlora_init_warmup: int = 100,
    flexlora_final_warmup: int = 200,
    flexlora_mask_interval: int = 50,
    flexlora_b: int = 4,
    flexlora_k: int = 2,
    flexlora_orth_reg_coef: float = 0.1,
    flexlora_enable_scheduler: bool = False,
    # mode
    mode_r: int = 8,
    mode_num_experts: int = 2,
    mode_alpha: float = 8.0,
    mode_scaling: float = None,
    mode_dropout: float = 0.05,
    mode_load_balance: bool = False,
    mode_lb_alpha: float = 0.01,
    mode_target_modules: str = "",
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 3,
    max_steps: int = 0,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.0,
    warmup_steps: int = 100,
    max_seq_length: int = 512,
    val_set_size: int = 2000,
    eval_step: int = 200,
    save_step: int = 200,
    load_8bit: bool = False,
    load_4bit: bool = False,
    train_on_inputs: bool = True,
    group_by_length: bool = False,
    use_gradient_checkpointing: bool = False,
    use_fsdp: bool = False,
    fsdp_mode: str = "full_shard auto_wrap",
    fsdp_layer_cls_to_wrap: str = "",
    use_deepspeed: bool = False,
    deepspeed_config: str = "",
    use_model_parallel: bool = False,
    heartbeat_interval_sec: int = 60,
    resume_from_checkpoint: Optional[str] = None,
    num_proc: int = 48,
    seed: int = 42,
    model_nickname: str = "model",
):
    assert base_model, "Please specify --base_model (required), e.g. --base_model='meta-llama/Llama-2-7b'"

    torch.manual_seed(seed)
    transformers.set_seed(seed)

    print("\n" + "=" * 80)
    print("LLAMA FINE-TUNING CONFIGURATION")
    print("=" * 80)
    config_dict = {
        "Model": {
            "base_model": base_model,
            "method": method.upper(),
        },
        "Data": {
            "data_path": data_path,
            "output_dir": output_dir,
            "max_seq_length": max_seq_length,
            "val_set_size": val_set_size,
        },
        "Training": {
            "batch_size": batch_size,
            "micro_batch_size": micro_batch_size,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "use_gradient_checkpointing": use_gradient_checkpointing,
        },
    }

    if method == "lora" or method == "qlora":
        config_dict["LoRA"] = {
            "rank": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "target_modules": target_modules,
            "quantized": "4-bit NF4" if method == "qlora" else "no",
        }
    elif method == "control":
        config_dict["Control"] = {
            "control_rank": control_rank,
            "control_alpha": control_alpha,
            "double_control": double_control,
            "double_control_rank": double_control_rank,
            "control_dropout": control_dropout,
            "target_layers": control_target_layers,
        }
    elif method == "redcon_layer_moc":
        config_dict["RedConLayerMoC"] = {
            "control_rank": control_rank,
            "control_alpha": control_alpha,
            "control_dropout": control_dropout,
            "gate_proj_dim": moc_gate_proj_dim,
            "top_k": moc_top_k,
            "gate_temperature_init": moc_gate_temperature_init,
            "balance_loss_weight": moc_balance_loss_weight,
            "target_layers": control_target_layers,
        }
    elif method in ("redcon_2_layers", "redcon_2_layers_cycle", "redcon_2_layers_cycle_rev") \
            or re.fullmatch(r"redcon_(\d+)_layers", method):
        if method in ("redcon_2_layers", "redcon_2_layers_cycle", "redcon_2_layers_cycle_rev"):
            _group_size = 2
            _pairing = {
                "redcon_2_layers": "consecutive",
                "redcon_2_layers_cycle": "cycle",
                "redcon_2_layers_cycle_rev": "cycle_rev",
            }[method]
        else:
            _group_size = int(re.fullmatch(r"redcon_(\d+)_layers", method).group(1))
            _pairing = "consecutive"
        config_dict["RedCon2Layers"] = {
            "method": method,
            "pairing": _pairing,
            "group_size": _group_size,
            "control_alpha": control_alpha,
            "control_dropout": control_dropout,
            "target_layers": control_target_layers,
        }
    elif method == "gatecon":
        config_dict["GateCon"] = {
            "method": method,
            "control_rank": gatecon_rank,
            "control_topk": gatecon_topk,
            "control_group_size": gatecon_group_size,
            "control_group_mode": gatecon_group_mode,
            "control_group_k": gatecon_group_k,
            "control_topk_per_group": gatecon_topk_per_group,
            "control_cka_threshold": gatecon_cka_threshold,
            "control_lb_type": gatecon_lb_type,
            "control_bias_u": gatecon_bias_u,
            "control_alpha": control_alpha,
            "control_dropout": control_dropout,
            "target_layers": control_target_layers,
        }
    elif method.startswith("redcon"):
        config_dict["RedCon"] = {
            "variant": method,
            "control_alpha": control_alpha,
            "control_dropout": control_dropout,
            "target_layers": control_target_layers,
        }
    elif method == "mode":
        # derive alpha so that alpha / r == mode_scaling
        if mode_scaling is not None:
            mode_alpha = mode_scaling * mode_r
        config_dict["MoDE"] = {
            "r": mode_r,
            "num_experts": mode_num_experts,
            "alpha": mode_alpha,
            "dropout": mode_dropout,
            "load_balance": mode_load_balance,
            "lb_alpha": mode_lb_alpha,
            "target_modules": mode_target_modules or "default",
        }
    elif method == "moc" or method == "molex":
        config_dict["MoC"] = {
            "moc_type": moc_type,
            "share_gate": moc_share_gate,
            "gate_proj_dim": moc_gate_proj_dim,
            "top_k": moc_top_k,
            "control_rank": moc_control_rank,
            "attn_control_rank": moc_attn_control_rank,
            "control_alpha": moc_control_alpha,
            "gate_temperature_init": moc_gate_temperature_init,
            "share_gate_embeddings": moc_share_gate_embeddings,
            "balance_loss_weight": moc_balance_loss_weight,
        }
        if method == "molex":
            config_dict["MoLEx"] = {
                "use_learn_weight": molex_use_learn_weight,
                "weight_main_init": molex_weight_main_init,
                "weight_other_init": molex_weight_other_init,
                "expert_selection": molex_expert_selection,
                "layers_to_use": molex_layers_to_use,
                "use_load_balance": molex_use_load_balance,
            }
    elif method == "flexlora":
        config_dict["FlexLoRA"] = {
            "rank": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "target_modules": target_modules,
            "init_warmup": flexlora_init_warmup,
            "final_warmup": flexlora_final_warmup,
            "mask_interval": flexlora_mask_interval,
            "b": flexlora_b,
            "k": flexlora_k,
            "orth_reg_coef": flexlora_orth_reg_coef,
            "enable_scheduler": flexlora_enable_scheduler,
        }
    else:
        config_dict["DoRA"] = {
            "rank": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "target_modules": target_modules,
        }

    for section, params in config_dict.items():
        print(f"\n[{section}]")
        for key, value in params.items():
            print(f"  {key}: {value}")
    print("=" * 80 + "\n")
    gradient_accumulation_steps = batch_size // micro_batch_size
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if use_model_parallel:
        world_size = 1
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    if ddp and torch.cuda.is_available():
        # pin each ddp process to its own gpu
        torch.cuda.set_device(local_rank)
    if ddp:
        gradient_accumulation_steps = max(1, gradient_accumulation_steps // world_size)
    elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print("Warning: multiple visible GPUs detected but WORLD_SIZE=1. Use torchrun for distributed sharding.")

    # prefer bf16 when available to avoid fp16 overflow
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Mixed precision: {'bf16' if use_bf16 else 'fp16'} (dtype={torch_dtype})")

    print(f"Loading model: {base_model}")
    if ddp:
        load_device_map = {"": local_rank}
    elif use_model_parallel and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        load_device_map = "auto"
    else:
        load_device_map = None

    # qlora implies 4-bit loading
    if method == "qlora":
        load_4bit = True
    # flexlora needs materialized weights, not bnb layers
    if method == "flexlora" and (load_4bit or load_8bit):
        print("Warning: FlexLoRA requires materialized weights; ignoring --load_4bit/--load_8bit.")
        load_4bit = False
        load_8bit = False
    if load_4bit and load_8bit:
        raise ValueError("Set only one of --load_4bit / --load_8bit, not both.")

    quantization_config = None
    if load_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        print("Quantization: 4-bit NF4 (double quant): QLoRA")
    elif load_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        print("Quantization: 8-bit")

    if quantization_config is not None and load_device_map is None:
        # quantized weights must live on a gpu
        load_device_map = {"": local_rank} if torch.cuda.is_available() else None

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map=load_device_map,
        quantization_config=quantization_config,
        trust_remote_code=True,
    )
    if model.config.model_type == "llama":
        if "Llama-3" in base_model or "llama3" in base_model.lower():
            tokenizer = AutoTokenizer.from_pretrained(base_model)
        else:
            tokenizer = LlamaTokenizer.from_pretrained(base_model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")

    target_modules_list = ["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]

    if method == "molex" and molex_layers_to_use <= 0:
        molex_layers_to_use = int(getattr(model.config, "num_hidden_layers", 0))

    print(f"\nSetting up {method.upper()} configuration...")
    router_config = None
    peft_config = None
    rank_allocator = None

    if method == "flexlora":
        if SVDLinear is None:
            raise ImportError("FlexLoRA requested but flexlora.py failed to import.")
        print(f"  - Rank: {lora_r}")
        print(f"  - Alpha: {lora_alpha}")
        print(f"  - Dropout: {lora_dropout}")
        print(f"  - Target modules: {target_modules_list}")
        print(f"  - Init/final warmup: {flexlora_init_warmup}/{flexlora_final_warmup}")
        print(f"  - Mask interval: {flexlora_mask_interval}")
        print(f"  - b (matrices reallocated per step): {flexlora_b}")
        print(f"  - Orthogonal regularization coef: {flexlora_orth_reg_coef}")

        def _replace_with_svdlinear(module):
            for child_name, child in list(module.named_children()):
                if isinstance(child, torch.nn.Linear) and child_name in target_modules_list:
                    svd = SVDLinear(
                        child.in_features,
                        child.out_features,
                        r=lora_r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        bias=child.bias is not None,
                    )
                    svd.weight.data.copy_(child.weight.data)
                    if child.bias is not None:
                        svd.bias.data.copy_(child.bias.data)
                    svd = svd.to(device=child.weight.device, dtype=child.weight.dtype)
                    setattr(module, child_name, svd)
                else:
                    _replace_with_svdlinear(child)

        _replace_with_svdlinear(model)

        # train only the flexlora singular-triple params
        for n, p in model.named_parameters():
            p.requires_grad = ("lora_A" in n or "lora_E" in n or "lora_B" in n)

        rank_allocator = FlexRankAllocator(
            model,
            init_warmup=flexlora_init_warmup,
            final_warmup=flexlora_final_warmup,
            mask_interval=flexlora_mask_interval,
            k=flexlora_k,
            b=flexlora_b,
            enable_scheduler=flexlora_enable_scheduler,
            output_dir=output_dir,
        )
    elif method == "moc":
        print(f"  - MoC type: {moc_type}")
        print(f"  - Share gate: {moc_share_gate}")
        print(f"  - Gate projection dim: {moc_gate_proj_dim}")
        print(f"  - Top-k: {moc_top_k}")
        print(f"  - Control rank: {moc_control_rank}")
        print(f"  - Attn control rank: {moc_attn_control_rank}")
        print(f"  - Control alpha: {moc_control_alpha}")
        print(f"  - Gate temperature init: {moc_gate_temperature_init}")
        print(f"  - Share gate embeddings: {moc_share_gate_embeddings}")
        print(f"  - Balance loss weight: {moc_balance_loss_weight}")
        peft_config = MoCConfig(
            moc_type=moc_type,
            share_gate=moc_share_gate,
            gate_proj_dim=moc_gate_proj_dim,
            top_k=moc_top_k,
            control_rank=moc_control_rank,
            attn_control_rank=moc_attn_control_rank,
            control_alpha=moc_control_alpha,
            double_control=double_control,
            double_control_rank=double_control_rank,
            gate_temperature_init=moc_gate_temperature_init,
            share_gate_embeddings=moc_share_gate_embeddings,
            balance_loss_weight=moc_balance_loss_weight,
            control_dropout=control_dropout,
            routing_strategy="moc",
            target_layers="all",
        )
    elif method == "molex":
        print(f"  - LoRA rank: {lora_r}")
        print(f"  - LoRA alpha: {lora_alpha}")
        print(f"  - LoRA dropout: {lora_dropout}")
        print(f"  - LoRA target modules: {target_modules_list}")
        print(f"  - Route via pretrained blocks: True")
        print(f"  - Share gate: {moc_share_gate}")
        print(f"  - Gate projection dim: {moc_gate_proj_dim}")
        print(f"  - Top-k: {moc_top_k}")
        print(f"  - Gate temperature init: {moc_gate_temperature_init}")
        print(f"  - Balance loss weight: {moc_balance_loss_weight}")
        print(f"  - MoLEx use learn weight: {molex_use_learn_weight}")
        print(f"  - MoLEx weight main init: {molex_weight_main_init}")
        print(f"  - MoLEx weight other init: {molex_weight_other_init}")
        print(f"  - MoLEx expert selection: {molex_expert_selection}")
        print(f"  - MoLEx layers to use: {molex_layers_to_use}")
        print(f"  - MoLEx use load balance: {molex_use_load_balance}")

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules_list,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=False,
        )

        router_config = MoCConfig(
            moc_type=moc_type,
            share_gate=moc_share_gate,
            gate_proj_dim=moc_gate_proj_dim,
            top_k=moc_top_k,
            control_rank=moc_control_rank,
            attn_control_rank=moc_attn_control_rank,
            control_alpha=moc_control_alpha,
            double_control=double_control,
            double_control_rank=double_control_rank,
            gate_temperature_init=moc_gate_temperature_init,
            share_gate_embeddings=moc_share_gate_embeddings,
            balance_loss_weight=moc_balance_loss_weight,
            control_dropout=control_dropout,
            
            routing_strategy="molex",
            use_learn_weight=molex_use_learn_weight,
            weight_main_init=molex_weight_main_init,
            weight_other_init=molex_weight_other_init,
            expert_selection=molex_expert_selection,
            layers_to_use=molex_layers_to_use,
            use_load_balance=molex_use_load_balance,
            target_layers="all",
        )
    elif method == "control":
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "peft"))
        from peft import ControlConfig

        if control_target_layers == "all":
            target_layers = "all"
        else:
            target_layers = [int(x.strip()) for x in control_target_layers.split(",")]

        print(f"  - Control rank: {control_rank}")
        print(f"  - Control alpha: {control_alpha}")
        print(f"  - Double control: {double_control}")
        print(f"  - Control dropout: {control_dropout}")
        print(f"  - Target layers: {target_layers}")

        peft_config = ControlConfig(
            control_rank=control_rank,
            control_alpha=control_alpha,
            double_control=double_control,
            double_control_rank=double_control_rank,
            control_dropout=control_dropout,
            target_layers=target_layers,
        )
    elif method == "redcon_layer_moc":
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "peft"))
        from peft import RedConLayerMoCConfig

        if control_target_layers == "all":
            target_layers = "all"
        else:
            target_layers = [int(x.strip()) for x in control_target_layers.split(",")]

        print(f"  - RedConLayerMoC control rank: {control_rank}")
        print(f"  - Control alpha: {control_alpha}")
        print(f"  - Control dropout: {control_dropout}")
        print(f"  - Gate projection dim: {moc_gate_proj_dim}")
        print(f"  - Top-k (other-layer experts): {moc_top_k}")
        print(f"  - Gate temperature init: {moc_gate_temperature_init}")
        print(f"  - Balance loss weight: {moc_balance_loss_weight}")
        print(f"  - Target layers: {target_layers}")

        peft_config = RedConLayerMoCConfig(
            control_rank=control_rank,
            control_alpha=control_alpha,
            control_dropout=control_dropout,
            gate_proj_dim=moc_gate_proj_dim,
            top_k=moc_top_k,
            gate_temperature_init=moc_gate_temperature_init,
            balance_loss_weight=moc_balance_loss_weight,
            target_layers=target_layers,
        )
    elif method in ("redcon_2_layers", "redcon_2_layers_cycle", "redcon_2_layers_cycle_rev") \
            or re.fullmatch(r"redcon_(\d+)_layers", method):
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "peft"))
        from peft import RedCon2LayersConfig

        if control_target_layers == "all":
            target_layers = "all"
        else:
            target_layers = [int(x.strip()) for x in control_target_layers.split(",")]

        # n consecutive layers share one control of rank n*128
        base_rank = 128
        if method in ("redcon_2_layers", "redcon_2_layers_cycle", "redcon_2_layers_cycle_rev"):
            group_size = 2
            pairing = {
                "redcon_2_layers": "consecutive",
                "redcon_2_layers_cycle": "cycle",
                "redcon_2_layers_cycle_rev": "cycle_rev",
            }[method]
        else:
            group_size = int(re.fullmatch(r"redcon_(\d+)_layers", method).group(1))
            if group_size < 2:
                raise ValueError(f"redcon_N_layers requires N>=2, got {group_size} from {method!r}")
            pairing = "consecutive"

        print(f"  - RedCon-N-Layers group size: {group_size}")
        print(f"  - RedCon-N-Layers pairing: {pairing}")
        print(f"  - Control rank: {group_size * base_rank}")
        print(f"  - Control alpha: {control_alpha}")
        print(f"  - Control dropout: {control_dropout}")
        print(f"  - Target layers: {target_layers}")

        peft_config = RedCon2LayersConfig(
            control_rank=group_size * base_rank,
            control_alpha=control_alpha,
            control_dropout=control_dropout,
            group_size=group_size,
            pairing=pairing,
            target_layers=target_layers,
        )
    elif method == "gatecon":
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "peft"))
        from peft import GateConConfig

        if control_target_layers == "all":
            target_layers = "all"
        else:
            target_layers = [int(x.strip()) for x in control_target_layers.split(",")]

        # gatecon: one shared gated low-rank control, ctrl = alpha * B diag(g) A x
        print(f"  - GateCon shared rank R: {gatecon_rank}")
        print(f"  - Control alpha: {control_alpha}")
        print(f"  - Control dropout: {control_dropout}")
        if gatecon_group_mode == "cka":
            print(f"  - Grouped routing: CKA-adaptive similarity clusters (tau={gatecon_cka_threshold})")
        elif gatecon_group_mode == "allgram":
            print(f"  - Grouped routing: all.gram weight clusters (K={gatecon_group_k}, data-free)")
        elif gatecon_group_mode == "cosine":
            print(f"  - Grouped routing: adjacent-layer cosine contiguous clusters (threshold={gatecon_cosine_threshold})")
        elif gatecon_group_size and gatecon_group_size > 1:
            print(f"  - Grouped routing: control computed once per block of {gatecon_group_size} layers")

        # layer grouping is computed on the unwrapped base model
        control_layer_groups = None
        if gatecon_group_mode == "cka":
            from cka_grouping import compute_cka_layer_groups
            control_layer_groups = compute_cka_layer_groups(
                model, tokenizer, data_path, target_layers,
                threshold=gatecon_cka_threshold, n_samples=gatecon_cka_samples,
                max_len=max_seq_length,
            )
        elif gatecon_group_mode == "allgram":
            from allgram_grouping import compute_allgram_layer_groups
            control_layer_groups = compute_allgram_layer_groups(
                model, target_layers, k=gatecon_group_k,
            )
        elif gatecon_group_mode == "cosine":
            if gatecon_cosine_groups_json:
                with open(gatecon_cosine_groups_json) as _gf:
                    _payload = json.load(_gf)
                control_layer_groups = [int(x) for x in _payload["control_layer_groups"]]
                print(f"  - Cosine grouping: LOADED precomputed groups from {gatecon_cosine_groups_json} "
                      f"({len(set(control_layer_groups))} groups over {len(control_layer_groups)} layers) "
                      "-- skipping base-model calibration")
            else:
                from cosine_grouping import compute_cosine_layer_groups
                control_layer_groups = compute_cosine_layer_groups(
                    model, tokenizer, data_path, target_layers,
                    threshold=gatecon_cosine_threshold, n_samples=gatecon_cosine_samples,
                    max_len=max_seq_length,
                )
            # save the partition for inspection
            try:
                os.makedirs(output_dir, exist_ok=True)
                with open(os.path.join(output_dir, "cosine_groups.json"), "w") as _gf:
                    json.dump({
                        "group_mode": "cosine",
                        "cosine_threshold": gatecon_cosine_threshold,
                        "cosine_samples": gatecon_cosine_samples,
                        "cosine_groups_json": gatecon_cosine_groups_json or None,
                        "target_layers": target_layers,
                        "control_layer_groups": control_layer_groups,
                    }, _gf, indent=2)
            except Exception as _e:
                print(f"  - (warning) could not write cosine_groups.json: {_e}")

        if gatecon_topk and gatecon_topk > 0:
            print(f"  - Gate: top-{gatecon_topk} of R (softmax renormalized over selected, shared across layers)")
            if gatecon_topk_per_group != "fixed":
                print(f"  - Per-group top-k: {gatecon_topk_per_group} scaling of base k={gatecon_topk} by group size")
            if gatecon_lb_type == "free":
                print(f"  - Load balancing: aux-loss-FREE routing bias (DeepSeek), bias_u={gatecon_bias_u}")
            elif gatecon_lb_type == "aux":
                print(f"  - Load balancing: Switch/GShard aux loss, coef (training only)={gatecon_lb_coef}")
            else:
                print(f"  - Load balancing: none")
        else:
            print(f"  - Gate: softmax(W_gate x) over R components (shared across layers)")
        print(f"  - Control input RMSNorm: {gatecon_input_rmsnorm}")
        print(f"  - Target layers: {target_layers}")

        peft_config = GateConConfig(
            control_rank=gatecon_rank,
            control_topk=gatecon_topk,
            control_topk_per_group=gatecon_topk_per_group,
            control_group_size=gatecon_group_size,
            control_group_mode=gatecon_group_mode,
            control_group_k=gatecon_group_k,
            control_cka_threshold=gatecon_cka_threshold,
            control_cosine_threshold=gatecon_cosine_threshold,
            control_layer_groups=control_layer_groups,
            control_lb_type=gatecon_lb_type,
            control_bias_u=gatecon_bias_u,
            control_alpha=control_alpha,
            control_dropout=control_dropout,
            control_input_rmsnorm=gatecon_input_rmsnorm,
            target_layers=target_layers,
        )
    elif method.startswith("redcon"):
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "peft"))
        from peft import RedConConfig

        if control_target_layers == "all":
            target_layers = "all"
        else:
            target_layers = [int(x.strip()) for x in control_target_layers.split(",")]
        redcon_variant_map = {
            "redcon_ffn": ("ffn", 128),
            "redcon_attn": ("attn", 128),
            "redcon_2": ("layer", 128),
            "redcon_both": ("both", control_rank),
        }
        if method not in redcon_variant_map:
            raise ValueError(
                f"Unknown redcon variant: {method!r}. "
                f"Expected one of {sorted(redcon_variant_map)}."
            )
        redcon_variant, redcon_rank = redcon_variant_map[method]

        print(f"  - RedCon variant: {redcon_variant}")
        print(f"  - Control rank: {redcon_rank}")
        print(f"  - Control alpha: {control_alpha}")
        print(f"  - Control dropout: {control_dropout}")
        print(f"  - Control input RMSNorm: {redcon_control_input_rmsnorm}")
        print(f"  - Target layers: {target_layers}")

        peft_config = RedConConfig(
            variant=redcon_variant,
            control_rank=redcon_rank,
            control_alpha=control_alpha,
            control_dropout=control_dropout,
            target_layers=target_layers,
            control_input_rmsnorm=redcon_control_input_rmsnorm,
        )
    elif method == "mode":
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "peft"))
        from peft import MoDEConfig

        # fire parses comma-separated values as tuples
        if not mode_target_modules:
            mode_targets = None
        elif isinstance(mode_target_modules, (list, tuple)):
            mode_targets = [str(m).strip() for m in mode_target_modules if str(m).strip()]
        else:
            mode_targets = [m.strip() for m in str(mode_target_modules).split(",") if m.strip()]
        print(f"  - Rank components (r): {mode_r}")
        print(f"  - Experts per rank (m): {mode_num_experts}")
        print(f"  - Alpha: {mode_alpha}")
        print(f"  - Scaling (alpha/r): {mode_alpha / mode_r}")
        print(f"  - Dropout: {mode_dropout}")
        print(f"  - Load balancing: {mode_load_balance} (alpha={mode_lb_alpha})")
        print(f"  - Target modules: {mode_targets or 'default (attn + MLP)'}")

        peft_config = MoDEConfig(
            r=mode_r,
            num_experts=mode_num_experts,
            mode_alpha=mode_alpha,
            mode_dropout=mode_dropout,
            enable_load_balance=mode_load_balance,
            load_balance_alpha=mode_lb_alpha,
            target_modules=mode_targets,
        )
    else:
        print(f"  - Rank: {lora_r}")
        print(f"  - Alpha: {lora_alpha}")
        print(f"  - Dropout: {lora_dropout}")
        print(f"  - Target modules: {target_modules_list}")

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules_list,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=(method == "dora"),
        )

    if quantization_config is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gradient_checkpointing
        )

    if quantization_config is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gradient_checkpointing
        )
    if method != "flexlora":
        model = get_peft_model(model, peft_config)
        if router_config is not None:
            model = get_peft_model(model, router_config, adapter_name="molex_router")

    print("\nTrainable parameters:")
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(
            f"trainable params: {trainable:,} || all params: {total:,} "
            f"|| trainable%: {100 * trainable / total:.4f}"
        )

    if method == "moc" or method == "molex":
        print("\n" + "="*80)
        print("MoC Model Parameters Summary")
        print("="*80)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"Base Model: {base_model}")
        print(f"Total Parameters: {total_params:,} ({total_params/1e9:.2f}B)")
        print(f"Trainable Parameters (MoC): {trainable_params:,} ({trainable_params/1e6:.2f}M)")

        if total_params > 0:
            moc_percentage = (trainable_params / total_params) * 100
            print(f"MoC Overhead: {moc_percentage:.2f}%")

        print(f"\nMoC Configuration:")
        print(f"  - Type: {moc_type}")
        print(f"  - Control Rank: {moc_control_rank}")
        print(f"  - Attn Control Rank: {moc_attn_control_rank}")
        print(f"  - Control Alpha: {moc_control_alpha}")
        print(f"  - Share Gate: {moc_share_gate}")
        print(f"  - Gate Proj Dim: {moc_gate_proj_dim}")
        print(f"  - Top-K: {moc_top_k}")
        print(f"  - Balance Loss Weight: {moc_balance_loss_weight}")

        print(f"\nTrainable Parameters (MoC):")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"  {name}: {param.numel():,}")

        print("="*80 + "\n")

    model.config.use_cache = False

    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print("Gradient checkpointing: enabled (lower VRAM, slower backward)")

    print(f"\nLoading dataset: {data_path}")
    if data_path.endswith(".json"):
        data = load_dataset("json", data_files=data_path)
    else:
        data = load_dataset(data_path)

    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_tensors=None,
        )

        if (
            result["input_ids"][-1] != tokenizer.eos_token_id
            and len(result["input_ids"]) < max_seq_length
            and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()
        return result

    def generate_prompt(data_point: Dict) -> str:
        """Build the training prompt; must match the eval prompt format."""
        instruction = data_point.get("instruction", "")
        input_text = data_point.get("input", "")
        output = data_point.get("output", "")

        if input_text:
            prompt = f"Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            prompt = f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n{output}"
        return prompt

    def generate_and_tokenize_prompt(data_point: Dict) -> Dict:
        """Tokenize full prompt with optional input masking."""
        full_prompt = generate_prompt(data_point)
        tokenized_full_prompt = tokenize(full_prompt)

        if not train_on_inputs:
            # mask prompt tokens
            instruction = data_point.get("instruction", "")
            input_text = data_point.get("input", "")

            if input_text:
                user_prompt = f"Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
            else:
                user_prompt = f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"

            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])
            tokenized_full_prompt["labels"] = (
                [-100] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
            )

        return tokenized_full_prompt

    print(f"\nTokenizing dataset...")
    if val_set_size > 0:
        train_val = data["train"].train_test_split(
            test_size=val_set_size, shuffle=True, seed=seed
        )
        print(f"Tokenizing training data ({len(train_val['train'])} samples)...")
        train_data = train_val["train"].shuffle().map(
            generate_and_tokenize_prompt, num_proc=num_proc, remove_columns=data["train"].column_names
        )
        print(f"Tokenizing validation data ({len(train_val['test'])} samples)...")
        val_data = train_val["test"].shuffle().map(
            generate_and_tokenize_prompt, num_proc=num_proc, remove_columns=data["train"].column_names
        )
    else:
        print(f"Tokenizing training data ({len(data['train'])} samples)...")
        train_data = data["train"].shuffle().map(
            generate_and_tokenize_prompt, num_proc=num_proc, remove_columns=data["train"].column_names
        )
        val_data = None

    print(f"Training samples: {len(train_data)}")
    if val_data:
        print(f"Validation samples: {len(val_data)}")
    ddp_find_unused_parameters = None
    if ddp:
        ddp_find_unused_parameters = False

    training_args_kwargs = dict(
        per_device_train_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        fp16=not use_bf16,
        bf16=use_bf16,
        max_grad_norm=1.0,
        logging_steps=10,
        optim="adamw_torch",
        label_names=["labels"],
        eval_strategy="steps" if val_set_size > 0 else "no",
        save_strategy="steps",
        eval_steps=eval_step if val_set_size > 0 else None,
        # keep only the eval loss; accuracy is computed by the eval callback
        prediction_loss_only=True,
        eval_accumulation_steps=1,
        save_steps=save_step,
        output_dir=output_dir,
        save_total_limit=3,
        load_best_model_at_end=val_set_size > 0,
        ddp_find_unused_parameters=ddp_find_unused_parameters,
    )
    if use_gradient_checkpointing and "gradient_checkpointing" in inspect.signature(TrainingArguments.__init__).parameters:
        training_args_kwargs["gradient_checkpointing"] = True

    # max_steps > 0 overrides num_train_epochs
    if max_steps and max_steps > 0:
        training_args_kwargs["max_steps"] = max_steps

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "group_by_length" in ta_params:
        training_args_kwargs["group_by_length"] = group_by_length
    if ddp and method == "molex" and "ddp_static_graph" in ta_params:
        training_args_kwargs["ddp_static_graph"] = True
    if use_fsdp and "fsdp" in ta_params:
        training_args_kwargs["fsdp"] = fsdp_mode
    if use_fsdp and "fsdp_transformer_layer_cls_to_wrap" in ta_params and "auto_wrap" in str(fsdp_mode):
        if fsdp_layer_cls_to_wrap:
            training_args_kwargs["fsdp_transformer_layer_cls_to_wrap"] = fsdp_layer_cls_to_wrap
        elif "llama" in base_model.lower():
            training_args_kwargs["fsdp_transformer_layer_cls_to_wrap"] = "LlamaDecoderLayer"
        elif "mistral" in base_model.lower():
            training_args_kwargs["fsdp_transformer_layer_cls_to_wrap"] = "MistralDecoderLayer"
        elif "qwen" in base_model.lower():
            training_args_kwargs["fsdp_transformer_layer_cls_to_wrap"] = "Qwen2DecoderLayer"
    if use_deepspeed and "deepspeed" in ta_params:
        if not deepspeed_config:
            raise ValueError("use_deepspeed=True requires --deepspeed_config")
        training_args_kwargs["deepspeed"] = deepspeed_config

    training_args = TrainingArguments(**training_args_kwargs)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
    )

    callbacks = [
        LossLoggerCallback(os.path.join(output_dir, "training_loss.log")),
        EarlyStopOnNaNCallback(),
        ProgressHeartbeatCallback(interval_sec=heartbeat_interval_sec),
    ]

    if val_set_size > 0:
        eval_config = {}

        if method == "moc":
            eval_config = {
                "moc_type": moc_type,
                "moc_attn_control_rank": moc_attn_control_rank,
                "moc_control_rank": moc_control_rank,
            }
        elif method == "molex":
            eval_config = {
                "molex_layers_to_use": molex_layers_to_use,
                "molex_use_load_balance": molex_use_load_balance,
                "molex_use_learn_weight": molex_use_learn_weight,
                "molex_weight_main_init": molex_weight_main_init,
                "molex_weight_other_init": molex_weight_other_init,
                "molex_expert_selection": molex_expert_selection,
                "molex_generation_mode": molex_generation_mode,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "moc_top_k": moc_top_k,
            }
        elif method == "control":
            eval_config = {
                "control_rank": control_rank,
                "double_control": double_control,
                "double_control_rank": double_control_rank,
            }
        elif method == "lora" or method == "dora" or method == "qlora":
            eval_config = {
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
            }
        elif method == "flexlora":
            eval_config = {
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
            }
        eval_callback = BoolQEvalCallback(
            model=model,
            output_dir=output_dir,
            base_model=base_model,
            method=method,
            tokenizer=tokenizer,
            test_data_path=os.path.join(os.path.dirname(__file__), "datasets", "data"),
            model_nickname=model_nickname,
            eval_batch_size=32,
            max_seq_length=max_seq_length,
            **eval_config,
        )
        callbacks.append(eval_callback)

    class NaNSafeTrainer(Trainer):
        """Zeros gradients and skips the optimizer step when the loss is NaN or Inf."""
        def training_step(self, model, inputs, num_items_in_batch=None):
            kwargs = {} if num_items_in_batch is None else {"num_items_in_batch": num_items_in_batch}
            loss = super().training_step(model, inputs, **kwargs)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: NaN/Inf loss ({loss.item()}) at step {self.state.global_step}: zeroing gradients")
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.zero_()
                return torch.zeros_like(loss)
            return loss

    if method == "moc" or method == "molex":
        class MoCTrainer(NaNSafeTrainer):
            def __init__(self, *args, balance_loss_weight=0.01, **kwargs):
                super().__init__(*args, **kwargs)
                self.balance_loss_weight = balance_loss_weight

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                outputs = model(**inputs)
                main_loss = outputs.loss

                if torch.isnan(main_loss) or torch.isinf(main_loss):
                    print(f"Warning: main_loss is {main_loss.item()}, skipping aux loss")
                    return (main_loss, outputs) if return_outputs else main_loss

                try:
                    from peft.tuners.moc.layer import MoCLayer
                    layer_aux_losses = [
                        m._last_aux_loss
                        for m in model.modules()
                        if isinstance(m, MoCLayer)
                        and hasattr(m, "_last_aux_loss")
                        and m._last_aux_loss is not None
                        and not torch.isnan(m._last_aux_loss)
                        and not torch.isinf(m._last_aux_loss)
                    ]
                    aux_loss = sum(layer_aux_losses) if layer_aux_losses else None
                except Exception:
                    aux_loss = None
                if aux_loss is not None:
                    loss = main_loss + self.balance_loss_weight * aux_loss
                else:
                    loss = main_loss
                return (loss, outputs) if return_outputs else loss

        trainer = MoCTrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=data_collator,
            callbacks=callbacks,
            balance_loss_weight=moc_balance_loss_weight,
        )
    elif method == "redcon_layer_moc":
        class RedConLayerMoCTrainer(NaNSafeTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                outputs = model(**inputs)
                main_loss = outputs.loss

                if torch.isnan(main_loss) or torch.isinf(main_loss):
                    print(f"Warning: main_loss is {main_loss.item()}, skipping aux loss")
                    return (main_loss, outputs) if return_outputs else main_loss

                try:
                    from peft.tuners.redcon_layer_moc.layer import RedConLayerMoCLayer
                    # _last_aux_loss is already scaled by balance_loss_weight inside the layer.
                    layer_aux_losses = [
                        m._last_aux_loss
                        for m in model.modules()
                        if isinstance(m, RedConLayerMoCLayer)
                        and getattr(m, "_last_aux_loss", None) is not None
                        and not torch.isnan(m._last_aux_loss)
                        and not torch.isinf(m._last_aux_loss)
                    ]
                    aux_loss = sum(layer_aux_losses) if layer_aux_losses else None
                except Exception:
                    aux_loss = None
                loss = main_loss + aux_loss.to(main_loss.device) if aux_loss is not None else main_loss
                return (loss, outputs) if return_outputs else loss

        trainer = RedConLayerMoCTrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=data_collator,
            callbacks=callbacks,
        )
    elif method == "flexlora":
        flex_callback = FlexLoRACallback(rank_allocator)
        callbacks.append(flex_callback)

        class FlexLoRATrainer(NaNSafeTrainer):
            def __init__(self, *args, orth_reg_coef=0.1, **kwargs):
                super().__init__(*args, **kwargs)
                self.orth_reg_coef = orth_reg_coef

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                outputs = model(**inputs)
                main_loss = outputs.loss

                if torch.isnan(main_loss) or torch.isinf(main_loss):
                    print(f"Warning: main_loss is {main_loss.item()}, skipping orth regu")
                    return (main_loss, outputs) if return_outputs else main_loss

                if self.orth_reg_coef > 0:
                    loss = main_loss + compute_orth_regu(model, self.orth_reg_coef)
                else:
                    loss = main_loss
                return (loss, outputs) if return_outputs else loss

            def _save(self, output_dir=None, state_dict=None):
                # save only the flexlora params, not the full base model
                output_dir = output_dir if output_dir is not None else self.args.output_dir
                os.makedirs(output_dir, exist_ok=True)
                flex_state = {
                    n: p.detach().cpu()
                    for n, p in self.model.named_parameters()
                    if ("lora_A" in n or "lora_E" in n or "lora_B" in n)
                }
                torch.save({"state_dict": flex_state}, os.path.join(output_dir, "flexlora_adapter.bin"))
                if self.processing_class is not None:
                    self.processing_class.save_pretrained(output_dir)
                torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

        trainer = FlexLoRATrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=data_collator,
            callbacks=callbacks,
            orth_reg_coef=flexlora_orth_reg_coef,
        )
        flex_callback.trainer = trainer
    elif method == "gatecon":
        class GateConTrainer(NaNSafeTrainer):
            """Adds the top-k routing load-balancing aux loss to the training loss."""
            def __init__(self, *args, lb_coef=0.01, **kwargs):
                super().__init__(*args, **kwargs)
                self.lb_coef = lb_coef

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                outputs = model(**inputs)
                main_loss = outputs.loss

                if self.lb_coef <= 0 or torch.isnan(main_loss) or torch.isinf(main_loss):
                    return (main_loss, outputs) if return_outputs else main_loss

                try:
                    from peft.tuners.gatecon.layer import GateConControl
                    aux_terms = [
                        a
                        for m in model.modules()
                        if isinstance(m, GateConControl)
                        for a in [m.collect_aux_loss()]
                        if a is not None and not torch.isnan(a) and not torch.isinf(a)
                    ]
                    aux_loss = sum(aux_terms) if aux_terms else None
                except Exception:
                    aux_loss = None

                if aux_loss is not None:
                    loss = main_loss + self.lb_coef * aux_loss.to(main_loss.device)
                else:
                    loss = main_loss
                return (loss, outputs) if return_outputs else loss

        trainer = GateConTrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=data_collator,
            callbacks=callbacks,
            lb_coef=gatecon_lb_coef,
        )
    elif method == "mode" and mode_load_balance:
        class MoDETrainer(NaNSafeTrainer):
            """Adds the per-rank router load-balancing loss."""
            def __init__(self, *args, lb_alpha=0.0, **kwargs):
                super().__init__(*args, **kwargs)
                self.lb_alpha = lb_alpha

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                main_loss, outputs = super().compute_loss(
                    model, inputs, return_outputs=True, **kwargs
                )

                if torch.isnan(main_loss) or torch.isinf(main_loss):
                    print(f"Warning: main_loss is {main_loss.item()}, skipping aux loss")
                    return (main_loss, outputs) if return_outputs else main_loss

                loss = main_loss
                try:
                    from peft.tuners.mode import mode_balance_loss
                    if self.lb_alpha > 0:
                        bal = mode_balance_loss(model)
                        if bal is not None and not torch.isnan(bal) and not torch.isinf(bal):
                            loss = loss + self.lb_alpha * bal.to(main_loss.device)
                except Exception as e:
                    print(f"Warning: MoDE load-balance computation failed: {e}")
                return (loss, outputs) if return_outputs else loss

        trainer = MoDETrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=data_collator,
            callbacks=callbacks,
            lb_alpha=mode_lb_alpha,
        )
    else:
        trainer = NaNSafeTrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=data_collator,
            callbacks=callbacks,
        )

    if isinstance(resume_from_checkpoint, str) and resume_from_checkpoint.strip().lower() in {"", "none", "null", "false"}:
        resume_from_checkpoint = None

    if resume_from_checkpoint and method == "flexlora":
        print("Warning: resume_from_checkpoint is not supported for FlexLoRA "
              "(rank shapes drift during training). Starting fresh.")
        resume_from_checkpoint = None

    if resume_from_checkpoint:
        checkpoint_paths = [
            os.path.join(resume_from_checkpoint, "model.bin"),
            os.path.join(resume_from_checkpoint, "adapter_model.bin"),
            os.path.join(resume_from_checkpoint, "adapter_model.safetensors"),
            os.path.join(resume_from_checkpoint, "molex_router", "adapter_model.bin"),
            os.path.join(resume_from_checkpoint, "molex_router", "adapter_model.safetensors"),
        ]

        checkpoint_name = None
        for path in checkpoint_paths:
            if os.path.exists(path):
                checkpoint_name = path
                break

        if checkpoint_name:
            print(f"\nResuming from checkpoint: {checkpoint_name}")
            if checkpoint_name.endswith(".safetensors"):
                from safetensors.torch import load_file
                adapters_weights = load_file(checkpoint_name)
            else:
                adapters_weights = torch.load(checkpoint_name)
            # loads in place and returns _IncompatibleKeys, not the model
            load_result = set_peft_model_state_dict(model, adapters_weights)
            missing = getattr(load_result, "missing_keys", None)
            unexpected = getattr(load_result, "unexpected_keys", None)
            if missing:
                print(f"  missing keys: {len(missing)}")
            if unexpected:
                print(f"  unexpected keys: {len(unexpected)}")
        else:
            print(f"Warning: No adapter weights found in {resume_from_checkpoint}")
            print(f"  Tried: {checkpoint_paths}")
            resume_from_checkpoint = None

    print(f"\nStarting training with {method.upper()}...")
    print("=" * 80)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    train_metrics = getattr(train_result, "metrics", {}) or {}

    if torch.cuda.is_available():
        local_peak_alloc = torch.tensor([torch.cuda.max_memory_allocated()], device=torch.device("cuda"))
        local_peak_reserved = torch.tensor([torch.cuda.max_memory_reserved()], device=torch.device("cuda"))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            peak_alloc_sum = local_peak_alloc.clone()
            peak_reserved_sum = local_peak_reserved.clone()
            peak_alloc_max = local_peak_alloc.clone()
            peak_reserved_max = local_peak_reserved.clone()
            torch.distributed.all_reduce(peak_alloc_sum, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(peak_reserved_sum, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(peak_alloc_max, op=torch.distributed.ReduceOp.MAX)
            torch.distributed.all_reduce(peak_reserved_max, op=torch.distributed.ReduceOp.MAX)
            if int(os.environ.get("RANK", "0")) == 0:
                print("\nMemory summary (bytes):")
                print(f"  - peak_alloc_sum: {int(peak_alloc_sum.item())}")
                print(f"  - peak_reserved_sum: {int(peak_reserved_sum.item())}")
                print(f"  - peak_alloc_max_per_gpu: {int(peak_alloc_max.item())}")
                print(f"  - peak_reserved_max_per_gpu: {int(peak_reserved_max.item())}")
        else:
            print("\nMemory summary (bytes):")
            print(f"  - peak_alloc_single_gpu: {int(local_peak_alloc.item())}")
            print(f"  - peak_reserved_single_gpu: {int(local_peak_reserved.item())}")

    if train_metrics:
        runtime = train_metrics.get("train_runtime")
        samples_per_sec = train_metrics.get("train_samples_per_second")
        steps_per_sec = train_metrics.get("train_steps_per_second")
        print("\nTraining time summary:")
        if runtime is not None:
            print(f"  - train_runtime_sec: {runtime}")
        if samples_per_sec is not None:
            print(f"  - train_samples_per_second: {samples_per_sec}")
        if steps_per_sec is not None:
            print(f"  - train_steps_per_second: {steps_per_sec}")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)

    print(f"\nSaving model to: {output_dir}")
    if method == "flexlora":
        # save only the flexlora params and the final rank pattern
        os.makedirs(output_dir, exist_ok=True)
        flex_state = {
            n: p.detach().cpu()
            for n, p in model.named_parameters()
            if ("lora_A" in n or "lora_E" in n or "lora_B" in n)
        }
        adapter_path = os.path.join(output_dir, "flexlora_adapter.bin")
        torch.save(
            {
                "state_dict": flex_state,
                "rank_pattern": rank_allocator.get_rank_pattern() if rank_allocator else {},
            },
            adapter_path,
        )
        print(f"FlexLoRA adapter saved to: {adapter_path}")
    else:
        model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    config_path = os.path.join(output_dir, "training_config.json")
    config_to_save = {
        "base_model": base_model,
        "method": method,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": target_modules,
        "control_rank": control_rank,
        "control_alpha": control_alpha,
        "double_control": double_control,
        "double_control_rank": double_control_rank,
        "control_dropout": control_dropout,
        "control_target_layers": control_target_layers,
        "moc_type": moc_type,
        "moc_share_gate": moc_share_gate,
        "moc_gate_proj_dim": moc_gate_proj_dim,
        "moc_top_k": moc_top_k,
        "moc_control_rank": moc_control_rank,
        "moc_attn_control_rank": moc_attn_control_rank,
        "moc_control_alpha": moc_control_alpha,
        "moc_gate_temperature_init": moc_gate_temperature_init,
        "moc_share_gate_embeddings": moc_share_gate_embeddings,
        "moc_balance_loss_weight": moc_balance_loss_weight,
        "molex_use_learn_weight": molex_use_learn_weight,
        "molex_weight_main_init": molex_weight_main_init,
        "molex_weight_other_init": molex_weight_other_init,
        "molex_expert_selection": molex_expert_selection,
        "molex_layers_to_use": molex_layers_to_use,
        "molex_use_load_balance": molex_use_load_balance,
        "flexlora_init_warmup": flexlora_init_warmup,
        "flexlora_final_warmup": flexlora_final_warmup,
        "flexlora_mask_interval": flexlora_mask_interval,
        "flexlora_b": flexlora_b,
        "flexlora_k": flexlora_k,
        "flexlora_orth_reg_coef": flexlora_orth_reg_coef,
        "flexlora_enable_scheduler": flexlora_enable_scheduler,
        "use_fsdp": use_fsdp,
        "fsdp_mode": fsdp_mode,
        "fsdp_layer_cls_to_wrap": fsdp_layer_cls_to_wrap,
        "use_deepspeed": use_deepspeed,
        "deepspeed_config": deepspeed_config,
        "use_model_parallel": use_model_parallel,
        "use_gradient_checkpointing": use_gradient_checkpointing,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "micro_batch_size": micro_batch_size,
        "max_seq_length": max_seq_length,
    }
    with open(config_path, "w") as f:
        json.dump(config_to_save, f, indent=2)
    print(f"Configuration saved to: {config_path}")


if __name__ == "__main__":
    fire.Fire(train)
