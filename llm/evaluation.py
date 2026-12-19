import argparse
import ast
import copy
import json
import os
import re
import sys
from typing import Dict, List, Tuple, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, GenerationConfig, LlamaTokenizer

# Use the local peft copy
_LOCAL_PEFT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "peft")
if _LOCAL_PEFT not in sys.path:
    sys.path.insert(0, _LOCAL_PEFT)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MAP_NAME_MODEL = {
    'meta-llama/Llama-2-7b-hf': 'llama2',
    'Qwen/Qwen2.5-14B-Instruct': 'qwen14b',
    'google/gemma-3-12b-it': 'gemma12b',
    'mistralai/Mistral-7B-Instruct-v0.3': 'mistral7b',
    'meta-llama/Meta-Llama-3-8B': 'llama3'
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Llama2/Llama3 models")
    parser.add_argument(
        "--model",
        choices=["llama2-7b", "llama2-13b", "llama3-8b", "llama3-70b"],
        default="llama3-8b",
        help="Model size",
    )
    parser.add_argument(
        "--dataset",
        choices=[
            "boolq",
            "piqa",
            "social_i_qa",
            "hellaswag",
            "winogrande",
            "ARC-Challenge",
            "ARC-Easy",
            "openbookqa",
        ],
        default="boolq",
        help="Dataset to evaluate on",
    )
    parser.add_argument(
        "--test_data_path",
        required=True,
        help="Path to test data directory",
    )
    parser.add_argument(
        "--base_model",
        default="meta-llama/Llama-2-7b",
        help="Base model name from HuggingFace",
    )
    parser.add_argument(
        "--adapter_path",
        required=True,
        help="Path to fine-tuned adapter weights",
    )
    parser.add_argument(
        "--method",
        choices=["lora", "dora", "control", "moc", "gatecon"],
        default="lora",
        help="Fine-tuning method used",
    )
    parser.add_argument(
        "--control_rank",
        type=int,
        default=64,
        help="Control adapter rank (used when --method control)",
    )
    parser.add_argument(
        "--control_alpha",
        type=float,
        default=1.0,
        help="Control adapter alpha (used when --method control)",
    )
    parser.add_argument(
        "--double_control",
        action="store_true",
        default=False,
        help="Use double control (attention + MLP) when --method control",
    )
    parser.add_argument(
        "--double_control_rank",
        type=int,
        default=64,
        help="Double control rank (used when --method control and --double_control)",
    )
    parser.add_argument(
        "--control_dropout",
        type=float,
        default=0.0,
        help="Control adapter dropout (used when --method control)",
    )
    parser.add_argument(
        "--control_target_layers",
        type=str,
        default="all",
        help="Target layers for control ('all' or comma-separated indices)",
    )
    # MoC-specific arguments
    parser.add_argument(
        "--moc_type",
        choices=["ffn", "attn", "both"],
        default="both",
        help="MoC application type (used when --method moc)",
    )
    parser.add_argument(
        "--moc_share_gate",
        action="store_true",
        default=False,
        help="Share gate between FFN and Attention in MoC",
    )
    parser.add_argument(
        "--moc_gate_proj_dim",
        type=int,
        default=256,
        help="Gate projection dimension for MoC",
    )
    parser.add_argument(
        "--moc_top_k",
        type=int,
        default=None,
        help="Top-k experts to select in MoC (None for dense routing)",
    )
    parser.add_argument(
        "--moc_control_rank",
        type=int,
        default=64,
        help="Control rank for MoC",
    )
    parser.add_argument(
        "--moc_attn_control_rank",
        type=int,
        default=None,
        help="Attention control rank for MoC (if different from control_rank)",
    )
    parser.add_argument(
        "--moc_control_alpha",
        type=float,
        default=0.95,
        help="Control alpha for MoC",
    )
    parser.add_argument(
        "--moc_gate_temperature_init",
        type=float,
        default=1.0,
        help="Gate temperature initialization for MoC",
    )
    parser.add_argument(
        "--moc_share_gate_embeddings",
        action="store_true",
        default=False,
        help="Share gate embeddings between FFN and Attention in MoC",
    )
    parser.add_argument(
        "--moc_balance_loss_weight",
        type=float,
        default=0.01,
        help="Load balancing loss weight for MoC",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory for evaluation results",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=512,
        help="Max sequence length",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.75,
        help="Nucleus sampling parameter",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=40,
        help="Top-k sampling parameter",
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=1,
        help="Number of beams for beam search",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--load_8bit",
        action="store_true",
        default=False,
        help="Load model in 8-bit",
    )
    parser.add_argument(
        "--load_4bit",
        action="store_true",
        default=False,
        help="Load model in 4-bit",
    )
    parser.add_argument(
        "--name_log",
        default=None,
        help="Name for logging results",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    return parser.parse_args()


def _eval_dtype(model_name: str):
    """bf16 for Gemma (fp16 overflows), fp16 otherwise."""
    name = (model_name or "").lower()
    if "gemma" in name and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _load_control_model(args) -> Tuple:
    """Load a base model and inject Control adapter weights from adapter_path."""
    from peft import ControlConfig, get_peft_model

    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map=device_map,
        torch_dtype=_eval_dtype(args.base_model),
        trust_remote_code=True,
    )

    if args.control_target_layers == "all":
        target_layers = "all"
    else:
        target_layers = [int(x.strip()) for x in args.control_target_layers.split(",")]

    control_config = ControlConfig(
        control_rank=args.control_rank,
        control_alpha=args.control_alpha,
        double_control=args.double_control,
        double_control_rank=args.double_control_rank,
        control_dropout=args.control_dropout,
        target_layers=target_layers,
    )
    model = get_peft_model(model, control_config)

    weights_path = os.path.join(args.adapter_path, "model.bin")
    if not os.path.exists(weights_path):
        for candidate in ("adapter_model.bin", "adapter_model.safetensors"):
            candidate_path = os.path.join(args.adapter_path, candidate)
            if os.path.exists(candidate_path):
                weights_path = candidate_path
                break
        else:
            raise FileNotFoundError(
                f"No control adapter weights found in {args.adapter_path}. "
                "Expected model.bin, adapter_model.bin, or adapter_model.safetensors."
            )

    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location="cpu")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        print(f"  Warning: unexpected keys in state_dict: {unexpected[:5]}...")

    model.eval()
    return model


def _load_gatecon_model(args) -> Tuple:
    """Load a base model and GateCon weights; the config is read from adapter_config.json."""
    from peft import GateConConfig, get_peft_model

    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map=device_map,
        torch_dtype=_eval_dtype(args.base_model),
        trust_remote_code=True,
    )

    config_path = os.path.join(args.adapter_path, "adapter_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"No adapter_config.json found in {args.adapter_path}")
    with open(config_path, "r") as f:
        saved = json.load(f)

    gatecon_config = GateConConfig(
        control_rank=saved["control_rank"],
        control_topk=saved.get("control_topk", 0),
        control_topk_per_group=saved.get("control_topk_per_group", "fixed"),
        control_group_size=saved.get("control_group_size", 1),
        control_group_mode=saved.get("control_group_mode", "consecutive"),
        control_cka_threshold=saved.get("control_cka_threshold", 0.1),
        control_cosine_threshold=saved.get("control_cosine_threshold", 0.7),
        control_layer_groups=saved.get("control_layer_groups"),
        control_lb_type=saved.get("control_lb_type", "aux"),
        control_bias_u=saved.get("control_bias_u", 1e-3),
        control_alpha=saved.get("control_alpha", 1.0),
        control_dropout=saved.get("control_dropout", 0.0),
        control_input_rmsnorm=saved.get("control_input_rmsnorm", False),
        target_layers=saved.get("target_layers", "all"),
    )
    model = get_peft_model(model, gatecon_config)

    weights_path = os.path.join(args.adapter_path, "model.bin")
    if not os.path.exists(weights_path):
        for candidate in ("adapter_model.bin", "adapter_model.safetensors"):
            candidate_path = os.path.join(args.adapter_path, candidate)
            if os.path.exists(candidate_path):
                weights_path = candidate_path
                break
        else:
            raise FileNotFoundError(
                f"No gatecon adapter weights found in {args.adapter_path}. "
                "Expected model.bin, adapter_model.bin, or adapter_model.safetensors."
            )

    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location="cpu")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        print(f"  Warning: unexpected keys in state_dict: {unexpected[:5]}...")

    model.eval()
    return model


def _load_moc_model(args) -> Tuple:
    """Load a base model and inject MoC adapter weights from adapter_path."""
    from peft.tuners.moc import MoCConfig
    from peft import get_peft_model

    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map=device_map,
        torch_dtype=_eval_dtype(args.base_model),
        trust_remote_code=True,
    )

    moc_config = MoCConfig(
        moc_type=args.moc_type,
        share_gate=args.moc_share_gate,
        gate_proj_dim=args.moc_gate_proj_dim,
        top_k=args.moc_top_k,
        control_rank=args.moc_control_rank,
        attn_control_rank=args.moc_attn_control_rank,
        control_alpha=args.moc_control_alpha,
        gate_temperature_init=args.moc_gate_temperature_init,
        share_gate_embeddings=args.moc_share_gate_embeddings,
        balance_loss_weight=args.moc_balance_loss_weight,
    )
    model = get_peft_model(model, moc_config)

    weights_path = os.path.join(args.adapter_path, "model.bin")
    if not os.path.exists(weights_path):
        for candidate in ("adapter_model.bin", "adapter_model.safetensors"):
            candidate_path = os.path.join(args.adapter_path, candidate)
            if os.path.exists(candidate_path):
                weights_path = candidate_path
                break
        else:
            raise FileNotFoundError(
                f"No MoC adapter weights found in {args.adapter_path}. "
                "Expected model.bin, adapter_model.bin, or adapter_model.safetensors."
            )

    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location="cpu")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        print(f"  Warning: unexpected keys in state_dict: {unexpected[:5]}...")

    model.eval()
    return model


def load_model(args) -> Tuple:
    if not os.path.exists(args.adapter_path):
        raise FileNotFoundError(f"Adapter path not found: {args.adapter_path}")

    print(f"Adapter path: {args.adapter_path}")
    print(f"Base model: {args.base_model}")
    print(f"Method: {args.method.upper()}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Device count: {torch.cuda.device_count()}")

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")

    tokenizer = (
        AutoTokenizer.from_pretrained(args.adapter_path)
        if os.path.exists(os.path.join(args.adapter_path, "tokenizer.model"))
        else AutoTokenizer.from_pretrained(args.base_model)
    )

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device_map}")

    if args.method == "moc":
        model = _load_moc_model(args)
    elif args.method == "control":
        model = _load_control_model(args)
    elif args.method == "gatecon":
        model = _load_gatecon_model(args)
    else:
        try:
            model = AutoPeftModelForCausalLM.from_pretrained(
                args.adapter_path,
                device_map=device_map,
                torch_dtype=_eval_dtype(args.base_model),
                load_in_8bit=args.load_8bit,
                load_in_4bit=args.load_4bit,
            )
        except Exception as e:
            model = AutoModelForCausalLM.from_pretrained(
                args.adapter_path,
                device_map=device_map,
                torch_dtype=_eval_dtype(args.base_model),
                load_in_8bit=args.load_8bit,
                load_in_4bit=args.load_4bit,
            )

    model.eval()
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"Device: {next(model.parameters()).device}")

    return tokenizer, model


def load_data(args) -> list:
    file_path = f"{args.test_data_path}/{args.dataset}/test.json"
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    with open(file_path, "r") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples from {args.dataset}")
    return data


def create_batch(dataset: list, batch_size: int) -> list:
    num_batch = (len(dataset) + batch_size - 1) // batch_size
    batches = []
    for i in range(num_batch):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(dataset))
        batches.append(dataset[start_idx:end_idx])
    return batches


def extract_answer(dataset_name: str, sentence: str) -> str:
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
        pred_answers = re.findall(patterns[dataset_name], sentence)
        return pred_answers[0] if pred_answers else ""
    return ""


def get_result_path(args) -> str:
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        return args.output_dir

    base_path = f"results/{args.name_log or args.method}"
    os.makedirs(base_path, exist_ok=True)
    return base_path


def main():
    args = parse_args()
    model_name = MAP_NAME_MODEL[args.base_model]
    print(f"LLM Evaluation: {model_name}")
    
    tokenizer, model = load_model(args)
    datasets = [
        "boolq",
        "piqa",
        "social_i_qa",
        "winogrande",
        "ARC-Challenge",
        "ARC-Easy",
        "openbookqa",
        "hellaswag",
    ]

    def generate_prompt(instruction: str, input_text: str = "") -> str:
        if input_text:
            prompt = f"Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        else:
            prompt = f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"
        return prompt

    def evaluate(
        batch_data: List[Dict],
        temperature: float = 0.7,
        top_p: float = 0.55,
        top_k: int = 40,
        num_beams: int = 1,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> List[str]:
        prompts = [
            generate_prompt(
                data.get("instruction", ""),
                data.get("input", "")
            )
            for data in batch_data
        ]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_seq_length
        )
        input_ids = inputs["input_ids"].to(DEVICE)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(DEVICE)

        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_beams=num_beams,
            do_sample=False,  
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **kwargs,
        )

        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=False,
                max_new_tokens=max_new_tokens,
            )


        sequences = generation_output.sequences
        outputs = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        outputs = [o.split("### Response:")[-1].strip() for o in outputs]
        return outputs

    results_summary = {}
    for dataset_name in datasets:
        print(f"Evaluating on: {dataset_name.upper()}")

        try:
            args.dataset = dataset_name
            dataset = load_data(args)
            batches = create_batch(dataset, args.batch_size)
            result_path = get_result_path(args)

            log_file = open(f"{result_path}/{model_name}_{args.method}_result_{dataset_name}_seed_{args.seed}.log", "w")
            original_stdout = sys.stdout
            sys.stdout = log_file

            try:
                total = len(batches)
                correct = 0
                output_data = []
                pbar = tqdm(total=total, file=sys.stderr, desc=dataset_name)

                with torch.no_grad():
                    for batch_idx, batch in enumerate(batches):
                        outputs = evaluate(
                            batch,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            num_beams=args.num_beams,
                            max_new_tokens=args.max_new_tokens,
                        )

                        for data, output in zip(batch, outputs):
                            label = data.get("answer", "").lower()
                            pred = extract_answer(dataset_name, output)
                            is_correct = label == pred
                            if is_correct:
                                correct += 1

                            print(f"Instruction: {data['instruction']}")
                            if data.get("input"):
                                print(f"Input: {data['input']}")
                            print(f"Output: {output}")
                            print(f"Prediction: {pred}")
                            print(f"Label: {label}")
                            print(f"Correct: {is_correct}")
                            print("-" * 70)

                            result = copy.deepcopy(data)
                            result.update({"output": output, "pred": pred, "correct": is_correct})
                            output_data.append(result)

                        accuracy = correct / len(output_data) if output_data else 0
                        print(f"\nBatch {batch_idx + 1}/{total} | Accuracy: {accuracy:.2%}\n")
                        sys.stdout.flush()
                        pbar.update(1)

                pbar.close()
                final_accuracy = correct / len(output_data) if output_data else 0

                print(f"Final Accuracy on {dataset_name}: {final_accuracy:.2%} ({correct}/{len(output_data)})")
                sys.stdout = original_stdout
                print(f"{dataset_name.upper()}: {final_accuracy:.2%} ({correct}/{len(output_data)})")
                sys.stdout = log_file

                results_json_path = f"{result_path}/{args.method}_results_{dataset_name}.json"
                with open(results_json_path, "w") as f:
                    json.dump(output_data, f, indent=2)

                results_summary[dataset_name] = {
                    "accuracy": final_accuracy,
                    "correct": correct,
                    "total": len(output_data),
                }

            finally:
                sys.stdout = original_stdout
                log_file.close()

        except Exception as e:
            print(f"Error evaluating {dataset_name}: {e}")
            import traceback

            traceback.print_exc()
            continue

    print("EVALUATION SUMMARY")
    print(f"{'Dataset':<20} {'Accuracy':<15} {'Correct':<15}")
    print("-" * 70)

    for dataset_name, metrics in results_summary.items():
        print(f"{dataset_name:<20} {metrics['accuracy']:.2%}{'':>8} {metrics['correct']}/{metrics['total']}")

    avg_accuracy = (
        sum(m["accuracy"] for m in results_summary.values()) / len(results_summary)
        if results_summary
        else 0
    )
    print(f"{'Average':<20} {avg_accuracy:.2%}")

    result_path = get_result_path(args)
    summary_path = f"{result_path}/{args.method}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "method": args.method,
                "model": args.base_model,
                "results": results_summary,
                "average_accuracy": avg_accuracy,
            },
            f,
            indent=2,
        )
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
