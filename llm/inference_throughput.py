"""Inference throughput benchmark (tokens/s per method and batch size) on BoolQ prompts."""

import json
import os
import re
import sys
import time
from typing import Dict, List, Optional

import fire
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer

try:
    from peft import LoraConfig, get_peft_model
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft"))
    from peft import ControlConfig
    from peft import ResConConfig
    from peft import RedConConfig
    from peft import RedConLayerMoCConfig
    from peft import RedCon2LayersConfig
    from peft import GateConConfig
    from peft.tuners.moc import MoCConfig
except ImportError as e:
    print(f"Warning: PEFT import error: {e}, trying alternate path")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "peft"))
    from peft import LoraConfig, get_peft_model
    try:
        from peft import ControlConfig
    except ImportError:
        ControlConfig = None
    try:
        from peft import ResConConfig
    except ImportError:
        ResConConfig = None
    try:
        from peft import RedConConfig
    except ImportError:
        RedConConfig = None
    try:
        from peft import RedConLayerMoCConfig
    except ImportError:
        RedConLayerMoCConfig = None
    try:
        from peft import RedCon2LayersConfig
    except ImportError:
        RedCon2LayersConfig = None
    try:
        from peft import GateConConfig
    except ImportError:
        GateConConfig = None
    try:
        from peft.tuners.moc import MoCConfig
    except ImportError:
        MoCConfig = None


def _generate_prompt(instruction: str, input_text: str = "") -> str:
    if input_text:
        return (
            "Below is an instruction that describes a task, paired with an input that "
            "provides further context. Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
        )
    return (
        "Below is an instruction that describes a task. Write a response that appropriately "
        f"completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"
    )


def load_boolq(data_path: str = "./datasets/data", n: int = 100) -> List[Dict]:
    file_path = os.path.join(data_path, "boolq", "test.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"BoolQ test file not found: {file_path}")
    with open(file_path) as f:
        data = json.load(f)
    return data[:n]


def build_peft_config(
    method: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules_list: List[str],
    control_rank: int,
    control_alpha: float,
    moc_type: str,
    moc_control_rank: int,
    moc_attn_control_rank: Optional[int],
    moc_gate_proj_dim: int,
    moc_control_alpha: float,
    moc_balance_loss_weight: float,
    moc_gate_temperature_init: float,
    moc_share_gate: bool,
    moc_share_gate_embeddings: bool,
    moc_top_k: Optional[int],
    moc_routing_strategy: str,
    # MoLEx
    molex_use_learn_weight: bool,
    molex_weight_main_init: float,
    molex_weight_other_init: float,
    molex_layers_to_use: int,
    molex_use_load_balance: bool,
    # surf (cosine-grouped gatecon)
    gatecon_rank: int = 512,
    gatecon_topk: int = 0,
    gatecon_topk_per_group: str = "fixed",
    gatecon_control_layer_groups: Optional[List[int]] = None,
):
    if method in ("lora", "dora"):
        return LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules_list,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=(method == "dora"),
        )
    elif method == "control":
        if ControlConfig is None:
            raise RuntimeError("ControlConfig not available: check PEFT installation")
        return ControlConfig(
            control_rank=control_rank,
            control_alpha=control_alpha,
            double_control=False,
            double_control_rank=control_rank,
            control_dropout=0.0,
        )
    elif method == "rescon":
        if ResConConfig is None:
            raise RuntimeError("ResConConfig not available: check PEFT installation")
        return ResConConfig(
            control_rank=control_rank,
            control_alpha=control_alpha,
            control_dropout=0.0,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            attn_target_modules=["q_proj", "k_proj", "v_proj"],
            target_layers="all",
        )
    elif method == "redcon_layer_moc":
        if RedConLayerMoCConfig is None:
            raise RuntimeError("RedConLayerMoCConfig not available: check PEFT installation")
        # One control expert per decoder layer with MoC cross-layer routing.
        return RedConLayerMoCConfig(
            control_rank=control_rank,
            control_alpha=control_alpha,
            control_dropout=0.0,
            gate_proj_dim=moc_gate_proj_dim,
            top_k=moc_top_k,
            gate_temperature_init=moc_gate_temperature_init,
            balance_loss_weight=moc_balance_loss_weight,
            target_layers="all",
        )
    elif re.fullmatch(r"redcon_(\d+)_layers", method):
        if RedCon2LayersConfig is None:
            raise RuntimeError("RedCon2LayersConfig not available: check PEFT installation")
        # One rank-(N*control_rank) control shared by each block of N layers.
        group_size = int(re.fullmatch(r"redcon_(\d+)_layers", method).group(1))
        if group_size < 2:
            raise ValueError(f"redcon_N_layers requires N>=2, got {group_size} from {method!r}")
        return RedCon2LayersConfig(
            control_rank=group_size * control_rank,
            control_alpha=control_alpha,
            control_dropout=0.0,
            group_size=group_size,
            target_layers="all",
        )
    elif method == "surf":
        # GateCon with layer groups from adjacent-layer cosine similarity.
        if GateConConfig is None:
            raise RuntimeError("GateConConfig not available: check PEFT installation")
        if gatecon_control_layer_groups is None:
            raise ValueError("surf requires gatecon_control_layer_groups (a per-layer group-id list)")
        return GateConConfig(
            control_rank=gatecon_rank,
            control_topk=gatecon_topk,
            control_topk_per_group=gatecon_topk_per_group,
            control_group_mode="cosine",
            control_layer_groups=list(gatecon_control_layer_groups),
            control_alpha=control_alpha,
            control_dropout=0.0,
            target_layers="all",
        )
    elif method.startswith("gatecon"):
        if GateConConfig is None:
            raise RuntimeError("GateConConfig not available: check PEFT installation")
        # gatecon[_<N>layers]_r<R>[_top<K>]; without _top the gate is a dense softmax.
        m = re.fullmatch(r"gatecon(?:_(\d+)layers)?_r(\d+)(?:_top(\d+))?", method)
        if not m:
            raise ValueError(
                f"Unknown gatecon variant: {method!r} (expected gatecon[_<N>layers]_r<R>[_top<K>])"
            )
        group_size = int(m.group(1)) if m.group(1) is not None else 1
        rank = int(m.group(2))
        topk = int(m.group(3)) if m.group(3) is not None else 0
        return GateConConfig(
            control_rank=rank,
            control_topk=topk,
            control_group_size=group_size,
            control_alpha=control_alpha,
            control_dropout=0.0,
            target_layers="all",
        )
    elif method.startswith("redcon"):
        if RedConConfig is None:
            raise RuntimeError("RedConConfig not available: check PEFT installation")
        # redcon_both uses two rank-64 branches (128 total rank per layer).
        variant_map = {
            "redcon_ffn": ("ffn", 128),
            "redcon_attn": ("attn", 128),
            "redcon_2": ("layer", 128),
            "redcon_both": ("both", 64),
        }
        if method not in variant_map:
            raise ValueError(f"Unknown redcon variant: {method}")
        variant, rank = variant_map[method]
        return RedConConfig(
            variant=variant,
            control_rank=rank,
            control_alpha=control_alpha,
            control_dropout=0.0,
            target_layers="all",
        )
    elif method in ("moc", "molex"):
        if MoCConfig is None:
            raise RuntimeError("MoCConfig not available: check PEFT installation")
        return MoCConfig(
            moc_type=moc_type,
            share_gate=moc_share_gate,
            gate_proj_dim=moc_gate_proj_dim,
            top_k=moc_top_k,
            control_rank=moc_control_rank,
            attn_control_rank=moc_attn_control_rank,
            control_alpha=moc_control_alpha,
            double_control=False,
            double_control_rank=moc_control_rank,
            gate_temperature_init=moc_gate_temperature_init,
            share_gate_embeddings=moc_share_gate_embeddings,
            balance_loss_weight=moc_balance_loss_weight,
            control_dropout=0.0,
            target_layers="all",
            routing_strategy="molex" if method == "molex" else moc_routing_strategy,
            use_learn_weight=molex_use_learn_weight,
            weight_main_init=molex_weight_main_init,
            weight_other_init=molex_weight_other_init,
            layers_to_use=molex_layers_to_use,
            use_load_balance=molex_use_load_balance,
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def _save_results(output_json: str, all_results: Dict[str, List[Dict]]) -> List[str]:
    """Merge ``all_results`` into any existing JSON and write it out."""
    merged: Dict[str, List[Dict]] = {}
    if os.path.exists(output_json):
        try:
            with open(output_json) as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                merged.update(existing)
        except (json.JSONDecodeError, OSError):
            print(f"Warning: could not read existing {output_json}; it will be overwritten.")
    merged.update(all_results)
    tmp = f"{output_json}.tmp"
    with open(tmp, "w") as f:
        json.dump(merged, f, indent=2)
    os.replace(tmp, output_json)
    return sorted(merged.keys())


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _maybe_merge_lora_into_base(model, method: str, merge_lora_at_inference: bool) -> None:
    """Merge the ``default`` LoRA adapter into the base linear weights; routing is unchanged."""
    if not merge_lora_at_inference:
        return
    if method == "rescon":
        # Merge the attention LoRA layers; the residual control stays unmerged.
        from peft.tuners.rescon.layer import LoRALinear

        merged = 0
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.merge()
                merged += 1
        print(f"  rescon: merged {merged} attention-LoRA linears into base weights")
        return
    if method not in ("lora", "dora", "molex"):
        return
    model.merge_adapter(adapter_names=["default"], safe_merge=False)


def _count_actual_new_tokens(out: torch.Tensor, input_len: int, pad_id: int, eos_id: int) -> int:
    """Count tokens actually generated per sample (stop at first EOS, exclude pad)."""
    total = 0
    for row in out:
        generated = row[input_len:]
        count = 0
        for tok in generated:
            tok_id = tok.item()
            if tok_id == eos_id:
                count += 1
                break
            if tok_id == pad_id:
                break
            count += 1
        total += count
    return total


def measure_throughput(
    model,
    tokenizer,
    prompts: List[str],
    batch_size: int,
    max_new_tokens: int,
    max_seq_length: int,
    num_warmup: int = 3,
    num_repeats: int = 1,
    use_cache: bool = True,
    force_full_generation: bool = False,
) -> Dict:
    """Measure generation tokens/s for one batch size (mean and std over repeats)."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    # Tokenize outside the timed region
    raw_batches = [prompts[i : i + batch_size] for i in range(0, len(prompts), batch_size)]
    tokenized_batches = []
    for batch in raw_batches:
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_length,
        )
        tokenized_batches.append({
            "input_ids": enc["input_ids"].to(device),
            "attention_mask": enc["attention_mask"].to(device),
            "input_len": enc["input_ids"].shape[1],
        })

    def _generate(enc):
        gen_kwargs = dict(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=use_cache,
        )
        if force_full_generation:
            # Generate exactly max_new_tokens per sample
            gen_kwargs["min_new_tokens"] = max_new_tokens
            gen_kwargs["eos_token_id"] = None
        model.generation_config.max_length = None
        return model.generate(**gen_kwargs)

    # Warmup
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=dtype):
            for _ in range(num_warmup):
                _sync()
                _generate(tokenized_batches[0])
                _sync()

    repeat_tokens_per_sec: List[float] = []

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=dtype):
            for rep in range(num_repeats):
                rep_tokens = 0
                rep_elapsed = 0.0

                for enc in tokenized_batches:
                    _sync()
                    t0 = time.perf_counter()
                    out = _generate(enc)
                    _sync()
                    t1 = time.perf_counter()

                    rep_elapsed += t1 - t0
                    if force_full_generation:
                        rep_tokens += out.shape[0] * max_new_tokens
                    else:
                        rep_tokens += _count_actual_new_tokens(out, enc["input_len"], pad_id, eos_id)

                tps = rep_tokens / rep_elapsed if rep_elapsed > 0 else 0.0
                repeat_tokens_per_sec.append(tps)

    mean_tps = sum(repeat_tokens_per_sec) / num_repeats
    std_tps = (
        (sum((x - mean_tps) ** 2 for x in repeat_tokens_per_sec) / num_repeats) ** 0.5
        if num_repeats > 1 else 0.0
    )

    total_tokens = rep_tokens
    avg_latency_ms = (rep_elapsed / len(tokenized_batches) * 1000) if tokenized_batches else 0.0

    return {
        "batch_size": batch_size,
        "total_samples": len(prompts),
        "total_tokens_generated": total_tokens,
        "tokens_per_sec_mean": round(mean_tps, 2),
        "tokens_per_sec_std": round(std_tps, 2),
        "avg_batch_latency_ms": round(avg_latency_ms, 2),
        "num_warmup": num_warmup,
        "num_repeats": num_repeats,
        "use_cache": use_cache,
    }


def benchmark(
    base_model: str = "",
    data_path: str = "./datasets/data",
    n_samples: int = 100,
    max_new_tokens: int = 64,
    max_seq_length: int = 512,
    batch_sizes: str = "1,2,4,8,16,32",
    # LoRA / DoRA
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: str = "q_proj,k_proj,v_proj,up_proj,down_proj",
    # Control
    control_rank: int = 64,
    control_alpha: float = 1.0,
    # surf (cosine-grouped gatecon)
    gatecon_rank: int = 512,
    gatecon_topk: int = 0,
    gatecon_topk_per_group: str = "fixed",
    gatecon_cosine_groups_json: str = "",
    # MoC
    moc_type: str = "both",
    moc_control_rank: int = 64,
    moc_attn_control_rank: Optional[int] = None,
    moc_gate_proj_dim: int = 256,
    moc_control_alpha: float = 0.95,
    moc_balance_loss_weight: float = 0.01,
    moc_gate_temperature_init: float = 1.0,
    moc_share_gate: bool = False,
    moc_share_gate_embeddings: bool = False,
    moc_top_k: Optional[int] = None,
    moc_routing_strategy: str = "moc",
    # MoLEx
    molex_use_learn_weight: bool = False,
    molex_weight_main_init: float = 0.95,
    molex_weight_other_init: float = 0.05,
    molex_layers_to_use: int = -1,
    molex_use_load_balance: bool = False,
    # "full" disables the KV cache for MoLEx, as in finetuning.py
    molex_generation_mode: str = "fast",
    merge_lora_at_inference: bool = False,
    # Ignore EOS and generate exactly max_new_tokens
    force_full_generation: bool = False,
    methods: str = "lora,dora,control,moc,molex",
    output_json: str = "throughput_results.json",
):
    assert base_model, "Specify --base_model, e.g. --base_model=meta-llama/Llama-2-7b-hf"

    # fire may parse "1,2,4" as a tuple
    bs_list = [int(x) for x in (batch_sizes if isinstance(batch_sizes, (list, tuple)) else batch_sizes.split(","))]
    method_list = [m.strip() for m in (methods if isinstance(methods, (list, tuple)) else methods.split(","))]
    target_modules_list = [m.strip() for m in (target_modules if isinstance(target_modules, (list, tuple)) else target_modules.split(","))]

    # Precomputed per-layer cosine group ids for surf
    gatecon_control_layer_groups = None
    if "surf" in method_list:
        assert gatecon_cosine_groups_json, "surf requires --gatecon_cosine_groups_json <path>"
        with open(gatecon_cosine_groups_json) as _gf:
            _payload = json.load(_gf)
        gatecon_control_layer_groups = _payload["control_layer_groups"]
        print(
            f"surf: loaded {max(gatecon_control_layer_groups)+1} cosine groups over "
            f"{len(gatecon_control_layer_groups)} layers from {gatecon_cosine_groups_json} "
            f"(rank={gatecon_rank}, topk={gatecon_topk}, per_group={gatecon_topk_per_group})"
        )

    print(f"\nLoading BoolQ ({n_samples} samples) from {data_path}...")
    samples = load_boolq(data_path, n_samples)
    prompts = [_generate_prompt(s.get("instruction", ""), s.get("input", "")) for s in samples]
    print(f"Loaded {len(prompts)} prompts.")
    if "molex" in method_list:
        _molex_uc = str(molex_generation_mode).lower() != "full"
        print(
            f"MoLEx generation mode: {molex_generation_mode!r} "
            f"(model.generate use_cache={_molex_uc}; matches finetuning when molex_generation_mode is set)"
        )
    if merge_lora_at_inference:
        print(
            "merge_lora_at_inference=True: LoRA adapter 'default' will be merged into base weights "
            "(q/k/v/up/down); MoLEx routing is unchanged."
        )
    if force_full_generation:
        print(
            f"force_full_generation=True: every sample generates exactly {max_new_tokens} tokens "
            "(min_new_tokens set, EOS disabled) for an EOS-independent tok/s comparison."
        )

    all_results: Dict[str, List[Dict]] = {}

    for method in method_list:
        print(f"\n{'='*70}")
        print(f"METHOD: {method.upper()}")
        print(f"{'='*70}")

        print(f"Loading base model: {base_model}")
        if "llama" in base_model.lower() or "Llama" in base_model:
            if "Llama-3" in base_model or "llama3" in base_model.lower():
                tokenizer = AutoTokenizer.from_pretrained(base_model)
            else:
                try:
                    tokenizer = LlamaTokenizer.from_pretrained(base_model)
                except Exception:
                    tokenizer = AutoTokenizer.from_pretrained(base_model)
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map=None,
            trust_remote_code=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base = base.to(device)
        base.config.use_cache = True

        # Random-init adapter, no checkpoint
        print(f"Wrapping model with {method.upper()} adapter (random init)...")
        if method == "molex":
            # LoRA on q/k/v/up/down plus the MoLEx router, as in finetuning.py
            lora_cfg = build_peft_config(
                method="lora",
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules_list=target_modules_list,
                control_rank=control_rank,
                control_alpha=control_alpha,
                moc_type=moc_type,
                moc_control_rank=moc_control_rank,
                moc_attn_control_rank=moc_attn_control_rank,
                moc_gate_proj_dim=moc_gate_proj_dim,
                moc_control_alpha=moc_control_alpha,
                moc_balance_loss_weight=moc_balance_loss_weight,
                moc_gate_temperature_init=moc_gate_temperature_init,
                moc_share_gate=moc_share_gate,
                moc_share_gate_embeddings=moc_share_gate_embeddings,
                moc_top_k=moc_top_k,
                moc_routing_strategy=moc_routing_strategy,
                molex_use_learn_weight=molex_use_learn_weight,
                molex_weight_main_init=molex_weight_main_init,
                molex_weight_other_init=molex_weight_other_init,
                molex_layers_to_use=molex_layers_to_use,
                molex_use_load_balance=molex_use_load_balance,
            )
            model = get_peft_model(base, lora_cfg)
            resolved_layers_to_use = (
                int(getattr(base.config, "num_hidden_layers", 0))
                if molex_layers_to_use <= 0 else molex_layers_to_use
            )
            molex_cfg = build_peft_config(
                method="molex",
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules_list=target_modules_list,
                control_rank=control_rank,
                control_alpha=control_alpha,
                moc_type=moc_type,
                moc_control_rank=moc_control_rank,
                moc_attn_control_rank=moc_attn_control_rank,
                moc_gate_proj_dim=moc_gate_proj_dim,
                moc_control_alpha=moc_control_alpha,
                moc_balance_loss_weight=moc_balance_loss_weight,
                moc_gate_temperature_init=moc_gate_temperature_init,
                moc_share_gate=moc_share_gate,
                moc_share_gate_embeddings=moc_share_gate_embeddings,
                moc_top_k=moc_top_k,
                moc_routing_strategy=moc_routing_strategy,
                molex_use_learn_weight=molex_use_learn_weight,
                molex_weight_main_init=molex_weight_main_init,
                molex_weight_other_init=molex_weight_other_init,
                molex_layers_to_use=resolved_layers_to_use,
                molex_use_load_balance=molex_use_load_balance,
            )
            model = get_peft_model(model, molex_cfg, adapter_name="molex_router")
        else:
            peft_cfg = build_peft_config(
                method=method,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules_list=target_modules_list,
                control_rank=control_rank,
                control_alpha=control_alpha,
                moc_type=moc_type,
                moc_control_rank=moc_control_rank,
                moc_attn_control_rank=moc_attn_control_rank,
                moc_gate_proj_dim=moc_gate_proj_dim,
                moc_control_alpha=moc_control_alpha,
                moc_balance_loss_weight=moc_balance_loss_weight,
                moc_gate_temperature_init=moc_gate_temperature_init,
                moc_share_gate=moc_share_gate,
                moc_share_gate_embeddings=moc_share_gate_embeddings,
                moc_top_k=moc_top_k,
                moc_routing_strategy=moc_routing_strategy,
                molex_use_learn_weight=molex_use_learn_weight,
                molex_weight_main_init=molex_weight_main_init,
                molex_weight_other_init=molex_weight_other_init,
                molex_layers_to_use=molex_layers_to_use,
                molex_use_load_balance=molex_use_load_balance,
                gatecon_rank=gatecon_rank,
                gatecon_topk=gatecon_topk,
                gatecon_topk_per_group=gatecon_topk_per_group,
                gatecon_control_layer_groups=gatecon_control_layer_groups,
            )
            model = get_peft_model(base, peft_cfg)
        model.eval()
        _maybe_merge_lora_into_base(model, method, merge_lora_at_inference)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Adapter params: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

        method_results = []

        generation_use_cache = True
        if method == "molex":
            generation_use_cache = str(molex_generation_mode).lower() != "full"

        for bs in bs_list:
            print(f"\n  batch_size={bs} | {len(prompts)} samples | max_new_tokens={max_new_tokens} | use_cache={generation_use_cache}")
            try:
                stats = measure_throughput(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    batch_size=bs,
                    max_new_tokens=max_new_tokens,
                    max_seq_length=max_seq_length,
                    use_cache=generation_use_cache,
                    force_full_generation=force_full_generation,
                )
                stats["method"] = method
                stats["merge_lora_at_inference"] = merge_lora_at_inference
                stats["force_full_generation"] = force_full_generation
                if method == "molex":
                    stats["molex_generation_mode"] = molex_generation_mode
                method_results.append(stats)
                print(
                    f"  -> {stats['tokens_per_sec_mean']:>10.2f} ± {stats['tokens_per_sec_std']:.2f} tok/s  |  "
                    f"total_tokens={stats['total_tokens_generated']}  |  "
                    f"avg_batch_latency={stats['avg_batch_latency_ms']}ms"
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  -> OOM at batch_size={bs}, skipping larger batches")
                method_results.append({"method": method, "batch_size": bs, "error": "OOM"})
                break
            except Exception as e:
                print(f"  -> Error at batch_size={bs}: {e}")
                method_results.append({"method": method, "batch_size": bs, "error": str(e)})

        all_results[method] = method_results

        # Save after each method
        present = _save_results(output_json, all_results)
        print(f"  [checkpoint] saved {method} to {output_json} (methods now present: {present})")

        del model, base
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print(f"\n{'='*70}")
    print("THROUGHPUT SUMMARY  (mean ± std  tok/s,  warmup=3  repeats=3)")
    print(f"{'='*70}")
    header = f"{'Method':<10}" + "".join(f"  BS={bs:<14}" for bs in bs_list)
    print(header)
    print("-" * len(header))
    for method in method_list:
        row = f"{method:<10}"
        results_by_bs = {r["batch_size"]: r for r in all_results.get(method, [])}
        for bs in bs_list:
            r = results_by_bs.get(bs)
            if r is None:
                row += f"  {'N/A':<16}"
            elif "error" in r:
                row += f"  {r['error']:<16}"
            else:
                cell = f"{r['tokens_per_sec_mean']:.1f}±{r['tokens_per_sec_std']:.1f}"
                row += f"  {cell:<16}"
        print(row)
    print(f"{'='*70}\n")

    present = _save_results(output_json, all_results)
    print(f"Results saved to: {output_json} (methods now present: {present})")


if __name__ == "__main__":
    fire.Fire(benchmark)
