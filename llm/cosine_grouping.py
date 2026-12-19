"""Contiguous GateCon layer grouping from adjacent-layer cosine similarity of base-model hidden states."""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence, Union

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "peft"))

from peft.tuners.gatecon.model import _is_decoder_layer, _layer_index  # noqa: E402

from analyze_gatecon_routing import load_samples  # noqa: E402


def _select_decoder_layers(model: torch.nn.Module, target_layer_indices: Union[str, Sequence[int]]):
    """Return [(layer_idx, module), ...] for the decoder layers to cluster, sorted by index."""
    keep = None if target_layer_indices == "all" else {int(i) for i in target_layer_indices}
    found = []
    for name, module in model.named_modules():
        if not _is_decoder_layer(module):
            continue
        idx = _layer_index(name)
        if idx is None:
            continue
        if keep is None or idx in keep:
            found.append((idx, module))
    found.sort(key=lambda t: t[0])
    return found


def compute_cosine_layer_groups(
    model: torch.nn.Module,
    tokenizer,
    data_path: str,
    target_layer_indices: Union[str, Sequence[int]],
    threshold: float,
    n_samples: int = 128,
    batch_size: int = 8,
    max_len: int = 512,
    seed: int = 0,
    token_cap: int = 4096,
    device: Optional[str] = None,
    verbose: bool = True,
) -> List[int]:
    """Return one group id per target layer; layer i+1 joins layer i's group iff their cosine >= threshold."""
    layers = _select_decoder_layers(model, target_layer_indices)
    if len(layers) == 0:
        raise RuntimeError("No decoder layers found for cosine grouping.")
    if len(layers) == 1:
        return [0]

    if device is None:
        device = next(model.parameters()).device
    L = len(layers)
    acts: List[List[np.ndarray]] = [[] for _ in range(L)]
    collected = 0
    mask_holder = {"mask": None}
    handles = []

    def make_hook(li: int):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if hidden is None:
                return
            m = mask_holder["mask"]
            if m is not None:
                sel = hidden[m.to(hidden.device).bool()]          # (n_valid, d)
            else:
                sel = hidden.reshape(-1, hidden.shape[-1])
            acts[li].append(sel.detach().to("cpu", torch.float32).numpy())
        return hook

    for li, (_, module) in enumerate(layers):
        handles.append(module.register_forward_hook(make_hook(li)))

    try:
        samples = load_samples(data_path, n_samples, seed)
        model_was_training = model.training
        model.eval()
        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True,
                                truncation=True, max_length=max_len)
                enc = {k: v.to(device) for k, v in enc.items()}
                mask_holder["mask"] = enc["attention_mask"]
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                collected += int(enc["attention_mask"].sum().item())
                if collected >= token_cap:
                    break
        if model_was_training:
            model.train()
    finally:
        for h in handles:
            h.remove()
        mask_holder["mask"] = None

    # Truncate all layers to a common token count
    mats = [np.concatenate(chunks, axis=0) for chunks in acts]
    n = min(m.shape[0] for m in mats)
    n = min(n, token_cap)
    mats = [m[:n].astype(np.float32) for m in mats]

    # s_i = mean token cosine between layers i and i+1
    eps = 1e-8
    sims: List[float] = []
    for a in range(L - 1):
        Ha, Hb = mats[a], mats[a + 1]
        num = (Ha * Hb).sum(axis=1)
        den = np.linalg.norm(Ha, axis=1) * np.linalg.norm(Hb, axis=1) + eps
        sims.append(float(np.mean(num / den)))

    groups: List[int] = [0]
    g = 0
    for i in range(L - 1):
        if sims[i] < threshold:
            g += 1
        groups.append(g)

    if verbose:
        idxs = [idx for idx, _ in layers]
        members: dict = {}
        for pos, gid in enumerate(groups):
            members.setdefault(gid, []).append(idxs[pos])
        print(f"  - Cosine grouping (threshold={threshold}, {n} tokens): {g + 1} groups over {L} layers")
        print("      adjacent-layer cosine s_i (layer i -> i+1):")
        for i in range(L - 1):
            mark = "   | merge" if sims[i] >= threshold else "   | SPLIT"
            print(f"        L{idxs[i]:>2} -> L{idxs[i + 1]:>2}: {sims[i]:.4f}{mark}")
        for gid in sorted(members):
            print(f"      group {gid}: layers {members[gid]}  (size={len(members[gid])})")
    return groups
