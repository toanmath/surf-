"""GateCon layer grouping by average-linkage clustering of linear CKA between layer inputs."""
from __future__ import annotations

import os
import sys
from typing import List, Optional, Sequence, Union

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "peft"))

from peft.tuners.gatecon.model import _is_decoder_layer, _layer_index  # noqa: E402

from analyze_gatecon_routing import build_prompt, load_samples  # noqa: E402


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


def _centered_gram(A: np.ndarray) -> np.ndarray:
    """Double-centered linear Gram matrix H (A A^T) H."""
    K = A @ A.T
    row = K.mean(axis=0, keepdims=True)
    total = K.mean()
    return K - row - row.T + total


def compute_cka_layer_groups(
    model: torch.nn.Module,
    tokenizer,
    data_path: str,
    target_layer_indices: Union[str, Sequence[int]],
    threshold: float,
    n_samples: int = 128,
    batch_size: int = 8,
    max_len: int = 512,
    seed: int = 0,
    token_cap: int = 1024,
    device: Optional[str] = None,
    verbose: bool = True,
) -> List[int]:
    """Cluster the target decoder layers by linear CKA; returns one group id per layer."""
    layers = _select_decoder_layers(model, target_layer_indices)
    if len(layers) == 0:
        raise RuntimeError("No decoder layers found for CKA grouping.")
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
        def hook(module, args, kwargs):
            hidden = args[0] if args else kwargs.get("hidden_states")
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
        handles.append(module.register_forward_pre_hook(make_hook(li), with_kwargs=True))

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
    mats = [m[:n] for m in mats]

    grams = [_centered_gram(m) for m in mats]
    norms = np.array([np.sqrt((g * g).sum()) for g in grams])
    S = np.eye(L)
    for a in range(L):
        for b in range(a + 1, L):
            denom = norms[a] * norms[b]
            cka = float((grams[a] * grams[b]).sum() / denom) if denom > 0 else 0.0
            S[a, b] = S[b, a] = cka
    D = np.clip(1.0 - S, 0.0, None)
    np.fill_diagonal(D, 0.0)

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    Z = linkage(squareform(D, checks=False), method="average")
    raw = fcluster(Z, t=float(threshold), criterion="distance")

    # Relabel groups in order of first appearance
    remap: dict = {}
    groups: List[int] = []
    for lab in raw:
        if lab not in remap:
            remap[lab] = len(remap)
        groups.append(remap[lab])

    if verbose:
        idxs = [idx for idx, _ in layers]
        members = {}
        for pos, g in enumerate(groups):
            members.setdefault(g, []).append(idxs[pos])
        print(f"  - CKA grouping (tau={threshold}, {n} tokens): {len(remap)} groups over {L} layers")
        for g in sorted(members):
            print(f"      group {g}: layers {members[g]}")
    return groups
