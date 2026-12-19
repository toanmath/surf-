"""Data-free GateCon layer grouping: cluster layers by weight-space CKA averaged over the seven Linear blocks."""
from __future__ import annotations

import os
import sys
from typing import List, Sequence, Union

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "peft"))

from cka_grouping import _select_decoder_layers  # noqa: E402
from weight_jaccard import FAMILIES, _gram_cka_matrix, _layer_module_weights  # noqa: E402
from weight_cluster import _cluster, _contiguous, _normalize  # noqa: E402


def _all_gram_matrix(layer_modules) -> np.ndarray:
    """Mean Gram CKA over the attention and MLP Linear blocks."""
    keys = FAMILIES["all"]
    mats = []
    for key in keys:
        Ws = _layer_module_weights(layer_modules, key)
        if any(w is None for w in Ws):
            print(f"  - allgram: module {key} missing in some layer; skipping", flush=True)
            continue
        with torch.no_grad():
            mats.append(_gram_cka_matrix(Ws))
    if not mats:
        raise RuntimeError("allgram: no weight blocks found to build the all.gram matrix.")
    return np.mean(mats, axis=0)


def compute_allgram_layer_groups(
    model: torch.nn.Module,
    target_layer_indices: Union[str, Sequence[int]],
    k: int = 6,
    verbose: bool = True,
) -> List[int]:
    """Cluster the target decoder layers into K groups; returns one group id per layer."""
    layers = _select_decoder_layers(model, target_layer_indices)
    if len(layers) == 0:
        raise RuntimeError("No decoder layers found for allgram grouping.")
    if len(layers) == 1:
        return [0]

    L = len(layers)
    k = max(1, min(int(k), L))
    S = _all_gram_matrix(layers)
    Sn = _normalize(S)
    raw, _ = _cluster(Sn, k)  # average linkage on 1 - S

    # Relabel groups in order of first appearance
    remap: dict = {}
    groups: List[int] = []
    for lab in raw:
        if lab not in remap:
            remap[lab] = len(remap)
        groups.append(remap[lab])

    if verbose:
        idxs = [idx for idx, _ in layers]
        members: dict = {}
        for pos, g in enumerate(groups):
            members.setdefault(g, []).append(idxs[pos])
        contig = _contiguous(np.asarray(groups) + 1)
        print(f"  - allgram grouping (K={k}, all.gram over {len(FAMILIES['all'])} blocks): "
              f"{len(remap)} groups over {L} layers, contiguous={contig}", flush=True)
        for g in sorted(members):
            ms = members[g]
            rng = f"{ms[0]}-{ms[-1]}" if len(ms) > 1 and ms == list(range(ms[0], ms[-1] + 1)) else str(ms)
            print(f"      group {g} (size {len(ms)}): layers {rng}", flush=True)
    return groups
