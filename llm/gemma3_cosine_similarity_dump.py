"""Dump adjacent-layer output cosine similarity of the Gemma-3-12B-it base model and the layer groups
each cosine threshold would produce.

Usage:
  CUDA_VISIBLE_DEVICES=0 python gemma3_cosine_similarity_dump.py
"""
from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "peft"))

from transformers import AutoModelForCausalLM

import analyze_gatecon_routing as agr
from cosine_grouping import _select_decoder_layers

MODEL_NICK = "gemma3"
THRESHOLDS = [0.8, 0.85, 0.90, 0.95, 0.99]
N_SAMPLES = 128
MAX_LEN = 512
BATCH_SIZE = 8
TOKEN_CAP = 4096
SEED = 0


def capture_adjacent_cosine(model, layers, samples, tokenizer, device):
    L = len(layers)
    acts: List[List[np.ndarray]] = [[] for _ in range(L)]
    collected = 0
    mask_holder = {"mask": None}
    handles = []

    def make_hook(li):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if hidden is None:
                return
            m = mask_holder["mask"]
            sel = hidden[m.to(hidden.device).bool()] if m is not None else hidden.reshape(-1, hidden.shape[-1])
            acts[li].append(sel.detach().to("cpu", torch.float32).numpy())
        return hook

    for li, (_, module) in enumerate(layers):
        handles.append(module.register_forward_hook(make_hook(li)))
    try:
        model.eval()
        with torch.no_grad():
            for i in range(0, len(samples), BATCH_SIZE):
                batch = samples[i:i + BATCH_SIZE]
                enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
                enc = {k: v.to(device) for k, v in enc.items()}
                mask_holder["mask"] = enc["attention_mask"]
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                collected += int(enc["attention_mask"].sum().item())
                if collected >= TOKEN_CAP:
                    break
    finally:
        for h in handles:
            h.remove()

    mats = [np.concatenate(c, axis=0) for c in acts]
    n = min(min(m.shape[0] for m in mats), TOKEN_CAP)
    mats = [m[:n].astype(np.float32) for m in mats]
    eps = 1e-8
    sims = []
    for a in range(L - 1):
        Ha, Hb = mats[a], mats[a + 1]
        num = (Ha * Hb).sum(axis=1)
        den = np.linalg.norm(Ha, axis=1) * np.linalg.norm(Hb, axis=1) + eps
        sims.append(float(np.mean(num / den)))
    return np.asarray(sims), n


def groups_for_threshold(sims: np.ndarray, thr: float):
    groups = [0]
    g = 0
    for s in sims:
        if s < thr:
            g += 1
        groups.append(g)
    return groups


def main():
    base_model = agr.MODEL_PATHS[MODEL_NICK]
    tok = agr.load_tokenizer(base_model)
    samples = agr.load_samples(os.path.join(_HERE, "datasets", "commonsense_170k.json"), N_SAMPLES, SEED)
    print(f"[{MODEL_NICK}] loading base model {base_model} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
    )
    device = "cuda:0"
    layers = _select_decoder_layers(model, "all")
    if len(layers) == 0:
        raise RuntimeError("No decoder layers found for gemma3 -- check Gemma3DecoderLayer registration.")
    idxs = [idx for idx, _ in layers]
    L = len(layers)
    print(f"[{MODEL_NICK}] {L} decoder layers; computing adjacent-layer output cosine ...", flush=True)
    sims, n = capture_adjacent_cosine(model, layers, samples, tok, device)

    print(f"\n=== {MODEL_NICK} adjacent-layer OUTPUT cosine similarity (n={n} tokens, {N_SAMPLES} prompts) ===")
    print("  layer i -> i+1 : cosine")
    for i in range(L - 1):
        print(f"    L{idxs[i]:>2} -> L{idxs[i+1]:>2} : {sims[i]:.4f}")
    print(f"\n  min={sims.min():.4f}  max={sims.max():.4f}  mean={sims.mean():.4f}  median={np.median(sims):.4f}")

    print(f"\n=== group counts per sweep threshold (over {L} layers) ===")
    for thr in THRESHOLDS:
        groups = groups_for_threshold(sims, thr)
        ng = groups[-1] + 1
        members = {}
        for pos, gid in enumerate(groups):
            members.setdefault(gid, []).append(idxs[pos])
        sizes = [len(members[g]) for g in sorted(members)]
        print(f"  threshold={thr:<4}: {ng:>2} groups   sizes={sizes}")

    out = os.path.join(_HERE, "figures", "gatecon_routing", f"{MODEL_NICK}_adjacent_cosine.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, sims=sims, layer_idx=np.asarray(idxs), n_tokens=n)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
