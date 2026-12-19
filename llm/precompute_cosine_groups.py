"""Write one cosine-grouping JSON per threshold from a dumped adjacent-layer cosine .npz.

Usage:
  python precompute_cosine_groups.py --npz figures/gatecon_routing/gemma3_adjacent_cosine.npz \
      --model gemma3 --thresholds 0.95 0.97 0.99 \
      --out_dir figures/gatecon_routing/groups
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def groups_for_threshold(sims: np.ndarray, thr: float) -> list[int]:
    groups = [0]
    g = 0
    for s in sims:
        if float(s) < thr:
            g += 1
        groups.append(g)
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="dumped adjacent-layer cosine npz (sims, layer_idx)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    data = np.load(args.npz)
    sims = data["sims"]
    layer_idx = [int(x) for x in data["layer_idx"]]
    n_layers = len(layer_idx)
    if len(sims) != n_layers - 1:
        raise ValueError(f"npz mismatch: {len(sims)} sims but {n_layers} layers (expected {n_layers - 1})")

    os.makedirs(args.out_dir, exist_ok=True)
    for thr in args.thresholds:
        groups = groups_for_threshold(sims, thr)
        ng = groups[-1] + 1
        members: dict = {}
        for pos, gid in enumerate(groups):
            members.setdefault(gid, []).append(layer_idx[pos])
        thr_tag = ("%g" % thr)
        out = os.path.join(args.out_dir, f"{args.model}_cos{thr_tag}_groups.json")
        with open(out, "w") as f:
            json.dump({
                "group_mode": "cosine",
                "model": args.model,
                "cosine_threshold": thr,
                "source_npz": os.path.relpath(args.npz),
                "layer_idx": layer_idx,
                "n_groups": ng,
                "control_layer_groups": groups,
            }, f, indent=2)
        sizes = [len(members[g]) for g in sorted(members)]
        print(f"threshold={thr_tag:<4}: {ng:>2} groups over {n_layers} layers  sizes={sizes}  -> {out}")


if __name__ == "__main__":
    main()
