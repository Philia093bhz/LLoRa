#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, struct
import numpy as np
import torch

WORK = os.environ.get("FDA_WORK_DIR", "/data/data/com.termux/files/home/qwen4_ablation")

def save_safetensors(tensors, path):
    header = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)

def unit(v):
    return v / (v.norm() + 1e-30)

def orth_to(v, ub):
    return v - (v @ ub) * ub

def main():
    acts = torch.load(os.path.join(WORK, "activations.pt"), map_location="cpu", weights_only=True)
    ah, ab = acts["A"].float(), acts["B"].float()
    N, L, D = ah.shape

    # 1. all_orth_r4_perlayer: L01..L39, rank-4 from SVD of (ah - ab) orth to ub
    t_perlayer = {}
    for l in range(1, L):
        ub = unit(ab[:, l, :].mean(0))
        diffs = ah[:, l, :] - ab[:, l, :]  # [N, D]
        # Orthogonalize each sample diff to ub
        diffs = diffs - (diffs @ ub)[:, None] * ub[None, :]
        _, S, Vh = torch.linalg.svd(diffs, full_matrices=False)
        B = Vh[:4].T.numpy()  # [D, 4]
        B, _ = np.linalg.qr(B)
        t_perlayer[f"model.layers.{l}.self_attn.out_proj.B"] = B.astype(np.float32)
        t_perlayer[f"model.layers.{l}.mlp.down_proj.B"] = B.astype(np.float32)
    p1 = os.path.join(WORK, "all_orth_r4_perlayer.safetensors")
    save_safetensors(t_perlayer, p1)
    print(f"Saved {p1} ({os.path.getsize(p1)/1024:.1f} KB)")

    # 2. all_orth_r2_global: global rank-2 subspace from mean diffs across L13..L28, applied to ALL 40 layers
    core_diffs = []
    for l in range(13, 29):
        ub = unit(ab[:, l, :].mean(0))
        d = orth_to(ah[:, l, :].mean(0) - ab[:, l, :].mean(0), ub)
        core_diffs.append(unit(d))
    core_mat = torch.stack(core_diffs)  # [16, D]
    _, S_g, Vh_g = torch.linalg.svd(core_mat, full_matrices=False)
    print("Global core L13..L28 top-4 singular values:", [round(x, 3) for x in S_g[:4].tolist()])
    B_g = Vh_g[:2].T.numpy()
    B_g, _ = np.linalg.qr(B_g)
    t_global = {}
    for l in range(L):
        t_global[f"model.layers.{l}.self_attn.out_proj.B"] = B_g.astype(np.float32)
        t_global[f"model.layers.{l}.mlp.down_proj.B"] = B_g.astype(np.float32)
    p2 = os.path.join(WORK, "all_orth_r2_global.safetensors")
    save_safetensors(t_global, p2)
    print(f"Saved {p2} ({os.path.getsize(p2)/1024:.1f} KB)")

if __name__ == "__main__":
    main()
