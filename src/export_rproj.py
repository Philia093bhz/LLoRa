#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, struct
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

def main():
    plan = sys.argv[1] if len(sys.argv) > 1 else "win_orth_r2"
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(WORK, f"{plan}.safetensors")
    U_all = torch.load(os.path.join(WORK, "directions.pt"), map_location="cpu", weights_only=True)[plan].float().numpy()
    tensors = {}
    n_layers = 0
    for l in range(U_all.shape[0]):
        rows = [U_all[l, i] for i in range(U_all.shape[1]) if np.linalg.norm(U_all[l, i]) > 1e-6]
        if not rows:
            continue
        B = np.stack(rows, axis=1)  # [2048, k]
        # Re-orthonormalize columns just to be exact
        B, _ = np.linalg.qr(B)
        tensors[f"model.layers.{l}.self_attn.out_proj.B"] = B.astype(np.float32)
        tensors[f"model.layers.{l}.mlp.down_proj.B"] = B.astype(np.float32)
        n_layers += 1
    save_safetensors(tensors, out_path)
    print(f"Saved {out_path}: plan={plan}, {n_layers} layers, {len(tensors)} tensors, {os.path.getsize(out_path)/1024:.1f} KB")

if __name__ == "__main__":
    main()
