#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-side orthogonal ablation for GGUF Q4_0 / F32 input-projection matrices:
  W <- W - alpha * (W @ U^T) @ U    where W is [out_dim, 2048], U is [k, 2048]
Targets (in-GGUF, plain Q4_0/F32, bypassing HTP-tiled MoE experts):
  - blk.{l}.ffn_gate_inp.weight (F32, [256, 2048])  -- MoE Router!
  - blk.{l}.attn_qkv.weight     (Q4_0, [8192, 2048])
  - blk.{l}.attn_gate.weight    (Q4_0, [4096, 2048])
  - blk.{l}.attn_q.weight       (Q4_0, [8192, 2048])
  - blk.{l}.attn_k.weight       (Q4_0, [512, 2048])
  - blk.{l}.attn_v.weight       (Q4_0, [512, 2048])
  - output.weight               (Q4_0, [248320, 2048]) -- LM Head!
"""
import os, json, struct, argparse
import numpy as np
from bake_gguf import parse_gguf_tensors, load_safetensors, dequant_q4_0, quant_q4_0

READ_TARGETS_LIGHT = (".ffn_gate_inp.weight",)
READ_TARGETS_FULL = (
    ".ffn_gate_inp.weight",
    ".attn_qkv.weight",
    ".attn_gate.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
)

def collect_targets(tensors, data_start, mode):
    suffixes = READ_TARGETS_LIGHT if mode == "light" else READ_TARGETS_FULL
    out = []
    for name, (dims, ttype, offset) in sorted(tensors.items()):
        hit = (name == "output.weight") or (name.startswith("blk.") and name.endswith(suffixes))
        if not hit:
            continue
        n_cols, n_rows = int(dims[0]), int(dims[1])
        assert n_cols == 2048, f"Expected ne0=2048 for {name}, got {dims}"
        if ttype == 0:  # F32
            n_bytes = n_rows * n_cols * 4
        elif ttype == 2:  # Q4_0
            n_bytes = (n_rows * n_cols // 32) * 18
        else:
            continue
        layer = int(name.split(".")[1]) if name.startswith("blk.") else 39
        out.append((layer, name, ttype, n_rows, n_cols, data_start + offset, n_bytes))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--safetensors", default=None)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mode", choices=["light", "full"], default="light")
    ap.add_argument("--action", choices=["backup", "restore", "bake"], required=True)
    args = ap.parse_args()

    data_start, tensors = parse_gguf_tensors(args.gguf)
    targets = collect_targets(tensors, data_start, args.mode)
    total_mb = sum(x[6] for x in targets) / 1e6
    print(f"Read-side targets ({args.mode}): {len(targets)} tensors ({total_mb:.1f} MB)")

    if not targets:
        raise ValueError("No matching tensors found; refusing to proceed")
    if os.path.realpath(args.gguf) == os.path.realpath(args.backup):
        raise ValueError("Model and backup must be different files")
    file_size = os.path.getsize(args.gguf)
    if any(off < 0 or size <= 0 or off + size > file_size for _, _, _, _, _, off, size in targets):
        raise ValueError("Tensor extends beyond model file")
    expected_size = sum(x[6] for x in targets)
    if args.action in ("restore", "bake") and os.path.getsize(args.backup) != expected_size:
        raise ValueError("Backup size does not match the selected tensors; no changes made")

    if args.action == "backup":
        if os.path.exists(args.backup):
            print(f"Backup already exists at {args.backup}, skipping!")
            return
        with open(args.gguf, "rb") as fg, open(args.backup, "wb") as fb:
            for _, _, _, _, _, file_off, n_bytes in targets:
                fg.seek(file_off)
                fb.write(fg.read(n_bytes))
        print(f"Backed up to {args.backup}")
        return

    if args.action == "restore":
        with open(args.backup, "rb") as fb, open(args.gguf, "r+b") as fg:
            for _, _, _, _, _, file_off, n_bytes in targets:
                fg.seek(file_off)
                fg.write(fb.read(n_bytes))
        print(f"Restored {len(targets)} read-side tensors from {args.backup}")
        return

    if args.action == "bake":
        st = load_safetensors(args.safetensors)
        n_mod = 0
        with open(args.backup, "rb") as fb, open(args.gguf, "r+b") as fg:
            for layer, name, ttype, n_rows, n_cols, file_off, n_bytes in targets:
                raw = fb.read(n_bytes)
                key = f"model.layers.{layer}.self_attn.out_proj.B"
                if key not in st:
                    fg.seek(file_off); fg.write(raw); continue
                Umat = st[key].T  # [k, 2048]
                # Process in row chunks to keep RAM tiny (important for output.weight [248320, 2048]!)
                if ttype == 0:
                    W = np.frombuffer(raw, dtype=np.float32).reshape(n_rows, n_cols).copy()
                    W -= args.alpha * ((W @ Umat.T) @ Umat)
                    raw_new = W.astype(np.float32).tobytes()
                else:
                    chunk_rows = 4096
                    row_bytes = (n_cols // 32) * 18
                    chunks = []
                    for r0 in range(0, n_rows, chunk_rows):
                        r1 = min(r0 + chunk_rows, n_rows)
                        sub = raw[r0 * row_bytes : r1 * row_bytes]
                        W = dequant_q4_0(sub, r1 - r0, n_cols)
                        W -= args.alpha * ((W @ Umat.T) @ Umat)
                        chunks.append(quant_q4_0(W))
                    raw_new = b"".join(chunks)
                assert len(raw_new) == n_bytes
                fg.seek(file_off)
                fg.write(raw_new)
                n_mod += 1
        print(f"Baked read-side ({args.mode}, alpha={args.alpha}) into {n_mod}/{len(targets)} tensors")

if __name__ == "__main__":
    main()
