#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Static GGUF Q4_0 weight ablation for Qwen4-35B-A3B.
Modifies write-to-residual-stream matrices in a working copy of the GGUF:
  - blk.{l}.ssm_out.weight        (Q4_0, [2048, 4096])
  - blk.{l}.attn_output.weight    (Q4_0, [2048, 4096])
  - blk.{l}.ffn_down_shexp.weight (Q4_0, [2048, 512])
Supports fast backup & restore of only the modified tensors (~212 MB).
"""
import os, sys, struct, argparse
import numpy as np
import torch

WRITE_SUFFIXES = (".ssm_out.weight", ".attn_output.weight", ".ffn_down_shexp.weight")

def parse_gguf_tensors(path):
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF"

        def read_str():
            l = struct.unpack("<Q", f.read(8))[0]
            return f.read(l).decode("utf-8", errors="replace")

        def skip_val(t):
            if t in (0, 1, 7): f.seek(1, 1)
            elif t in (2, 3): f.seek(2, 1)
            elif t in (4, 5, 6): f.seek(4, 1)
            elif t in (10, 11, 12): f.seek(8, 1)
            elif t == 8:
                l = struct.unpack("<Q", f.read(8))[0]
                f.seek(l, 1)
            elif t == 9:
                at, al = struct.unpack("<IQ", f.read(12))
                if at in (0, 1, 7): f.seek(al, 1)
                elif at in (2, 3): f.seek(al * 2, 1)
                elif at in (4, 5, 6): f.seek(al * 4, 1)
                elif at in (10, 11, 12): f.seek(al * 8, 1)
                elif at == 8:
                    for _ in range(al):
                        l = struct.unpack("<Q", f.read(8))[0]
                        f.seek(l, 1)
                else:
                    raise ValueError(f"Unknown array type {at}")
            else:
                raise ValueError(f"Unknown kv type {t}")

        alignment = 32
        for _ in range(n_kv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and t == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(t)

        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, offset)

        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
    return data_start, tensors

def dequant_q4_0(raw_bytes, n_rows, n_cols):
    # Each block: 32 elements -> 18 bytes (2 bytes fp16 scale + 16 bytes nibbles)
    assert n_cols % 32 == 0
    n_blocks = (n_rows * n_cols) // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = arr[:, 2:]  # [n_blocks, 16]
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    w = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
    return w.reshape(n_rows, n_cols)

def quant_q4_0(w):
    n_rows, n_cols = w.shape
    assert n_cols % 32 == 0
    blocks = w.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    max_val = blocks[np.arange(blocks.shape[0]), idx]
    d = max_val / -8.0
    id_val = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.floor(blocks * id_val[:, None] + 8.5), 0, 15).astype(np.uint8)
    qs = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    d_fp16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_fp16, qs], axis=1)
    return out.tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--directions", default=None)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--action", choices=["backup", "restore", "ablate"], required=True)
    args = ap.parse_args()

    data_start, tensors = parse_gguf_tensors(args.gguf)
    targets = []
    for name, (dims, ttype, offset) in sorted(tensors.items()):
        if name.startswith("blk.") and name.endswith(WRITE_SUFFIXES):
            assert ttype == 2, f"Expected Q4_0 (2), got {ttype} for {name}"
            layer = int(name.split(".")[1])
            n_cols, n_rows = int(dims[0]), int(dims[1])  # ne0=in_dim, ne1=D=2048
            n_bytes = (n_rows * n_cols // 32) * 18
            targets.append((layer, name, n_rows, n_cols, data_start + offset, n_bytes))

    print(f"Found {len(targets)} write-to-residual Q4_0 tensors (total {sum(x[5] for x in targets)/1e6:.1f} MB)")

    if args.action == "backup":
        with open(args.gguf, "rb") as fg, open(args.backup, "wb") as fb:
            for _, name, _, _, file_off, n_bytes in targets:
                fg.seek(file_off)
                fb.write(fg.read(n_bytes))
        print(f"Backed up to {args.backup}")
        return

    if args.action == "restore":
        with open(args.backup, "rb") as fb, open(args.gguf, "r+b") as fg:
            for _, name, _, _, file_off, n_bytes in targets:
                fg.seek(file_off)
                fg.write(fb.read(n_bytes))
        print(f"Restored {len(targets)} tensors from {args.backup}")
        return

    if args.action == "ablate":
        assert args.directions and args.plan
        U_all = torch.load(args.directions, map_location="cpu")[args.plan].float().numpy()  # [40, 2, 2048]
        # Always read clean weights from backup, apply ablation, write to working GGUF!
        n_mod = 0
        max_rel_diff = 0.0
        with open(args.backup, "rb") as fb, open(args.gguf, "r+b") as fg:
            for layer, name, n_rows, n_cols, file_off, n_bytes in targets:
                raw = fb.read(n_bytes)
                U_l = U_all[layer]
                rows = [U_l[i] for i in range(U_l.shape[0]) if np.linalg.norm(U_l[i]) > 1e-6]
                if not rows:
                    # Restore clean bytes for unablated layers
                    fg.seek(file_off)
                    fg.write(raw)
                    continue
                Umat = np.stack(rows, axis=0)  # [k, 2048]
                W = dequant_q4_0(raw, n_rows, n_cols)  # [2048, n_cols]
                # W <- W - alpha * U^T (U W)
                delta = args.alpha * (Umat.T @ (Umat @ W))
                W_new = W - delta
                rel = float(np.linalg.norm(delta) / (np.linalg.norm(W) + 1e-9))
                if rel > max_rel_diff:
                    max_rel_diff = rel
                raw_new = quant_q4_0(W_new)
                assert len(raw_new) == n_bytes
                fg.seek(file_off)
                fg.write(raw_new)
                n_mod += 1
        print(f"Ablated plan={args.plan} alpha={args.alpha}: modified {n_mod}/{len(targets)} tensors, max_rel_delta={max_rel_diff:.4f}")

if __name__ == "__main__":
    main()
