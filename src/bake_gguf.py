#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Static GGUF Q4_0 weight baker for Qwen4-35B-A3B using a global or per-layer .safetensors basis.
Experimental legacy in-place editor. Backups lack model identity and integrity metadata.
"""
import os, json, struct, argparse
import numpy as np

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
                l = struct.unpack("<Q", f.read(8))[0]; f.seek(l, 1)
            elif t == 9:
                at, al = struct.unpack("<IQ", f.read(12))
                if at in (0, 1, 7): f.seek(al, 1)
                elif at in (2, 3): f.seek(al * 2, 1)
                elif at in (4, 5, 6): f.seek(al * 4, 1)
                elif at in (10, 11, 12): f.seek(al * 8, 1)
                elif at == 8:
                    for _ in range(al):
                        l = struct.unpack("<Q", f.read(8))[0]; f.seek(l, 1)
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

def load_safetensors(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        out = {}
        for k, meta in hdr.items():
            if k == "__metadata__": continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            out[k] = np.frombuffer(f.read(e - s), dtype=np.float32).reshape(meta["shape"]).copy()
    return out

def dequant_q4_0(raw_bytes, n_rows, n_cols):
    n_blocks = (n_rows * n_cols) // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(n_rows, n_cols)

def quant_q4_0(w):
    blocks = w.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    max_val = blocks[np.arange(blocks.shape[0]), idx]
    d = max_val / -8.0
    id_val = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.floor(blocks * id_val[:, None] + 8.5), 0, 15).astype(np.uint8)
    qs = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    d_fp16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_fp16, qs], axis=1).tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--safetensors", default=None)
    ap.add_argument("--alpha", type=float, default=1.8)
    ap.add_argument("--action", choices=["backup", "restore", "bake"], required=True)
    args = ap.parse_args()

    data_start, tensors = parse_gguf_tensors(args.gguf)
    targets = []
    for name, (dims, ttype, offset) in sorted(tensors.items()):
        if name.startswith("blk.") and name.endswith(WRITE_SUFFIXES):
            assert ttype == 2
            layer = int(name.split(".")[1])
            n_cols, n_rows = int(dims[0]), int(dims[1])
            n_bytes = (n_rows * n_cols // 32) * 18
            targets.append((layer, name, n_rows, n_cols, data_start + offset, n_bytes))

    if not targets:
        raise ValueError("No matching tensors found; refusing to proceed")
    if os.path.realpath(args.gguf) == os.path.realpath(args.backup):
        raise ValueError("Model and backup must be different files")
    file_size = os.path.getsize(args.gguf)
    if any(off < 0 or size <= 0 or off + size > file_size for _, _, _, _, off, size in targets):
        raise ValueError("Tensor extends beyond model file")
    expected_size = sum(x[5] for x in targets)
    if args.action in ("restore", "bake") and os.path.getsize(args.backup) != expected_size:
        raise ValueError("Backup size does not match the selected tensors; no changes made")

    if args.action == "backup":
        if os.path.exists(args.backup):
            print(f"Backup already exists at {args.backup}, skipping overwrite!")
            return
        with open(args.gguf, "rb") as fg, open(args.backup, "wb") as fb:
            for _, _, _, _, file_off, n_bytes in targets:
                fg.seek(file_off)
                fb.write(fg.read(n_bytes))
        print(f"Backed up {len(targets)} tensors ({sum(x[5] for x in targets)/1e6:.1f} MB) to {args.backup}")
        return

    if args.action == "restore":
        with open(args.backup, "rb") as fb, open(args.gguf, "r+b") as fg:
            for _, _, _, _, file_off, n_bytes in targets:
                fg.seek(file_off)
                fg.write(fb.read(n_bytes))
        print(f"Bit-exact restored {len(targets)} tensors from {args.backup}")
        return

    if args.action == "bake":
        st = load_safetensors(args.safetensors)
        n_mod = 0
        with open(args.backup, "rb") as fb, open(args.gguf, "r+b") as fg:
            for layer, name, n_rows, n_cols, file_off, n_bytes in targets:
                raw = fb.read(n_bytes)
                key = f"model.layers.{layer}.self_attn.out_proj.B"
                if key not in st:
                    fg.seek(file_off); fg.write(raw); continue
                B = st[key]  # [2048, k]
                Umat = B.T   # [k, 2048]
                W = dequant_q4_0(raw, n_rows, n_cols)
                W_new = W - args.alpha * (Umat.T @ (Umat @ W))
                raw_new = quant_q4_0(W_new)
                assert len(raw_new) == n_bytes
                fg.seek(file_off)
                fg.write(raw_new)
                n_mod += 1
        print(f"Baked {args.safetensors} (alpha={args.alpha}) into {n_mod}/{len(targets)} Q4_0 tensors in {args.gguf}")

if __name__ == "__main__":
    main()
