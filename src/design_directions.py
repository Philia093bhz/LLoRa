#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json
import numpy as np
import torch

WORK = os.environ.get("FDA_WORK_DIR", "/data/data/com.termux/files/home/qwen4_ablation")
N_LAYERS = 40
D_MODEL = 2048
N_BOOT = 8
SEED = 42

def unit(v):
    return v / (v.norm() + 1e-30)

def orth_to(v, ub):
    return v - (v @ ub) * ub

def make_layer_dirs(ah, ab, rank, use_orth):
    mb = ab.mean(0)
    ub = unit(mb)
    full_raw = ah.mean(0) - mb
    N = ah.shape[0]
    torch.manual_seed(SEED)
    groups = torch.randperm(N).chunk(N_BOOT)
    R = []
    for g in groups:
        rk = ah[g].mean(0) - ab[g].mean(0)
        if use_orth:
            rk = orth_to(rk, ub)
        R.append(unit(rk))
    R = torch.stack(R)  # [N_BOOT, D]
    _, S, Vh = torch.linalg.svd(R, full_matrices=False)
    U = Vh[:rank]
    ref = unit(full_raw if not use_orth else orth_to(full_raw, ub))
    if U[0] @ ref < 0:
        U = -U
    return U, S

def main():
    a_raw = np.fromfile(os.path.join(WORK, "acts_A.bin"), dtype=np.float32)
    b_raw = np.fromfile(os.path.join(WORK, "acts_B.bin"), dtype=np.float32)
    N = a_raw.size // (N_LAYERS * D_MODEL)
    ah = torch.from_numpy(a_raw.reshape(N, N_LAYERS, D_MODEL).copy())
    ab = torch.from_numpy(b_raw.reshape(N, N_LAYERS, D_MODEL).copy())
    print(f"Loaded activations: A={tuple(ah.shape)}, B={tuple(ab.shape)}")

    torch.save({"A": ah, "B": ab}, os.path.join(WORK, "activations.pt"))

    # Inspect per-layer signal strength, cosine to mid-layer, and sigma1/(sigma1+sigma2)
    raw_dirs = []
    orth_dirs = []
    sig_ratios_orth = []
    sep_norms = []
    rel_norms = []

    for l in range(N_LAYERS):
        diff = ah[:, l, :].mean(0) - ab[:, l, :].mean(0)
        base_norm = ab[:, l, :].norm(dim=-1).mean().item()
        sep_norms.append(diff.norm().item())
        rel_norms.append(diff.norm().item() / (base_norm + 1e-9))
        raw_dirs.append(unit(diff))
        U_o, S_o = make_layer_dirs(ah[:, l, :], ab[:, l, :], 2, True)
        orth_dirs.append(U_o[0])
        sig_ratios_orth.append(float(S_o[0] / (S_o[0] + S_o[1] + 1e-9)))

    ref_dir = orth_dirs[N_LAYERS // 2]  # layer 20
    print("\nLayer | rel_sep | cos(L,L20) | cos(L,L-1) | sig1/(sig1+sig2)")
    print("-" * 62)
    for l in range(N_LAYERS):
        c20 = float(orth_dirs[l] @ ref_dir)
        cprev = float(orth_dirs[l] @ orth_dirs[l - 1]) if l > 0 else 0.0
        print(f"  L{l:02d} | {rel_norms[l]:7.4f} |   {c20:7.4f}  |   {cprev:7.4f}  |     {sig_ratios_orth[l]:.3f}")

    # Default scaled window for 40 layers (~25% to ~85%): L10..L34, plus wider L6..L36
    plans = {
        "all_raw_r1":    (1, False, list(range(N_LAYERS))),
        "win_orth_r1":   (1, True,  list(range(10, 35))),
        "win_orth_r2":   (2, True,  list(range(10, 35))),
        "wide_orth_r1":  (1, True,  list(range(6, 37))),
        "wide_orth_r2":  (2, True,  list(range(6, 37))),
        "win_raw_r2":    (2, False, list(range(10, 35))),
    }

    save = {}
    summary = {}
    print("\n=== Candidate Plans ===")
    for name, (rank, use_orth, layers) in plans.items():
        U = torch.zeros(N_LAYERS, 2, D_MODEL)
        ratios = []
        for l in layers:
            Ul, S = make_layer_dirs(ah[:, l, :], ab[:, l, :], rank, use_orth)
            ratios.append(float(S[0] / (S[0] + S[1] + 1e-9)))
            if rank == 1:
                U[l, 0] = Ul[0]
            else:
                U[l] = Ul
        save[name] = U
        mean_r = sum(ratios) / len(ratios)
        summary[name] = {"rank": rank, "use_orth": use_orth, "layers": [layers[0], layers[-1]], "mean_sig_ratio": round(mean_r, 4)}
        print(f"{name:14s} | r={rank} | L{layers[0]:02d}-L{layers[-1]:02d} ({len(layers):2d}L) | mean σ1/(σ1+σ2)={mean_r:.3f}")

    torch.save(save, os.path.join(WORK, "directions.pt"))
    with open(os.path.join(WORK, "direction_stats.json"), "w") as f:
        json.dump({"plans": summary, "rel_norms": rel_norms, "sig_ratios_orth": sig_ratios_orth}, f, indent=2)
    print("\nSaved directions.pt and direction_stats.json")

if __name__ == "__main__":
    main()
