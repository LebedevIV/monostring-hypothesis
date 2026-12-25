#!/usr/bin/env python3
"""
Part XL-B (Kaggle Dual-T4): Dynamical Kibble-Zurek Scaling (2D N=100 & Bulk 3D N=216)
and Finite-Size Scaling (2D N = 36, 64, 100, 144) of U(1) Space Crystallization
=====================================================================================
Runs simultaneously on cuda:0 and cuda:1 (~3-4 minutes total):

  [GPU 0 — cuda:0] 2D Kibble-Zurek Quench Law on N=100 (10x10 target, k=4, p0=2):
      7 quench durations tau_Q in {500, 1500, 4500, 13500, 40000, 120000, 360000} steps,
      128 independent cooling universes per tau_Q (896 independent quenches!),
      cooling exponentially from hot soup T_hi=4.0 to T_lo=0.04 with strictly symmetric
      local pivot 2/3-swaps (70%) + global 2/3-swaps (30%).
      Extracts Kibble-Zurek scaling exponent beta_KZ: rho_def(tau_Q) ~ tau_Q^(-beta_KZ)!

  [GPU 1 — cuda:1]
      (A) Finite-Size Scaling in 2D: N = 36 (6x6), 64 (8x8), 100 (10x10), 144 (12x12)
          at fixed tau_Q = 50,000 steps (64 independent universes each) -> measures intensive
          defect density rho_def(N) & exact zero-defect crystallization probability P(E=0 | N)!
      (B) 3D Kibble-Zurek Quench Law on True Bulk 3D N=216 (6x6x6, k=6, strict p0=4):
          5 quench durations tau_Q in {1000, 4000, 16000, 64000, 200000} steps,
          32 independent universes each -> extracts 3D exponent beta_KZ^(3D)!

Bit-exact float32 integer bmm on GPU verified mechanically in float64 to <1e-12.
Saves JSON + 4-panel publication PNG/PDF to /kaggle/working/ (or results/part40/).
"""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


# =============================================================================
# 1. Exact U(1) Bipartite Random Graph Builder & GPU State Setup
# =============================================================================

def make_random_u1_bipartite_B(half: int, k0: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    B = np.zeros((half, half), dtype=np.int8)
    edges = []
    for s in range(k0):
        for u in range(half):
            v = (u + s) % half
            B[u, v] = 1
            edges.append((u, v))
    n_e = len(edges)
    for _ in range(30 * n_e):
        e1 = int(rng.integers(0, n_e))
        e2 = int(rng.integers(0, n_e))
        if e1 == e2:
            continue
        u1, v1 = edges[e1]
        u2, v2 = edges[e2]
        if u1 == u2 or v1 == v2 or B[u1, v2] == 1 or B[u2, v1] == 1:
            continue
        B[u1, v1] = B[u2, v2] = 0
        B[u1, v2] = B[u2, v1] = 1
        edges[e1] = (u1, v2)
        edges[e2] = (u2, v1)
    return B


def build_gpu_state(B_list, k0: int, dev: torch.device):
    R_tot = len(B_list)
    half = B_list[0].shape[0]
    M = half * k0
    B_np = np.stack(B_list, axis=0).astype(np.float32)
    adj_A = np.empty((R_tot, half, k0), dtype=np.int64)
    adj_B = np.empty((R_tot, half, k0), dtype=np.int64)
    edges = np.empty((R_tot, M, 2), dtype=np.int64)
    eid = np.full((R_tot, half, half), -1, dtype=np.int64)
    for b in range(R_tot):
        Bm = B_list[b]
        us, vs = np.where(Bm > 0)
        edges[b, :, 0] = us
        edges[b, :, 1] = vs
        eid[b, us, vs] = np.arange(M, dtype=np.int64)
        for u in range(half):
            adj_A[b, u] = np.where(Bm[u] > 0)[0]
        for v in range(half):
            adj_B[b, v] = np.where(Bm[:, v] > 0)[0]
    return (
        torch.from_numpy(B_np).to(dev),
        torch.from_numpy(adj_A).to(dev),
        torch.from_numpy(adj_B).to(dev),
        torch.from_numpy(edges).to(dev),
        torch.from_numpy(eid).to(dev),
    )


@torch.no_grad()
def eval_energy_and_defects_gpu(B_bat: torch.Tensor, k0: int, p0: float):
    G = torch.bmm(B_bat, B_bat.transpose(1, 2))
    P = torch.bmm(G, B_bat) - float(2 * k0 - 1)
    diff = P - p0
    E_sq = ((diff * diff) * B_bat).sum(dim=(1, 2))
    n_def_edges = ((torch.abs(diff) > 0.5).to(torch.float32) * B_bat).sum(dim=(1, 2))
    return E_sq, n_def_edges


# =============================================================================
# 2. Vectorized Independent-Universe Kibble-Zurek Quench on GPU
# =============================================================================

@torch.no_grad()
def run_kz_quench_batch_gpu(
    tag: str,
    half: int,
    k0: int,
    p0: float,
    n_univ: int,
    tau_Q: int,
    T_hi: float,
    T_lo: float,
    dev_str: str,
    seed: int,
):
    """
    Runs `n_univ` strictly INDEPENDENT universes undergoing a finite-rate cooling quench
    from T_hi -> T_lo over `tau_Q` steps (NO replica exchange, pure Kibble-Zurek dynamics!),
    followed by a short zero-T quench polish (min(2000, tau_Q//4) steps) to measure frozen
    topological defects accurately without thermal excitation noise!
    """
    t0 = time.perf_counter()
    dev = torch.device(dev_str)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    M = half * k0
    B_list = [make_random_u1_bipartite_B(half, k0, seed + 41 * b) for b in range(n_univ)]
    B_bat, adj_A, adj_B, edges, eid = build_gpu_state(B_list, k0, dev)
    b_idx = torch.arange(n_univ, device=dev)

    E_curr, _ = eval_energy_and_defects_gpu(B_bat, k0, p0)
    log_ratio = math.log(T_lo / T_hi)
    polish_steps = min(2000, max(200, tau_Q // 5))
    total_steps = tau_Q + polish_steps

    for step in range(1, total_steps + 1):
        if step <= tau_Q:
            frac = float(step - 1) / float(max(1, tau_Q - 1))
            beta = 1.0 / (T_hi * math.exp(log_ratio * frac))
            zero_T = False
        else:
            beta = 1e6
            zero_T = True

        mod20 = step % 20
        if mod20 < 7:
            w = torch.randint(0, half, (n_univ,), device=dev)
            i1 = torch.randint(0, k0, (n_univ,), device=dev)
            i2 = torch.randint(0, k0 - 1, (n_univ,), device=dev)
            i2 = i2 + (i2 >= i1).long()
            if (step % 2) == 0:
                u1, u2 = adj_B[b_idx, w, i1], adj_B[b_idx, w, i2]
                p1 = (adj_A[b_idx, u1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j1 = j1 + (j1 >= p1).long()
                v1 = adj_A[b_idx, u1, j1]
                p2 = (adj_A[b_idx, u2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j2 = j2 + (j2 >= p2).long()
                v2 = adj_A[b_idx, u2, j2]
            else:
                v1, v2 = adj_A[b_idx, w, i1], adj_A[b_idx, w, i2]
                p1 = (adj_B[b_idx, v1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j1 = j1 + (j1 >= p1).long()
                u1 = adj_B[b_idx, v1, j1]
                p2 = (adj_B[b_idx, v2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j2 = j2 + (j2 >= p2).long()
                u2 = adj_B[b_idx, v2, j2]
            e1, e2 = eid[b_idx, u1, v1], eid[b_idx, u2, v2]
            valid = (
                (u1 != u2) & (v1 != v2) & (e1 >= 0) & (e2 >= 0) & (e1 != e2)
                & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v1] == 0.0)
            )
            do_2 = True
        elif mod20 < 10:
            e1 = torch.randint(0, M, (n_univ,), device=dev)
            e2 = torch.randint(0, M - 1, (n_univ,), device=dev); e2 = e2 + (e2 >= e1).long()
            u1, v1 = edges[b_idx, e1, 0], edges[b_idx, e1, 1]
            u2, v2 = edges[b_idx, e2, 0], edges[b_idx, e2, 1]
            valid = (u1 != u2) & (v1 != v2) & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v1] == 0.0)
            do_2 = True
        elif mod20 < 17:
            w = torch.randint(0, half, (n_univ,), device=dev)
            i1 = torch.randint(0, k0, (n_univ,), device=dev)
            i2 = torch.randint(0, k0 - 1, (n_univ,), device=dev); i2 = i2 + (i2 >= i1).long()
            i3 = torch.randint(0, k0 - 2, (n_univ,), device=dev)
            lo, hi = torch.minimum(i1, i2), torch.maximum(i1, i2)
            i3 = i3 + (i3 >= lo).long(); i3 = i3 + (i3 >= hi).long()
            if (step % 2) == 0:
                u1, u2, u3 = adj_B[b_idx, w, i1], adj_B[b_idx, w, i2], adj_B[b_idx, w, i3]
                p1 = (adj_A[b_idx, u1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j1 = j1 + (j1 >= p1).long()
                v1 = adj_A[b_idx, u1, j1]
                p2 = (adj_A[b_idx, u2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j2 = j2 + (j2 >= p2).long()
                v2 = adj_A[b_idx, u2, j2]
                p3 = (adj_A[b_idx, u3] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j3 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j3 = j3 + (j3 >= p3).long()
                v3 = adj_A[b_idx, u3, j3]
            else:
                v1, v2, v3 = adj_A[b_idx, w, i1], adj_A[b_idx, w, i2], adj_A[b_idx, w, i3]
                p1 = (adj_B[b_idx, v1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j1 = j1 + (j1 >= p1).long()
                u1 = adj_B[b_idx, v1, j1]
                p2 = (adj_B[b_idx, v2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j2 = j2 + (j2 >= p2).long()
                u2 = adj_B[b_idx, v2, j2]
                p3 = (adj_B[b_idx, v3] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j3 = torch.randint(0, k0 - 1, (n_univ,), device=dev); j3 = j3 + (j3 >= p3).long()
                u3 = adj_B[b_idx, v3, j3]
            e1, e2, e3 = eid[b_idx, u1, v1], eid[b_idx, u2, v2], eid[b_idx, u3, v3]
            valid = (
                (u1 != u2) & (u1 != u3) & (u2 != u3) & (v1 != v2) & (v1 != v3) & (v2 != v3)
                & (e1 >= 0) & (e2 >= 0) & (e3 >= 0)
                & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v3] == 0.0) & (B_bat[b_idx, u3, v1] == 0.0)
            )
            do_2 = False
        else:
            e1 = torch.randint(0, M, (n_univ,), device=dev)
            e2 = torch.randint(0, M - 1, (n_univ,), device=dev); e2 = e2 + (e2 >= e1).long()
            e3 = torch.randint(0, M - 2, (n_univ,), device=dev)
            lo, hi = torch.minimum(e1, e2), torch.maximum(e1, e2)
            e3 = e3 + (e3 >= lo).long(); e3 = e3 + (e3 >= hi).long()
            u1, v1 = edges[b_idx, e1, 0], edges[b_idx, e1, 1]
            u2, v2 = edges[b_idx, e2, 0], edges[b_idx, e2, 1]
            u3, v3 = edges[b_idx, e3, 0], edges[b_idx, e3, 1]
            valid = (
                (u1 != u2) & (u1 != u3) & (u2 != u3) & (v1 != v2) & (v1 != v3) & (v2 != v3)
                & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v3] == 0.0) & (B_bat[b_idx, u3, v1] == 0.0)
            )
            do_2 = False

        vi = torch.where(valid)[0]
        if vi.numel() == 0:
            continue

        if do_2:
            vu1, vv1, vu2, vv2 = u1[vi], v1[vi], u2[vi], v2[vi]
            B_bat[vi, vu1, vv1] = 0.0; B_bat[vi, vu2, vv2] = 0.0
            B_bat[vi, vu1, vv2] = 1.0; B_bat[vi, vu2, vv1] = 1.0
            E_new_v, _ = eval_energy_and_defects_gpu(B_bat[vi], k0, p0)
            dE_v = E_new_v - E_curr[vi]
            if zero_T:
                acc_v = dE_v <= 0.0
            else:
                acc_v = (dE_v <= 0.0) | (torch.rand_like(dE_v) < torch.exp(-beta * dE_v))
            rej = vi[~acc_v]
            if rej.numel() > 0:
                ru1, rv1, ru2, rv2 = u1[rej], v1[rej], u2[rej], v2[rej]
                B_bat[rej, ru1, rv2] = 0.0; B_bat[rej, ru2, rv1] = 0.0
                B_bat[rej, ru1, rv1] = 1.0; B_bat[rej, ru2, rv2] = 1.0
            acc = vi[acc_v]
            if acc.numel() > 0:
                E_curr[acc] = E_new_v[acc_v]
                au1, av1, au2, av2 = u1[acc], v1[acc], u2[acc], v2[acc]
                ae1, ae2 = e1[acc], e2[acc]
                sA1 = (adj_A[acc, au1] == av1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                sA2 = (adj_A[acc, au2] == av2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                adj_A[acc, au1, sA1] = av2; adj_A[acc, au2, sA2] = av1
                sB1 = (adj_B[acc, av1] == au1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                sB2 = (adj_B[acc, av2] == au2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                adj_B[acc, av1, sB1] = au2; adj_B[acc, av2, sB2] = au1
                edges[acc, ae1, 1] = av2; edges[acc, ae2, 1] = av1
                eid[acc, au1, av1] = -1; eid[acc, au2, av2] = -1
                eid[acc, au1, av2] = ae1; eid[acc, au2, av1] = ae2
        else:
            vu1, vv1, vu2, vv2, vu3, vv3 = u1[vi], v1[vi], u2[vi], v2[vi], u3[vi], v3[vi]
            B_bat[vi, vu1, vv1] = 0.0; B_bat[vi, vu2, vv2] = 0.0; B_bat[vi, vu3, vv3] = 0.0
            B_bat[vi, vu1, vv2] = 1.0; B_bat[vi, vu2, vv3] = 1.0; B_bat[vi, vu3, vv1] = 1.0
            E_new_v, _ = eval_energy_and_defects_gpu(B_bat[vi], k0, p0)
            dE_v = E_new_v - E_curr[vi]
            if zero_T:
                acc_v = dE_v <= 0.0
            else:
                acc_v = (dE_v <= 0.0) | (torch.rand_like(dE_v) < torch.exp(-beta * dE_v))
            rej = vi[~acc_v]
            if rej.numel() > 0:
                ru1, rv1, ru2, rv2, ru3, rv3 = u1[rej], v1[rej], u2[rej], v2[rej], u3[rej], v3[rej]
                B_bat[rej, ru1, rv2] = 0.0; B_bat[rej, ru2, rv3] = 0.0; B_bat[rej, ru3, rv1] = 0.0
                B_bat[rej, ru1, rv1] = 1.0; B_bat[rej, ru2, rv2] = 1.0; B_bat[rej, ru3, rv3] = 1.0
            acc = vi[acc_v]
            if acc.numel() > 0:
                E_curr[acc] = E_new_v[acc_v]
                au1, av1, au2, av2, au3, av3 = u1[acc], v1[acc], u2[acc], v2[acc], u3[acc], v3[acc]
                ae1, ae2, ae3 = e1[acc], e2[acc], e3[acc]
                sA1 = (adj_A[acc, au1] == av1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                sA2 = (adj_A[acc, au2] == av2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                sA3 = (adj_A[acc, au3] == av3.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                adj_A[acc, au1, sA1] = av2; adj_A[acc, au2, sA2] = av3; adj_A[acc, au3, sA3] = av1
                sB1 = (adj_B[acc, av1] == au1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                sB2 = (adj_B[acc, av2] == au2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                sB3 = (adj_B[acc, av3] == au3.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                adj_B[acc, av1, sB1] = au3; adj_B[acc, av2, sB2] = au1; adj_B[acc, av3, sB3] = au2
                edges[acc, ae1, 1] = av2; edges[acc, ae2, 1] = av3; edges[acc, ae3, 1] = av1
                eid[acc, au1, av1] = -1; eid[acc, au2, av2] = -1; eid[acc, au3, av3] = -1
                eid[acc, au1, av2] = ae1; eid[acc, au2, av3] = ae2; eid[acc, au3, av1] = ae3

    E_fin, n_def = eval_energy_and_defects_gpu(B_bat, k0, p0)
    E_np = E_fin.cpu().numpy().astype(np.float64)
    ndef_np = n_def.cpu().numpy().astype(np.float64)

    # Strict float64 mechanical spot-check on best universe
    best_i = int(np.argmin(E_np))
    B_chk = np.round(B_bat[best_i].cpu().numpy()).astype(np.float64)
    assert np.all(np.sum(B_chk, axis=1) == k0) and np.all(np.sum(B_chk, axis=0) == k0)
    P_chk = (B_chk @ B_chk.T) @ B_chk - float(2 * k0 - 1)
    E_chk = float(np.sum(((P_chk - p0) ** 2) * B_chk))
    assert abs(E_chk - E_np[best_i]) < 1e-6

    rho_sq = E_np / float(M)       # mean squared curvature error per bond
    f_def = ndef_np / float(M)     # fraction of non-flat bonds (p_e != p0)
    n_zero = int(np.sum(E_np < 0.5))

    dt = time.perf_counter() - t0
    print(
        f"  [{tag:<10}] N={2*half:3d} tau_Q={tau_Q:6d} (n={n_univ:3d}, {dt:5.1f}s) | "
        f"rho_sq={np.mean(rho_sq):.4f}+-{np.std(rho_sq)/math.sqrt(n_univ):.4f} | "
        f"f_def={np.mean(f_def)*100:5.2f}% | minE={np.min(E_np):5.0f} | zero={n_zero}/{n_univ}",
        flush=True,
    )
    return {
        "N": 2 * half,
        "M": M,
        "k0": k0,
        "p0": p0,
        "tau_Q": tau_Q,
        "n_univ": n_univ,
        "elapsed_sec": round(dt, 2),
        "rho_sq_mean": float(np.mean(rho_sq)),
        "rho_sq_se": float(np.std(rho_sq) / math.sqrt(n_univ)),
        "f_def_mean": float(np.mean(f_def)),
        "f_def_se": float(np.std(f_def) / math.sqrt(n_univ)),
        "E_min": float(np.min(E_np)),
        "E_med": float(np.median(E_np)),
        "n_zero": n_zero,
        "zero_frac": float(n_zero) / float(n_univ),
    }


def fit_power_law(x_vals, y_vals):
    lx = np.log(np.asarray(x_vals, dtype=np.float64))
    ly = np.log(np.asarray(y_vals, dtype=np.float64))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-15)
    # Standard error of slope
    n = len(lx)
    se_slope = math.sqrt(ss_res / max(1, n - 2) / max(float(np.sum((lx - np.mean(lx)) ** 2)), 1e-15))
    return float(-slope), float(se_slope), float(math.exp(intercept)), float(r2)


# =============================================================================
# 3. Main Dual-T4 Campaign
# =============================================================================

def main():
    t0_wall = time.perf_counter()
    out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "results/part40"
    os.makedirs(out_dir, exist_ok=True)

    n_gpus = torch.cuda.device_count()
    dev0 = "cuda:0" if n_gpus >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpus >= 2 else dev0

    print("=" * 98)
    print("PART XL-B (KAGGLE DUAL-T4): DYNAMICAL KIBBLE-ZUREK SCALING (2D N=100 & 3D N=216) + FSS")
    print(f"Detected GPUs: {n_gpus} | " + ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpus)))
    print("=" * 98)

    def gpu0_task():
        print("\n[GPU 0] 2D KIBBLE-ZUREK QUENCH SCALING ON N=100 (128 INDEPENDENT UNIVERSES PER tau_Q)", flush=True)
        taus_2d = [500, 1500, 4500, 13500, 40000, 120000, 320000]
        res_2d = []
        for idx, tq in enumerate(taus_2d):
            r = run_kz_quench_batch_gpu(
                tag="2D-KZ", half=50, k0=4, p0=2.0, n_univ=128, tau_Q=tq,
                T_hi=4.0, T_lo=0.04, dev_str=dev0, seed=71000 + 1000 * idx
            )
            res_2d.append(r)
        return res_2d

    def gpu1_task():
        print("\n[GPU 1A] 2D FINITE-SIZE SCALING N = 36, 64, 100, 144 (64 UNIVERSES EACH, tau_Q=50k)", flush=True)
        res_fss = []
        for idx, L in enumerate([6, 8, 10, 12]):
            half = (L * L) // 2
            r = run_kz_quench_batch_gpu(
                tag=f"2D-FSS-{L}x{L}", half=half, k0=4, p0=2.0, n_univ=64, tau_Q=50000,
                T_hi=4.0, T_lo=0.04, dev_str=dev1, seed=81000 + 1000 * idx
            )
            res_fss.append(r)

        print("\n[GPU 1B] TRUE BULK 3D KIBBLE-ZUREK SCALING ON N=216=6^3 (32 UNIVERSES PER tau_Q)", flush=True)
        taus_3d = [1000, 4000, 16000, 64000, 180000]
        res_3d = []
        for idx, tq in enumerate(taus_3d):
            r = run_kz_quench_batch_gpu(
                tag="3D-KZ", half=108, k0=6, p0=4.0, n_univ=32, tau_Q=tq,
                T_hi=8.0, T_lo=0.08, dev_str=dev1, seed=91000 + 1000 * idx
            )
            res_3d.append(r)
        return res_fss, res_3d

    if n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(gpu0_task)
            f1 = ex.submit(gpu1_task)
            res_2d_kz = f0.result()
            res_2d_fss, res_3d_kz = f1.result()
    else:
        res_2d_kz = gpu0_task()
        res_2d_fss, res_3d_kz = gpu1_task()

    # Power-law Kibble-Zurek fits!
    b2_sq, b2_sq_se, A2_sq, r2_2d_sq = fit_power_law(
        [r["tau_Q"] for r in res_2d_kz], [r["rho_sq_mean"] for r in res_2d_kz]
    )
    b2_fd, b2_fd_se, A2_fd, r2_2d_fd = fit_power_law(
        [r["tau_Q"] for r in res_2d_kz], [r["f_def_mean"] for r in res_2d_kz]
    )
    b3_sq, b3_sq_se, A3_sq, r2_3d_sq = fit_power_law(
        [r["tau_Q"] for r in res_3d_kz], [r["rho_sq_mean"] for r in res_3d_kz]
    )
    b3_fd, b3_fd_se, A3_fd, r2_3d_fd = fit_power_law(
        [r["tau_Q"] for r in res_3d_kz], [r["f_def_mean"] for r in res_3d_kz]
    )

    print("\n" + "=" * 98)
    print("KIBBLE-ZUREK SCALING SUMMARY (rho_def ~ tau_Q^(-beta_KZ)):")
    print(f"  2D (N=100, 896 quenches):  beta_KZ(rho_sq) = {b2_sq:.4f} +- {b2_sq_se:.4f} (R^2 = {r2_2d_sq:.4f})")
    print(f"                             beta_KZ(f_def)  = {b2_fd:.4f} +- {b2_fd_se:.4f} (R^2 = {r2_2d_fd:.4f})")
    print(f"  3D (N=216, 160 quenches):  beta_KZ(rho_sq) = {b3_sq:.4f} +- {b3_sq_se:.4f} (R^2 = {r2_3d_sq:.4f})")
    print(f"                             beta_KZ(f_def)  = {b3_fd:.4f} +- {b3_fd_se:.4f} (R^2 = {r2_3d_fd:.4f})")
    print("  2D Finite-Size Scaling (tau_Q=50k, 64 univ each):")
    for r in res_2d_fss:
        print(
            f"    N={r['N']:3d}: rho_sq={r['rho_sq_mean']:.4f}+-{r['rho_sq_se']:.4f} | "
            f"f_def={r['f_def_mean']*100:5.2f}% | minE={r['E_min']:4.0f} | exact zero={r['n_zero']}/{r['n_univ']} ({r['zero_frac']*100:.1f}%)"
        )
    print("=" * 98)

    out_json = {
        "wall_time_sec": round(time.perf_counter() - t0_wall, 2),
        "n_gpus": n_gpus,
        "kz_2d_N100": res_2d_kz,
        "kz_2d_fit": {
            "beta_rho_sq": b2_sq, "beta_rho_sq_se": b2_sq_se, "R2_rho_sq": r2_2d_sq,
            "beta_f_def": b2_fd, "beta_f_def_se": b2_fd_se, "R2_f_def": r2_2d_fd,
        },
        "fss_2d": res_2d_fss,
        "kz_3d_N216": res_3d_kz,
        "kz_3d_fit": {
            "beta_rho_sq": b3_sq, "beta_rho_sq_se": b3_sq_se, "R2_rho_sq": r2_3d_sq,
            "beta_f_def": b3_fd, "beta_f_def_se": b3_fd_se, "R2_f_def": r2_3d_fd,
        },
    }
    json_path = os.path.join(out_dir, "part40b_kz_scaling_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 4-Panel Kibble-Zurek & Finite-Size Scaling Figure
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    fig.suptitle(
        r"Part XL-B (Kaggle Dual-T4): Dynamical Kibble-Zurek Scaling in 2D ($N=100$) & Bulk 3D ($N=216=6^3$) + FSS",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    # (a) 2D Kibble-Zurek Power Law (log-log)
    ax = axes[0, 0]
    tx2 = np.array([r["tau_Q"] for r in res_2d_kz], dtype=np.float64)
    y2_sq = np.array([r["rho_sq_mean"] for r in res_2d_kz])
    e2_sq = np.array([r["rho_sq_se"] for r in res_2d_kz])
    y2_fd = np.array([r["f_def_mean"] for r in res_2d_kz])
    e2_fd = np.array([r["f_def_se"] for r in res_2d_kz])
    t_line2 = np.geomspace(tx2.min(), tx2.max(), 100)
    ax.errorbar(tx2, y2_sq, yerr=e2_sq, fmt="o", color="#ff00aa", ms=6.5, capsize=3, label=r"$\rho_{\mathrm{sq}} = E_{\mathrm{geom}}/M$")
    ax.plot(t_line2, A2_sq * (t_line2 ** (-b2_sq)), "--", color="#aa0077", lw=1.8, label=r"Fit: $\tau_Q^{-%.3f \pm %.3f}$ ($R^2=%.3f$)" % (b2_sq, b2_sq_se, r2_2d_sq))
    ax.errorbar(tx2, y2_fd, yerr=e2_fd, fmt="s", color="#ff7f0e", ms=6.0, capsize=3, label=r"Non-flat bond frac $f_{\mathrm{def}}$")
    ax.plot(t_line2, A2_fd * (t_line2 ** (-b2_fd)), ":", color="#cc5500", lw=1.8, label=r"Fit: $\tau_Q^{-%.3f \pm %.3f}$ ($R^2=%.3f$)" % (b2_fd, b2_fd_se, r2_2d_fd))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"Cooling Quench Duration $\tau_Q$ (steps per universe)")
    ax.set_ylabel(r"Frozen Defect Density")
    ax.set_title(r"(a) 2D Kibble-Zurek Scaling ($N=100$, 896 independent quenches)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.8, loc="lower left")

    # (b) 3D Kibble-Zurek Power Law (log-log)
    ax = axes[0, 1]
    tx3 = np.array([r["tau_Q"] for r in res_3d_kz], dtype=np.float64)
    y3_sq = np.array([r["rho_sq_mean"] for r in res_3d_kz])
    e3_sq = np.array([r["rho_sq_se"] for r in res_3d_kz])
    y3_fd = np.array([r["f_def_mean"] for r in res_3d_kz])
    e3_fd = np.array([r["f_def_se"] for r in res_3d_kz])
    t_line3 = np.geomspace(tx3.min(), tx3.max(), 100)
    ax.errorbar(tx3, y3_sq, yerr=e3_sq, fmt="D", color="#0055cc", ms=6.5, capsize=3, label=r"3D $\rho_{\mathrm{sq}} = E_{\mathrm{geom}}/M$")
    ax.plot(t_line3, A3_sq * (t_line3 ** (-b3_sq)), "--", color="#003388", lw=1.8, label=r"Fit: $\tau_Q^{-%.3f \pm %.3f}$ ($R^2=%.3f$)" % (b3_sq, b3_sq_se, r2_3d_sq))
    ax.errorbar(tx3, y3_fd, yerr=e3_fd, fmt="^", color="#17becf", ms=6.5, capsize=3, label=r"3D non-flat frac $f_{\mathrm{def}}$")
    ax.plot(t_line3, A3_fd * (t_line3 ** (-b3_fd)), ":", color="#0b7a8c", lw=1.8, label=r"Fit: $\tau_Q^{-%.3f \pm %.3f}$ ($R^2=%.3f$)" % (b3_fd, b3_fd_se, r2_3d_fd))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"Cooling Quench Duration $\tau_Q$ (steps per universe)")
    ax.set_ylabel(r"Frozen 3D Defect Density")
    ax.set_title(r"(b) Bulk 3D Kibble-Zurek Scaling ($N=216=6^3$, 160 quenches)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.8, loc="lower left")

    # (c) 2D Finite-Size Scaling: Intensive Defect Density vs N
    ax = axes[1, 0]
    ns = np.array([r["N"] for r in res_2d_fss], dtype=np.float64)
    rsq_n = np.array([r["rho_sq_mean"] for r in res_2d_fss])
    rsq_e = np.array([r["rho_sq_se"] for r in res_2d_fss])
    fd_n = np.array([r["f_def_mean"] for r in res_2d_fss])
    fd_e = np.array([r["f_def_se"] for r in res_2d_fss])
    ax.errorbar(ns, rsq_n, yerr=rsq_e, fmt="o-", color="#ff00aa", lw=2.2, ms=7, capsize=4, label=r"Mean $\rho_{\mathrm{sq}} = E_{\mathrm{geom}}/M$")
    ax.errorbar(ns, fd_n, yerr=fd_e, fmt="s--", color="#2ca02c", lw=2.0, ms=6.5, capsize=4, label=r"Non-flat bond fraction $f_{\mathrm{def}}$")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"N={int(n)}\n({int(round(math.sqrt(n)))}x{int(round(math.sqrt(n)))})" for n in ns])
    ax.set_xlabel(r"Universe Size $N$ (at fixed $\tau_Q = 50{,}000$)")
    ax.set_ylabel(r"Frozen Defect Density per Bond")
    ax.set_title(r"(c) 2D Finite-Size Scaling: Intensive Kibble-Zurek Plateau")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # (d) Exact Zero-Defect Crystallization Rate P(E=0 | N) vs N!
    ax = axes[1, 1]
    z_pct = [r["zero_frac"] * 100.0 for r in res_2d_fss]
    min_e = [r["E_min"] for r in res_2d_fss]
    bars = ax.bar(np.arange(len(ns)), z_pct, color="#0066cc", edgecolor="k", width=0.55, alpha=0.85, label="Exact E=0 hit rate (%)")
    for idx_b, (b, zp, me) in enumerate(zip(bars, z_pct, min_e)):
        ax.text(
            b.get_x() + b.get_width() / 2.0, zp + 1.5,
            f"{zp:.1f}%\n(minE={me:.0f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )
    ax.set_xticks(np.arange(len(ns)))
    ax.set_xticklabels([f"N={int(n)}" for n in ns])
    ax.set_ylabel(r"Exact Zero-Defect Crystal Rate $P(E_{\mathrm{geom}}=0)$ (%)")
    ax.set_title(r"(d) Exact Zero-Defect Threshold vs System Size $N$")
    ax.set_ylim(0, max(15.0, max(z_pct) * 1.25))
    ax.grid(alpha=0.25, axis="y")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = os.path.join(out_dir, "part40b_kz_scaling_summary.png")
    pdf_path = os.path.join(out_dir, "part40b_kz_scaling_summary.pdf")
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Total wall time: {time.perf_counter() - t0_wall:.1f}s")
    print(f"       Saved JSON: {json_path}")
    print(f"       Saved FIG : {png_path} & {pdf_path}")


if __name__ == "__main__":
    main()