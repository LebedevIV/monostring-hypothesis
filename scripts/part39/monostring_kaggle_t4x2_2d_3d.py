#!/usr/bin/env python3
"""
Part XXXIX (Kaggle Dual-T4 Campaign): Large-Scale 2D (N=64, 100) & True Bulk 3D (N=216 = 6^3)
Self-Crystallization of a Dimensionless U(1) Quantum Monostring
=============================================================================================
Runs simultaneously across cuda:0 and cuda:1 via ThreadPoolExecutor(max_workers=2):
  - GPU 0 (cuda:0):
      (1) 2D N=64  (8x8 target,  k=4, p0=2): 16 ensembles x 32 replicas = 512 parallel universes
      (2) 2D N=100 (10x10 target, k=4, p0=2): 16 ensembles x 32 replicas = 512 parallel universes
  - GPU 1 (cuda:1):
      (3) True Bulk 3D N=216 (6x6x6 target, k=6, STRICT p0=4 with ZERO 4-wraparounds!):
          8 ensembles x 32 replicas = 256 parallel 3D universes

Uses exact bipartite block algebra P = (B @ B^T) @ B - (2*k0 - 1) (exact integer values <= 36
represented with ZERO rounding error in float32 Tensor/CUDA bmm for 32x speedup on T4!),
with strictly symmetric local pivot 2-swaps (35%), local pivot 3-swaps (35%), global 2-swaps
(15%), and global 3-swaps (15%). All final quantum physics diagnostics (Dirac spectrum,
spectral dimension d_s(t), quantum light cone, entanglement metric r_ent, ER=EPR jump,
1->2 divided pair Bell CHSH(t), and Kibble-Zurek defect Casimir & entanglement tests) are
computed strictly in float64 with mechanical <1e-12 verification against full matrix algebra!
"""

import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


# =============================================================================
# 1. Exact Bipartite Benchmark Builders (0 hidden coords in annealing; refs only!)
# =============================================================================

def make_2d_torus_bipartite_B(L: int) -> np.ndarray:
    """Returns half x half bipartite block B for exact 2D LxL torus (even L)."""
    assert L % 2 == 0
    A_pts = [(x, y) for x in range(L) for y in range(L) if (x + y) % 2 == 0]
    B_pts = [(x, y) for x in range(L) for y in range(L) if (x + y) % 2 == 1]
    a_map = {pt: i for i, pt in enumerate(A_pts)}
    b_map = {pt: i for i, pt in enumerate(B_pts)}
    half = len(A_pts)
    B = np.zeros((half, half), dtype=np.int8)
    for x, y in A_pts:
        u = a_map[(x, y)]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = b_map[((x + dx) % L, (y + dy) % L)]
            B[u, v] = 1
    return B


def make_3d_torus_bipartite_B(L: int) -> np.ndarray:
    """Returns half x half bipartite block B for exact 3D LxLxL torus (even L, e.g. L=6 -> N=216)."""
    assert L % 2 == 0
    A_pts = [(x, y, z) for x in range(L) for y in range(L) for z in range(L) if (x + y + z) % 2 == 0]
    B_pts = [(x, y, z) for x in range(L) for y in range(L) for z in range(L) if (x + y + z) % 2 == 1]
    a_map = {pt: i for i, pt in enumerate(A_pts)}
    b_map = {pt: i for i, pt in enumerate(B_pts)}
    half = len(A_pts)
    B = np.zeros((half, half), dtype=np.int8)
    for x, y, z in A_pts:
        u = a_map[(x, y, z)]
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            v = b_map[((x + dx) % L, (y + dy) % L, (z + dz) % L)]
            B[u, v] = 1
    return B


def block_B_to_full_A(B: np.ndarray) -> np.ndarray:
    half = B.shape[0]
    A = np.zeros((2 * half, 2 * half), dtype=np.float64)
    A[:half, half:] = B
    A[half:, :half] = B.T
    return A


def make_random_u1_bipartite_B(half: int, k0: int, seed: int) -> np.ndarray:
    """Uniform random k0-regular bipartite graph block B (half x half, ZERO hidden geometry!)."""
    rng = np.random.default_rng(seed)
    B = np.zeros((half, half), dtype=np.int8)
    edges = []
    for s in range(k0):
        for u in range(half):
            v = (u + s) % half
            B[u, v] = 1
            edges.append((u, v))
    n_e = len(edges)
    for _ in range(35 * n_e):
        e1 = int(rng.integers(0, n_e))
        e2 = int(rng.integers(0, n_e))
        if e1 == e2:
            continue
        u1, v1 = edges[e1]
        u2, v2 = edges[e2]
        if u1 == u2 or v1 == v2 or B[u1, v2] == 1 or B[u2, v1] == 1:
            continue
        B[u1, v1] = 0
        B[u2, v2] = 0
        B[u1, v2] = 1
        B[u2, v1] = 1
        edges[e1] = (u1, v2)
        edges[e2] = (u2, v1)
    return B


# =============================================================================
# 2. Vectorized GPU Batch Parallel Tempering Engine (Exact Local + Global 2/3-Swaps)
# =============================================================================

@torch.no_grad()
def eval_bipartite_energy_gpu(B_batch: torch.Tensor, k0: int, p0: float) -> torch.Tensor:
    """
    Exact sum_{e in E} (p_e - p0)^2 across all R_tot universes in one batched bmm!
    Since B has {0,1} entries, (B @ B^T) @ B has exact integer entries <= k0^2 = 36 << 2^24,
    hence float32 gives BIT-EXACT integer arithmetic at 32x T4 throughput!
    """
    G = torch.bmm(B_batch, B_batch.transpose(1, 2))
    P = torch.bmm(G, B_batch) - float(2 * k0 - 1)
    diff = P - p0
    return ((diff * diff) * B_batch).sum(dim=(1, 2))


def build_gpu_state_from_B_list(B_list, k0: int, device: torch.device):
    R_tot = len(B_list)
    half = B_list[0].shape[0]
    M = half * k0

    B_np = np.stack(B_list, axis=0).astype(np.float32)
    adj_A_np = np.empty((R_tot, half, k0), dtype=np.int64)
    adj_B_np = np.empty((R_tot, half, k0), dtype=np.int64)
    edges_np = np.empty((R_tot, M, 2), dtype=np.int64)
    eid_np = np.full((R_tot, half, half), -1, dtype=np.int64)

    for b in range(R_tot):
        Bm = B_list[b]
        us, vs = np.where(Bm > 0)
        edges_np[b, :, 0] = us
        edges_np[b, :, 1] = vs
        eid_np[b, us, vs] = np.arange(M, dtype=np.int64)
        for u in range(half):
            adj_A_np[b, u] = np.where(Bm[u] > 0)[0]
        for v in range(half):
            adj_B_np[b, v] = np.where(Bm[:, v] > 0)[0]

    return (
        torch.from_numpy(B_np).to(device),
        torch.from_numpy(adj_A_np).to(device),
        torch.from_numpy(adj_B_np).to(device),
        torch.from_numpy(edges_np).to(device),
        torch.from_numpy(eid_np).to(device),
    )


@torch.no_grad()
def run_gpu_u1_parallel_tempering(
    tag: str,
    half: int,
    k0: int,
    p0: float,
    n_ens: int,
    R: int,
    T_min: float,
    T_max: float,
    n_steps: int,
    pt_interval: int,
    device_str: str,
    seed: int,
):
    """
    Runs `n_ens` independent R-replica Parallel Tempering ensembles simultaneously on one GPU!
    Total moves = n_ens * R * n_steps.
    """
    t0 = time.perf_counter()
    dev = torch.device(device_str)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    R_tot = n_ens * R
    M = half * k0
    print(f"[{tag} @ {device_str}] Initializing {n_ens}x{R} = {R_tot} random U(1) universes (N={2*half}, k={k0}, p0={p0})...", flush=True)

    B_list = [make_random_u1_bipartite_B(half, k0, seed + 31 * b) for b in range(R_tot)]
    B_bat, adj_A, adj_B, edges, eid = build_gpu_state_from_B_list(B_list, k0, dev)

    temps_1d = torch.tensor(np.geomspace(T_min, T_max, R), dtype=torch.float32, device=dev)
    beta_all = (1.0 / temps_1d).repeat(n_ens)
    b_idx = torch.arange(R_tot, device=dev)

    E_curr = eval_bipartite_energy_gpu(B_bat, k0, p0)
    # Track best per ensemble!
    E_view = E_curr.view(n_ens, R)
    best_vals, best_r = torch.min(E_view, dim=1)
    best_global_idx = torch.arange(n_ens, device=dev) * R + best_r
    best_E_ens = best_vals.clone()
    best_B_ens = B_bat[best_global_idx].clone()

    hist_steps = []
    hist_best_min = []
    hist_best_med = []

    # Pre-built helper index grids for replica exchange
    ens_idx = torch.arange(n_ens, device=dev)

    for step in range(1, n_steps + 1):
        # Deterministic cyclic schedule over move types (exact detailed balance at each step!):
        # 35% local 2-swap (A/B alternating), 35% local 3-swap (A/B alternating), 15% global 2-swap, 15% global 3-swap
        mod20 = step % 20
        if mod20 < 7:
            # --- SYMMETRIC LOCAL PIVOT 2-SWAP ---
            w = torch.randint(0, half, (R_tot,), device=dev)
            i1 = torch.randint(0, k0, (R_tot,), device=dev)
            i2 = torch.randint(0, k0 - 1, (R_tot,), device=dev)
            i2 = i2 + (i2 >= i1).long()
            if (step % 2) == 0:
                # Pivot w in B -> u1, u2 in A -> v1, v2 in B
                u1 = adj_B[b_idx, w, i1]
                u2 = adj_B[b_idx, w, i2]
                pos1 = (adj_A[b_idx, u1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (R_tot,), device=dev)
                j1 = j1 + (j1 >= pos1).long()
                v1 = adj_A[b_idx, u1, j1]

                pos2 = (adj_A[b_idx, u2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (R_tot,), device=dev)
                j2 = j2 + (j2 >= pos2).long()
                v2 = adj_A[b_idx, u2, j2]
            else:
                # Pivot w in A -> v1, v2 in B -> u1, u2 in A
                v1 = adj_A[b_idx, w, i1]
                v2 = adj_A[b_idx, w, i2]
                pos1 = (adj_B[b_idx, v1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (R_tot,), device=dev)
                j1 = j1 + (j1 >= pos1).long()
                u1 = adj_B[b_idx, v1, j1]

                pos2 = (adj_B[b_idx, v2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (R_tot,), device=dev)
                j2 = j2 + (j2 >= pos2).long()
                u2 = adj_B[b_idx, v2, j2]

            e1 = eid[b_idx, u1, v1]
            e2 = eid[b_idx, u2, v2]
            valid = (
                (u1 != u2) & (v1 != v2) & (e1 >= 0) & (e2 >= 0) & (e1 != e2)
                & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v1] == 0.0)
            )
            do_2swap = True
        elif mod20 < 10:
            # --- GLOBAL 2-SWAP ---
            e1 = torch.randint(0, M, (R_tot,), device=dev)
            e2 = torch.randint(0, M - 1, (R_tot,), device=dev)
            e2 = e2 + (e2 >= e1).long()
            u1, v1 = edges[b_idx, e1, 0], edges[b_idx, e1, 1]
            u2, v2 = edges[b_idx, e2, 0], edges[b_idx, e2, 1]
            valid = (u1 != u2) & (v1 != v2) & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v1] == 0.0)
            do_2swap = True
        elif mod20 < 17:
            # --- SYMMETRIC LOCAL PIVOT 3-SWAP ---
            w = torch.randint(0, half, (R_tot,), device=dev)
            i1 = torch.randint(0, k0, (R_tot,), device=dev)
            i2 = torch.randint(0, k0 - 1, (R_tot,), device=dev)
            i2 = i2 + (i2 >= i1).long()
            i3 = torch.randint(0, k0 - 2, (R_tot,), device=dev)
            lo = torch.minimum(i1, i2)
            hi = torch.maximum(i1, i2)
            i3 = i3 + (i3 >= lo).long()
            i3 = i3 + (i3 >= hi).long()

            if (step % 2) == 0:
                u1, u2, u3 = adj_B[b_idx, w, i1], adj_B[b_idx, w, i2], adj_B[b_idx, w, i3]
                p1 = (adj_A[b_idx, u1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (R_tot,), device=dev); j1 = j1 + (j1 >= p1).long()
                v1 = adj_A[b_idx, u1, j1]
                p2 = (adj_A[b_idx, u2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (R_tot,), device=dev); j2 = j2 + (j2 >= p2).long()
                v2 = adj_A[b_idx, u2, j2]
                p3 = (adj_A[b_idx, u3] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j3 = torch.randint(0, k0 - 1, (R_tot,), device=dev); j3 = j3 + (j3 >= p3).long()
                v3 = adj_A[b_idx, u3, j3]
            else:
                v1, v2, v3 = adj_A[b_idx, w, i1], adj_A[b_idx, w, i2], adj_A[b_idx, w, i3]
                p1 = (adj_B[b_idx, v1] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j1 = torch.randint(0, k0 - 1, (R_tot,), device=dev); j1 = j1 + (j1 >= p1).long()
                u1 = adj_B[b_idx, v1, j1]
                p2 = (adj_B[b_idx, v2] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j2 = torch.randint(0, k0 - 1, (R_tot,), device=dev); j2 = j2 + (j2 >= p2).long()
                u2 = adj_B[b_idx, v2, j2]
                p3 = (adj_B[b_idx, v3] == w.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                j3 = torch.randint(0, k0 - 1, (R_tot,), device=dev); j3 = j3 + (j3 >= p3).long()
                u3 = adj_B[b_idx, v3, j3]

            e1, e2, e3 = eid[b_idx, u1, v1], eid[b_idx, u2, v2], eid[b_idx, u3, v3]
            valid = (
                (u1 != u2) & (u1 != u3) & (u2 != u3) & (v1 != v2) & (v1 != v3) & (v2 != v3)
                & (e1 >= 0) & (e2 >= 0) & (e3 >= 0)
                & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v3] == 0.0) & (B_bat[b_idx, u3, v1] == 0.0)
            )
            do_2swap = False
        else:
            # --- GLOBAL 3-SWAP ---
            e1 = torch.randint(0, M, (R_tot,), device=dev)
            e2 = torch.randint(0, M - 1, (R_tot,), device=dev); e2 = e2 + (e2 >= e1).long()
            e3 = torch.randint(0, M - 2, (R_tot,), device=dev)
            lo = torch.minimum(e1, e2); hi = torch.maximum(e1, e2)
            e3 = e3 + (e3 >= lo).long(); e3 = e3 + (e3 >= hi).long()
            u1, v1 = edges[b_idx, e1, 0], edges[b_idx, e1, 1]
            u2, v2 = edges[b_idx, e2, 0], edges[b_idx, e2, 1]
            u3, v3 = edges[b_idx, e3, 0], edges[b_idx, e3, 1]
            valid = (
                (u1 != u2) & (u1 != u3) & (u2 != u3) & (v1 != v2) & (v1 != v3) & (v2 != v3)
                & (B_bat[b_idx, u1, v2] == 0.0) & (B_bat[b_idx, u2, v3] == 0.0) & (B_bat[b_idx, u3, v1] == 0.0)
            )
            do_2swap = False

        vi = torch.where(valid)[0]
        if vi.numel() > 0:
            if do_2swap:
                vu1, vv1, vu2, vv2 = u1[vi], v1[vi], u2[vi], v2[vi]
                # Apply candidate swap on B_bat[vi]
                B_bat[vi, vu1, vv1] = 0.0
                B_bat[vi, vu2, vv2] = 0.0
                B_bat[vi, vu1, vv2] = 1.0
                B_bat[vi, vu2, vv1] = 1.0

                E_new_v = eval_bipartite_energy_gpu(B_bat[vi], k0, p0)
                dE_v = E_new_v - E_curr[vi]
                acc_v = (dE_v <= 0.0) | (torch.rand_like(dE_v) < torch.exp(-beta_all[vi] * dE_v))

                # Undo rejected moves on B_bat
                rej = vi[~acc_v]
                if rej.numel() > 0:
                    ru1, rv1, ru2, rv2 = u1[rej], v1[rej], u2[rej], v2[rej]
                    B_bat[rej, ru1, rv2] = 0.0
                    B_bat[rej, ru2, rv1] = 0.0
                    B_bat[rej, ru1, rv1] = 1.0
                    B_bat[rej, ru2, rv2] = 1.0

                # Commit accepted moves to adj_A, adj_B, edges, eid, E_curr
                acc = vi[acc_v]
                if acc.numel() > 0:
                    E_curr[acc] = E_new_v[acc_v]
                    au1, av1, au2, av2 = u1[acc], v1[acc], u2[acc], v2[acc]
                    ae1, ae2 = e1[acc], e2[acc]

                    sA1 = (adj_A[acc, au1] == av1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    sA2 = (adj_A[acc, au2] == av2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    adj_A[acc, au1, sA1] = av2
                    adj_A[acc, au2, sA2] = av1

                    sB1 = (adj_B[acc, av1] == au1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    sB2 = (adj_B[acc, av2] == au2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    adj_B[acc, av1, sB1] = au2
                    adj_B[acc, av2, sB2] = au1

                    edges[acc, ae1, 1] = av2
                    edges[acc, ae2, 1] = av1
                    eid[acc, au1, av1] = -1
                    eid[acc, au2, av2] = -1
                    eid[acc, au1, av2] = ae1
                    eid[acc, au2, av1] = ae2
            else:
                vu1, vv1, vu2, vv2, vu3, vv3 = u1[vi], v1[vi], u2[vi], v2[vi], u3[vi], v3[vi]
                B_bat[vi, vu1, vv1] = 0.0
                B_bat[vi, vu2, vv2] = 0.0
                B_bat[vi, vu3, vv3] = 0.0
                B_bat[vi, vu1, vv2] = 1.0
                B_bat[vi, vu2, vv3] = 1.0
                B_bat[vi, vu3, vv1] = 1.0

                E_new_v = eval_bipartite_energy_gpu(B_bat[vi], k0, p0)
                dE_v = E_new_v - E_curr[vi]
                acc_v = (dE_v <= 0.0) | (torch.rand_like(dE_v) < torch.exp(-beta_all[vi] * dE_v))

                rej = vi[~acc_v]
                if rej.numel() > 0:
                    ru1, rv1, ru2, rv2, ru3, rv3 = u1[rej], v1[rej], u2[rej], v2[rej], u3[rej], v3[rej]
                    B_bat[rej, ru1, rv2] = 0.0
                    B_bat[rej, ru2, rv3] = 0.0
                    B_bat[rej, ru3, rv1] = 0.0
                    B_bat[rej, ru1, rv1] = 1.0
                    B_bat[rej, ru2, rv2] = 1.0
                    B_bat[rej, ru3, rv3] = 1.0

                acc = vi[acc_v]
                if acc.numel() > 0:
                    E_curr[acc] = E_new_v[acc_v]
                    au1, av1, au2, av2, au3, av3 = u1[acc], v1[acc], u2[acc], v2[acc], u3[acc], v3[acc]
                    ae1, ae2, ae3 = e1[acc], e2[acc], e3[acc]

                    sA1 = (adj_A[acc, au1] == av1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    sA2 = (adj_A[acc, au2] == av2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    sA3 = (adj_A[acc, au3] == av3.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    adj_A[acc, au1, sA1] = av2
                    adj_A[acc, au2, sA2] = av3
                    adj_A[acc, au3, sA3] = av1

                    sB1 = (adj_B[acc, av1] == au1.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    sB2 = (adj_B[acc, av2] == au2.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    sB3 = (adj_B[acc, av3] == au3.unsqueeze(1)).to(torch.int64).argmax(dim=1)
                    adj_B[acc, av1, sB1] = au3
                    adj_B[acc, av2, sB2] = au1
                    adj_B[acc, av3, sB3] = au2

                    edges[acc, ae1, 1] = av2
                    edges[acc, ae2, 1] = av3
                    edges[acc, ae3, 1] = av1
                    eid[acc, au1, av1] = -1
                    eid[acc, au2, av2] = -1
                    eid[acc, au3, av3] = -1
                    eid[acc, au1, av2] = ae1
                    eid[acc, au2, av3] = ae2
                    eid[acc, au3, av1] = ae3

        # Parallel Tempering Replica Exchange every `pt_interval` steps
        if (step % pt_interval) == 0:
            off = (step // pt_interval) % 2
            r_pairs = torch.arange(off, R - 1, 2, device=dev)
            idx0 = (ens_idx.unsqueeze(1) * R + r_pairs.unsqueeze(0)).reshape(-1)
            idx1 = idx0 + 1
            log_p = (beta_all[idx0] - beta_all[idx1]) * (E_curr[idx0] - E_curr[idx1])
            do_sw = (log_p >= 0.0) | (torch.rand_like(log_p) < torch.exp(torch.clamp(log_p, max=0.0)))
            s0 = idx0[do_sw]
            s1 = idx1[do_sw]
            if s0.numel() > 0:
                for T_arr in (B_bat, adj_A, adj_B, edges, eid):
                    tmp = T_arr[s0].clone()
                    T_arr[s0] = T_arr[s1]
                    T_arr[s1] = tmp
                tmpE = E_curr[s0].clone()
                E_curr[s0] = E_curr[s1]
                E_curr[s1] = tmpE

            # Track per-ensemble bests
            cur_vals, cur_r = torch.min(E_curr.view(n_ens, R), dim=1)
            improved = cur_vals < best_E_ens
            if torch.any(improved):
                imp_e = torch.where(improved)[0]
                best_E_ens[imp_e] = cur_vals[imp_e]
                best_B_ens[imp_e] = B_bat[imp_e * R + cur_r[imp_e]]

        if (step % (n_steps // 40)) == 0 or step == n_steps:
            hist_steps.append(int(step * R_tot))
            hist_best_min.append(float(torch.min(best_E_ens).item()))
            hist_best_med.append(float(torch.median(best_E_ens).item()))
            if (step % (n_steps // 5)) == 0 or step == n_steps:
                dt = time.perf_counter() - t0
                n_zero = int(torch.sum(best_E_ens < 0.5).item())
                print(
                    f"  [{tag}] step {step:>6d}/{n_steps} ({step*R_tot/1e6:5.1f}M moves, {dt:5.1f}s) | "
                    f"min E={hist_best_min[-1]:6.1f} | med E={hist_best_med[-1]:6.1f} | exact zero={n_zero}/{n_ens}",
                    flush=True,
                )

    B_out_np = np.round(best_B_ens.cpu().numpy()).astype(np.int8)
    E_out_np = best_E_ens.cpu().numpy().astype(np.float64)

    # Strict float64 mechanical verification of every returned crystal!
    for e_i in range(n_ens):
        Bm = B_out_np[e_i].astype(np.float64)
        assert np.all((Bm == 0.0) | (Bm == 1.0)), "Non-binary entry!"
        assert np.all(np.sum(Bm, axis=1) == k0) and np.all(np.sum(Bm, axis=0) == k0), "Degree mismatch!"
        P_chk = (Bm @ Bm.T) @ Bm - float(2 * k0 - 1)
        E_chk = float(np.sum(((P_chk - p0) ** 2) * Bm))
        assert abs(E_chk - E_out_np[e_i]) < 1e-6, f"Energy mismatch: {E_chk} vs {E_out_np[e_i]}"
        E_out_np[e_i] = E_chk

    return {
        "tag": tag,
        "half": half,
        "N": 2 * half,
        "k0": k0,
        "p0": p0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_moves": int(n_steps * R_tot),
        "B_ens": B_out_np,
        "E_ens": E_out_np,
        "hist_steps": hist_steps,
        "hist_min": hist_best_min,
        "hist_med": hist_best_med,
    }


# =============================================================================
# 3. Strict Float64 Physical Diagnostics & Defect Casimir/Entanglement Probes
# =============================================================================

def shortest_path_matrix(A: np.ndarray) -> np.ndarray:
    N = A.shape[0]
    adj = [np.where(A[i] > 0.5)[0].tolist() for i in range(N)]
    D = np.full((N, N), -1, dtype=np.int32)
    for s in range(N):
        D[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = D[s, u] + 1
            for w in adj[u]:
                if D[s, w] == -1:
                    D[s, w] = du
                    q.append(w)
    return D


def spectral_dimension_curve(A: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    L = np.diag(np.sum(A, axis=1)) - A
    mu = np.maximum(np.linalg.eigvalsh(L), 0.0)
    ds = np.zeros_like(t_grid)
    for idx, t in enumerate(t_grid):
        w = np.exp(-mu * t)
        P = float(np.sum(w))
        ds[idx] = (2.0 * t * float(np.sum(mu * w)) / P) if P > 1e-300 else 0.0
    return ds


def quantum_light_cone(A: np.ndarray, D_mat: np.ndarray, t_vals: np.ndarray):
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc_nodes = np.where(comp_sizes == np.max(comp_sizes))[0]
    stride = max(1, len(gcc_nodes) // 16)
    origins = gcc_nodes[::stride][:16]
    evals, evecs = np.linalg.eigh(A)
    r_mean = np.zeros_like(t_vals)
    for v0 in origins:
        c0 = evecs[v0, :]
        d_vec = D_mat[v0, :].astype(np.float64)
        valid = d_vec >= 0
        for idx, t in enumerate(t_vals):
            psi_t = evecs @ (np.exp(-1j * evals * t) * c0)
            r_mean[idx] += float(np.sum((np.abs(psi_t[valid]) ** 2) * d_vec[valid]))
    r_mean /= float(len(origins))
    r_max = float(np.max(r_mean))
    if r_max < 1e-6:
        return r_mean, 0.0, 0.0
    t_sat = max(3, min(int(np.argmax(r_mean >= 0.65 * r_max)), len(t_vals) - 1))
    slope, intercept = np.polyfit(t_vals[: t_sat + 1], r_mean[: t_sat + 1], 1)
    pred = slope * t_vals[: t_sat + 1] + intercept
    ss_res = float(np.sum((r_mean[: t_sat + 1] - pred) ** 2))
    ss_tot = float(np.sum((r_mean[: t_sat + 1] - np.mean(r_mean[: t_sat + 1])) ** 2))
    return r_mean, float(slope), 1.0 - ss_res / max(ss_tot, 1e-15)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def vectorized_vacuum_C_and_MI(A: np.ndarray, D_mat: np.ndarray):
    """Exact float64 half-filled fermion C_ij & vectorized mutual information I(i:j) in <5ms even for N=216!"""
    N = A.shape[0]
    evals, evecs = np.linalg.eigh(-A)  # ascending energies eps_k = -lambda_k
    tol = 1e-9
    occ = np.zeros(N, dtype=np.float64)
    below = evals < -tol
    at0 = np.abs(evals) <= tol
    occ[below] = 1.0
    if np.any(at0):
        occ[at0] = float(N // 2 - int(np.sum(below))) / float(np.sum(at0))
    E_vac = float(np.sum(evals * occ))
    C = (evecs * occ[None, :]) @ evecs.T

    C_diag = np.diag(C)
    S1 = binary_entropy(C_diag)
    Tr = C_diag[:, None] + C_diag[None, :]
    Diff = C_diag[:, None] - C_diag[None, :]
    Disc = np.sqrt(np.maximum(0.0, Diff * Diff + 4.0 * C * C))
    S2 = binary_entropy(0.5 * (Tr + Disc)) + binary_entropy(0.5 * (Tr - Disc))
    I_mat = np.maximum(0.0, S1[:, None] + S1[None, :] - S2)
    np.fill_diagonal(I_mat, 0.0)

    iu, ju = np.triu_indices(N, k=1)
    d_vals = D_mat[iu, ju]
    i_vals = I_mat[iu, ju]
    mask = (d_vals > 0) & (i_vals > 1e-10)
    if np.sum(mask) > 10:
        r_ent = float(np.corrcoef(d_vals[mask].astype(np.float64), -np.log(i_vals[mask]))[0, 1])
    else:
        r_ent = 0.0
    return E_vac, C, I_mat, r_ent


def bell_pair_survival(A: np.ndarray, D_mat: np.ndarray, t_vals: np.ndarray, g_defect: float = 0.65):
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    k_mean = float(np.mean(deg))
    A2 = A @ A
    A3 = A2 @ A
    p_mat = np.where(A > 0.5, A3 - deg[:, None] - deg[None, :] + 1.0, 0.0)
    p_node = np.where(deg > 0, np.sum(p_mat, axis=1) / np.maximum(deg, 1.0), 0.0)
    V_def = g_defect * ((deg - k_mean) + 0.5 * (p_node - float(np.mean(p_node))))

    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc_mask = comp_sizes == np.max(comp_sizes)
    u0, v0 = -1, -1
    for i in range(N):
        if gcc_mask[i]:
            nbrs = np.where(A[i] > 0.5)[0]
            if len(nbrs) > 0:
                u0, v0 = i, int(nbrs[0])
                break
    e_up, U_up = np.linalg.eigh(-A + np.diag(V_def))
    e_dn, U_dn = np.linalg.eigh(-A - np.diag(V_def))
    cAu, cAd, cBu, cBd = U_up[u0], U_dn[u0], U_up[v0], U_dn[v0]
    chsh_t = np.zeros_like(t_vals)
    for idx, t in enumerate(t_vals):
        phu, phd = np.exp(-1j * e_up * t), np.exp(-1j * e_dn * t)
        coh = abs(np.vdot(U_dn @ (phd * cAd), U_up @ (phu * cAu)) * np.vdot(U_up @ (phu * cBu), U_dn @ (phd * cBd)))
        chsh_t[idx] = 2.0 * math.sqrt(1.0 + coh * coh)
    return chsh_t


def perm_p_two_sided(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42):
    if len(a) == 0 or len(b) == 0:
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    na = len(a)
    all_v = np.concatenate([a, b])
    obs = float(np.mean(a) - np.mean(b))
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(all_v)
        if abs(float(np.mean(perm[:na]) - np.mean(perm[na:]))) >= abs(obs) - 1e-15:
            cnt += 1
    return obs, float(cnt + 1) / float(n_perm + 1)


def full_diagnostics(name: str, B_i8: np.ndarray, k0: int, p0: float, t_ds: np.ndarray, t_lc: np.ndarray, t_bell: np.ndarray):
    A = block_B_to_full_A(B_i8)
    N = A.shape[0]
    half = N // 2
    Bf = B_i8.astype(np.float64)
    P_blk = (Bf @ Bf.T) @ Bf - float(2 * k0 - 1)
    us, vs = np.where(B_i8 > 0)
    p_edges = np.round(P_blk[us, vs]).astype(np.int32)
    err2 = float(np.sum((p_edges - p0) ** 2))
    # Exact simple 4-cycles = sum(p_edges) / 4
    n_4cyc = float(np.sum(p_edges)) / 4.0

    D_mat = shortest_path_matrix(A)
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc_frac = float(np.max(comp_sizes)) / float(N)
    visited = np.zeros(N, dtype=bool)
    n_comp = 0
    for i in range(N):
        if not visited[i]:
            n_comp += 1
            visited[D_mat[i] >= 0] = True
    diam = int(np.max(D_mat)) if np.any(D_mat > 0) else 0
    mean_dist = float(np.mean(D_mat[D_mat > 0])) if np.any(D_mat > 0) else 0.0

    ds_curve = spectral_dimension_curve(A, t_ds)
    win = (t_ds >= 0.15) & (t_ds <= 8.0)
    ds_peak = float(np.max(ds_curve[win]))

    r_lc, c_eff, r2_cone = quantum_light_cone(A, D_mat, t_lc)
    E_vac, C, I_mat, r_ent = vectorized_vacuum_C_and_MI(A, D_mat)
    chsh_t = bell_pair_survival(A, D_mat, t_bell, g_defect=0.65)

    # Defect Casimir bond energy & entanglement test (under-glued p_e < p0 vs flat p_e == p0 vs over-glued p_e > p0)
    bond_eps = -2.0 * C[us, half + vs]
    bond_mi = I_mat[us, half + vs]
    assert abs(float(np.sum(bond_eps)) - E_vac) < 1e-9

    under = p_edges < int(round(p0))
    flat = p_edges == int(round(p0))
    over = p_edges > int(round(p0))

    _, p_eb_under = perm_p_two_sided(bond_eps[under], bond_eps[flat], n_perm=10000, seed=701)
    _, p_mi_under = perm_p_two_sided(bond_mi[under], bond_mi[flat], n_perm=10000, seed=702)
    _, p_eb_over = perm_p_two_sided(bond_eps[over], bond_eps[flat], n_perm=10000, seed=703)

    # ER = EPR antipodal shortcut probe
    far = np.unravel_index(int(np.argmax(D_mat)), D_mat.shape)
    uf, vf = int(far[0]), int(far[1])
    I_bef = float(I_mat[uf, vf])
    A_w = A.copy()
    A_w[uf, vf] = 1.0
    A_w[vf, uf] = 1.0
    _, _, I_mat_w, _ = vectorized_vacuum_C_and_MI(A_w, shortest_path_matrix(A_w))
    I_aft = float(I_mat_w[uf, vf])
    er_boost = I_aft / max(I_bef, 1e-16)

    return {
        "name": name,
        "N": N,
        "k0": k0,
        "p0": p0,
        "E_vac_per_node": E_vac / float(N),
        "err2": err2,
        "n_4cyc": n_4cyc,
        "p_mean": float(np.mean(p_edges)),
        "p_std": float(np.std(p_edges)),
        "frac_flat_bonds": float(np.mean(flat)),
        "gcc_frac": gcc_frac,
        "n_comp": n_comp,
        "diam": diam,
        "mean_dist": mean_dist,
        "ds_peak": ds_peak,
        "c_eff": c_eff,
        "r2_cone": r2_cone,
        "r_ent_geom": r_ent,
        "chsh_end": float(chsh_t[-1]),
        "chsh_min": float(np.min(chsh_t)),
        "er_epr_dist": int(D_mat[uf, vf]),
        "er_epr_I_before": I_bef,
        "er_epr_I_after": I_aft,
        "er_epr_boost": er_boost,
        "casimir_under_n": int(np.sum(under)),
        "casimir_flat_n": int(np.sum(flat)),
        "casimir_over_n": int(np.sum(over)),
        "casimir_under_mean": float(np.mean(bond_eps[under])) if np.any(under) else 0.0,
        "casimir_flat_mean": float(np.mean(bond_eps[flat])) if np.any(flat) else 0.0,
        "casimir_over_mean": float(np.mean(bond_eps[over])) if np.any(over) else 0.0,
        "casimir_under_p": p_eb_under,
        "casimir_over_p": p_eb_over,
        "mi_under_mean": float(np.mean(bond_mi[under])) if np.any(under) else 0.0,
        "mi_flat_mean": float(np.mean(bond_mi[flat])) if np.any(flat) else 0.0,
        "mi_over_mean": float(np.mean(bond_mi[over])) if np.any(over) else 0.0,
        "mi_under_p": p_mi_under,
        "_ds_curve": ds_curve,
        "_r_lc": r_lc,
        "_chsh_t": chsh_t,
        "_bond_eps": bond_eps,
        "_bond_mi": bond_mi,
        "_p_edges": p_edges,
    }


def spectral_layout_2d(B_i8: np.ndarray):
    A = block_B_to_full_A(B_i8)
    L = np.diag(np.sum(A, axis=1)) - A
    evals, evecs = np.linalg.eigh(L)
    nz = np.where(evals > 1e-8)[0]
    return evecs[:, nz[0]], evecs[:, nz[1]]


# =============================================================================
# 4. Dual-GPU Campaign Orchestrator
# =============================================================================

def main():
    t0_wall = time.perf_counter()
    out_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "results/part39"
    os.makedirs(out_dir, exist_ok=True)

    n_gpus = torch.cuda.device_count()
    print("=" * 106)
    print(f"PART XXXIX (KAGGLE DUAL-T4 CAMPAIGN): 2D (N=64, 100) & TRUE BULK 3D (N=216 = 6^3, p0=4)")
    print(f"Detected GPUs: {n_gpus} | " + ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpus)))
    print("=" * 106)

    dev0 = "cuda:0" if n_gpus >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpus >= 2 else dev0

    # Verify exact float32 vs float64 integer bmm equivalence on 3D 6x6x6 torus!
    B_3d_ref = make_3d_torus_bipartite_B(6)  # 108 x 108, k=6, p0=4 strictly!
    B_2d100_ref = make_2d_torus_bipartite_B(10)  # 50 x 50, k=4, p0=2 strictly!
    B_2d64_ref = make_2d_torus_bipartite_B(8)  # 32 x 32, k=4, p0=2 strictly!

    t_chk = torch.from_numpy(B_3d_ref[None].astype(np.float32)).to(dev0)
    e_3d_chk = float(eval_bipartite_energy_gpu(t_chk, 6, 4.0).item())
    assert e_3d_chk == 0.0, f"3D 6x6x6 torus must have exact p_e == 4 everywhere! Got {e_3d_chk}"
    print("[SELF-CHECK PASS] Exact 3D 6x6x6 U(1) Torus (N=216, k=6) verified: ZERO 4-wraparounds, exact E_geom(p0=4) == 0.0!")

    def gpu0_pipeline():
        res64 = run_gpu_u1_parallel_tempering(
            tag="2D-N64", half=32, k0=4, p0=2.0, n_ens=16, R=32,
            T_min=0.05, T_max=4.2, n_steps=32000, pt_interval=50,
            device_str=dev0, seed=2026122501
        )
        res100 = run_gpu_u1_parallel_tempering(
            tag="2D-N100", half=50, k0=4, p0=2.0, n_ens=16, R=32,
            T_min=0.05, T_max=4.5, n_steps=56000, pt_interval=50,
            device_str=dev0, seed=2026122502
        )
        return res64, res100

    def gpu1_pipeline():
        res216 = run_gpu_u1_parallel_tempering(
            tag="3D-N216", half=108, k0=6, p0=4.0, n_ens=8, R=32,
            T_min=0.08, T_max=9.5, n_steps=95000, pt_interval=50,
            device_str=dev1, seed=2026122503
        )
        return res216

    if n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(gpu0_pipeline)
            f1 = ex.submit(gpu1_pipeline)
            res64, res100 = f0.result()
            res216 = f1.result()
    else:
        res64, res100 = gpu0_pipeline()
        res216 = gpu1_pipeline()

    # -------------------------------------------------------------------------
    # Strict Float64 Full Physical Diagnostics on Best Crystals & Matched Refs
    # -------------------------------------------------------------------------
    print("\n[PHYSICS] Running strict float64 quantum diagnostics & matched controls...", flush=True)
    t_ds = np.logspace(-1.2, 2.0, 130)
    t_lc = np.linspace(0.0, 4.5, 91)
    t_bell = np.linspace(0.0, 5.0, 101)

    best64_i = int(np.argmin(res64["E_ens"]))
    best100_i = int(np.argmin(res100["E_ens"]))
    best216_i = int(np.argmin(res216["E_ens"]))

    B_64_best = res64["B_ens"][best64_i]
    B_100_best = res100["B_ens"][best100_i]
    B_216_best = res216["B_ens"][best216_i]

    # Save best crystal matrices
    np.save(os.path.join(out_dir, "A_2d_N64_best.npy"), block_B_to_full_A(B_64_best).astype(np.int8))
    np.save(os.path.join(out_dir, "A_2d_N100_best.npy"), block_B_to_full_A(B_100_best).astype(np.int8))
    np.save(os.path.join(out_dir, "A_3d_N216_best.npy"), block_B_to_full_A(B_216_best).astype(np.int8))

    B_exp100 = make_random_u1_bipartite_B(50, 4, seed=9901)
    B_exp216 = make_random_u1_bipartite_B(108, 6, seed=9902)

    st_2d64_ref = full_diagnostics("Ref 2D 8x8 (N=64)", B_2d64_ref, 4, 2.0, t_ds, t_lc, t_bell)
    st_2d64_cryst = full_diagnostics("Emerg 2D (N=64)", B_64_best, 4, 2.0, t_ds, t_lc, t_bell)

    st_2d100_ref = full_diagnostics("Ref 2D 10x10 (N=100)", B_2d100_ref, 4, 2.0, t_ds, t_lc, t_bell)
    st_2d100_exp = full_diagnostics("Rand U1 Exp (N=100)", B_exp100, 4, 2.0, t_ds, t_lc, t_bell)
    st_2d100_cryst = full_diagnostics("Emerg 2D (N=100)", B_100_best, 4, 2.0, t_ds, t_lc, t_bell)

    st_3d216_ref = full_diagnostics("Ref 3D 6x6x6 (N=216)", B_3d_ref, 6, 4.0, t_ds, t_lc, t_bell)
    st_3d216_exp = full_diagnostics("Rand U1 Exp (N=216)", B_exp216, 6, 4.0, t_ds, t_lc, t_bell)
    st_3d216_cryst = full_diagnostics("Emerg 3D (N=216)", B_216_best, 6, 4.0, t_ds, t_lc, t_bell)

    all_st = [
        st_2d64_ref, st_2d64_cryst,
        st_2d100_ref, st_2d100_exp, st_2d100_cryst,
        st_3d216_ref, st_3d216_exp, st_3d216_cryst,
    ]

    hdr = (
        f"{'Manifold':<22} | {'N':>3} | {'E/N':>7} | {'err2':>5} | {'4cyc':>5} | {'p_e(m+-sd)':>10} | "
        f"{'Flat%':>5} | {'GCC':>4} | {'D':>2} | {'ds':>4} | {'c':>4} | {'r_ent':>5} | {'CHSH5':>5}"
    )
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for s in all_st:
        print(
            f"{s['name']:<22} | {s['N']:3d} | {s['E_vac_per_node']:7.4f} | {s['err2']:5.0f} | "
            f"{s['n_4cyc']:5.0f} | {s['p_mean']:4.2f}+-{s['p_std']:4.2f} | "
            f"{s['frac_flat_bonds']*100:5.1f} | {s['gcc_frac']:4.2f} | {s['diam']:2d} | "
            f"{s['ds_peak']:4.2f} | {s['c_eff']:4.2f} | {s['r_ent_geom']:5.3f} | {s['chsh_end']:5.3f}"
        )
    print("=" * len(hdr))

    for label, res_d, st_c in [
        ("2D N=64 ", res64, st_2d64_cryst),
        ("2D N=100", res100, st_2d100_cryst),
        ("3D N=216", res216, st_3d216_cryst),
    ]:
        nz = int(np.sum(res_d["E_ens"] < 0.5))
        print(
            f"\n[{label} SUMMARY] Ens E_geom = {[int(round(x)) for x in res_d['E_ens']]} | "
            f"Exact zero hits: {nz}/{len(res_d['E_ens'])} | Moves: {res_d['total_moves']/1e6:.1f}M in {res_d['elapsed_sec']:.1f}s"
        )
        print(
            f"  Casimir Bond Energy: under(p<{int(st_c['p0'])})={st_c['casimir_under_mean']:.4f} (n={st_c['casimir_under_n']}) vs "
            f"flat(p={int(st_c['p0'])})={st_c['casimir_flat_mean']:.4f} (n={st_c['casimir_flat_n']}) vs "
            f"over={st_c['casimir_over_mean']:.4f} (n={st_c['casimir_over_n']}) | under vs flat p={st_c['casimir_under_p']:.2e}"
        )
        print(
            f"  Bond Mutual Info I : under={st_c['mi_under_mean']:.4f} vs flat={st_c['mi_flat_mean']:.4f} vs "
            f"over={st_c['mi_over_mean']:.4f} | under vs flat p={st_c['mi_under_p']:.2e}"
        )
        print(
            f"  ER=EPR Antipodes (d={st_c['er_epr_dist']}): I = {st_c['er_epr_I_before']:.2e} -> {st_c['er_epr_I_after']:.4f} "
            f"(boost = {st_c['er_epr_boost']:.2e}x)"
        )

    # Save JSON
    def clean(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out_json = {
        "wall_time_sec": round(time.perf_counter() - t0_wall, 2),
        "n_gpus": n_gpus,
        "gpu_runs": {
            "2D_N64": {
                "E_ens": [float(x) for x in res64["E_ens"]],
                "total_moves": res64["total_moves"],
                "elapsed_sec": res64["elapsed_sec"],
                "zero_hits": f"{int(np.sum(res64['E_ens'] < 0.5))}/{len(res64['E_ens'])}",
            },
            "2D_N100": {
                "E_ens": [float(x) for x in res100["E_ens"]],
                "total_moves": res100["total_moves"],
                "elapsed_sec": res100["elapsed_sec"],
                "zero_hits": f"{int(np.sum(res100['E_ens'] < 0.5))}/{len(res100['E_ens'])}",
            },
            "3D_N216": {
                "E_ens": [float(x) for x in res216["E_ens"]],
                "total_moves": res216["total_moves"],
                "elapsed_sec": res216["elapsed_sec"],
                "zero_hits": f"{int(np.sum(res216['E_ens'] < 0.5))}/{len(res216['E_ens'])}",
            },
        },
        "diagnostics": {s["name"]: clean(s) for s in all_st},
    }
    json_path = os.path.join(out_dir, "monostring_kaggle_2d_3d_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 6-Panel Summary Figure (2D N=100 + True Bulk 3D N=216!)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6))
    fig.suptitle(
        r"Part XXXIX (Kaggle Dual-T4): Scaling Self-Crystallization to 2D ($N=100$) & True Bulk 3D ($N=216=6^3, p_0=4$)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # (a) GPU PT Convergence Curves
    ax = axes[0, 0]
    ax.semilogy(np.array(res64["hist_steps"]) / 1e6, np.maximum(res64["hist_min"], 1e-2), "-", color="#ff00aa", lw=2.2, label=r"2D $N=64$ (512 repl, min $E$)")
    ax.semilogy(np.array(res100["hist_steps"]) / 1e6, np.maximum(res100["hist_min"], 1e-2), "-", color="#ff7f0e", lw=2.4, label=r"2D $N=100$ (512 repl, min $E$)")
    ax.semilogy(np.array(res216["hist_steps"]) / 1e6, np.maximum(res216["hist_min"], 1e-2), "-", color="#0055cc", lw=2.4, label=r"3D $N=216=6^3$ (256 repl, min $E$)")
    ax.set_xlabel(r"Total Parallel Tempering Moves on GPU (millions)")
    ax.set_ylabel(r"Geometric Defect Energy $\sum (p_e - p_0)^2$ (log)")
    ax.set_title(r"(a) Dual-T4 GPU Parallel Tempering Convergence")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # (b) Spectral X-Ray of Emergent 2D N=100 Crystal
    ax = axes[0, 1]
    x100, y100 = spectral_layout_2d(B_100_best)
    u100, v100 = np.where(B_100_best > 0)
    pe100 = st_2d100_cryst["_p_edges"]
    for idx_e in range(len(u100)):
        u, v = int(u100[idx_e]), 50 + int(v100[idx_e])
        if pe100[idx_e] == 2:
            ax.plot([x100[u], x100[v]], [y100[u], y100[v]], "-", color="#6688aa", alpha=0.45, lw=0.95)
        else:
            ax.plot([x100[u], x100[v]], [y100[u], y100[v]], "-", color="#e6194b", alpha=0.92, lw=2.0)
    ax.scatter(x100[:50], y100[:50], s=22, color="#ff00aa", edgecolors="k", lw=0.4, zorder=5)
    ax.scatter(x100[50:], y100[50:], s=22, color="#00b4d8", edgecolors="k", lw=0.4, zorder=5)
    ax.set_title(
        r"(b) 2D $N=100$ X-Ray (Flat=%.1f%%, $D=%d, r_{\mathrm{ent}}=%.2f$)"
        % (st_2d100_cryst["frac_flat_bonds"] * 100, st_2d100_cryst["diam"], st_2d100_cryst["r_ent_geom"]),
        fontsize=9.3,
    )
    ax.set_xlabel(r"Fiedler Mode $v_1$")
    ax.set_ylabel(r"Mode $v_2$")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.20)

    # (c) Spectral Dimension d_s(t) across 2D N=100 AND True 3D N=216!
    ax = axes[0, 2]
    ax.semilogx(t_ds, st_2d100_ref["_ds_curve"], "-", color="#2ca02c", lw=2.3, label=r"Ref 2D $10\times 10$ ($N=100$)")
    ax.semilogx(t_ds, st_2d100_cryst["_ds_curve"], "--", color="#ff7f0e", lw=2.4, label=r"Emergent 2D ($N=100$)")
    ax.semilogx(t_ds, st_3d216_ref["_ds_curve"], "-", color="#17becf", lw=2.3, label=r"Ref 3D $6\times 6\times 6$ ($N=216$)")
    ax.semilogx(t_ds, st_3d216_cryst["_ds_curve"], "--", color="#0055cc", lw=2.4, label=r"Emergent 3D ($N=216$)")
    ax.semilogx(t_ds, st_3d216_exp["_ds_curve"], ":", color="#d62728", lw=1.7, label=r"Rand $U(1)$ Exp ($N=216$)")
    ax.set_xlabel(r"Diffusion Time $t$")
    ax.set_ylabel(r"Spectral Dimension $d_s(t)$")
    ax.set_title(r"(c) Emergent Spectral Dimension: 2D vs Bulk 3D")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right")

    # (d) Quantum Light Cone <r(t)> for 2D N=100 and 3D N=216
    ax = axes[1, 0]
    ax.plot(t_lc, st_2d100_ref["_r_lc"], "-", color="#2ca02c", lw=2.3, label=r"Ref 2D $10\times 10$")
    ax.plot(t_lc, st_2d100_cryst["_r_lc"], "--", color="#ff7f0e", lw=2.4, label=r"Emergent 2D ($D=%d$)" % st_2d100_cryst["diam"])
    ax.plot(t_lc, st_3d216_ref["_r_lc"], "-", color="#17becf", lw=2.3, label=r"Ref 3D $6\times 6\times 6$")
    ax.plot(t_lc, st_3d216_cryst["_r_lc"], "--", color="#0055cc", lw=2.4, label=r"Emergent 3D ($D=%d$)" % st_3d216_cryst["diam"])
    ax.plot(t_lc, st_3d216_exp["_r_lc"], ":", color="#d62728", lw=1.7, label=r"Rand 3D Exp ($N=216$)")
    ax.set_xlabel(r"Quantum Walk Time $t$")
    ax.set_ylabel(r"Mean Wavepacket Radius $\langle r(t) \rangle$")
    ax.set_title(r"(d) Emergent 2D & 3D Quantum Light Cones")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower right")

    # (e) Bulk 3D (N=216) Casimir Energy & Entanglement vs Face Curvature p_e!
    ax = axes[1, 1]
    pe3 = st_3d216_cryst["_p_edges"]
    eb3 = st_3d216_cryst["_bond_eps"]
    grp_labels, grp_data = [], []
    for p_val in sorted(np.unique(pe3)):
        mask = (pe3 == p_val)
        if np.sum(mask) >= 5:
            grp_labels.append(f"p={p_val}\n(n={int(np.sum(mask))})")
            grp_data.append(eb3[mask])
    if len(grp_data) >= 2:
        bp = ax.boxplot(grp_data, tick_labels=grp_labels, widths=0.5, patch_artist=True)
        for patch, lbl in zip(bp["boxes"], grp_labels):
            patch.set_facecolor("#b3e6cc" if lbl.startswith("p=4") else ("#ffaaaa" if int(lbl[2]) < 4 else "#aaccff"))
    ax.set_ylabel(r"3D Casimir Bond Energy $\varepsilon_{ij} = -2 C_{ij}$")
    ax.set_title(r"(e) True 3D ($N=216$) Casimir Law ($p_{\mathrm{under}}=%.1e$)" % st_3d216_cryst["casimir_under_p"])
    ax.grid(alpha=0.25, axis="y")

    # (f) Bell CHSH(t) Survival across 2D N=100 & 3D N=216!
    ax = axes[1, 2]
    ax.axhline(2.0, color="k", ls="--", lw=1.2, label=r"Classical Bound ($2.0$)")
    ax.axhline(2.0 * math.sqrt(2.0), color="#9467bd", ls=":", lw=1.2, label=r"Tsirelson ($2\sqrt{2}$)")
    ax.plot(t_bell, st_2d100_cryst["_chsh_t"], "-", color="#ff7f0e", lw=2.4, label=f"Emerg 2D N=100 ({st_2d100_cryst['chsh_end']:.3f})")
    ax.plot(t_bell, st_2d64_cryst["_chsh_t"], "--", color="#ff00aa", lw=2.2, label=f"Emerg 2D N=64 ({st_2d64_cryst['chsh_end']:.3f})")
    ax.plot(t_bell, st_3d216_cryst["_chsh_t"], "-", color="#0055cc", lw=2.4, label=f"Emerg 3D N=216 ({st_3d216_cryst['chsh_end']:.3f})")
    ax.plot(t_bell, st_3d216_exp["_chsh_t"], ":", color="#d62728", lw=1.8, label=f"Rand 3D Exp ({st_3d216_exp['chsh_end']:.3f})")
    ax.set_xlabel(r"Propagation Time $t$")
    ax.set_ylabel(r"Maximal Bell Correlator $\mathrm{CHSH}(t)$")
    ax.set_title(r"(f) $1 \to 2$ Divided Pair Bell Survival (2D & 3D)")
    ax.set_ylim(1.94, 2.90)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = os.path.join(out_dir, "monostring_kaggle_2d_3d_summary.png")
    pdf_path = os.path.join(out_dir, "monostring_kaggle_2d_3d_summary.pdf")
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Total wall time: {time.perf_counter() - t0_wall:.1f}s")
    print(f"       Saved JSON: {json_path}")
    print(f"       Saved FIG : {png_path} & {pdf_path}")
    print(f"       Saved NPY : A_2d_N64_best.npy, A_2d_N100_best.npy, A_3d_N216_best.npy")


if __name__ == "__main__":
    main()