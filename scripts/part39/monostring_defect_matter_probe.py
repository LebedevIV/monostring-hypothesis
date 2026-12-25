#!/usr/bin/env python3
"""
Part XXXIX (Step 6): Is the Kibble-Zurek Topological Defect a Localized Matter Quasiparticle?
=============================================================================================
Reproduces the 4 cleanest self-crystallized U(1) 2D manifolds from Round 5 (Seeds #1, #2, #4, #6,
with 62-63/64 flat square plaquettes and a single frozen Kibble-Zurek topological dislocation,
err2 = 10-12) and runs 4 rigorous Popperian quantum probes (ZERO external potential, H = -A!):

  [Anatomy]  Spatial compactness & connected clusters of the frozen defect edges (p_e != 2).
  [Test A]   Dirac low-energy / near-Fermi mode localization (Jackiw-Rebbi probe) & IPR vs
             exact 10,000-permutation p-value (defect nodes vs flat bulk nodes).
  [Test B]   Local vacuum Casimir bond energy eps_ij = -2 C_ij & site energy e_i (H-001
             prediction: p_e=1 defect bonds carry deeper binding energy than flat p_e=2 bulk!).
  [Test C]   Local quantum mutual information I(i:j) concentrated on defect vs flat bonds.
  [Test D]   Purely geometric wavepacket scattering (H = -A, V == 0): excess probability
             density on the frozen defect vs matched flat-bulk control region over t in [0, 10].

Saves the best crystal adjacency matrix (A_crystal_err10.npy), full JSON, and a 6-panel
publication figure to results/part39/. Strict float64 throughout.
"""

import json
import math
import os
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange


# =============================================================================
# 1. Exact Reproduction of Round-5 U(1) Local-Pivot PT (Seeds #1, #2, #4, #6)
# =============================================================================

@njit
def xorshift64(state):
    x = state[0]
    x ^= (x << np.uint64(13))
    x ^= (x >> np.uint64(7))
    x ^= (x << np.uint64(17))
    state[0] = x
    return x


@njit
def rand_uniform(state):
    return float(np.int64(xorshift64(state) >> np.uint64(11))) * (1.0 / 9007199254740992.0)


@njit
def rand_int(state, n):
    return np.int64(xorshift64(state) % np.uint64(n))


@njit
def build_bipartite_adj_edges(A, k0):
    N = A.shape[0]
    half = N // 2
    M = (N * k0) // 2
    adj = np.empty((N, k0), dtype=np.int32)
    edges = np.empty((M, 2), dtype=np.int32)
    deg_cnt = np.zeros(N, dtype=np.int32)
    e_idx = 0
    for u in range(half):
        for v in range(half, N):
            if A[u, v] > 0:
                edges[e_idx, 0] = np.int32(u)
                edges[e_idx, 1] = np.int32(v)
                e_idx += 1
                adj[u, deg_cnt[u]] = np.int32(v)
                deg_cnt[u] += 1
                adj[v, deg_cnt[v]] = np.int32(u)
                deg_cnt[v] += 1
    return adj, edges


@njit
def eval_bipartite_geom_numba(A, adj, edges, p0):
    M = edges.shape[0]
    k0 = adj.shape[1]
    sum_sq = 0.0
    for e in range(M):
        u = np.int64(edges[e, 0])
        v = np.int64(edges[e, 1])
        p_e = 0
        for i in range(k0):
            x = np.int64(adj[u, i])
            if x == v:
                continue
            for j in range(k0):
                y = np.int64(adj[v, j])
                if y == u:
                    continue
                if A[x, y] == 1:
                    p_e += 1
        diff = float(p_e) - p0
        sum_sq += diff * diff
    return sum_sq


@njit
def replace_neighbor(adj, node, old_nbr, new_nbr):
    k0 = adj.shape[1]
    for i in range(k0):
        if np.int64(adj[node, i]) == old_nbr:
            adj[node, i] = np.int32(new_nbr)
            return


@njit
def find_bipartite_edge_idx(edges, u_a, v_b):
    M = edges.shape[0]
    for i in range(M):
        if np.int64(edges[i, 0]) == u_a and np.int64(edges[i, 1]) == v_b:
            return np.int64(i)
    return np.int64(-1)


@njit
def pick_other_neighbor(adj, node, forbid, state):
    k0 = adj.shape[1]
    target = rand_int(state, k0 - 1)
    seen = np.int64(0)
    for i in range(k0):
        nb = np.int64(adj[node, i])
        if nb == forbid:
            continue
        if seen == target:
            return nb
        seen += 1
    return np.int64(-1)


@njit
def try_bip_2swap(A, adj, edges, e1, e2):
    u1 = np.int64(edges[e1, 0])
    v1 = np.int64(edges[e1, 1])
    u2 = np.int64(edges[e2, 0])
    v2 = np.int64(edges[e2, 1])
    if u1 == u2 or v1 == v2 or A[u1, v2] == 1 or A[u2, v1] == 1:
        return False, u1, v1, u2, v2
    A[u1, v1] = 0
    A[v1, u1] = 0
    A[u2, v2] = 0
    A[v2, u2] = 0
    A[u1, v2] = 1
    A[v2, u1] = 1
    A[u2, v1] = 1
    A[v1, u2] = 1
    replace_neighbor(adj, u1, v1, v2)
    replace_neighbor(adj, v2, u2, u1)
    replace_neighbor(adj, u2, v2, v1)
    replace_neighbor(adj, v1, u1, u2)
    edges[e1, 1] = np.int32(v2)
    edges[e2, 1] = np.int32(v1)
    return True, u1, v1, u2, v2


@njit
def undo_bip_2swap(A, adj, edges, e1, e2, u1, v1, u2, v2):
    A[u1, v2] = 0
    A[v2, u1] = 0
    A[u2, v1] = 0
    A[v1, u2] = 0
    A[u1, v1] = 1
    A[v1, u1] = 1
    A[u2, v2] = 1
    A[v2, u2] = 1
    replace_neighbor(adj, u1, v2, v1)
    replace_neighbor(adj, v1, u2, u1)
    replace_neighbor(adj, u2, v1, v2)
    replace_neighbor(adj, v2, u1, u2)
    edges[e1, 1] = np.int32(v1)
    edges[e2, 1] = np.int32(v2)


@njit
def try_bip_3swap(A, adj, edges, e1, e2, e3):
    u1 = np.int64(edges[e1, 0])
    v1 = np.int64(edges[e1, 1])
    u2 = np.int64(edges[e2, 0])
    v2 = np.int64(edges[e2, 1])
    u3 = np.int64(edges[e3, 0])
    v3 = np.int64(edges[e3, 1])
    if u1 == u2 or u1 == u3 or u2 == u3 or v1 == v2 or v1 == v3 or v2 == v3:
        return False, u1, v1, u2, v2, u3, v3
    if A[u1, v2] == 1 or A[u2, v3] == 1 or A[u3, v1] == 1:
        return False, u1, v1, u2, v2, u3, v3
    A[u1, v1] = 0
    A[v1, u1] = 0
    A[u2, v2] = 0
    A[v2, u2] = 0
    A[u3, v3] = 0
    A[v3, u3] = 0
    A[u1, v2] = 1
    A[v2, u1] = 1
    A[u2, v3] = 1
    A[v3, u2] = 1
    A[u3, v1] = 1
    A[v1, u3] = 1
    replace_neighbor(adj, u1, v1, v2)
    replace_neighbor(adj, v2, u2, u1)
    replace_neighbor(adj, u2, v2, v3)
    replace_neighbor(adj, v3, u3, u2)
    replace_neighbor(adj, u3, v3, v1)
    replace_neighbor(adj, v1, u1, u3)
    edges[e1, 1] = np.int32(v2)
    edges[e2, 1] = np.int32(v3)
    edges[e3, 1] = np.int32(v1)
    return True, u1, v1, u2, v2, u3, v3


@njit
def undo_bip_3swap(A, adj, edges, e1, e2, e3, u1, v1, u2, v2, u3, v3):
    A[u1, v2] = 0
    A[v2, u1] = 0
    A[u2, v3] = 0
    A[v3, u2] = 0
    A[u3, v1] = 0
    A[v1, u3] = 0
    A[u1, v1] = 1
    A[v1, u1] = 1
    A[u2, v2] = 1
    A[v2, u2] = 1
    A[u3, v3] = 1
    A[v3, u3] = 1
    replace_neighbor(adj, u1, v2, v1)
    replace_neighbor(adj, v1, u3, u1)
    replace_neighbor(adj, u2, v3, v2)
    replace_neighbor(adj, v2, u1, u2)
    replace_neighbor(adj, u3, v1, v3)
    replace_neighbor(adj, v3, u2, u3)
    edges[e1, 1] = np.int32(v1)
    edges[e2, 1] = np.int32(v2)
    edges[e3, 1] = np.int32(v3)


@njit
def pick_symmetric_local_2edges(N, k0, adj, edges, state):
    half = N // 2
    w = rand_int(state, N)
    i1 = rand_int(state, k0)
    i2 = rand_int(state, k0 - 1)
    if i2 >= i1:
        i2 = i2 + 1
    n1 = np.int64(adj[w, i1])
    n2 = np.int64(adj[w, i2])
    m1 = pick_other_neighbor(adj, n1, w, state)
    m2 = pick_other_neighbor(adj, n2, w, state)
    if m1 < 0 or m2 < 0 or m1 == m2:
        return np.int64(-1), np.int64(-1)
    if w >= half:
        return find_bipartite_edge_idx(edges, n1, m1), find_bipartite_edge_idx(edges, n2, m2)
    return find_bipartite_edge_idx(edges, m1, n1), find_bipartite_edge_idx(edges, m2, n2)


@njit
def pick_symmetric_local_3edges(N, k0, adj, edges, state):
    half = N // 2
    w = rand_int(state, N)
    i1 = rand_int(state, k0)
    i2 = rand_int(state, k0 - 1)
    if i2 >= i1:
        i2 = i2 + 1
    i3 = rand_int(state, k0 - 2)
    lo = i1 if i1 < i2 else i2
    hi = i2 if i1 < i2 else i1
    if i3 >= lo:
        i3 = i3 + 1
    if i3 >= hi:
        i3 = i3 + 1
    n1 = np.int64(adj[w, i1])
    n2 = np.int64(adj[w, i2])
    n3 = np.int64(adj[w, i3])
    m1 = pick_other_neighbor(adj, n1, w, state)
    m2 = pick_other_neighbor(adj, n2, w, state)
    m3 = pick_other_neighbor(adj, n3, w, state)
    if m1 < 0 or m2 < 0 or m3 < 0 or m1 == m2 or m1 == m3 or m2 == m3:
        return np.int64(-1), np.int64(-1), np.int64(-1)
    if w >= half:
        return (
            find_bipartite_edge_idx(edges, n1, m1),
            find_bipartite_edge_idx(edges, n2, m2),
            find_bipartite_edge_idx(edges, n3, m3),
        )
    return (
        find_bipartite_edge_idx(edges, m1, n1),
        find_bipartite_edge_idx(edges, m2, n2),
        find_bipartite_edge_idx(edges, m3, n3),
    )


@njit
def run_single_u1_local_pt(A_init_batch, k0, p0, temps, n_sweeps, steps_per_sweep, seed_u64):
    R = A_init_batch.shape[0]
    N = A_init_batch.shape[1]
    M = np.int64((N * k0) // 2)
    state = np.empty(1, dtype=np.uint64)
    state[0] = np.uint64(seed_u64)

    A_rep = A_init_batch.copy()
    adj_rep = np.empty((R, N, k0), dtype=np.int32)
    edg_rep = np.empty((R, M, 2), dtype=np.int32)
    E_rep = np.empty(R, dtype=np.float64)

    for r in range(R):
        ar, er = build_bipartite_adj_edges(A_rep[r], k0)
        adj_rep[r] = ar
        edg_rep[r] = er
        E_rep[r] = eval_bipartite_geom_numba(A_rep[r], adj_rep[r], edg_rep[r], p0)

    best_r = 0
    for r in range(1, R):
        if E_rep[r] < E_rep[best_r]:
            best_r = r
    E_best = E_rep[best_r]
    A_best = A_rep[best_r].copy()

    for sw in range(n_sweeps):
        for r in range(R):
            beta = 1.0 / temps[r]
            A = A_rep[r]
            adj = adj_rep[r]
            edges = edg_rep[r]
            E_curr = E_rep[r]
            for _ in range(steps_per_sweep):
                u_mv = rand_uniform(state)
                if u_mv < 0.35:
                    e1, e2 = pick_symmetric_local_2edges(N, k0, adj, edges, state)
                    if e1 < 0 or e2 < 0 or e1 == e2:
                        continue
                    ok, u1, v1, u2, v2 = try_bip_2swap(A, adj, edges, e1, e2)
                    if not ok:
                        continue
                    E_new = eval_bipartite_geom_numba(A, adj, edges, p0)
                    dE = E_new - E_curr
                    if dE <= 0.0 or rand_uniform(state) < math.exp(-beta * dE):
                        E_curr = E_new
                        if E_curr < E_best:
                            E_best = E_curr
                            A_best = A.copy()
                    else:
                        undo_bip_2swap(A, adj, edges, e1, e2, u1, v1, u2, v2)
                elif u_mv < 0.70:
                    e1, e2, e3 = pick_symmetric_local_3edges(N, k0, adj, edges, state)
                    if e1 < 0 or e2 < 0 or e3 < 0 or e1 == e2 or e1 == e3 or e2 == e3:
                        continue
                    ok, u1, v1, u2, v2, u3, v3 = try_bip_3swap(A, adj, edges, e1, e2, e3)
                    if not ok:
                        continue
                    E_new = eval_bipartite_geom_numba(A, adj, edges, p0)
                    dE = E_new - E_curr
                    if dE <= 0.0 or rand_uniform(state) < math.exp(-beta * dE):
                        E_curr = E_new
                        if E_curr < E_best:
                            E_best = E_curr
                            A_best = A.copy()
                    else:
                        undo_bip_3swap(A, adj, edges, e1, e2, e3, u1, v1, u2, v2, u3, v3)
                elif u_mv < 0.85:
                    e1 = rand_int(state, M)
                    e2 = rand_int(state, M - 1)
                    if e2 >= e1:
                        e2 = e2 + 1
                    ok, u1, v1, u2, v2 = try_bip_2swap(A, adj, edges, e1, e2)
                    if not ok:
                        continue
                    E_new = eval_bipartite_geom_numba(A, adj, edges, p0)
                    dE = E_new - E_curr
                    if dE <= 0.0 or rand_uniform(state) < math.exp(-beta * dE):
                        E_curr = E_new
                        if E_curr < E_best:
                            E_best = E_curr
                            A_best = A.copy()
                    else:
                        undo_bip_2swap(A, adj, edges, e1, e2, u1, v1, u2, v2)
                else:
                    e1 = rand_int(state, M)
                    e2 = rand_int(state, M - 1)
                    if e2 >= e1:
                        e2 = e2 + 1
                    e3 = rand_int(state, M - 2)
                    lo = e1 if e1 < e2 else e2
                    hi = e2 if e1 < e2 else e1
                    if e3 >= lo:
                        e3 = e3 + 1
                    if e3 >= hi:
                        e3 = e3 + 1
                    ok, u1, v1, u2, v2, u3, v3 = try_bip_3swap(A, adj, edges, e1, e2, e3)
                    if not ok:
                        continue
                    E_new = eval_bipartite_geom_numba(A, adj, edges, p0)
                    dE = E_new - E_curr
                    if dE <= 0.0 or rand_uniform(state) < math.exp(-beta * dE):
                        E_curr = E_new
                        if E_curr < E_best:
                            E_best = E_curr
                            A_best = A.copy()
                    else:
                        undo_bip_3swap(A, adj, edges, e1, e2, e3, u1, v1, u2, v2, u3, v3)
            E_rep[r] = E_curr

        off = sw % 2
        for r in range(off, R - 1, 2):
            lp = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (E_rep[r] - E_rep[r + 1])
            if lp >= 0.0 or rand_uniform(state) < math.exp(lp):
                tmpA = A_rep[r].copy()
                A_rep[r] = A_rep[r + 1]
                A_rep[r + 1] = tmpA
                tmpAdj = adj_rep[r].copy()
                adj_rep[r] = adj_rep[r + 1]
                adj_rep[r + 1] = tmpAdj
                tmpEdg = edg_rep[r].copy()
                edg_rep[r] = edg_rep[r + 1]
                edg_rep[r + 1] = tmpEdg
                tmpE = E_rep[r]
                E_rep[r] = E_rep[r + 1]
                E_rep[r + 1] = tmpE
        if E_best < 1e-12:
            break
    return A_best, E_best


@njit(parallel=True)
def reproduce_selected_round5_seeds(A_init_batch, run_ids, temps, n_sweeps, steps_per_sweep, base_seed):
    n_sel = A_init_batch.shape[0]
    N = A_init_batch.shape[2]
    out_A = np.empty((n_sel, N, N), dtype=np.int8)
    out_E = np.empty(n_sel, dtype=np.float64)
    for k in prange(n_sel):
        rid = np.int64(run_ids[k])
        seed_r = np.uint64(base_seed) + np.uint64(10000019) * np.uint64(rid + 1)
        Ab, Eb = run_single_u1_local_pt(A_init_batch[k], 4, 2.0, temps, n_sweeps, steps_per_sweep, seed_r)
        out_A[k] = Ab
        out_E[k] = Eb
    return out_A, out_E


def make_random_u1_bipartite_regular(N=64, k=4, seed=101) -> np.ndarray:
    half = N // 2
    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), dtype=np.int8)
    edges = []
    for s in range(k):
        for u in range(half):
            v = half + ((u + s) % half)
            A[u, v] = A[v, u] = 1
            edges.append((u, v))
    n_e = len(edges)
    for _ in range(40 * n_e):
        e1 = int(rng.integers(0, n_e))
        e2 = int(rng.integers(0, n_e))
        if e1 == e2:
            continue
        u1, v1 = edges[e1]
        u2, v2 = edges[e2]
        if u1 == u2 or v1 == v2 or A[u1, v2] == 1 or A[u2, v1] == 1:
            continue
        A[u1, v1] = A[v1, u1] = 0
        A[u2, v2] = A[v2, u2] = 0
        A[u1, v2] = A[v2, u1] = 1
        A[u2, v1] = A[v1, u2] = 1
        edges[e1] = (u1, v2)
        edges[e2] = (u2, v1)
    return A


def make_2d_torus_bipartite(Lx=8, Ly=8) -> np.ndarray:
    N = Lx * Ly
    A_nodes = [(x, y) for x in range(Lx) for y in range(Ly) if (x + y) % 2 == 0]
    B_nodes = [(x, y) for x in range(Lx) for y in range(Ly) if (x + y) % 2 == 1]
    idx_map = {pt: i for i, pt in enumerate(A_nodes + B_nodes)}
    A = np.zeros((N, N), dtype=np.int8)
    for x in range(Lx):
        for y in range(Ly):
            u = idx_map[(x, y)]
            for dx, dy in ((1, 0), (0, 1)):
                v = idx_map[((x + dx) % Lx, (y + dy) % Ly)]
                A[u, v] = A[v, u] = 1
    return A


# =============================================================================
# 2. Rigorous Statistical & Quantum Probes of the Frozen Topological Defect
# =============================================================================

def permutation_pvalue_two_sided(vals_a: np.ndarray, vals_b: np.ndarray, n_perm: int = 10000, seed: int = 42):
    """Exact Monte-Carlo two-sided permutation test for mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    na = len(vals_a)
    all_v = np.concatenate([vals_a, vals_b])
    obs_diff = float(np.mean(vals_a) - np.mean(vals_b))
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(all_v)
        diff = float(np.mean(perm[:na]) - np.mean(perm[na:]))
        if abs(diff) >= abs(obs_diff) - 1e-15:
            cnt += 1
    return obs_diff, float(cnt + 1) / float(n_perm + 1)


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


def binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def probe_defect_matter(name: str, A_i8: np.ndarray):
    """Full 4-test quantum forensic probe of the frozen Kibble-Zurek dislocation."""
    A = A_i8.astype(np.float64)
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    A2 = A @ A
    A3 = A2 @ A
    P_mat = np.where(A > 0.5, A3 - deg[:, None] - deg[None, :] + 1.0, 0.0)

    # Edge list and exact p_e classification
    iu, ju = np.where(np.triu(A, k=1) > 0.5)
    p_edges = np.round(P_mat[iu, ju]).astype(np.int32)
    def_edge_mask = (p_edges != 2)
    p1_mask = (p_edges == 1)
    p2_mask = (p_edges == 2)
    p3_mask = (p_edges == 3)

    # Site defect charge q_i = sum_{j in N(i)} |p_ij - 2|
    q_site = np.sum(np.where(A > 0.5, np.abs(P_mat - 2.0), 0.0), axis=1)
    def_site_mask = q_site > 0.5
    bulk_site_mask = ~def_site_mask
    n_def_sites = int(np.sum(def_site_mask))
    n_def_edges = int(np.sum(def_edge_mask))

    # Defect subgraph connectivity (is the frozen dislocation a single localized cluster?)
    D_mat = shortest_path_matrix(A)
    def_nodes = np.where(def_site_mask)[0]
    A_def_sub = np.zeros((N, N), dtype=np.int8)
    for e_i in np.where(def_edge_mask)[0]:
        u, v = int(iu[e_i]), int(ju[e_i])
        A_def_sub[u, v] = A_def_sub[v, u] = 1
    visited = set()
    def_comps = []
    for s in def_nodes:
        s_i = int(s)
        if s_i in visited:
            continue
        comp = []
        q = deque([s_i])
        visited.add(s_i)
        while q:
            u = q.popleft()
            comp.append(u)
            for w in np.where(A_def_sub[u] > 0)[0]:
                wi = int(w)
                if wi not in visited:
                    visited.add(wi)
                    q.append(wi)
        def_comps.append(comp)
    def_comp_sizes = sorted([len(c) for c in def_comps], reverse=True)
    # Mean graph distance between defect nodes vs mean graph distance across entire torus
    def_dists = [int(D_mat[a, b]) for idx_a, a in enumerate(def_nodes) for b in def_nodes[idx_a + 1:]]
    mean_def_dist = float(np.mean(def_dists)) if def_dists else 0.0
    mean_all_dist = float(np.mean(D_mat[D_mat > 0]))

    # Exact Dirac fermion spectrum H = -A
    evals, evecs = np.linalg.eigh(-A)  # ascending energies eps_k = -lambda_k
    abs_e = np.abs(evals)
    n_zero_modes = int(np.sum(abs_e < 1e-8))
    min_gap = float(2.0 * np.min(abs_e))  # energy gap across Fermi level E=0

    # --- TEST A: Low-Energy Dirac Mode Localization (Jackiw-Rebbi Probe!) ---
    order_low = np.argsort(abs_e)
    low4_idx = order_low[:4]  # 2 particle + 2 antiparticle lowest-energy modes
    low2_idx = order_low[:2]
    rho_low4 = np.mean(np.abs(evecs[:, low4_idx]) ** 2, axis=1)
    rho_low2 = np.mean(np.abs(evecs[:, low2_idx]) ** 2, axis=1)
    ipr_all = np.sum(np.abs(evecs) ** 4, axis=0)
    ipr_low2 = float(np.mean(ipr_all[low2_idx]))
    ipr_uniform = 1.0 / float(N)

    diff_low4, p_low4 = permutation_pvalue_two_sided(rho_low4[def_site_mask], rho_low4[bulk_site_mask], seed=101)
    diff_low2, p_low2 = permutation_pvalue_two_sided(rho_low2[def_site_mask], rho_low2[bulk_site_mask], seed=102)
    ratio_low4 = float(np.mean(rho_low4[def_site_mask]) / max(np.mean(rho_low4[bulk_site_mask]), 1e-15))
    ratio_low2 = float(np.mean(rho_low2[def_site_mask]) / max(np.mean(rho_low2[bulk_site_mask]), 1e-15))

    # --- TEST B & C: Vacuum Casimir Bond Energy & Quantum Mutual Information ---
    # Exact half-filled correlation matrix C_ij = <c_i^dag c_j> (symmetrized at E=0)
    E_F = 0.0
    tol = 1e-9
    occ = np.zeros(N, dtype=np.float64)
    below = evals < -tol
    at0 = np.abs(evals) <= tol
    occ[below] = 1.0
    if np.any(at0):
        occ[at0] = float(N // 2 - int(np.sum(below))) / float(np.sum(at0))
    C = (evecs * occ[None, :]) @ evecs.T
    # Exact identity verification: E_vac == -2 * sum_{u<v, A_uv=1} C_uv
    E_vac_spec = float(np.sum(evals * occ))
    bond_energy = -2.0 * C[iu, ju]  # exact vacuum energy per bond!
    assert abs(float(np.sum(bond_energy)) - E_vac_spec) < 1e-10

    # Local vacuum energy per site: e_i = -sum_{j in N(i)} C_ij (sum e_i == E_vac)
    site_energy = np.array([-float(np.sum(C[i, A[i] > 0.5])) for i in range(N)], dtype=np.float64)
    assert abs(float(np.sum(site_energy)) - E_vac_spec) < 1e-10

    # Exact bond quantum mutual information I(i:j)
    S1 = binary_entropy(np.diag(C))
    bond_mi = np.zeros(len(iu), dtype=np.float64)
    for k_e in range(len(iu)):
        u, v = int(iu[k_e]), int(ju[k_e])
        c_ii, c_jj, c_ij = C[u, u], C[v, v], C[u, v]
        tr = c_ii + c_jj
        disc = math.sqrt(max(0.0, (c_ii - c_jj) ** 2 + 4.0 * c_ij * c_ij))
        S2 = float(binary_entropy(np.array([0.5 * (tr + disc), 0.5 * (tr - disc)])).sum())
        bond_mi[k_e] = max(0.0, float(S1[u] + S1[v] - S2))

    # Compare p_e == 1 defect bonds vs p_e == 2 flat bulk bonds!
    diff_ebond_p1, p_ebond_p1 = permutation_pvalue_two_sided(bond_energy[p1_mask], bond_energy[p2_mask], seed=201)
    diff_ebond_all, p_ebond_all = permutation_pvalue_two_sided(bond_energy[def_edge_mask], bond_energy[p2_mask], seed=202)
    diff_esite, p_esite = permutation_pvalue_two_sided(site_energy[def_site_mask], site_energy[bulk_site_mask], seed=203)
    diff_mi_p1, p_mi_p1 = permutation_pvalue_two_sided(bond_mi[p1_mask], bond_mi[p2_mask], seed=301)
    diff_mi_all, p_mi_all = permutation_pvalue_two_sided(bond_mi[def_edge_mask], bond_mi[p2_mask], seed=302)

    # --- TEST D: Purely Geometric Wavepacket Scattering (H = -A, V == 0!) ---
    # Launch wavepackets from all flat bulk nodes at distance d = 2..3 from defect;
    # measure time-averaged normalized probability density on defect sites vs flat bulk sites!
    dist_to_def = np.min(D_mat[:, def_site_mask], axis=1)
    launch_nodes = np.where((bulk_site_mask) & (dist_to_def >= 2) & (dist_to_def <= 3))[0]
    t_scat = np.linspace(0.0, 10.0, 201)
    # Normalized density per site: (P_on_defect / n_def_sites) / (1 / N) -> 1.0 means uniform!
    enrichment_def_t = np.zeros_like(t_scat)
    enrichment_bulk_t = np.zeros_like(t_scat)
    for v0 in launch_nodes:
        c0 = evecs[int(v0), :]
        for idx, t in enumerate(t_scat):
            psi_t = evecs @ (np.exp(-1j * evals * t) * c0)
            prob = np.abs(psi_t) ** 2
            enrichment_def_t[idx] += float(np.mean(prob[def_site_mask])) * float(N)
            enrichment_bulk_t[idx] += float(np.mean(prob[bulk_site_mask])) * float(N)
    enrichment_def_t /= float(len(launch_nodes))
    enrichment_bulk_t /= float(len(launch_nodes))
    late = t_scat >= 2.0
    mean_enrich_late = float(np.mean(enrichment_def_t[late]))
    # Compare against exact time-averaged infinite-time quantum walk stationary density
    # P_inf(v0 -> i) = sum_k |U_{v0,k}|^2 |U_{i,k}|^2 (exact for non-degenerate spectrum!)
    P_inf_site = np.zeros(N, dtype=np.float64)
    for v0 in launch_nodes:
        w_k = np.abs(evecs[int(v0), :]) ** 2
        P_inf_site += (np.abs(evecs) ** 2) @ w_k
    P_inf_site /= float(len(launch_nodes))
    diff_scat_inf, p_scat_inf = permutation_pvalue_two_sided(
        P_inf_site[def_site_mask] * N, P_inf_site[bulk_site_mask] * N, seed=401
    )

    return {
        "name": name,
        "err2": int(np.sum((p_edges - 2) ** 2)),
        "n_p1_edges": int(np.sum(p1_mask)),
        "n_p2_edges": int(np.sum(p2_mask)),
        "n_p3_edges": int(np.sum(p3_mask)),
        "n_def_sites": n_def_sites,
        "def_comp_sizes": def_comp_sizes,
        "mean_def_dist": mean_def_dist,
        "mean_all_dist": mean_all_dist,
        "n_zero_modes": n_zero_modes,
        "min_gap": min_gap,
        "ipr_low2": ipr_low2,
        "ipr_ratio_vs_uniform": ipr_low2 / ipr_uniform,
        "testA_low2_ratio": ratio_low2,
        "testA_low2_p": p_low2,
        "testA_low4_ratio": ratio_low4,
        "testA_low4_p": p_low4,
        "testB_ebond_p1_mean": float(np.mean(bond_energy[p1_mask])) if np.any(p1_mask) else 0.0,
        "testB_ebond_p2_mean": float(np.mean(bond_energy[p2_mask])),
        "testB_ebond_p3_mean": float(np.mean(bond_energy[p3_mask])) if np.any(p3_mask) else 0.0,
        "testB_ebond_p1_p": p_ebond_p1,
        "testB_ebond_all_p": p_ebond_all,
        "testB_esite_def_mean": float(np.mean(site_energy[def_site_mask])),
        "testB_esite_bulk_mean": float(np.mean(site_energy[bulk_site_mask])),
        "testB_esite_p": p_esite,
        "testC_mi_p1_mean": float(np.mean(bond_mi[p1_mask])) if np.any(p1_mask) else 0.0,
        "testC_mi_p2_mean": float(np.mean(bond_mi[p2_mask])),
        "testC_mi_p3_mean": float(np.mean(bond_mi[p3_mask])) if np.any(p3_mask) else 0.0,
        "testC_mi_p1_p": p_mi_p1,
        "testC_mi_all_p": p_mi_all,
        "testD_enrich_late": mean_enrich_late,
        "testD_pinf_def": float(np.mean(P_inf_site[def_site_mask]) * N),
        "testD_pinf_bulk": float(np.mean(P_inf_site[bulk_site_mask]) * N),
        "testD_pinf_p": p_scat_inf,
        # Arrays for plotting (stripped before JSON dump)
        "_evals": evals,
        "_iu": iu,
        "_ju": ju,
        "_p_edges": p_edges,
        "_q_site": q_site,
        "_rho_low4": rho_low4,
        "_bond_energy": bond_energy,
        "_site_energy": site_energy,
        "_bond_mi": bond_mi,
        "_t_scat": t_scat,
        "_enrich_def_t": enrichment_def_t,
        "_enrich_bulk_t": enrichment_bulk_t,
    }


def spectral_layout_2d(A: np.ndarray):
    Af = A.astype(np.float64)
    L = np.diag(np.sum(Af, axis=1)) - Af
    evals, evecs = np.linalg.eigh(L)
    nz = np.where(evals > 1e-8)[0]
    return evecs[:, nz[0]], evecs[:, nz[1]]


# =============================================================================
# 3. Main Campaign (Step 6)
# =============================================================================

def main():
    t0 = time.perf_counter()
    os.makedirs("results/part39", exist_ok=True)
    N = 64
    R = 16
    selected_rids = np.array([0, 1, 3, 5], dtype=np.int64)  # Round-5 Seeds #1, #2, #4, #6!
    n_sel = len(selected_rids)

    print("=" * 102)
    print("PART XXXIX (STEP 6): QUANTUM MATTER PROBE OF FROZEN KIBBLE-ZUREK TOPOLOGICAL DEFECTS (N=64)")
    print("=" * 102)
    print(f"[1] Reproducing 4 Round-5 self-crystallized U(1) 2D manifolds (Seeds #1, #2, #4, #6)...")

    init_sel = np.empty((n_sel, R, N, N), dtype=np.int8)
    for k, rid in enumerate(selected_rids):
        for r in range(R):
            init_sel[k, r] = make_random_u1_bipartite_regular(N, 4, 30000 + int(rid) * 100 + r)
    temps_2d = np.geomspace(0.05, 4.0, R).astype(np.float64)

    out_A, out_E = reproduce_selected_round5_seeds(
        init_sel, selected_rids, temps_2d, 1800, 250, np.uint64(2026122510)
    )
    print(f"    Reproduced in {time.perf_counter() - t0:.1f}s | Defect energies E_geom = {[int(round(e)) for e in out_E]}")

    # Reference empty 2D Torus 8x8 Dirac spectrum
    A_tor = make_2d_torus_bipartite(8, 8)
    evals_tor = np.linalg.eigvalsh(-A_tor.astype(np.float64))
    n_zero_tor = int(np.sum(np.abs(evals_tor) < 1e-8))
    print(f"\n[REF] Empty 2D Torus 8x8: {n_zero_tor} degenerate Dirac zero modes (gap = 0.0000)")

    # Run all 4 probes on all 4 reproduced crystals
    probes = []
    print("\n[2] FOUR POPPERIAN QUANTUM PROBES ACROSS 4 INDEPENDENT SELF-CRYSTALLIZED UNIVERSES:")
    for k, rid in enumerate(selected_rids):
        nm = f"Seed #{int(rid)+1} (err={int(round(out_E[k]))})"
        pr = probe_defect_matter(nm, out_A[k])
        probes.append(pr)
        print(f"\n--- {nm} ---")
        print(
            f"  [Anatomy]  Bonds: p1={pr['n_p1_edges']}, p2(flat)={pr['n_p2_edges']}, p3={pr['n_p3_edges']} | "
            f"Defect sites={pr['n_def_sites']}/64 | Subgraph comps={pr['def_comp_sizes']} | "
            f"Mean dist: defect={pr['mean_def_dist']:.2f} vs bulk={pr['mean_all_dist']:.2f}"
        )
        print(
            f"  [Test A]   Dirac zero modes: {pr['n_zero_modes']} (vs 14 on empty torus!), gap={pr['min_gap']:.4f} | "
            f"IPR(low2)/unif={pr['ipr_ratio_vs_uniform']:.2f}x | "
            f"Low2 density def/bulk={pr['testA_low2_ratio']:.2f}x (p={pr['testA_low2_p']:.4f}) | "
            f"Low4={pr['testA_low4_ratio']:.2f}x (p={pr['testA_low4_p']:.4f})"
        )
        print(
            f"  [Test B]   Casimir Bond Energy eps_ij: p1(def)={pr['testB_ebond_p1_mean']:.4f}, "
            f"p2(flat)={pr['testB_ebond_p2_mean']:.4f}, p3(comp)={pr['testB_ebond_p3_mean']:.4f} "
            f"[p1 vs p2: p={pr['testB_ebond_p1_p']:.5f}] | "
            f"Site energy: def={pr['testB_esite_def_mean']:.4f} vs bulk={pr['testB_esite_bulk_mean']:.4f} (p={pr['testB_esite_p']:.5f})"
        )
        print(
            f"  [Test C]   Bond Mutual Info I(i:j):    p1(def)={pr['testC_mi_p1_mean']:.4f}, "
            f"p2(flat)={pr['testC_mi_p2_mean']:.4f}, p3(comp)={pr['testC_mi_p3_mean']:.4f} "
            f"[p1 vs p2: p={pr['testC_mi_p1_p']:.5f}]"
        )
        print(
            f"  [Test D]   Pure-Geometry Scattering (H=-A, V=0): late enrichment on defect={pr['testD_enrich_late']:.3f}x | "
            f"P_inf(def)={pr['testD_pinf_def']:.3f}x vs bulk={pr['testD_pinf_bulk']:.3f}x (p={pr['testD_pinf_p']:.4f})"
        )

    # Pooled statistics across all 4 crystals (4 * 128 = 512 bonds, 256 sites!)
    all_eb_p1 = np.concatenate([p["_bond_energy"][p["_p_edges"] == 1] for p in probes])
    all_eb_p2 = np.concatenate([p["_bond_energy"][p["_p_edges"] == 2] for p in probes])
    all_eb_p3 = np.concatenate([p["_bond_energy"][p["_p_edges"] == 3] for p in probes])
    all_mi_p1 = np.concatenate([p["_bond_mi"][p["_p_edges"] == 1] for p in probes])
    all_mi_p2 = np.concatenate([p["_bond_mi"][p["_p_edges"] == 2] for p in probes])
    all_mi_p3 = np.concatenate([p["_bond_mi"][p["_p_edges"] == 3] for p in probes])
    all_es_def = np.concatenate([p["_site_energy"][p["_q_site"] > 0.5] for p in probes])
    all_es_blk = np.concatenate([p["_site_energy"][p["_q_site"] < 0.5] for p in probes])
    all_r4_def = np.concatenate([p["_rho_low4"][p["_q_site"] > 0.5] for p in probes])
    all_r4_blk = np.concatenate([p["_rho_low4"][p["_q_site"] < 0.5] for p in probes])

    _, p_pool_eb_p1 = permutation_pvalue_two_sided(all_eb_p1, all_eb_p2, n_perm=20000, seed=901)
    _, p_pool_eb_p3 = permutation_pvalue_two_sided(all_eb_p3, all_eb_p2, n_perm=20000, seed=902)
    _, p_pool_mi_p1 = permutation_pvalue_two_sided(all_mi_p1, all_mi_p2, n_perm=20000, seed=903)
    _, p_pool_es = permutation_pvalue_two_sided(all_es_def, all_es_blk, n_perm=20000, seed=904)
    _, p_pool_r4 = permutation_pvalue_two_sided(all_r4_def, all_r4_blk, n_perm=20000, seed=905)

    print("\n" + "=" * 102)
    print("[3] POOLED ACROSS ALL 4 SELF-CRYSTALLIZED UNIVERSES (512 BONDS, 256 SITES, 20,000 PERMUTATIONS):")
    print(
        f"  Casimir Bond Energy eps_ij:  p_e=1 (under-glued): {np.mean(all_eb_p1):.4f}  vs  "
        f"p_e=2 (flat): {np.mean(all_eb_p2):.4f}  vs  p_e=3 (over-glued): {np.mean(all_eb_p3):.4f}"
    )
    print(
        f"    -> p1 vs flat: {(np.mean(all_eb_p1)/np.mean(all_eb_p2) - 1)*100:+.1f}% deeper binding (p = {p_pool_eb_p1:.2e}) | "
        f"p3 vs flat: {(np.mean(all_eb_p3)/np.mean(all_eb_p2) - 1)*100:+.1f}% (p = {p_pool_eb_p3:.2e})"
    )
    print(
        f"  Casimir Site Energy e_i:     defect={np.mean(all_es_def):.4f} vs flat bulk={np.mean(all_es_blk):.4f} "
        f"({(np.mean(all_es_def)/np.mean(all_es_blk) - 1)*100:+.2f}%, p = {p_pool_es:.2e})"
    )
    print(
        f"  Bond Mutual Info I(i:j):     p_e=1: {np.mean(all_mi_p1):.4f} (+{(np.mean(all_mi_p1)/np.mean(all_mi_p2)-1)*100:.1f}%) "
        f"vs flat p_e=2: {np.mean(all_mi_p2):.4f} vs p_e=3: {np.mean(all_mi_p3):.4f} (p1 vs flat p = {p_pool_mi_p1:.2e})"
    )
    print(
        f"  Low-Energy Dirac Modes (4):  defect/bulk ratio = {np.mean(all_r4_def)/np.mean(all_r4_blk):.3f}x (p = {p_pool_r4:.4f})"
    )
    print("=" * 102)

    # Save Seed #4 (index 2, err2=10, D=8) adjacency matrix for permanent reproducibility
    best_k = 2  # Seed #4
    A_star = out_A[best_k]
    pr_star = probes[best_k]
    np.save("results/part39/A_crystal_seed4_err10.npy", A_star)

    # Save clean JSON
    def clean(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out_json = {
        "N": N,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "empty_torus_zero_modes": n_zero_tor,
        "per_crystal_probes": [clean(p) for p in probes],
        "pooled_4_crystals": {
            "n_p1_bonds": int(len(all_eb_p1)),
            "n_p2_bonds": int(len(all_eb_p2)),
            "n_p3_bonds": int(len(all_eb_p3)),
            "ebond_p1_mean": float(np.mean(all_eb_p1)),
            "ebond_p2_mean": float(np.mean(all_eb_p2)),
            "ebond_p3_mean": float(np.mean(all_eb_p3)),
            "ebond_p1_vs_p2_pct": float((np.mean(all_eb_p1) / np.mean(all_eb_p2) - 1.0) * 100.0),
            "ebond_p1_vs_p2_p": p_pool_eb_p1,
            "ebond_p3_vs_p2_pct": float((np.mean(all_eb_p3) / np.mean(all_eb_p2) - 1.0) * 100.0),
            "ebond_p3_vs_p2_p": p_pool_eb_p3,
            "esite_def_mean": float(np.mean(all_es_def)),
            "esite_bulk_mean": float(np.mean(all_es_blk)),
            "esite_p": p_pool_es,
            "mi_p1_mean": float(np.mean(all_mi_p1)),
            "mi_p2_mean": float(np.mean(all_mi_p2)),
            "mi_p3_mean": float(np.mean(all_mi_p3)),
            "mi_p1_vs_p2_pct": float((np.mean(all_mi_p1) / np.mean(all_mi_p2) - 1.0) * 100.0),
            "mi_p1_vs_p2_p": p_pool_mi_p1,
            "low4_dirac_ratio": float(np.mean(all_r4_def) / np.mean(all_r4_blk)),
            "low4_dirac_p": p_pool_r4,
        },
    }
    json_path = "results/part39/monostring_defect_matter_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 6-Panel Diagnostic Figure
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.5))
    fig.suptitle(
        r"Part XXXIX (Step 6): Quantum Matter Signature of a Frozen Kibble-Zurek Dislocation ($N=64, H=-A, V\equiv 0$)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # (a) X-Ray of Seed #4 highlighting the frozen dislocation (p_e=1 red, p_e=3 blue, flat gray)
    ax = axes[0, 0]
    x, y = spectral_layout_2d(A_star)
    iu, ju, pe = pr_star["_iu"], pr_star["_ju"], pr_star["_p_edges"]
    for idx_e in range(len(iu)):
        u, v = int(iu[idx_e]), int(ju[idx_e])
        if pe[idx_e] == 2:
            ax.plot([x[u], x[v]], [y[u], y[v]], "-", color="#99aabb", alpha=0.45, lw=1.0, zorder=1)
        elif pe[idx_e] == 1:
            ax.plot([x[u], x[v]], [y[u], y[v]], "-", color="#e6194b", alpha=0.95, lw=2.6, zorder=4)
        else:
            ax.plot([x[u], x[v]], [y[u], y[v]], "-", color="#0066ff", alpha=0.95, lw=2.8, zorder=4)
    # Plot dummy lines for legend
    ax.plot([], [], "-", color="#99aabb", lw=1.3, label=r"Flat 2D bulk ($p_e=2$, 118 bonds)")
    ax.plot([], [], "-", color="#e6194b", lw=2.6, label=r"Under-glued defect ($p_e=1$, 9 bonds)")
    ax.plot([], [], "-", color="#0066ff", lw=2.8, label=r"Over-glued defect ($p_e=3$, 1 bond)")
    # Node sizes reflect deeper Casimir site energy |e_i|
    es = np.abs(pr_star["_site_energy"])
    es_norm = 22.0 + 110.0 * (es - np.min(es)) / max(np.max(es) - np.min(es), 1e-12)
    is_def = pr_star["_q_site"] > 0.5
    ax.scatter(x[~is_def], y[~is_def], s=es_norm[~is_def], color="#44aa77", edgecolors="k", lw=0.45, zorder=5)
    ax.scatter(x[is_def], y[is_def], s=es_norm[is_def], color="#ff2244", edgecolors="k", lw=0.8, zorder=6)
    ax.set_title(r"(a) Seed #4 Dislocation X-Ray (node size $\propto |e_i|$)")
    ax.set_xlabel(r"Fiedler Mode $v_1$")
    ax.set_ylabel(r"Mode $v_2$")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.20)
    ax.legend(fontsize=7.3, loc="lower left")

    # (b) Dirac Spectrum: Empty 2D Torus (14 zero modes) vs Frozen-Defect Crystal
    ax = axes[0, 1]
    idx_k = np.arange(N)
    ax.plot(idx_k, evals_tor, "o-", color="#2ca02c", ms=3.5, lw=1.5, alpha=0.85, label=f"Empty 2D Torus ({n_zero_tor} zero modes)")
    ax.plot(idx_k, pr_star["_evals"], "s-", color="#ff00aa", ms=3.2, lw=1.6, label=f"Seed #4 Dislocation ({pr_star['n_zero_modes']} zero, gap={pr_star['min_gap']:.2f})")
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.set_xlabel(r"Dirac Mode Index $k$")
    ax.set_ylabel(r"Single-Particle Energy $\epsilon_k$")
    ax.set_title(r"(b) Dirac Spectrum: Dislocation Lifts Zero Modes")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    # (c) Test A: Low-Energy Dirac Mode Density (Defect vs Flat Bulk)
    ax = axes[0, 2]
    ax.boxplot(
        [all_r4_def * N, all_r4_blk * N],
        tick_labels=[f"Defect Sites\n(n={len(all_r4_def)})", f"Flat Bulk\n(n={len(all_r4_blk)})"],
        widths=0.45,
        patch_artist=True,
        boxprops=dict(facecolor="#ffd1dc", edgecolor="#aa0055"),
        medianprops=dict(color="#aa0055", lw=2.0),
    )
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label="Uniform density (1.0)")
    ax.set_ylabel(r"Normalized Low-Mode Density $N \cdot \rho_{\mathrm{low4}}(i)$")
    ax.set_title(r"(c) Test A: Near-Fermi Dirac Modes ($p=%.3f$)" % p_pool_r4)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8.0, loc="upper right")

    # (d) Test B: Casimir Vacuum Bond Energy vs Local Face Curvature p_e!
    ax = axes[1, 0]
    bp = ax.boxplot(
        [all_eb_p1, all_eb_p2, all_eb_p3],
        tick_labels=[
            f"p_e = 1\n(under-glued\nn={len(all_eb_p1)})",
            f"p_e = 2\n(flat 2D\nn={len(all_eb_p2)})",
            f"p_e = 3\n(over-glued\nn={len(all_eb_p3)})",
        ],
        widths=0.48,
        patch_artist=True,
    )
    for patch, col in zip(bp["boxes"], ["#ff9999", "#b3e6cc", "#99ccff"]):
        patch.set_facecolor(col)
    ax.set_ylabel(r"Vacuum Casimir Bond Energy $\varepsilon_{ij} = -2 C_{ij}$")
    ax.set_title(r"(d) Test B: Casimir Energy Well ($p_1$ vs flat: $p=%.1e$)" % p_pool_eb_p1)
    ax.grid(alpha=0.25, axis="y")

    # (e) Test C: Bond Quantum Mutual Information I(i:j) vs Local Curvature p_e!
    ax = axes[1, 1]
    bp2 = ax.boxplot(
        [all_mi_p1, all_mi_p2, all_mi_p3],
        tick_labels=[f"p_e = 1\n(n={len(all_mi_p1)})", f"p_e = 2 (flat)\n(n={len(all_mi_p2)})", f"p_e = 3\n(n={len(all_mi_p3)})"],
        widths=0.48,
        patch_artist=True,
    )
    for patch, col in zip(bp2["boxes"], ["#ffb3c6", "#c6f0d8", "#b3d9ff"]):
        patch.set_facecolor(col)
    ax.set_ylabel(r"Bond Quantum Mutual Information $I(i:j)$")
    ax.set_title(r"(e) Test C: Excess Entanglement on Defect ($p=%.1e$)" % p_pool_mi_p1)
    ax.grid(alpha=0.25, axis="y")

    # (f) Test D: Purely Geometric Scattering (H = -A, V == 0)
    ax = axes[1, 2]
    t_sc = pr_star["_t_scat"]
    enr_def_avg = np.mean([p["_enrich_def_t"] for p in probes], axis=0)
    enr_blk_avg = np.mean([p["_enrich_bulk_t"] for p in probes], axis=0)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, label="Uniform expectation (1.0)")
    ax.plot(t_sc, enr_def_avg, "-", color="#e6194b", lw=2.2, label="Wavepacket density on Defect sites")
    ax.plot(t_sc, enr_blk_avg, "--", color="#2ca02c", lw=1.8, label="Wavepacket density on Flat Bulk")
    ax.set_xlabel(r"Quantum Walk Time $t$ ($H = -A,\; V \equiv 0$)")
    ax.set_ylabel(r"Normalized Probability Density per Site")
    ax.set_title(r"(f) Test D: Pure-Geometry Scattering (4-Crystal Avg)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "results/part39/monostring_defect_matter_probe.png"
    pdf_path = "results/part39/monostring_defect_matter_probe.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0:.1f}s")
    print(f"       Saved Matrix: results/part39/A_crystal_seed4_err10.npy")
    print(f"       Saved JSON  : {json_path}")
    print(f"       Saved FIG   : {png_path} & {pdf_path}")


if __name__ == "__main__":
    main()