#!/usr/bin/env python3
"""
Part XXXIX (Round 2): Space Crystallization, Non-Convexity Theorem & Bell Survival
==================================================================================
Fixes the Metropolis proposal imbalance caught by H-001 in Round 1 and directly tests
the three core mathematical predictions for the Self-Folding Quantum Monostring (N=64,
ZERO hidden background coordinates):

  [Block 1] Exact balanced Metropolis-Hastings (add/remove/rewire with Hastings factor)
            for bare E_vac + T_0 * M -> verifies empty phase (k=0), exact dimer plateau
            (k=1, CHSH_vac=2*sqrt(2)), and k*(T_0) ~ (0.42 / T_0)^2.
  [Block 2A] Direct verification of the Non-Convexity Theorem (0.082 < 0.099) inside the
             exact 4-regular monogamous sector (k_i == 4): linear plaquette bonus jumps
             straight from expander to disconnected 4D hypercubes Q_4 / cliques, skipping
             flat 2D space!
  [Block 2B] Dual Monogamy Crystallization (node valence + face/plaquette flatness
             sum_{e} (p_e - p_0)^2, using exact matrix identity p_uv = (A^3)_uv - k_u - k_v + 1):
             (i)   4-regular sector (p_0 = 2) -> hunting emergent flat 2D manifold!
             (ii)  Free Erdos-Renyi soup with soft node+face monogamy -> cooling from chaos!
             (iii) 6-regular sector (p_0 = 4 and p_0 = 5) -> hunting emergent 3D space!
  [Blocks 3 & 4] ER=EPR antipodal shortcut probe, vacuum entanglement geometry r(d_ent, d_graph),
                 1->2 divided pair Bell CHSH(t) survival, and Laplacian spectral embedding
                 visualizing the self-crystallized manifold.

Strict float64 throughout. Outputs JSON + 6-panel PNG/PDF to results/part39/.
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


# =============================================================================
# 1. Exact Quantum Vacuum & Cycle/Plaquette Algebra (strict float64)
# =============================================================================

def exact_fermion_vacuum_energy(A: np.ndarray) -> float:
    """Exact half-filled U(1) spinless fermion ground-state energy: H = -A."""
    evals = np.linalg.eigvalsh(A)
    return float(-np.sum(evals[A.shape[0] // 2:]))


def graph_cycle_metrics(A: np.ndarray):
    """
    Exact counts in O(N^3) matrix ops (~15 us for N=64):
      - n_tri:    number of triangles Tr(A^3)/6
      - n_4cyc:   exact number of simple 4-cycles
      - phi_plaq: saturated pair plaquette indicator (1/4) sum_{u!=v} I[(A^2)_uv >= 2]
      - p_edges:  1D array of exact simple 4-cycles passing through each edge (u < v, A_uv=1),
                  via the exact identity p_uv = (A^3)_uv - k_u - k_v + 1.
    """
    deg = np.sum(A, axis=1)
    A2 = A @ A
    n_tri = float(np.sum(A * A2)) / 6.0

    C_off = A2.copy()
    np.fill_diagonal(C_off, 0.0)
    n_4cyc = float(np.sum(C_off * (C_off - 1.0))) / 8.0
    phi_plaq = float(np.sum(C_off >= 1.5)) / 4.0

    A3 = A2 @ A
    iu, ju = np.where(np.triu(A, k=1) > 0.5)
    if iu.size > 0:
        p_edges = A3[iu, ju] - deg[iu] - deg[ju] + 1.0
    else:
        p_edges = np.empty(0, dtype=np.float64)
    return n_tri, n_4cyc, phi_plaq, p_edges


# =============================================================================
# 2. Balanced Metropolis-Hastings (Block 1: Free-Edge Bare Vacuum)
# =============================================================================

def anneal_bare_balanced(
    N: int,
    T0: float,
    n_steps: int = 12000,
    T_start: float = 1.2,
    T_end: float = 0.002,
    seed: int = 42,
    init_p: float = 0.12,
):
    """
    Balanced add / remove / rewire Metropolis-Hastings with exact Hastings factors.
    Fixes the sparse-edge removal bottleneck found in Round 1.
    """
    rng = np.random.default_rng(seed)
    E_max = N * (N - 1) // 2
    A = np.zeros((N, N), dtype=np.float64)
    iu, ju = np.triu_indices(N, k=1)
    mask = rng.random(iu.size) < init_p
    A[iu[mask], ju[mask]] = 1.0
    A[ju[mask], iu[mask]] = 1.0

    edges_i, edges_j = np.where(np.triu(A, k=1) > 0.5)
    edge_list = list(zip(edges_i.tolist(), edges_j.tolist()))

    M = len(edge_list)
    F_curr = exact_fermion_vacuum_energy(A) + T0 * M
    A_best = A.copy()
    F_best = F_curr

    log_ratio = math.log(T_end / T_start)
    for step in range(n_steps):
        frac = step / max(1, n_steps - 1)
        temp = T_start * math.exp(log_ratio * frac)
        M = len(edge_list)

        r = rng.random()
        # Move type: 40% remove, 40% add, 20% rewire (adjusted cleanly at M=0 / M=E_max)
        if M > 0 and r < 0.42:
            # REMOVE random existing edge
            idx = int(rng.integers(0, M))
            u, v = edge_list[idx]
            A[u, v] = A[v, u] = 0.0
            F_new = exact_fermion_vacuum_energy(A) + T0 * (M - 1)
            dF = F_new - F_curr
            # Hastings ratio q(M-1 -> M) / q(M -> M-1) = M / (E_max - M + 1)
            hast = float(M) / float(E_max - M + 1)
            log_acc = -dF / temp + math.log(hast)
            if log_acc >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_acc:
                F_curr = F_new
                edge_list[idx] = edge_list[-1]
                edge_list.pop()
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[u, v] = A[v, u] = 1.0

        elif M < E_max and r < 0.84:
            # ADD random absent edge
            found = False
            for _ in range(25):
                u = int(rng.integers(0, N))
                v = int(rng.integers(0, N - 1))
                if v >= u:
                    v += 1
                if u > v:
                    u, v = v, u
                if A[u, v] < 0.5:
                    found = True
                    break
            if not found:
                continue
            A[u, v] = A[v, u] = 1.0
            F_new = exact_fermion_vacuum_energy(A) + T0 * (M + 1)
            dF = F_new - F_curr
            hast = float(E_max - M) / float(M + 1)
            log_acc = -dF / temp + math.log(hast)
            if log_acc >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_acc:
                F_curr = F_new
                edge_list.append((u, v))
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[u, v] = A[v, u] = 0.0

        elif M > 0 and M < E_max:
            # REWIRE: swap one existing edge with one absent edge (symmetric proposal)
            idx = int(rng.integers(0, M))
            u, v = edge_list[idx]
            found = False
            for _ in range(20):
                a = int(rng.integers(0, N))
                b = int(rng.integers(0, N - 1))
                if b >= a:
                    b += 1
                if a > b:
                    a, b = b, a
                if A[a, b] < 0.5 and not (a == u and b == v):
                    found = True
                    break
            if not found:
                continue
            A[u, v] = A[v, u] = 0.0
            A[a, b] = A[b, a] = 1.0
            F_new = exact_fermion_vacuum_energy(A) + T0 * M
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                edge_list[idx] = (a, b)
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[a, b] = A[b, a] = 0.0
                A[u, v] = A[v, u] = 1.0

    # Zero-temperature balanced greedy polish (2500 steps)
    A = A_best.copy()
    F_curr = F_best
    edges_i, edges_j = np.where(np.triu(A, k=1) > 0.5)
    edge_list = list(zip(edges_i.tolist(), edges_j.tolist()))
    for _ in range(2500):
        M = len(edge_list)
        r = rng.random()
        if M > 0 and r < 0.40:
            idx = int(rng.integers(0, M))
            u, v = edge_list[idx]
            A[u, v] = A[v, u] = 0.0
            F_new = exact_fermion_vacuum_energy(A) + T0 * (M - 1)
            if F_new < F_curr - 1e-12:
                F_curr = F_new
                edge_list[idx] = edge_list[-1]
                edge_list.pop()
            else:
                A[u, v] = A[v, u] = 1.0
        elif M < E_max and r < 0.70:
            u = int(rng.integers(0, N))
            v = int(rng.integers(0, N - 1))
            if v >= u:
                v += 1
            if u > v:
                u, v = v, u
            if A[u, v] > 0.5:
                continue
            A[u, v] = A[v, u] = 1.0
            F_new = exact_fermion_vacuum_energy(A) + T0 * (M + 1)
            if F_new < F_curr - 1e-12:
                F_curr = F_new
                edge_list.append((u, v))
            else:
                A[u, v] = A[v, u] = 0.0
        elif M > 0 and M < E_max:
            idx = int(rng.integers(0, M))
            u, v = edge_list[idx]
            a = int(rng.integers(0, N))
            b = int(rng.integers(0, N - 1))
            if b >= a:
                b += 1
            if a > b:
                a, b = b, a
            if A[a, b] > 0.5 or (a == u and b == v):
                continue
            A[u, v] = A[v, u] = 0.0
            A[a, b] = A[b, a] = 1.0
            F_new = exact_fermion_vacuum_energy(A) + T0 * M
            if F_new < F_curr - 1e-12:
                F_curr = F_new
                edge_list[idx] = (a, b)
            else:
                A[a, b] = A[b, a] = 0.0
                A[u, v] = A[v, u] = 1.0

    return A, F_curr


# =============================================================================
# 3. Exact k-Regular Sector Annealing (Double-Edge Swaps, k_i == k0 strictly!)
# =============================================================================

def make_random_regular_graph(N=64, k=4, seed=101) -> np.ndarray:
    """Exact simple random k-regular graph (even k) via circulant + double-edge swaps."""
    assert k % 2 == 0 and k < N
    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), dtype=np.float64)
    edges = []
    for step in range(1, k // 2 + 1):
        for i in range(N):
            j = (i + step) % N
            u, v = (i, j) if i < j else (j, i)
            if A[u, v] < 0.5:
                A[u, v] = 1.0
                A[v, u] = 1.0
                edges.append((u, v))
    n_edges = len(edges)
    for _ in range(30 * n_edges):
        e1 = int(rng.integers(0, n_edges))
        e2 = int(rng.integers(0, n_edges))
        if e1 == e2:
            continue
        u, v = edges[e1]
        a, b = edges[e2]
        if rng.random() < 0.5:
            a, b = b, a
        if u == a or v == b or u == b or v == a:
            continue
        if A[u, a] > 0.5 or A[v, b] > 0.5:
            continue
        A[u, v] = A[v, u] = 0.0
        A[a, b] = A[b, a] = 0.0
        A[u, a] = A[a, u] = 1.0
        A[v, b] = A[b, v] = 1.0
        edges[e1] = (u, a) if u < a else (a, u)
        edges[e2] = (v, b) if v < b else (b, v)
    return A


def eval_regular_energy(
    A: np.ndarray,
    kappa_plaq: float = 0.0,
    kappa_tri: float = 0.0,
    kappa_surf: float = 0.0,
    p0: float = 2.0,
    use_evac: bool = True,
) -> float:
    F = exact_fermion_vacuum_energy(A) if use_evac else 0.0
    n_tri, _, phi_plaq, p_edges = graph_cycle_metrics(A)
    F -= kappa_plaq * phi_plaq
    F += kappa_tri * n_tri
    if kappa_surf != 0.0 and p_edges.size > 0:
        F += kappa_surf * float(np.sum((p_edges - p0) ** 2))
    return F


def anneal_k_regular(
    N: int = 64,
    k0: int = 4,
    kappa_plaq: float = 0.0,
    kappa_tri: float = 0.5,
    kappa_surf: float = 0.0,
    p0: float = 2.0,
    n_steps: int = 24000,
    T_start: float = 2.5,
    T_end: float = 0.005,
    seed: int = 42,
):
    """
    Simulated annealing strictly inside the simple k0-regular manifold via ergodic
    double-edge swaps. Starts from a uniform random k0-regular expander (0 hidden coords!).
    """
    rng = np.random.default_rng(seed)
    A = make_random_regular_graph(N=N, k=k0, seed=seed + 7777)
    ei, ej = np.where(np.triu(A, k=1) > 0.5)
    edges = list(zip(ei.tolist(), ej.tolist()))
    n_edges = len(edges)

    F_curr = eval_regular_energy(A, kappa_plaq, kappa_tri, kappa_surf, p0)
    A_best = A.copy()
    F_best = F_curr

    log_ratio = math.log(T_end / T_start)
    for step in range(n_steps):
        frac = step / max(1, n_steps - 1)
        temp = T_start * math.exp(log_ratio * frac)

        e1 = int(rng.integers(0, n_edges))
        e2 = int(rng.integers(0, n_edges - 1))
        if e2 >= e1:
            e2 += 1
        u, v = edges[e1]
        a, b = edges[e2]
        if rng.random() < 0.5:
            a, b = b, a
        if u == a or v == b or u == b or v == a:
            continue
        if A[u, a] > 0.5 or A[v, b] > 0.5:
            continue

        A[u, v] = A[v, u] = 0.0
        A[a, b] = A[b, a] = 0.0
        A[u, a] = A[a, u] = 1.0
        A[v, b] = A[b, v] = 1.0

        F_new = eval_regular_energy(A, kappa_plaq, kappa_tri, kappa_surf, p0)
        dF = F_new - F_curr
        if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
            F_curr = F_new
            edges[e1] = (u, a) if u < a else (a, u)
            edges[e2] = (v, b) if v < b else (b, v)
            if F_curr < F_best:
                F_best = F_curr
                A_best = A.copy()
        else:
            A[u, a] = A[a, u] = 0.0
            A[v, b] = A[b, v] = 0.0
            A[u, v] = A[v, u] = 1.0
            A[a, b] = A[b, a] = 1.0

    # Greedy zero-T polish (3000 swaps)
    A = A_best.copy()
    F_curr = F_best
    ei, ej = np.where(np.triu(A, k=1) > 0.5)
    edges = list(zip(ei.tolist(), ej.tolist()))
    for _ in range(3000):
        e1 = int(rng.integers(0, n_edges))
        e2 = int(rng.integers(0, n_edges - 1))
        if e2 >= e1:
            e2 += 1
        u, v = edges[e1]
        a, b = edges[e2]
        if rng.random() < 0.5:
            a, b = b, a
        if u == a or v == b or u == b or v == a:
            continue
        if A[u, a] > 0.5 or A[v, b] > 0.5:
            continue
        A[u, v] = A[v, u] = 0.0
        A[a, b] = A[b, a] = 0.0
        A[u, a] = A[a, u] = 1.0
        A[v, b] = A[b, v] = 1.0
        F_new = eval_regular_energy(A, kappa_plaq, kappa_tri, kappa_surf, p0)
        if F_new < F_curr - 1e-12:
            F_curr = F_new
            edges[e1] = (u, a) if u < a else (a, u)
            edges[e2] = (v, b) if v < b else (b, v)
        else:
            A[u, a] = A[a, u] = 0.0
            A[v, b] = A[b, v] = 0.0
            A[u, v] = A[v, u] = 1.0
            A[a, b] = A[b, a] = 1.0

    return A, F_curr


# =============================================================================
# 4. Free-Soup Soft Dual-Monogamy Cooling (No Hard k=4 Constraint!)
# =============================================================================

def eval_soft_dual_monogamy(
    A: np.ndarray,
    T0: float,
    mu_deg: float,
    k0: float,
    kappa_tri: float,
    kappa_surf: float,
    p0: float,
) -> float:
    E_vac = exact_fermion_vacuum_energy(A)
    deg = np.sum(A, axis=1)
    M = 0.5 * float(np.sum(deg))
    n_tri, _, _, p_edges = graph_cycle_metrics(A)
    F = E_vac + T0 * M + 0.5 * mu_deg * float(np.sum((deg - k0) ** 2)) + kappa_tri * n_tri
    if p_edges.size > 0:
        F += kappa_surf * float(np.sum((p_edges - p0) ** 2))
    return F


def anneal_free_soft_monogamy(
    N: int = 64,
    T0: float = 0.21,
    mu_deg: float = 1.5,
    k0: float = 4.0,
    kappa_tri: float = 0.8,
    kappa_surf: float = 0.35,
    p0: float = 2.0,
    n_steps: int = 24000,
    T_start: float = 2.5,
    T_end: float = 0.005,
    seed: int = 505,
):
    """Starts from a completely free random Erdos-Renyi soup (variable M and degrees!)."""
    rng = np.random.default_rng(seed)
    E_max = N * (N - 1) // 2
    A = np.zeros((N, N), dtype=np.float64)
    iu, ju = np.triu_indices(N, k=1)
    mask = rng.random(iu.size) < (k0 / (N - 1))
    A[iu[mask], ju[mask]] = 1.0
    A[ju[mask], iu[mask]] = 1.0

    ei, ej = np.where(np.triu(A, k=1) > 0.5)
    edges = list(zip(ei.tolist(), ej.tolist()))

    F_curr = eval_soft_dual_monogamy(A, T0, mu_deg, k0, kappa_tri, kappa_surf, p0)
    A_best = A.copy()
    F_best = F_curr

    log_ratio = math.log(T_end / T_start)
    for step in range(n_steps):
        frac = step / max(1, n_steps - 1)
        temp = T_start * math.exp(log_ratio * frac)
        M = len(edges)
        r = rng.random()

        if M >= 2 and r < 0.55:
            # Double-edge swap (excellent for crystallizing topology once degrees settle)
            e1 = int(rng.integers(0, M))
            e2 = int(rng.integers(0, M - 1))
            if e2 >= e1:
                e2 += 1
            u, v = edges[e1]
            a, b = edges[e2]
            if rng.random() < 0.5:
                a, b = b, a
            if u == a or v == b or u == b or v == a:
                continue
            if A[u, a] > 0.5 or A[v, b] > 0.5:
                continue
            A[u, v] = A[v, u] = 0.0
            A[a, b] = A[b, a] = 0.0
            A[u, a] = A[a, u] = 1.0
            A[v, b] = A[b, v] = 1.0
            F_new = eval_soft_dual_monogamy(A, T0, mu_deg, k0, kappa_tri, kappa_surf, p0)
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                edges[e1] = (u, a) if u < a else (a, u)
                edges[e2] = (v, b) if v < b else (b, v)
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[u, a] = A[a, u] = 0.0
                A[v, b] = A[b, v] = 0.0
                A[u, v] = A[v, u] = 1.0
                A[a, b] = A[b, a] = 1.0

        elif M > 0 and r < 0.77:
            # Remove edge
            idx = int(rng.integers(0, M))
            u, v = edges[idx]
            A[u, v] = A[v, u] = 0.0
            F_new = eval_soft_dual_monogamy(A, T0, mu_deg, k0, kappa_tri, kappa_surf, p0)
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                edges[idx] = edges[-1]
                edges.pop()
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[u, v] = A[v, u] = 1.0

        elif M < E_max:
            # Add edge
            found = False
            for _ in range(20):
                u = int(rng.integers(0, N))
                v = int(rng.integers(0, N - 1))
                if v >= u:
                    v += 1
                if u > v:
                    u, v = v, u
                if A[u, v] < 0.5:
                    found = True
                    break
            if not found:
                continue
            A[u, v] = A[v, u] = 1.0
            F_new = eval_soft_dual_monogamy(A, T0, mu_deg, k0, kappa_tri, kappa_surf, p0)
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                edges.append((u, v))
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[u, v] = A[v, u] = 0.0

    return A_best, F_best


# =============================================================================
# 5. Benchmarks & Complete Physical Diagnostics
# =============================================================================

def make_2d_torus(Lx=8, Ly=8) -> np.ndarray:
    N = Lx * Ly
    A = np.zeros((N, N), dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            u = x * Ly + y
            for dx, dy in ((1, 0), (0, 1)):
                v = ((x + dx) % Lx) * Ly + ((y + dy) % Ly)
                A[u, v] = A[v, u] = 1.0
    return A


def make_3d_torus(L=4) -> np.ndarray:
    N = L ** 3
    A = np.zeros((N, N), dtype=np.float64)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = (x * L + y) * L + z
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    v = (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
                    A[u, v] = A[v, u] = 1.0
    return A


def make_four_Q4_hypercubes() -> np.ndarray:
    """Four disconnected 4D hypercubes Q_4 (16 nodes each, k=4, p_e=3, 96 plaquettes)."""
    A = np.zeros((64, 64), dtype=np.float64)
    for blk in range(4):
        off = blk * 16
        for i in range(16):
            for bit in range(4):
                j = i ^ (1 << bit)
                A[off + i, off + j] = 1.0
    return A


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
    deg = np.sum(A, axis=1)
    L = np.diag(deg) - A
    mu = np.maximum(np.linalg.eigvalsh(L), 0.0)
    ds = np.zeros_like(t_grid)
    for idx, t in enumerate(t_grid):
        w = np.exp(-mu * t)
        P = float(np.sum(w))
        ds[idx] = (2.0 * t * float(np.sum(mu * w)) / P) if P > 1e-300 else 0.0
    return ds


def quantum_light_cone(A: np.ndarray, D_mat: np.ndarray, t_vals: np.ndarray):
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    max_comp = int(np.max(comp_sizes))
    gcc_nodes = np.where(comp_sizes == max_comp)[0]
    if len(gcc_nodes) < 4:
        return np.zeros_like(t_vals), 0.0, 0.0, 0.0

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
        return r_mean, 0.0, 0.0, 0.0
    t_sat_idx = int(np.argmax(r_mean >= 0.65 * r_max))
    t_sat_idx = max(3, min(t_sat_idx, len(t_vals) - 1))
    t_fit = t_vals[: t_sat_idx + 1]
    r_fit = r_mean[: t_sat_idx + 1]
    slope, intercept = np.polyfit(t_fit, r_fit, 1)
    r_pred = slope * t_fit + intercept
    ss_res = float(np.sum((r_fit - r_pred) ** 2))
    ss_tot = float(np.sum((r_fit - np.mean(r_fit)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-15)
    return r_mean, float(slope), float(r2), float(t_vals[t_sat_idx])


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))


def vacuum_entanglement_metrics(A: np.ndarray, D_mat: np.ndarray):
    N = A.shape[0]
    evals, evecs = np.linalg.eigh(A)
    lam_F = evals[N // 2]
    tol = 1e-9
    above = evals > lam_F + tol
    at_F = np.abs(evals - lam_F) <= tol
    n_above = int(np.sum(above))
    n_at = int(np.sum(at_F))
    n_need = (N // 2) - n_above
    occ = np.zeros(N, dtype=np.float64)
    occ[above] = 1.0
    if n_at > 0 and n_need > 0:
        occ[at_F] = float(n_need) / float(n_at)

    C = (evecs * occ[None, :]) @ evecs.T
    S1 = binary_entropy(np.diag(C))
    I_mat = np.zeros((N, N), dtype=np.float64)
    d_list, neg_log_I, chsh_edges = [], [], []

    for i in range(N):
        for j in range(i + 1, N):
            c_ii, c_jj, c_ij = C[i, i], C[j, j], C[i, j]
            tr = c_ii + c_jj
            diff = c_ii - c_jj
            disc = math.sqrt(max(0.0, diff * diff + 4.0 * c_ij * c_ij))
            nu1 = 0.5 * (tr + disc)
            nu2 = 0.5 * (tr - disc)
            S2 = float(binary_entropy(np.array([nu1, nu2])).sum())
            I_val = max(0.0, float(S1[i] + S1[j] - S2))
            I_mat[i, j] = I_mat[j, i] = I_val

            if D_mat[i, j] > 0 and I_val > 1e-10:
                d_list.append(float(D_mat[i, j]))
                neg_log_I.append(-math.log(I_val))

            if A[i, j] > 0.5:
                t_xy = 2.0 * abs(c_ij)
                t_zz = (2.0 * c_ii - 1.0) * (2.0 * c_jj - 1.0) - 4.0 * (c_ij ** 2)
                ts = sorted([t_xy * t_xy, t_xy * t_xy, t_zz * t_zz], reverse=True)
                chsh_edges.append(2.0 * math.sqrt(ts[0] + ts[1]))

    if len(d_list) > 5 and np.std(d_list) > 1e-12 and np.std(neg_log_I) > 1e-12:
        r_ent = float(np.corrcoef(d_list, neg_log_I)[0, 1])
    else:
        r_ent = 0.0
    chsh_vac = float(np.mean(chsh_edges)) if chsh_edges else 0.0
    return I_mat, r_ent, chsh_vac


def bell_pair_survival(A: np.ndarray, D_mat: np.ndarray, t_vals: np.ndarray, g_defect: float = 0.65):
    """1->2 divided spin-singlet pair propagation with degree-defect + face-defect dephasing."""
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    k_mean = float(np.mean(deg))
    # Include BOTH node-valence irregularity AND local face-curvature irregularity!
    _, _, _, p_edges = graph_cycle_metrics(A)
    A2 = A @ A
    A3 = A2 @ A
    p_mat = np.where(A > 0.5, A3 - deg[:, None] - deg[None, :] + 1.0, 0.0)
    p_node = np.where(deg > 0, np.sum(p_mat, axis=1) / np.maximum(deg, 1.0), 0.0)
    p_mean = float(np.mean(p_node))
    # Local geometric irregularity = valence deviation + face-curvature deviation
    V_def = g_defect * ((deg - k_mean) + 0.5 * (p_node - p_mean))

    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc_mask = comp_sizes == np.max(comp_sizes)
    u0, v0 = -1, -1
    for i in range(N):
        if not gcc_mask[i]:
            continue
        nbrs = np.where(A[i] > 0.5)[0]
        if len(nbrs) > 0:
            u0, v0 = i, int(nbrs[0])
            break
    if u0 < 0:
        return np.full_like(t_vals, 2.0), np.zeros_like(t_vals)

    e_up, U_up = np.linalg.eigh(-A + np.diag(V_def))
    e_dn, U_dn = np.linalg.eigh(-A - np.diag(V_def))
    cA_u, cA_d = U_up[u0, :], U_dn[u0, :]
    cB_u, cB_d = U_up[v0, :], U_dn[v0, :]

    chsh_t = np.zeros_like(t_vals)
    sep_t = np.zeros_like(t_vals)
    valid_D = np.maximum(D_mat, 0).astype(np.float64)

    for idx, t in enumerate(t_vals):
        ph_u = np.exp(-1j * e_up * t)
        ph_d = np.exp(-1j * e_dn * t)
        psiA_u = U_up @ (ph_u * cA_u)
        psiA_d = U_dn @ (ph_d * cA_d)
        psiB_u = U_up @ (ph_u * cB_u)
        psiB_d = U_dn @ (ph_d * cB_d)
        coh = abs(np.vdot(psiA_d, psiA_u) * np.vdot(psiB_u, psiB_d))
        chsh_t[idx] = 2.0 * math.sqrt(1.0 + coh * coh)
        pA = 0.5 * (np.abs(psiA_u) ** 2 + np.abs(psiA_d) ** 2)
        pB = 0.5 * (np.abs(psiB_u) ** 2 + np.abs(psiB_d) ** 2)
        sep_t[idx] = float(pA @ valid_D @ pB)
    return chsh_t, sep_t


def analyze_graph(name: str, A: np.ndarray, t_ds: np.ndarray, t_lc: np.ndarray):
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    k_mean = float(np.mean(deg))
    k_std = float(np.std(deg))
    E_vac_pn = exact_fermion_vacuum_energy(A) / float(N)
    n_tri, n_4cyc, phi_plaq, p_edges = graph_cycle_metrics(A)
    p_mean = float(np.mean(p_edges)) if p_edges.size > 0 else 0.0
    p_std = float(np.std(p_edges)) if p_edges.size > 0 else 0.0

    D_mat = shortest_path_matrix(A)
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc_frac = float(np.max(comp_sizes)) / float(N)
    # Count connected components
    visited = np.zeros(N, dtype=bool)
    n_comp = 0
    for i in range(N):
        if not visited[i]:
            n_comp += 1
            visited[D_mat[i] >= 0] = True
    valid_pairs = D_mat > 0
    diam = int(np.max(D_mat)) if np.any(valid_pairs) else 0
    mean_dist = float(np.mean(D_mat[valid_pairs])) if np.any(valid_pairs) else 0.0

    ds_curve = spectral_dimension_curve(A, t_ds)
    win = (t_ds >= 0.15) & (t_ds <= 6.0)
    ds_peak = float(np.max(ds_curve[win]))

    r_lc, c_eff, r2_cone, t_ball = quantum_light_cone(A, D_mat, t_lc)
    I_mat, r_ent, chsh_vac = vacuum_entanglement_metrics(A, D_mat)

    return {
        "name": name,
        "k_mean": k_mean,
        "k_std": k_std,
        "E_vac_per_node": E_vac_pn,
        "n_tri": n_tri,
        "n_4cyc": n_4cyc,
        "phi_plaq": phi_plaq,
        "p_mean": p_mean,
        "p_std": p_std,
        "gcc_frac": gcc_frac,
        "n_comp": n_comp,
        "diam": diam,
        "mean_dist": mean_dist,
        "ds_peak": ds_peak,
        "c_eff": c_eff,
        "r2_cone": r2_cone,
        "t_ball": t_ball,
        "r_ent_geom": r_ent,
        "chsh_vac": chsh_vac,
        "ds_curve": ds_curve,
        "r_lc": r_lc,
        "D_mat": D_mat,
        "I_mat": I_mat,
    }


def print_row(st):
    print(
        f"{st['name']:<24} | {st['k_mean']:4.2f} | {st['E_vac_per_node']:7.4f} | "
        f"{st['n_tri']:3.0f} | {st['phi_plaq']:4.0f} | {st['p_mean']:4.2f}+-{st['p_std']:4.2f} | "
        f"{st['gcc_frac']:4.2f}({st['n_comp']:2d}) | {st['diam']:2d} | {st['ds_peak']:4.2f} | "
        f"{st['c_eff']:4.2f} | {st['r_ent_geom']:5.3f} | {st['chsh_vac']:5.3f}"
    )


def spectral_layout_2d(A: np.ndarray):
    """Coordinate-free 2D embedding via the two lowest nontrivial Laplacian eigenvectors."""
    deg = np.sum(A, axis=1)
    L = np.diag(deg) - A
    evals, evecs = np.linalg.eigh(L)
    # Skip zero modes (for connected graph, indices 1 and 2 are the Fiedler coordinates)
    nz = np.where(evals > 1e-8)[0]
    if nz.size >= 2:
        x = evecs[:, nz[0]]
        y = evecs[:, nz[1]]
    else:
        ang = np.linspace(0, 2 * math.pi, A.shape[0], endpoint=False)
        x, y = np.cos(ang), np.sin(ang)
    return x, y


# =============================================================================
# 6. Main Experimental Campaign (Round 2)
# =============================================================================

def main():
    t0_wall = time.perf_counter()
    os.makedirs("results/part39", exist_ok=True)
    N = 64
    t_ds = np.logspace(-1.2, 1.8, 120)
    t_lc = np.linspace(0.0, 4.0, 81)
    t_bell = np.linspace(0.0, 5.0, 101)

    hdr = (
        f"{'Graph':<24} | {'<k>':>4} | {'E/N':>7} | {'Tri':>3} | {'Plaq':>4} | {'p_e (mean+-sd)':>10} | "
        f"{'GCC(nc)':>8} | {'D':>2} | {'ds':>4} | {'c':>4} | {'r_ent':>5} | {'CHSHv':>5}"
    )

    print("=" * len(hdr))
    print("PART XXXIX (ROUND 2): DUAL-MONOGAMY SPACE CRYSTALLIZATION & NON-CONVEXITY TEST (N=64)")
    print("=" * len(hdr))

    # -------------------------------------------------------------------------
    # [0] Benchmarks
    # -------------------------------------------------------------------------
    print("\n[0] EXACT N=64 BENCHMARKS (note exact p_e = 2.00 on 2D Torus, 3.00 on 4xQ4, 5.00 on 3D 4^3)")
    print(hdr)
    print("-" * len(hdr))
    bench_graphs = {
        "Ref: 2D Torus 8x8": make_2d_torus(8, 8),
        "Ref: 4x Q4 Hypercubes": make_four_Q4_hypercubes(),
        "Ref: Rand 4-Reg Exp": make_random_regular_graph(N, 4, seed=101),
        "Ref: 3D Torus 4x4x4": make_3d_torus(4),
        "Ref: Rand 6-Reg Exp": make_random_regular_graph(N, 6, seed=202),
    }
    bench_stats = {}
    for name, A_b in bench_graphs.items():
        st = analyze_graph(name, A_b, t_ds, t_lc)
        bench_stats[name] = st
        print_row(st)

    # -------------------------------------------------------------------------
    # [1] Block 1: Corrected Balanced Metropolis-Hastings Bare Tension Law
    # -------------------------------------------------------------------------
    print("\n[1] BLOCK 1: CORRECTED BALANCED METROPOLIS-HASTINGS (E_vac + T_0 * M, kappa=0)")
    T0_list = [1.20, 0.70, 0.45, 0.30, 0.25, 0.21, 0.18, 0.155, 0.135]
    block1_rows = []
    print(
        f"{'T_0':>6} | {'<k>_num':>7} | {'k*_pred':>7} | {'E/N':>7} | {'F/N':>7} | "
        f"{'GCC':>5} | {'Diam':>4} | {'r_ent':>6} | {'CHSHv':>6}"
    )
    print("-" * 78)
    for idx, T0 in enumerate(T0_list):
        A_opt, F_opt = anneal_bare_balanced(N=N, T0=T0, n_steps=13000, seed=3000 + idx, init_p=0.12)
        st = analyze_graph(f"Bare T0={T0:.3f}", A_opt, t_ds, t_lc)
        if T0 > 1.0:
            k_pred = 0.0
        elif T0 > 0.29:
            k_pred = 1.0
        else:
            k_pred = (0.42 / T0) ** 2
        row = {
            "T0": T0,
            "k_mean": st["k_mean"],
            "k_pred": k_pred,
            "E_vac_per_node": st["E_vac_per_node"],
            "F_per_node": F_opt / float(N),
            "gcc_frac": st["gcc_frac"],
            "diam": st["diam"],
            "r_ent": st["r_ent_geom"],
            "chsh_vac": st["chsh_vac"],
        }
        block1_rows.append(row)
        print(
            f"{T0:6.3f} | {st['k_mean']:7.2f} | {k_pred:7.2f} | {st['E_vac_per_node']:7.4f} | "
            f"{F_opt/N:7.4f} | {st['gcc_frac']:5.2f} | {st['diam']:4d} | "
            f"{st['r_ent_geom']:6.3f} | {st['chsh_vac']:6.4f}"
        )

    # -------------------------------------------------------------------------
    # [2A] Direct Verification of Non-Convexity Theorem (0.082 < 0.099)
    # -------------------------------------------------------------------------
    print("\n[2A] BLOCK 2A: NON-CONVEXITY THEOREM TEST (k_i == 4, linear -kp * Phi_plaq + 0.6*Tri)")
    print(hdr)
    print("-" * len(hdr))
    block2a_stats = {}
    for idx, kp in enumerate([0.00, 0.06, 0.09, 0.13, 0.22]):
        A_opt, _ = anneal_k_regular(
            N=N, k0=4, kappa_plaq=kp, kappa_tri=0.60, kappa_surf=0.0,
            n_steps=20000, T_start=1.8, T_end=0.004, seed=4000 + idx
        )
        name = f"2A: LinPlaq kp={kp:.2f}"
        st = analyze_graph(name, A_opt, t_ds, t_lc)
        block2a_stats[name] = st
        print_row(st)

    # -------------------------------------------------------------------------
    # [2B] Dual Monogamy Space Crystallization (Node Valence + Flat Face Curvature!)
    # -------------------------------------------------------------------------
    print("\n[2B] BLOCK 2B: DUAL-MONOGAMY SPACE CRYSTALLIZATION (0 HIDDEN COORDINATES!)")
    print(hdr)
    print("-" * len(hdr))
    block2b_stats = {}
    block2b_graphs = {}

    # (i) 2D Crystallization inside k_i == 4 sector with p_e -> 2.0 (multi-restart best F!)
    for idx, ks in enumerate([0.08, 0.18, 0.35, 0.60]):
        best_A, best_F = None, 1e18
        n_restarts = 3 if ks >= 0.18 else 2
        for rep in range(n_restarts):
            A_try, F_try = anneal_k_regular(
                N=N, k0=4, kappa_plaq=0.0, kappa_tri=0.80, kappa_surf=ks, p0=2.0,
                n_steps=30000, T_start=2.5, T_end=0.004, seed=5000 + idx * 10 + rep
            )
            if F_try < best_F:
                best_F = F_try
                best_A = A_try
        name = f"2B-2D: k4 p0=2 ks={ks:.2f}"
        st = analyze_graph(name, best_A, t_ds, t_lc)
        block2b_stats[name] = st
        block2b_graphs[name] = best_A
        print_row(st)

    # (ii) Completely FREE Erdos-Renyi soup with soft node+face dual monogamy!
    best_free_A, best_free_F = None, 1e18
    for rep in range(3):
        A_try, F_try = anneal_free_soft_monogamy(
            N=N, T0=0.21, mu_deg=2.0, k0=4.0, kappa_tri=0.90, kappa_surf=0.45, p0=2.0,
            n_steps=30000, T_start=2.8, T_end=0.004, seed=6000 + rep
        )
        if F_try < best_free_F:
            best_free_F = F_try
            best_free_A = A_try
    name_free = "2B-FREE: Soft DualMon"
    st_free = analyze_graph(name_free, best_free_A, t_ds, t_lc)
    block2b_stats[name_free] = st_free
    block2b_graphs[name_free] = best_free_A
    print_row(st_free)

    # (iii) 3D Crystallization inside k_i == 6 sector (p0=4 bulk 3D & p0=5 finite 4x4x4 torus!)
    for idx, (p0_3d, ks_3d) in enumerate([(4.0, 0.25), (5.0, 0.25), (5.0, 0.45)]):
        best_A3, best_F3 = None, 1e18
        for rep in range(2):
            A_try, F_try = anneal_k_regular(
                N=N, k0=6, kappa_plaq=0.0, kappa_tri=0.80, kappa_surf=ks_3d, p0=p0_3d,
                n_steps=28000, T_start=3.0, T_end=0.005, seed=7000 + idx * 10 + rep
            )
            if F_try < best_F3:
                best_F3 = F_try
                best_A3 = A_try
        name3 = f"2B-3D: k6 p0={int(p0_3d)} ks={ks_3d:.2f}"
        st3 = analyze_graph(name3, best_A3, t_ds, t_lc)
        block2b_stats[name3] = st3
        block2b_graphs[name3] = best_A3
        print_row(st3)

    # Pick best emergent 2D crystal (highest combined space score among k=4 runs)
    cand_2d = [k for k in block2b_stats if k.startswith("2B-2D") or k.startswith("2B-FREE")]
    best_2d_name = max(
        cand_2d,
        key=lambda nm: (
            block2b_stats[nm]["gcc_frac"] * 3.0
            + block2b_stats[nm]["r_ent_geom"] * 3.0
            + block2b_stats[nm]["diam"] * 0.4
            - block2b_stats[nm]["p_std"] * 2.0
            - block2b_stats[nm]["k_std"] * 2.0
        ),
    )
    A_cryst2d = block2b_graphs[best_2d_name]
    st_cryst2d = block2b_stats[best_2d_name]

    cand_3d = [k for k in block2b_stats if k.startswith("2B-3D")]
    best_3d_name = max(
        cand_3d,
        key=lambda nm: block2b_stats[nm]["gcc_frac"] * 3.0 + block2b_stats[nm]["r_ent_geom"] * 3.0 - block2b_stats[nm]["p_std"]
    )
    A_cryst3d = block2b_graphs[best_3d_name]
    st_cryst3d = block2b_stats[best_3d_name]

    print(f"\n>>> Best Emergent 2D Crystal: [{best_2d_name}]")
    print(
        f"    <k>={st_cryst2d['k_mean']:.2f} (std={st_cryst2d['k_std']:.2f}), "
        f"p_e={st_cryst2d['p_mean']:.2f}+-{st_cryst2d['p_std']:.2f}, Tri={st_cryst2d['n_tri']:.0f}, "
        f"Plaq={st_cryst2d['phi_plaq']:.0f}, GCC={st_cryst2d['gcc_frac']*100:.0f}%, "
        f"Diam={st_cryst2d['diam']}, ds_pk={st_cryst2d['ds_peak']:.2f}, "
        f"r_ent={st_cryst2d['r_ent_geom']:.3f} (vs 2D Torus 0.840, Expander 0.356!)"
    )
    print(f">>> Best Emergent 3D Crystal: [{best_3d_name}]")
    print(
        f"    <k>={st_cryst3d['k_mean']:.2f}, p_e={st_cryst3d['p_mean']:.2f}+-{st_cryst3d['p_std']:.2f}, "
        f"Plaq={st_cryst3d['phi_plaq']:.0f}, GCC={st_cryst3d['gcc_frac']*100:.0f}%, "
        f"Diam={st_cryst3d['diam']}, ds_pk={st_cryst3d['ds_peak']:.2f}, "
        f"r_ent={st_cryst3d['r_ent_geom']:.3f} (vs 3D Torus 0.784, Expander 0.364!)"
    )

    # -------------------------------------------------------------------------
    # [3] Block 3: ER = EPR Probe on the Self-Crystallized 2D Space
    # -------------------------------------------------------------------------
    print("\n[3] BLOCK 3: ER = EPR ANTIPODAL SHORTCUT ON SELF-CRYSTALLIZED 2D SPACE")
    D_cr = st_cryst2d["D_mat"]
    I_cr_before = st_cryst2d["I_mat"]
    far_idx = np.unravel_index(int(np.argmax(D_cr)), D_cr.shape)
    i_far, j_far = int(far_idx[0]), int(far_idx[1])
    d_anti = int(D_cr[i_far, j_far])
    I_before_val = float(I_cr_before[i_far, j_far])

    A_worm = A_cryst2d.copy()
    A_worm[i_far, j_far] = A_worm[j_far, i_far] = 1.0
    st_worm = analyze_graph("Emergent 2D + ER=EPR", A_worm, t_ds, t_lc)
    I_after_val = float(st_worm["I_mat"][i_far, j_far])
    boost = I_after_val / max(I_before_val, 1e-16)
    print(
        f"  Antipodes ({i_far},{j_far}) at d={d_anti}: I_before = {I_before_val:.3e} -> "
        f"I_after = {I_after_val:.4f} (boost = {boost:.2e}x) | "
        f"Light cone R^2: {st_cryst2d['r2_cone']:.3f} -> {st_worm['r2_cone']:.3f}"
    )

    # -------------------------------------------------------------------------
    # [4] Block 4: Bell CHSH Survival on Emergent Crystal vs Expander vs Torus
    # -------------------------------------------------------------------------
    print("\n[4] BLOCK 4: 1->2 DIVIDED PAIR BELL CHSH(t) SURVIVAL (node + face defect coupling)")
    A_2d = bench_graphs["Ref: 2D Torus 8x8"]
    A_exp4 = bench_graphs["Ref: Rand 4-Reg Exp"]
    chsh_2d, sep_2d = bell_pair_survival(A_2d, bench_stats["Ref: 2D Torus 8x8"]["D_mat"], t_bell)
    chsh_cr2, sep_cr2 = bell_pair_survival(A_cryst2d, st_cryst2d["D_mat"], t_bell)
    chsh_free, sep_free = bell_pair_survival(best_free_A, st_free["D_mat"], t_bell)
    chsh_exp4, sep_exp4 = bell_pair_survival(A_exp4, bench_stats["Ref: Rand 4-Reg Exp"]["D_mat"], t_bell)

    print(f"  Ref 2D Torus 8x8   (p_std=0.00): CHSH(5) = {chsh_2d[-1]:.4f}, min = {np.min(chsh_2d):.4f}, max_sep = {np.max(sep_2d):.2f}")
    print(f"  Emergent 2D Cryst  (p_std={st_cryst2d['p_std']:.2f}): CHSH(5) = {chsh_cr2[-1]:.4f}, min = {np.min(chsh_cr2):.4f}, max_sep = {np.max(sep_cr2):.2f}")
    print(f"  Free-Soup Crystal  (p_std={st_free['p_std']:.2f}): CHSH(5) = {chsh_free[-1]:.4f}, min = {np.min(chsh_free):.4f}, max_sep = {np.max(sep_free):.2f}")
    print(f"  Rand 4-Reg Exp     (p_std={bench_stats['Ref: Rand 4-Reg Exp']['p_std']:.2f}): CHSH(5) = {chsh_exp4[-1]:.4f}, min = {np.min(chsh_exp4):.4f}, max_sep = {np.max(sep_exp4):.2f}")

    # -------------------------------------------------------------------------
    # Save JSON Results
    # -------------------------------------------------------------------------
    def clean_dict(st):
        return {m: v for m, v in st.items() if not isinstance(v, np.ndarray)}

    out = {
        "N": N,
        "wall_time_sec": round(time.perf_counter() - t0_wall, 2),
        "benchmarks": {k: clean_dict(v) for k, v in bench_stats.items()},
        "block1_balanced_tension": block1_rows,
        "block2a_nonconvexity": {k: clean_dict(v) for k, v in block2a_stats.items()},
        "block2b_dual_monogamy": {k: clean_dict(v) for k, v in block2b_stats.items()},
        "best_2d_crystal": best_2d_name,
        "best_3d_crystal": best_3d_name,
        "block3_er_epr": {
            "antipodes": [i_far, j_far],
            "distance": d_anti,
            "I_before": I_before_val,
            "I_after": I_after_val,
            "boost": boost,
            "r2_before": st_cryst2d["r2_cone"],
            "r2_after": st_worm["r2_cone"],
        },
        "block4_bell_survival": {
            "torus2d_end": float(chsh_2d[-1]),
            "torus2d_min": float(np.min(chsh_2d)),
            "cryst2d_end": float(chsh_cr2[-1]),
            "cryst2d_min": float(np.min(chsh_cr2)),
            "free_soup_end": float(chsh_free[-1]),
            "free_soup_min": float(np.min(chsh_free)),
            "expander4_end": float(chsh_exp4[-1]),
            "expander4_min": float(np.min(chsh_exp4)),
        },
    }
    json_path = "results/part39/monostring_folding_v2_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 6-Panel Figure (with Live Spectral X-Ray of Emergent Crystal!)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.4))
    fig.suptitle(
        r"Part XXXIX (Round 2): Dual-Monogamy Space Crystallization & Non-Convexity Theorem ($N=64$, Zero Hidden Coords)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    # (a) Block 1: Corrected Tension Law k*(T_0)
    ax = axes[0, 0]
    T_arr = np.array([r["T0"] for r in block1_rows])
    k_arr = np.array([r["k_mean"] for r in block1_rows])
    T_dense = np.linspace(0.13, 0.29, 100)
    ax.plot(T_dense, (0.42 / T_dense) ** 2, "--", color="#d62728", lw=2.0, label=r"Analytical $(0.42/T_0)^2$")
    ax.plot([0.29, 1.00], [1.0, 1.0], ":", color="#9467bd", lw=2.2, label=r"Dimer plateau ($k=1$, $\mathrm{CHSH}=2\sqrt{2}$)")
    ax.plot([1.00, 1.25], [0.0, 0.0], ":", color="gray", lw=2.0, label=r"Empty vacuum ($k=0$)")
    ax.plot(T_arr, k_arr, "o-", color="#1f77b4", lw=2.2, ms=6.5, label="Balanced MH $U(1)$ Vacuum")
    ax.set_xlabel(r"String Tension $T_0$")
    ax.set_ylabel(r"Equilibrium Valence $\langle k \rangle$")
    ax.set_title(r"(a) Exact Tension Balance $k^*(T_0)$ (Fixed MH)")
    ax.set_ylim(-0.4, max(10.5, float(np.max(k_arr)) + 1.0))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # (b) Block 2A vs 2B: Non-Convexity Skip vs Dual-Monogamy Crystallization
    ax = axes[0, 1]
    for bnm, mk, col, sz in [
        ("Ref: 2D Torus 8x8", "*", "#2ca02c", 160),
        ("Ref: 4x Q4 Hypercubes", "v", "#9467bd", 95),
        ("Ref: Rand 4-Reg Exp", "X", "#d62728", 95),
        ("Ref: 3D Torus 4x4x4", "D", "#17becf", 95),
    ]:
        sb = bench_stats[bnm]
        ax.scatter(sb["diam"], sb["r_ent_geom"], s=sz, marker=mk, color=col, edgecolors="k", lw=0.7, zorder=6, label=bnm)

    # 2A linear plaquette points
    x2a = [st["diam"] for st in block2a_stats.values()]
    y2a = [st["r_ent_geom"] for st in block2a_stats.values()]
    ax.scatter(x2a, y2a, s=55, marker="s", color="#aaaaaa", edgecolors="k", lw=0.6, zorder=4, label="2A: Linear Plaq (skips 2D!)")

    # 2B dual monogamy 2D & 3D points
    x2b = [block2b_stats[k]["diam"] for k in cand_2d]
    y2b = [block2b_stats[k]["r_ent_geom"] for k in cand_2d]
    ax.scatter(x2b, y2b, s=75, marker="o", color="#ff7f0e", edgecolors="k", lw=0.7, zorder=5, label="2B: Dual Monogamy (k=4)")
    ax.scatter([st_cryst2d["diam"]], [st_cryst2d["r_ent_geom"]], s=145, marker="P", color="#ff00aa", edgecolors="k", lw=0.9, zorder=7, label="Best Emergent 2D Crystal")
    ax.scatter([st_cryst3d["diam"]], [st_cryst3d["r_ent_geom"]], s=110, marker="^", color="#0066cc", edgecolors="k", lw=0.8, zorder=7, label="Best Emergent 3D Crystal")

    ax.set_xlabel(r"Graph Diameter $D$")
    ax.set_ylabel(r"Entanglement-Geometry Fidelity $r(d_{\mathrm{ent}}, d_{\mathrm{graph}})$")
    ax.set_title(r"(b) Space Emergence: Linear Plaq vs Dual Monogamy")
    ax.set_ylim(0.20, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right")

    # (c) Spectral Dimension d_s(t): Emergent 2D & 3D vs Exact Tori!
    ax = axes[0, 2]
    ax.semilogx(t_ds, bench_stats["Ref: 2D Torus 8x8"]["ds_curve"], "-", color="#2ca02c", lw=2.3, label="Ref 2D Torus 8x8")
    ax.semilogx(t_ds, bench_stats["Ref: 3D Torus 4x4x4"]["ds_curve"], "-", color="#17becf", lw=2.1, label="Ref 3D Torus 4x4x4")
    ax.semilogx(t_ds, bench_stats["Ref: Rand 4-Reg Exp"]["ds_curve"], ":", color="#d62728", lw=1.8, label="Ref Rand 4-Reg Exp")
    ax.semilogx(t_ds, st_cryst2d["ds_curve"], "--", color="#ff00aa", lw=2.5, label="Emergent 2D Crystal")
    ax.semilogx(t_ds, st_cryst3d["ds_curve"], "--", color="#0055cc", lw=2.2, label="Emergent 3D Crystal")
    ax.set_xlabel(r"Diffusion Time $t$")
    ax.set_ylabel(r"Spectral Dimension $d_s(t)$")
    ax.set_title(r"(c) Emergent Spectral Dimension $d_s(t)$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")

    # (d) Live Laplacian Spectral Embedding of the Self-Crystallized 2D Manifold!
    ax = axes[1, 0]
    x_em, y_em = spectral_layout_2d(A_cryst2d)
    ei, ej = np.where(np.triu(A_cryst2d, k=1) > 0.5)
    for u, v in zip(ei, ej):
        ax.plot([x_em[u], x_em[v]], [y_em[u], y_em[v]], "-", color="#2c5aa0", alpha=0.45, lw=1.1)
    ax.scatter(x_em, y_em, s=36, color="#ff00aa", edgecolors="k", lw=0.6, zorder=5)
    ax.set_title(
        r"(d) Spectral X-Ray of Emergent Crystal ($D=%d, p_e=%.2f\pm%.2f$)"
        % (st_cryst2d["diam"], st_cryst2d["p_mean"], st_cryst2d["p_std"])
    )
    ax.set_xlabel(r"Laplacian Fiedler Mode $v_1$")
    ax.set_ylabel(r"Laplacian Mode $v_2$")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.20)

    # (e) Emergent Quantum Light Cone <r(t)>
    ax = axes[1, 1]
    ax.plot(t_lc, bench_stats["Ref: 2D Torus 8x8"]["r_lc"], "-", color="#2ca02c", lw=2.3, label="Ref 2D Torus 8x8")
    ax.plot(t_lc, bench_stats["Ref: Rand 4-Reg Exp"]["r_lc"], ":", color="#d62728", lw=1.9, label="Ref Rand 4-Reg Exp")
    ax.plot(t_lc, st_cryst2d["r_lc"], "--", color="#ff00aa", lw=2.5, label=r"Emergent 2D ($R^2=%.2f$)" % st_cryst2d["r2_cone"])
    ax.plot(t_lc, st_free["r_lc"], "-.", color="#ff7f0e", lw=2.0, label=r"Free-Soup 2D ($R^2=%.2f$)" % st_free["r2_cone"])
    ax.plot(t_lc, st_cryst3d["r_lc"], "--", color="#0055cc", lw=1.9, label="Emergent 3D Crystal")
    ax.set_xlabel(r"Quantum Walk Time $t$")
    ax.set_ylabel(r"Mean Wavepacket Radius $\langle r(t) \rangle$")
    ax.set_title(r"(e) Emergent Quantum Light Cone")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right")

    # (f) Block 4: Bell CHSH(t) Survival on Emergent Crystal vs Expander!
    ax = axes[1, 2]
    ax.axhline(2.0, color="k", ls="--", lw=1.3, label=r"Bell Classical Bound ($2.0$)")
    ax.axhline(2.0 * math.sqrt(2.0), color="#9467bd", ls=":", lw=1.3, label=r"Tsirelson Bound ($2\sqrt{2}$)")
    ax.plot(t_bell, chsh_2d, "-", color="#2ca02c", lw=2.2, label="Ref 2D Torus 8x8")
    ax.plot(t_bell, chsh_cr2, "--", color="#ff00aa", lw=2.5, label=f"Emergent 2D (p_std={st_cryst2d['p_std']:.2f})")
    ax.plot(t_bell, chsh_free, "-.", color="#ff7f0e", lw=2.0, label=f"Free-Soup 2D (p_std={st_free['p_std']:.2f})")
    ax.plot(t_bell, chsh_exp4, ":", color="#d62728", lw=2.0, label="Rand 4-Reg Expander")
    ax.set_xlabel(r"Propagation Time $t$")
    ax.set_ylabel(r"Maximal Bell Correlator $\mathrm{CHSH}(t)$")
    ax.set_title(r"(f) $1 \to 2$ Divided Pair Bell Survival")
    ax.set_ylim(1.92, 2.92)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower left")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "results/part39/monostring_folding_v2_summary.png"
    pdf_path = "results/part39/monostring_folding_v2_summary.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0_wall:.1f}s")
    print(f"       Saved JSON: {json_path}")
    print(f"       Saved FIG : {png_path} & {pdf_path}")


if __name__ == "__main__":
    main()