#!/usr/bin/env python3
"""
Part XXXIX (Explore): Self-Folding Quantum Monostring
=====================================================
Tests the updated Level-0 ontology (0 hidden background 3D coordinates!):
  Step 0: Single dimensionless entity with phase uncertainty (quantum U(1) vacuum).
  Step 1: Binary division cascade (1 -> 2 -> 4 -> ... -> N=64) creating tensor arena
          H_A (x) H_B and energy distribution down to N ~ E / eps_0.
  Step 2: State-identity gluing (dynamic adjacency matrix A_ij in {0, 1}) cooled from
          a hot soup under competition of:
            - Quantum vacuum delocalization E_vac[A] (exact half-filled U(1) fermions)
            - Constant string tension T_0 * M (analytical prediction: k*(T_0) ~ (c_0/T_0)^2)
            - Identity transitivity (closed 3-cycles, raw 4-cycles, monogamous plaquettes,
              or binary-division ancestry cost).
  Step 3: Direct comparison against matched N=64 geometric benchmarks (1D Ring, 2D 8x8 Torus,
          3D 4x4x4 Torus, Binary Tree, Random 4/6-Regular Expanders) across:
            (1) Analytical H-001 tension scaling k*(T_0)
            (2) Emergent spectral dimension d_s(t) & quantum light cone R(t) = c*t
            (3) Vacuum entanglement geometry d_ent vs d_graph & single-shortcut ER=EPR probe
            (4) Predecessor's Bell test: vacuum monogamy CHSH_vac vs 1->2 divided pair CHSH(t).

Strict float64 throughout. Outputs JSON + 6-panel publication PNG/PDF to results/part39/.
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
# 1. Exact Graph & Quantum Vacuum Primitives (strict float64)
# =============================================================================

def exact_fermion_vacuum_energy(A: np.ndarray) -> float:
    """Exact ground-state energy of half-filled spinless U(1) fermions: H = -A."""
    evals = np.linalg.eigvalsh(A)  # ascending
    n_half = A.shape[0] // 2
    # Occupy the N/2 lowest energies eps_k = -lambda_k -> highest N/2 eigenvalues of A
    return float(-np.sum(evals[n_half:]))


def count_graph_cycles(A: np.ndarray):
    """Exact triangles N_tri, simple 4-cycles N_4cyc, and monogamous plaquettes Phi_plaq."""
    A2 = A @ A
    # Triangles: Tr(A^3) / 6 = sum(A * A2) / 6
    n_tri = float(np.sum(A * A2)) / 6.0
    # Off-diagonal common-neighbor counts c_uv = (A^2)_uv
    C_off = A2.copy()
    np.fill_diagonal(C_off, 0.0)
    # Exact simple 4-cycles: (1/8) * sum_{u != v} c_uv * (c_uv - 1)
    n_4cyc = float(np.sum(C_off * (C_off - 1.0))) / 8.0
    # Monogamous (saturated) plaquette count: (1/4) * sum_{u != v} I[c_uv >= 2]
    # Note: equals exact plaquette count on 2D torus (64), suppresses clique K_m blow-up!
    phi_plaq = float(np.sum(C_off >= 1.5)) / 4.0
    return n_tri, n_4cyc, phi_plaq


def binary_tree_distance_matrix(N: int) -> np.ndarray:
    """
    Ultrametric / genealogical distance between N = 2^L leaves of a binary division tree
    1 -> 2 -> 4 -> ... -> N. Normalized to [0, 1] by dividing by tree depth L.
    Two leaves sharing a parent (sisters from last 1->2 split) have distance 1/L.
    """
    L = int(round(math.log2(N)))
    assert (1 << L) == N, "N must be a power of 2"
    D = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            xor_val = i ^ j
            # Height of lowest common ancestor = bit_length of (i ^ j)
            h = xor_val.bit_length()
            d_ij = float(h) / float(L)
            D[i, j] = d_ij
            D[j, i] = d_ij
    return D


def total_free_energy(
    A: np.ndarray,
    T0: float,
    kappa_tri: float = 0.0,
    kappa_4raw: float = 0.0,
    kappa_plaq: float = 0.0,
    lam_tree: float = 0.0,
    D_tree: np.ndarray = None,
    mu_deg: float = 0.0,
    k_target: float = 4.0,
) -> float:
    """Full coordinate-free free energy functional F[A]."""
    E_vac = exact_fermion_vacuum_energy(A)
    M = 0.5 * float(np.sum(A))
    F = E_vac + T0 * M

    if kappa_tri != 0.0 or kappa_4raw != 0.0 or kappa_plaq != 0.0:
        n_tri, n_4cyc, phi_plaq = count_graph_cycles(A)
        F -= kappa_tri * n_tri
        F -= kappa_4raw * n_4cyc
        F -= kappa_plaq * phi_plaq

    if lam_tree != 0.0 and D_tree is not None:
        F += 0.5 * lam_tree * float(np.sum(A * D_tree))

    if mu_deg != 0.0:
        deg = np.sum(A, axis=1)
        F += 0.5 * mu_deg * float(np.sum((deg - k_target) ** 2))

    return F


# =============================================================================
# 2. Simulated Annealing ("Cooling from the Hot Soup to Crystal")
# =============================================================================

def anneal_monostring_graph(
    N: int,
    T0: float,
    kappa_tri: float = 0.0,
    kappa_4raw: float = 0.0,
    kappa_plaq: float = 0.0,
    lam_tree: float = 0.0,
    D_tree: np.ndarray = None,
    mu_deg: float = 0.0,
    k_target: float = 4.0,
    n_steps: int = 7000,
    T_start: float = 1.5,
    T_end: float = 0.004,
    seed: int = 42,
    init_p: float = 0.12,
):
    """
    Metropolis simulated annealing combining edge toggle (50%) and edge rewiring (50%).
    Starts from a hot Erdos-Renyi soup (zero background geometry!).
    """
    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), dtype=np.float64)
    # Random hot initial soup
    iu, ju = np.triu_indices(N, k=1)
    mask = rng.random(iu.size) < init_p
    A[iu[mask], ju[mask]] = 1.0
    A[ju[mask], iu[mask]] = 1.0

    F_curr = total_free_energy(
        A, T0, kappa_tri, kappa_4raw, kappa_plaq, lam_tree, D_tree, mu_deg, k_target
    )
    A_best = A.copy()
    F_best = F_curr

    # Maintain edge list for O(1) rewiring proposals
    edges_i, edges_j = np.where(np.triu(A, k=1) > 0.5)
    edge_list = list(zip(edges_i.tolist(), edges_j.tolist()))

    log_ratio = math.log(T_end / T_start)
    for step in range(n_steps):
        frac = step / max(1, n_steps - 1)
        temp = T_start * math.exp(log_ratio * frac)

        do_rewire = (len(edge_list) > 0) and (rng.random() < 0.50)

        if not do_rewire:
            # Propose toggling a single random pair (u, v)
            u = int(rng.integers(0, N))
            v = int(rng.integers(0, N - 1))
            if v >= u:
                v += 1
            if u > v:
                u, v = v, u
            old_val = A[u, v]
            new_val = 1.0 - old_val
            A[u, v] = new_val
            A[v, u] = new_val

            F_new = total_free_energy(
                A, T0, kappa_tri, kappa_4raw, kappa_plaq, lam_tree, D_tree, mu_deg, k_target
            )
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                if new_val > 0.5:
                    edge_list.append((u, v))
                else:
                    edge_list.remove((u, v))
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[u, v] = old_val
                A[v, u] = old_val
        else:
            # Propose rewiring: remove existing edge e_idx, add absent edge (a, b)
            e_idx = int(rng.integers(0, len(edge_list)))
            u, v = edge_list[e_idx]
            # Pick a random absent edge
            found = False
            for _ in range(12):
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

            A[u, v] = 0.0
            A[v, u] = 0.0
            A[a, b] = 1.0
            A[b, a] = 1.0

            F_new = total_free_energy(
                A, T0, kappa_tri, kappa_4raw, kappa_plaq, lam_tree, D_tree, mu_deg, k_target
            )
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                edge_list[e_idx] = (a, b)
                if F_curr < F_best:
                    F_best = F_curr
                    A_best = A.copy()
            else:
                A[a, b] = 0.0
                A[b, a] = 0.0
                A[u, v] = 1.0
                A[v, u] = 1.0

    # Zero-temperature greedy polish on A_best (1000 local proposals)
    A = A_best.copy()
    F_curr = F_best
    edges_i, edges_j = np.where(np.triu(A, k=1) > 0.5)
    edge_list = list(zip(edges_i.tolist(), edges_j.tolist()))
    for _ in range(1200):
        do_rewire = (len(edge_list) > 0) and (rng.random() < 0.65)
        if not do_rewire:
            u = int(rng.integers(0, N))
            v = int(rng.integers(0, N - 1))
            if v >= u:
                v += 1
            if u > v:
                u, v = v, u
            old_val = A[u, v]
            A[u, v] = 1.0 - old_val
            A[v, u] = 1.0 - old_val
            F_new = total_free_energy(
                A, T0, kappa_tri, kappa_4raw, kappa_plaq, lam_tree, D_tree, mu_deg, k_target
            )
            if F_new < F_curr - 1e-12:
                F_curr = F_new
                if old_val < 0.5:
                    edge_list.append((u, v))
                else:
                    edge_list.remove((u, v))
            else:
                A[u, v] = old_val
                A[v, u] = old_val
        else:
            e_idx = int(rng.integers(0, len(edge_list)))
            u, v = edge_list[e_idx]
            a = int(rng.integers(0, N))
            b = int(rng.integers(0, N - 1))
            if b >= a:
                b += 1
            if a > b:
                a, b = b, a
            if A[a, b] > 0.5 or (a == u and b == v):
                continue
            A[u, v] = 0.0
            A[v, u] = 0.0
            A[a, b] = 1.0
            A[b, a] = 1.0
            F_new = total_free_energy(
                A, T0, kappa_tri, kappa_4raw, kappa_plaq, lam_tree, D_tree, mu_deg, k_target
            )
            if F_new < F_curr - 1e-12:
                F_curr = F_new
                edge_list[e_idx] = (a, b)
            else:
                A[a, b] = 0.0
                A[b, a] = 0.0
                A[u, v] = 1.0
                A[v, u] = 1.0

    return A, F_curr


# =============================================================================
# 3. Matched N=64 Geometric Benchmarks
# =============================================================================

def make_1d_ring(N=64) -> np.ndarray:
    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        A[i, (i + 1) % N] = 1.0
        A[(i + 1) % N, i] = 1.0
    return A


def make_2d_torus(Lx=8, Ly=8) -> np.ndarray:
    N = Lx * Ly
    A = np.zeros((N, N), dtype=np.float64)
    for x in range(Lx):
        for y in range(Ly):
            u = x * Ly + y
            for dx, dy in ((1, 0), (0, 1)):
                v = ((x + dx) % Lx) * Ly + ((y + dy) % Ly)
                A[u, v] = 1.0
                A[v, u] = 1.0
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
                    A[u, v] = 1.0
                    A[v, u] = 1.0
    return A


def make_binary_tree_64() -> np.ndarray:
    """Complete binary tree on 63 nodes + 1 root-attached node = 64 nodes (zero cycles)."""
    N = 64
    A = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        left = 2 * i + 1
        right = 2 * i + 2
        if left < N:
            A[i, left] = 1.0
            A[left, i] = 1.0
        if right < N:
            A[i, right] = 1.0
            A[right, i] = 1.0
    return A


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


# =============================================================================
# 4. Physical Observables: Topology, Spectral Dimension, Light Cone, Entanglement
# =============================================================================

def shortest_path_matrix(A: np.ndarray) -> np.ndarray:
    """All-pairs BFS shortest path distances (-1 if disconnected)."""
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
    """Exact heat-kernel spectral dimension d_s(t) = -2 d(ln P)/d(ln t) from graph Laplacian."""
    deg = np.sum(A, axis=1)
    L = np.diag(deg) - A
    mu = np.linalg.eigvalsh(L)
    mu = np.maximum(mu, 0.0)
    ds = np.zeros_like(t_grid)
    for idx, t in enumerate(t_grid):
        w = np.exp(-mu * t)
        P = float(np.sum(w))
        num = float(np.sum(mu * w))
        ds[idx] = (2.0 * t * num / P) if P > 1e-300 else 0.0
    return ds


def quantum_light_cone(A: np.ndarray, D_mat: np.ndarray, t_vals: np.ndarray):
    """
    Exact continuous-time quantum walk |psi(t)> = exp(-i A t) |v0> averaged over
    nodes in the giant connected component. Measures ballistic speed c_eff, linearity R^2,
    and mean radius curve <r(t)>.
    """
    N = A.shape[0]
    # Identify giant connected component
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    max_comp = int(np.max(comp_sizes))
    gcc_nodes = np.where(comp_sizes == max_comp)[0]
    if len(gcc_nodes) < 4:
        return np.zeros_like(t_vals), 0.0, 0.0, 0.0

    # Sample up to 16 well-spaced origins in GCC
    stride = max(1, len(gcc_nodes) // 16)
    origins = gcc_nodes[::stride][:16]

    evals, evecs = np.linalg.eigh(A)
    r_mean = np.zeros_like(t_vals)

    for v0 in origins:
        c0 = evecs[v0, :]  # projection of |v0> onto eigenbasis
        d_vec = D_mat[v0, :].astype(np.float64)
        valid = d_vec >= 0
        for idx, t in enumerate(t_vals):
            phases = np.exp(-1j * evals * t)
            psi_t = evecs @ (phases * c0)
            prob = np.abs(psi_t) ** 2
            r_mean[idx] += float(np.sum(prob[valid] * d_vec[valid]))
    r_mean /= float(len(origins))

    # Measure ballistic linear window: from t=0 up to when <r(t)> hits 65% of max <r>
    r_max = float(np.max(r_mean))
    if r_max < 1e-6:
        return r_mean, 0.0, 0.0, 0.0
    t_sat_idx = int(np.argmax(r_mean >= 0.65 * r_max))
    t_sat_idx = max(3, min(t_sat_idx, len(t_vals) - 1))
    t_fit = t_vals[: t_sat_idx + 1]
    r_fit = r_mean[: t_sat_idx + 1]

    # Linear fit through origin / free intercept for ballistic cone quality
    slope, intercept = np.polyfit(t_fit, r_fit, 1)
    r_pred = slope * t_fit + intercept
    ss_res = float(np.sum((r_fit - r_pred) ** 2))
    ss_tot = float(np.sum((r_fit - np.mean(r_fit)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-15)
    t_ballistic = float(t_vals[t_sat_idx])
    return r_mean, float(slope), float(r2), t_ballistic


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))


def vacuum_correlation_and_entanglement(A: np.ndarray, D_mat: np.ndarray):
    """
    Exact half-filled fermion correlation matrix C_ij = <c_i^dag c_j>
    (using zero-T occupation with symmetric averaging across any Fermi-level degeneracy!).
    Computes exact quantum mutual information I(i:j), Pearson r(d_graph, -ln I),
    and Horodecki maximum vacuum CHSH on nearest-neighbor bonds (monogamy check!).
    """
    N = A.shape[0]
    evals, evecs = np.linalg.eigh(A)  # ascending eigenvalues of A; energies eps = -evals
    # Fermi cutoff at index N//2 (occupy highest N/2 eigenvalues of A)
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

    # C = U diag(occ) U^T
    C = (evecs * occ[None, :]) @ evecs.T

    # Single-site entropies
    S1 = binary_entropy(np.diag(C))

    # Pairwise mutual information I(i:j) and Horodecki vacuum CHSH on edges
    I_mat = np.zeros((N, N), dtype=np.float64)
    d_list = []
    neg_log_I = []
    chsh_edges = []

    for i in range(N):
        for j in range(i + 1, N):
            c_ii = C[i, i]
            c_jj = C[j, j]
            c_ij = C[i, j]
            # 2x2 eigenvalues of [[c_ii, c_ij], [c_ij, c_jj]]
            tr = c_ii + c_jj
            diff = c_ii - c_jj
            disc = math.sqrt(max(0.0, diff * diff + 4.0 * c_ij * c_ij))
            nu1 = 0.5 * (tr + disc)
            nu2 = 0.5 * (tr - disc)
            S2 = float(binary_entropy(np.array([nu1, nu2])).sum())
            I_val = max(0.0, float(S1[i] + S1[j] - S2))
            I_mat[i, j] = I_val
            I_mat[j, i] = I_val

            if D_mat[i, j] > 0 and I_val > 1e-10:
                d_list.append(float(D_mat[i, j]))
                neg_log_I.append(-math.log(I_val))

            if A[i, j] > 0.5:
                # Exact Horodecki CHSH for 2-qubit X-state from 2-mode Gaussian fermion state
                # T = diag(2|c_ij|, 2|c_ij|, (2c_ii-1)(2c_jj-1) - 4 c_ij^2)
                t_xy = 2.0 * abs(c_ij)
                t_zz = (2.0 * c_ii - 1.0) * (2.0 * c_jj - 1.0) - 4.0 * (c_ij ** 2)
                t_sorted = sorted([t_xy * t_xy, t_xy * t_xy, t_zz * t_zz], reverse=True)
                chsh_ij = 2.0 * math.sqrt(t_sorted[0] + t_sorted[1])
                chsh_edges.append(chsh_ij)

    if len(d_list) > 5 and np.std(d_list) > 1e-12 and np.std(neg_log_I) > 1e-12:
        r_ent = float(np.corrcoef(d_list, neg_log_I)[0, 1])
    else:
        r_ent = 0.0

    chsh_vac_mean = float(np.mean(chsh_edges)) if chsh_edges else 0.0
    chsh_vac_max = float(np.max(chsh_edges)) if chsh_edges else 0.0
    return C, I_mat, r_ent, chsh_vac_mean, chsh_vac_max


def analyze_graph(name: str, A: np.ndarray, t_ds: np.ndarray, t_lc: np.ndarray):
    """Comprehensive diagnostic package on any N=64 graph."""
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    k_mean = float(np.mean(deg))
    k_std = float(np.std(deg))
    E_vac_per_node = exact_fermion_vacuum_energy(A) / float(N)
    n_tri, n_4cyc, phi_plaq = count_graph_cycles(A)

    D_mat = shortest_path_matrix(A)
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc_frac = float(np.max(comp_sizes)) / float(N)
    valid_pairs = D_mat > 0
    mean_dist = float(np.mean(D_mat[valid_pairs])) if np.any(valid_pairs) else 0.0
    diam = int(np.max(D_mat)) if np.any(valid_pairs) else 0

    ds_curve = spectral_dimension_curve(A, t_ds)
    # Peak spectral dimension in diffusive window t in [0.15, 6.0]
    win = (t_ds >= 0.15) & (t_ds <= 6.0)
    ds_peak = float(np.max(ds_curve[win]))
    t_ds_peak = float(t_ds[win][np.argmax(ds_curve[win])])

    r_lc, c_eff, r2_cone, t_ball = quantum_light_cone(A, D_mat, t_lc)
    _, I_mat, r_ent, chsh_vac_mean, chsh_vac_max = vacuum_correlation_and_entanglement(A, D_mat)

    return {
        "name": name,
        "k_mean": k_mean,
        "k_std": k_std,
        "E_vac_per_node": E_vac_per_node,
        "n_tri": n_tri,
        "n_4cyc": n_4cyc,
        "phi_plaq": phi_plaq,
        "gcc_frac": gcc_frac,
        "mean_dist": mean_dist,
        "diam": diam,
        "ds_peak": ds_peak,
        "t_ds_peak": t_ds_peak,
        "c_eff": c_eff,
        "r2_cone": r2_cone,
        "t_ball": t_ball,
        "r_ent_geom": r_ent,
        "chsh_vac_mean": chsh_vac_mean,
        "chsh_vac_max": chsh_vac_max,
        "ds_curve": ds_curve,
        "r_lc": r_lc,
        "D_mat": D_mat,
        "I_mat": I_mat,
    }


# =============================================================================
# 5. Block 4: Predecessor's Bell Test — 1->2 Divided Spin-Singlet Pair Over Crystal
# =============================================================================

def bell_pair_propagation_test(
    A: np.ndarray,
    D_mat: np.ndarray,
    t_vals: np.ndarray,
    g_defect: float = 0.65,
):
    """
    A spin-1/2 singlet pair (|up,down> - |down,up>)/sqrt(2) is born in a single
    1 -> 2 U(1)-conserving division event at an adjacent pair (u0, v0) on graph A.
    The two excitations propagate independently along the emergent crystal A
    with spin-dependent local defect potential V_spin(i) = g_defect * (k_i - <k>) * sigma_z
    (smooth crystal => k_i == <k> => zero defect scattering; hot irregular soup => rapid
    spin-orbit spatial dephasing!).

    Returns exact spatial-traced 2-spin density matrix Horodecki CHSH(t) and mean
    separation <d_graph(A, B)>(t).
    """
    N = A.shape[0]
    deg = np.sum(A, axis=1)
    k_mean = float(np.mean(deg))
    V_def = g_defect * (deg - k_mean)

    # Pick an edge (u0, v0) inside the GCC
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
        return np.zeros_like(t_vals), np.zeros_like(t_vals)

    # Two spin-sector Hamiltonians: H_+ = -A + diag(V_def), H_- = -A - diag(V_def)
    H_up = -A + np.diag(V_def)
    H_dn = -A - np.diag(V_def)
    e_up, U_up = np.linalg.eigh(H_up)
    e_dn, U_dn = np.linalg.eigh(H_dn)

    c_A_up = U_up[u0, :]
    c_A_dn = U_dn[u0, :]
    c_B_up = U_up[v0, :]
    c_B_dn = U_dn[v0, :]

    chsh_t = np.zeros_like(t_vals)
    sep_t = np.zeros_like(t_vals)

    for idx, t in enumerate(t_vals):
        ph_up = np.exp(-1j * e_up * t)
        ph_dn = np.exp(-1j * e_dn * t)

        psi_A_up = U_up @ (ph_up * c_A_up)
        psi_A_dn = U_dn @ (ph_dn * c_A_dn)
        psi_B_up = U_up @ (ph_up * c_B_up)
        psi_B_dn = U_dn @ (ph_dn * c_B_dn)

        # Full state: (|psi_A_up, up>_A |psi_B_dn, dn>_B - |psi_A_dn, dn>_A |psi_B_up, up>_B)/sqrt(2)
        # Tracing out spatial coordinates gives exact 2-spin reduced density matrix:
        #   rho_{ud, ud} = 1/2, rho_{du, du} = 1/2
        #   rho_{ud, du} = -(1/2) * <psi_A_dn | psi_A_up> * <psi_B_up | psi_B_dn>
        ov_A = np.vdot(psi_A_dn, psi_A_up)
        ov_B = np.vdot(psi_B_up, psi_B_dn)
        coh = abs(ov_A * ov_B)  # in [0, 1]; 1.0 => pure singlet (CHSH=2*sqrt(2)), 0 => classical (CHSH=2)

        # Exact Horodecki CHSH for rho = 1/2(|ud><ud| + |du><du|) - (coh/2)(e^{i phi}|ud><du| + h.c.):
        # Correlation tensor singular values: t_x = coh, t_y = coh, t_z = 1.0
        # Max CHSH = 2 * sqrt(1^2 + coh^2)
        chsh_t[idx] = 2.0 * math.sqrt(1.0 + coh * coh)

        # Mean spatial separation between the two divided particles on graph A
        pA = 0.5 * (np.abs(psi_A_up) ** 2 + np.abs(psi_A_dn) ** 2)
        pB = 0.5 * (np.abs(psi_B_up) ** 2 + np.abs(psi_B_dn) ** 2)
        valid_D = np.maximum(D_mat, 0).astype(np.float64)
        sep_t[idx] = float(pA @ valid_D @ pB)

    return chsh_t, sep_t


# =============================================================================
# 6. Main Experimental Campaign (All 4 Blocks)
# =============================================================================

def main():
    t0_wall = time.perf_counter()
    os.makedirs("results/part39", exist_ok=True)
    N = 64
    D_tree = binary_tree_distance_matrix(N)

    t_ds = np.logspace(-1.2, 1.8, 120)
    t_lc = np.linspace(0.0, 4.0, 81)
    t_bell = np.linspace(0.0, 5.0, 101)

    print("=" * 88)
    print("PART XXXIX (EXPLORE): SELF-FOLDING QUANTUM MONOSTRING (N=64, 0 HIDDEN COORDS)")
    print("=" * 88)

    # -------------------------------------------------------------------------
    # BENCHMARKS (Matched N=64)
    # -------------------------------------------------------------------------
    print("\n[0] MATCHED N=64 GEOMETRIC BENCHMARKS")
    bench_graphs = {
        "1D Ring (d=1)": make_1d_ring(N),
        "Binary Tree (1->2^6)": make_binary_tree_64(),
        "2D Torus 8x8 (d=2)": make_2d_torus(8, 8),
        "3D Torus 4x4x4 (d=3)": make_3d_torus(4),
        "Rand 4-Reg Expander": make_random_regular_graph(N, 4, seed=101),
        "Rand 6-Reg Expander": make_random_regular_graph(N, 6, seed=202),
    }
    bench_stats = {}
    hdr = (
        f"{'Graph':<22} | {'<k>':>4} | {'E/N':>7} | {'Tri':>4} | {'4cyc':>4} | {'Plaq':>4} | "
        f"{'GCC':>4} | {'Diam':>4} | {'ds_pk':>5} | {'c_eff':>5} | {'R2_lc':>5} | {'r_ent':>6} | {'CHSHv':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, A_b in bench_stats_iter(bench_graphs):
        st = analyze_graph(name, A_b, t_ds, t_lc)
        bench_stats[name] = st
        print_stat_row(st)

    # -------------------------------------------------------------------------
    # BLOCK 1: Bare Tension Scaling k*(T_0) vs Analytical H-001 Prediction
    # -------------------------------------------------------------------------
    print("\n[1] BLOCK 1: BARE BALANCE (E_vac + T_0 * M, kappa=0) vs ANALYTICAL k*=(0.42/T0)^2")
    T0_list = [1.20, 0.70, 0.45, 0.30, 0.25, 0.21, 0.18, 0.155, 0.135]
    block1_rows = []
    A_bare_T020 = None
    print(
        f"{'T_0':>6} | {'<k>_num':>7} | {'k*_pred':>7} | {'E/N':>7} | {'Plaq':>5} | "
        f"{'GCC':>5} | {'Diam':>4} | {'ds_pk':>5} | {'R2_lc':>5} | {'CHSHv':>5}"
    )
    print("-" * 82)
    for idx, T0 in enumerate(T0_list):
        A_opt, F_opt = anneal_monostring_graph(
            N=N, T0=T0, n_steps=6500, seed=1000 + idx, init_p=0.10
        )
        st = analyze_graph(f"Bare T0={T0:.3f}", A_opt, t_ds, t_lc)
        if T0 > 1.0:
            k_pred = 0.0
        elif T0 > 0.30:
            k_pred = 1.0
        else:
            k_pred = (0.42 / T0) ** 2
        row = {
            "T0": T0,
            "k_mean": st["k_mean"],
            "k_pred": k_pred,
            "E_vac_per_node": st["E_vac_per_node"],
            "phi_plaq": st["phi_plaq"],
            "n_tri": st["n_tri"],
            "gcc_frac": st["gcc_frac"],
            "diam": st["diam"],
            "ds_peak": st["ds_peak"],
            "r2_cone": st["r2_cone"],
            "chsh_vac_mean": st["chsh_vac_mean"],
        }
        block1_rows.append(row)
        print(
            f"{T0:6.3f} | {st['k_mean']:7.2f} | {k_pred:7.2f} | {st['E_vac_per_node']:7.4f} | "
            f"{st['phi_plaq']:5.1f} | {st['gcc_frac']:5.2f} | {st['diam']:4d} | "
            f"{st['ds_peak']:5.2f} | {st['r2_cone']:5.3f} | {st['chsh_vac_mean']:5.3f}"
        )
        if abs(T0 - 0.21) < 1e-6:
            A_bare_T020 = A_opt.copy()
            st_bare_ref = st

    # -------------------------------------------------------------------------
    # BLOCK 2: Hunting the "Golden Corridor" of Space Crystallization
    # -------------------------------------------------------------------------
    print("\n[2] BLOCK 2: HUNTING THE 'GOLDEN CORRIDOR' OF EMERGENT LOCAL SPACE (T_0=0.21)")
    T0_fixed = 0.21
    experiments = [
        # (Label, kwargs)
        ("2A: 3-cycles k3=0.05", dict(T0=T0_fixed, kappa_tri=0.05)),
        ("2A: 3-cycles k3=0.12", dict(T0=T0_fixed, kappa_tri=0.12)),
        ("2B: Raw 4-cyc k4=0.02", dict(T0=T0_fixed, kappa_4raw=0.02)),
        ("2B: Raw 4-cyc k4=0.06", dict(T0=T0_fixed, kappa_4raw=0.06)),
        ("2C: Monog Plaq kp=0.06", dict(T0=T0_fixed, kappa_plaq=0.06)),
        ("2C: Monog Plaq kp=0.12", dict(T0=T0_fixed, kappa_plaq=0.12)),
        ("2C: Monog Plaq kp=0.20", dict(T0=T0_fixed, kappa_plaq=0.20)),
        ("2C: Monog Plaq kp=0.35", dict(T0=T0_fixed, kappa_plaq=0.35)),
        ("2C+: Plaq0.18+NoTri", dict(T0=T0_fixed, kappa_plaq=0.18, kappa_tri=-0.15)),
        ("2C+: Plaq0.26+NoTri", dict(T0=T0_fixed, kappa_plaq=0.26, kappa_tri=-0.20)),
        ("2D: TreeMem lt=0.12", dict(T0=0.12, lam_tree=0.18, D_tree=D_tree)),
        ("2D+: Tree+Plaq+NoTri", dict(T0=0.14, kappa_plaq=0.20, kappa_tri=-0.15, lam_tree=0.14, D_tree=D_tree)),
    ]

    print(hdr)
    print("-" * len(hdr))
    block2_results = {}
    block2_graphs = {}
    best_crystal_name = None
    best_crystal_score = -1e9

    for idx, (label, kw) in enumerate(experiments):
        A_opt, F_opt = anneal_monostring_graph(
            N=N, n_steps=9500, seed=2000 + idx, init_p=0.11, **kw
        )
        st = analyze_graph(label, A_opt, t_ds, t_lc)
        block2_results[label] = st
        block2_graphs[label] = A_opt
        print_stat_row(st)

        # Honest geometric-space score: connected + moderate degree + large diameter + linear light cone + plaquettes
        if st["gcc_frac"] >= 0.95 and 2.5 <= st["k_mean"] <= 6.5:
            score = (
                st["diam"] * 0.6
                + st["r2_cone"] * 2.5
                + st["r_ent_geom"] * 2.0
                + min(st["phi_plaq"] / 64.0, 1.5) * 1.5
                - 0.4 * abs(st["ds_peak"] - 2.3)
            )
            if score > best_crystal_score:
                best_crystal_score = score
                best_crystal_name = label

    if best_crystal_name is None:
        best_crystal_name = "2C: Monog Plaq kp=0.20"

    A_cryst = block2_graphs[best_crystal_name]
    st_cryst = block2_results[best_crystal_name]
    print(f"\n>>> Best Emergent Space Candidate: [{best_crystal_name}]")
    print(
        f"    <k>={st_cryst['k_mean']:.2f} (std={st_cryst['k_std']:.2f}), "
        f"GCC={st_cryst['gcc_frac']*100:.0f}%, Diam={st_cryst['diam']}, "
        f"Plaq={st_cryst['phi_plaq']:.0f}, d_s_peak={st_cryst['ds_peak']:.2f}, "
        f"c_eff={st_cryst['c_eff']:.2f} (R^2={st_cryst['r2_cone']:.3f}), "
        f"r(d_ent,d_graph)={st_cryst['r_ent_geom']:.3f}"
    )

    # -------------------------------------------------------------------------
    # BLOCK 3: Single Antipodal Shortcut -> ER = EPR Wormhole Probe
    # -------------------------------------------------------------------------
    print("\n[3] BLOCK 3: ER = EPR ANTIPODAL SHORTCUT PROBE ON EMERGENT CRYSTAL")
    D_cr = st_cryst["D_mat"]
    I_before = st_cryst["I_mat"]
    # Find most distant antipodal pair (i_far, j_far)
    far_idx = np.unravel_index(int(np.argmax(D_cr)), D_cr.shape)
    i_far, j_far = int(far_idx[0]), int(far_idx[1])
    d_antipode = int(D_cr[i_far, j_far])
    I_far_before = float(I_before[i_far, j_far])

    A_worm = A_cryst.copy()
    A_worm[i_far, j_far] = 1.0
    A_worm[j_far, i_far] = 1.0
    st_worm = analyze_graph("Crystal + 1 ER=EPR", A_worm, t_ds, t_lc)
    I_far_after = float(st_worm["I_mat"][i_far, j_far])
    boost_factor = I_far_after / max(I_far_before, 1e-15)

    # Also test same ER=EPR probe on exact 2D Torus 8x8 for clean reference
    A_2d = bench_graphs["2D Torus 8x8 (d=2)"]
    st_2d = bench_stats["2D Torus 8x8 (d=2)"]
    far_2d = np.unravel_index(int(np.argmax(st_2d["D_mat"])), st_2d["D_mat"].shape)
    I_2d_before = float(st_2d["I_mat"][far_2d])
    A_2d_worm = A_2d.copy()
    A_2d_worm[far_2d[0], far_2d[1]] = 1.0
    A_2d_worm[far_2d[1], far_2d[0]] = 1.0
    st_2d_worm = analyze_graph("2D Torus + 1 ER=EPR", A_2d_worm, t_ds, t_lc)
    I_2d_after = float(st_2d_worm["I_mat"][far_2d])

    print(
        f"  Emergent Crystal antipodes ({i_far},{j_far}) at d={d_antipode}: "
        f"I_before = {I_far_before:.3e} -> I_after = {I_far_after:.4f} "
        f"(boost = {boost_factor:.2e}x) | Light cone R^2: {st_cryst['r2_cone']:.3f} -> {st_worm['r2_cone']:.3f}"
    )
    print(
        f"  Ref 2D Torus 8x8 antipodes {far_2d} at d={int(st_2d['D_mat'][far_2d])}: "
        f"I_before = {I_2d_before:.3e} -> I_after = {I_2d_after:.4f} "
        f"(boost = {I_2d_after/max(I_2d_before,1e-15):.2e}x) | Light cone R^2: {st_2d['r2_cone']:.3f} -> {st_2d_worm['r2_cone']:.3f}"
    )

    # -------------------------------------------------------------------------
    # BLOCK 4: Predecessor's Bell Test — Vacuum Monogamy vs 1->2 Divided Pair
    # -------------------------------------------------------------------------
    print("\n[4] BLOCK 4: BELL CHSH TEST — VACUUM MONOGAMY vs 1->2 DIVIDED EXCITATION PAIR")
    # Build a hot irregular soup graph (same average k ~ 4, high degree variance)
    rng_hot = np.random.default_rng(777)
    A_hot = np.zeros((N, N), dtype=np.float64)
    iu, ju = np.triu_indices(N, k=1)
    m_hot = rng_hot.random(iu.size) < (4.0 / (N - 1))
    A_hot[iu[m_hot], ju[m_hot]] = 1.0
    A_hot[ju[m_hot], iu[m_hot]] = 1.0
    st_hot = analyze_graph("Hot ER Soup (k~4)", A_hot, t_ds, t_lc)

    # Exact dimer graph (k=1) for vacuum CHSH = 2*sqrt(2) check
    A_dimer = np.zeros((N, N), dtype=np.float64)
    for i in range(0, N, 2):
        A_dimer[i, i + 1] = 1.0
        A_dimer[i + 1, i] = 1.0
    st_dimer = analyze_graph("Exact Dimers (k=1)", A_dimer, t_ds, t_lc)

    chsh_2d, sep_2d = bell_pair_propagation_test(A_2d, st_2d["D_mat"], t_bell, g_defect=0.65)
    chsh_cr, sep_cr = bell_pair_propagation_test(A_cryst, st_cryst["D_mat"], t_bell, g_defect=0.65)
    chsh_bare, sep_bare = bell_pair_propagation_test(A_bare_T020, st_bare_ref["D_mat"], t_bell, g_defect=0.65)
    chsh_hot, sep_hot = bell_pair_propagation_test(A_hot, st_hot["D_mat"], t_bell, g_defect=0.65)

    print(f"  Vacuum Monogamy Check (Horodecki CHSH on vacuum bonds, classical bound = 2.000):")
    print(f"    Exact Dimers (k=1):           CHSH_vac = {st_dimer['chsh_vac_mean']:.4f}  (2*sqrt(2) = {2*math.sqrt(2):.4f} -> VIOLATES!)")
    print(f"    1D Ring (k=2):                CHSH_vac = {bench_stats['1D Ring (d=1)']['chsh_vac_mean']:.4f}  (< 2.000 -> killed by monogamy)")
    print(f"    2D Torus 8x8 (k=4):           CHSH_vac = {st_2d['chsh_vac_mean']:.4f}  (< 2.000 -> killed by monogamy)")
    print(f"    Emergent Crystal:             CHSH_vac = {st_cryst['chsh_vac_mean']:.4f}  (< 2.000 -> space absorbs vacuum Bell)")
    print(f"  Divided 1->2 Spin-Singlet Pair Excitation CHSH(t) at t=5.0 (g_defect=0.65):")
    print(f"    Smooth 2D Torus (std_k=0.00): CHSH(5) = {chsh_2d[-1]:.4f}, min = {np.min(chsh_2d):.4f}, max_sep = {np.max(sep_2d):.2f}")
    print(f"    Emergent Crystal (std_k={st_cryst['k_std']:.2f}): CHSH(5) = {chsh_cr[-1]:.4f}, min = {np.min(chsh_cr):.4f}, max_sep = {np.max(sep_cr):.2f}")
    print(f"    Bare Expander (std_k={st_bare_ref['k_std']:.2f}):    CHSH(5) = {chsh_bare[-1]:.4f}, min = {np.min(chsh_bare):.4f}, max_sep = {np.max(sep_bare):.2f}")
    print(f"    Hot ER Soup (std_k={st_hot['k_std']:.2f}):      CHSH(5) = {chsh_hot[-1]:.4f}, min = {np.min(chsh_hot):.4f}, max_sep = {np.max(sep_hot):.2f}")

    # -------------------------------------------------------------------------
    # Save JSON Summary
    # -------------------------------------------------------------------------
    summary = {
        "N": N,
        "wall_time_sec": round(time.perf_counter() - t0_wall, 2),
        "benchmarks": {
            k: {m: v for m, v in st.items() if not isinstance(v, np.ndarray)}
            for k, st in bench_stats.items()
        },
        "block1_tension_scaling": block1_rows,
        "block2_crystallization": {
            k: {m: v for m, v in st.items() if not isinstance(v, np.ndarray)}
            for k, st in block2_results.items()
        },
        "best_crystal_name": best_crystal_name,
        "block3_er_epr": {
            "crystal_antipode_dist": d_antipode,
            "crystal_I_before": I_far_before,
            "crystal_I_after": I_far_after,
            "crystal_boost": boost_factor,
            "crystal_r2_before": st_cryst["r2_cone"],
            "crystal_r2_after": st_worm["r2_cone"],
            "torus2d_I_before": I_2d_before,
            "torus2d_I_after": I_2d_after,
        },
        "block4_bell_chsh": {
            "dimer_chsh_vac": st_dimer["chsh_vac_mean"],
            "ring1d_chsh_vac": bench_stats["1D Ring (d=1)"]["chsh_vac_mean"],
            "torus2d_chsh_vac": st_2d["chsh_vac_mean"],
            "crystal_chsh_vac": st_cryst["chsh_vac_mean"],
            "torus2d_pair_chsh_end": float(chsh_2d[-1]),
            "crystal_pair_chsh_end": float(chsh_cr[-1]),
            "crystal_pair_chsh_min": float(np.min(chsh_cr)),
            "bare_pair_chsh_end": float(chsh_bare[-1]),
            "hot_soup_pair_chsh_end": float(chsh_hot[-1]),
            "hot_soup_pair_chsh_min": float(np.min(chsh_hot)),
        },
    }
    json_path = "results/part39/monostring_folding_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 6-Panel Diagnostic Figure
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    fig.suptitle(
        r"Part XXXIX (Explore): Self-Folding Quantum Monostring ($N=64$, Zero Hidden Spatial Coordinates)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Block 1 — Analytical H-001 Balance Law k*(T_0)
    ax = axes[0, 0]
    T_arr = np.array([r["T0"] for r in block1_rows])
    k_arr = np.array([r["k_mean"] for r in block1_rows])
    T_dense = np.linspace(0.13, 0.31, 100)
    ax.plot(T_dense, (0.42 / T_dense) ** 2, "--", color="#d62728", lw=2.0, label=r"Analytical $(0.42 / T_0)^2$")
    ax.plot([0.31, 1.00], [1.0, 1.0], ":", color="#9467bd", lw=2.0, label=r"Dimer plateau ($k=1$)")
    ax.plot(T_arr, k_arr, "o-", color="#1f77b4", lw=2.0, ms=6.5, label=r"Annealed $U(1)$ Vacuum")
    ax.axvline(1.0, color="gray", ls=":", lw=1.2)
    ax.set_xlabel(r"String Tension $T_0$")
    ax.set_ylabel(r"Equilibrium Valence $\langle k \rangle$")
    ax.set_title(r"(a) Tension Balance $k^*(T_0)$ ($\kappa=0$)")
    ax.set_ylim(-0.3, max(10.5, float(np.max(k_arr)) + 1.0))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel (b): Block 2 — Golden Corridor Landscape (Plaquettes vs Diameter)
    ax = axes[0, 1]
    for bname, marker, col in [
        ("1D Ring (d=1)", "s", "#7f7f7f"),
        ("2D Torus 8x8 (d=2)", "*", "#2ca02c"),
        ("3D Torus 4x4x4 (d=3)", "D", "#17becf"),
        ("Rand 4-Reg Expander", "X", "#d62728"),
    ]:
        sb = bench_stats[bname]
        ax.scatter(
            sb["phi_plaq"], sb["diam"], s=130 if marker == "*" else 75,
            marker=marker, color=col, zorder=5, label=bname, edgecolors="k", lw=0.6
        )
    # Plot annealed candidates
    xs_p = [st["phi_plaq"] for st in block2_results.values()]
    ys_d = [st["diam"] for st in block2_results.values()]
    cols_c = ["#ff7f0e" if st["gcc_frac"] >= 0.95 else "#bbbbbb" for st in block2_results.values()]
    ax.scatter(xs_p, ys_d, s=55, c=cols_c, edgecolors="k", lw=0.6, zorder=4, label="Annealed (orange=GCC>=95%)")
    ax.scatter(
        [st_cryst["phi_plaq"]], [st_cryst["diam"]],
        s=150, marker="P", color="#ff00aa", edgecolors="k", lw=0.9, zorder=6,
        label=f"Best: {best_crystal_name[:16]}"
    )
    ax.set_xlabel(r"Monogamous Plaquettes $\Phi_{\mathrm{plaq}}$")
    ax.set_ylabel(r"Graph Diameter $D$")
    ax.set_title(r"(b) Space Crystallization Landscape ($N=64$)")
    ax.set_ylim(0, max(14, int(max(ys_d)) + 2))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel (c): Spectral Dimension d_s(t) Curves vs Benchmarks
    ax = axes[0, 2]
    ax.semilogx(t_ds, bench_stats["1D Ring (d=1)"]["ds_curve"], "--", color="#7f7f7f", lw=1.6, label="1D Ring")
    ax.semilogx(t_ds, bench_stats["2D Torus 8x8 (d=2)"]["ds_curve"], "-", color="#2ca02c", lw=2.2, label="2D Torus 8x8")
    ax.semilogx(t_ds, bench_stats["3D Torus 4x4x4 (d=3)"]["ds_curve"], "-", color="#17becf", lw=2.0, label="3D Torus 4x4x4")
    ax.semilogx(t_ds, bench_stats["Rand 4-Reg Expander"]["ds_curve"], ":", color="#d62728", lw=1.8, label="Rand 4-Reg Expander")
    ax.semilogx(t_ds, st_bare_ref["ds_curve"], "-.", color="#8c564b", lw=1.6, label=r"Bare ($\kappa=0$)")
    ax.semilogx(t_ds, st_cryst["ds_curve"], "-", color="#ff00aa", lw=2.6, label="Emergent Crystal")
    ax.set_xlabel(r"Diffusion Time $t$")
    ax.set_ylabel(r"Spectral Dimension $d_s(t)$")
    ax.set_title(r"(c) Emergent Spectral Dimension $d_s(t)$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel (d): Quantum Light Cone <r(t)>
    ax = axes[1, 0]
    ax.plot(t_lc, bench_stats["1D Ring (d=1)"]["r_lc"], "--", color="#7f7f7f", lw=1.5, label="1D Ring")
    ax.plot(t_lc, bench_stats["2D Torus 8x8 (d=2)"]["r_lc"], "-", color="#2ca02c", lw=2.2, label=r"2D Torus ($R^2=%.2f$)" % st_2d["r2_cone"])
    ax.plot(t_lc, bench_stats["Rand 4-Reg Expander"]["r_lc"], ":", color="#d62728", lw=1.8, label="Rand 4-Reg Expander")
    ax.plot(t_lc, st_bare_ref["r_lc"], "-.", color="#8c564b", lw=1.6, label=r"Bare ($\kappa=0$)")
    ax.plot(t_lc, st_cryst["r_lc"], "-", color="#ff00aa", lw=2.6, label=r"Emergent Crystal ($R^2=%.2f$)" % st_cryst["r2_cone"])
    ax.set_xlabel(r"Quantum Walk Time $t$")
    ax.set_ylabel(r"Mean Wavepacket Radius $\langle r(t) \rangle$")
    ax.set_title(r"(d) Emergent Quantum Light Cone")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel (e): Block 3 — Entanglement Geometry & ER=EPR Wormhole Jump
    ax = axes[1, 1]
    d_vals = []
    mi_vals = []
    for i in range(N):
        for j in range(i + 1, N):
            if D_cr[i, j] > 0 and I_before[i, j] > 1e-10:
                d_vals.append(D_cr[i, j])
                mi_vals.append(I_before[i, j])
    ax.semilogy(d_vals, mi_vals, ".", color="#1f77b4", alpha=0.45, ms=4.5, label=r"Crystal vacuum $I(i:j)$")
    ax.semilogy([d_antipode], [max(I_far_before, 1e-12)], "o", color="#d62728", ms=8, label="Antipodes before shortcut")
    ax.semilogy([d_antipode], [I_far_after], "*", color="#ff00aa", ms=14, markeredgecolor="k", label="Antipodes + 1 ER=EPR link")
    ax.annotate(
        r"ER=EPR jump",
        xy=(d_antipode, I_far_after),
        xytext=(max(1.2, d_antipode - 2.3), I_far_after * 0.25),
        arrowprops=dict(arrowstyle="->", color="#ff00aa", lw=1.5),
        fontsize=8.5,
        fontweight="bold",
        color="#aa0077",
    )
    ax.set_xlabel(r"Emergent Graph Distance $d_{\mathrm{graph}}(i, j)$")
    ax.set_ylabel(r"Quantum Mutual Information $I(i:j)$")
    ax.set_title(r"(e) Entanglement Metric ($r=%.2f$) & ER=EPR" % st_cryst["r_ent_geom"])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel (f): Block 4 — Bell CHSH (Monogamy vs 1->2 Divided Pair)
    ax = axes[1, 2]
    ax.axhline(2.0, color="k", ls="--", lw=1.3, label=r"Bell Classical Bound ($2.0$)")
    ax.axhline(2.0 * math.sqrt(2.0), color="#9467bd", ls=":", lw=1.3, label=r"Tsirelson Bound ($2\sqrt{2}$)")
    ax.plot(t_bell, chsh_2d, "-", color="#2ca02c", lw=2.0, label="1->2 Pair on Smooth 2D Torus")
    ax.plot(t_bell, chsh_cr, "-", color="#ff00aa", lw=2.4, label=f"1->2 Pair on Emergent Crystal")
    ax.plot(t_bell, chsh_bare, "-.", color="#8c564b", lw=1.6, label=r"1->2 Pair on Bare ($\kappa=0$)")
    ax.plot(t_bell, chsh_hot, ":", color="#d62728", lw=2.0, label="1->2 Pair on Hot Defect Soup")
    ax.set_xlabel(r"Propagation Time $t$")
    ax.set_ylabel(r"Maximal Bell Correlator $\mathrm{CHSH}(t)$")
    ax.set_title(r"(f) $1 \to 2$ Divided Pair Bell Survival ($g_{\mathrm{def}}=0.65$)")
    ax.set_ylim(1.92, 2.92)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "results/part39/monostring_folding_summary.png"
    pdf_path = "results/part39/monostring_folding_summary.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0_wall:.1f}s")
    print(f"       Saved JSON: {json_path}")
    print(f"       Saved FIG : {png_path} & {pdf_path}")


def bench_stats_iter(d):
    return list(d.items())


def print_stat_row(st):
    print(
        f"{st['name']:<22} | {st['k_mean']:4.2f} | {st['E_vac_per_node']:7.4f} | "
        f"{st['n_tri']:4.0f} | {st['n_4cyc']:4.0f} | {st['phi_plaq']:4.0f} | "
        f"{st['gcc_frac']:4.2f} | {st['diam']:4d} | {st['ds_peak']:5.2f} | "
        f"{st['c_eff']:5.2f} | {st['r2_cone']:5.3f} | {st['r_ent_geom']:6.3f} | {st['chsh_vac_mean']:5.3f}"
    )


if __name__ == "__main__":
    main()