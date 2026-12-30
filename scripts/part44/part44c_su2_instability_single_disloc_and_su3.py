import json
import os
import sys
import time
from collections import deque

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part43"))
from part43a_u1_flux_and_induced_maxwell import (
    BipartiteGraph,
    load_saved_graph,
    make_torus_2d,
    make_torus_3d,
    relax_u1,
)
from part43c_droplet_ceiling_and_defect_mass import make_torus_2d_2swap_dislocation
from part44b_su2_nonabelian_emergent_space import (
    quat_to_su2_batch,
    relax_su2,
    su2_energy_and_grad,
    su2_plaquette_diagnostics,
)


# =============================================================================
# 1. Single Fixed-Valence (k=6 everywhere!) 2-Swap Dislocation on 3D Torus L^3
# =============================================================================

def make_torus_3d_2swap_dislocation(L):
    """
    Swap two parallel x-edges on LxLxL torus:
      (0,0,0)-(1,0,0) and (0,1,1)-(1,1,1) -> (0,0,0)-(1,1,1) and (0,1,1)-(1,0,0).
    Check bipartiteness: (x+y+z)%2:
      u1=(0,0,0) [A:0], v1=(1,0,0) [B:1]
      u2=(0,1,1) [A:0], v2=(1,1,1) [B:1]
    Check non-edges: d(u1,v2)=3, d(u2,v1)=3 -> strictly valid k=6 bipartite 2-swap!
    """
    A = make_torus_3d(L)
    def idx(x, y, z):
        return ((x % L) * L + (y % L)) * L + (z % L)
    u1, v1 = idx(0, 0, 0), idx(1, 0, 0)
    u2, v2 = idx(0, 1, 1), idx(1, 1, 1)
    assert A[u1, v1] == 1 and A[u2, v2] == 1
    assert A[u1, v2] == 0 and A[u2, v1] == 0
    A[u1, v1] = A[v1, u1] = 0
    A[u2, v2] = A[v2, u2] = 0
    A[u1, v2] = A[v2, u1] = 1
    A[u2, v1] = A[v1, u2] = 1
    assert np.all(A.sum(axis=1) == 6), "3D 2-swap must preserve k=6 everywhere!"
    return A, [u1, v1, u2, v2]


# =============================================================================
# 2. Exact SU(3) (Gell-Mann Lie Algebra + Daleckii-Krein Analytic Gradient)
# =============================================================================

def build_su3_generators():
    """The 8 traceless Hermitian Gell-Mann matrices (Tr(T_a T_b) = 2 delta_ab)."""
    T = np.zeros((8, 3, 3), dtype=np.complex128)
    T[0, 0, 1] = T[0, 1, 0] = 1.0
    T[1, 0, 1] = -1j; T[1, 1, 0] = 1j
    T[2, 0, 0] = 1.0; T[2, 1, 1] = -1.0
    T[3, 0, 2] = T[3, 2, 0] = 1.0
    T[4, 0, 2] = -1j; T[4, 2, 0] = 1j
    T[5, 1, 2] = T[5, 2, 1] = 1.0
    T[6, 1, 2] = -1j; T[6, 2, 1] = 1j
    s3 = 1.0 / np.sqrt(3.0)
    T[7, 0, 0] = s3; T[7, 1, 1] = s3; T[7, 2, 2] = -2.0 * s3
    return T


SU3_T = build_su3_generators()


def su3_expm_and_dk_batch(params):
    """
    params: shape (M, 8) real -> A_e = sum_a params[e, a] * T_a (Hermitian, traceless)
    Returns U_e = exp(i * A_e) of shape (M, 3, 3) plus eigen-decomp (evals, evecs) for exact Daleckii-Krein grad.
    """
    A = np.einsum("ma,aij->mij", params, SU3_T)
    evals, evecs = np.linalg.eigh(A)  # (M, 3), (M, 3, 3)
    exp_l = np.exp(1j * evals)       # (M, 3)
    U = np.einsum("mik,mk,mjk->mij", evecs, exp_l, evecs.conj())
    return U, evals, evecs, exp_l


def su3_energy_and_grad(g, x_flat):
    """Exact vacuum energy PER COLOR COMPONENT: E^(1) = -(1/3) * sum s_k(B_SU3) and exact Daleckii-Krein grad."""
    params = x_flat.reshape((g.M, 8))
    U_links, evals, evecs, exp_l = su3_expm_and_dk_batch(params)

    B = np.zeros((3 * g.NA, 3 * g.NB), dtype=np.complex128)
    a3 = 3 * g.ea
    b3 = 3 * g.eb
    for i in range(3):
        for j in range(3):
            B[a3 + i, b3 + j] = -U_links[:, i, j]

    u, s, vh = np.linalg.svd(B, full_matrices=False)
    E_per_color = -(1.0 / 3.0) * float(np.sum(s))
    w_s = np.where(s > 1e-12, 1.0, 0.0)
    W = (u * w_s[None, :]) @ vh

    # Extract 3x3 blocks W_e: shape (M, 3, 3)
    W_blk = np.empty((g.M, 3, 3), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            W_blk[:, i, j] = W[a3 + i, b3 + j]

    # Daleckii-Krein: delta E = +(1/3) Re Tr(W_e^H delta U_e)
    # In eigenbasis of A_e: (V^H delta U V)_{pq} = i * Phi_{pq} * (V^H delta A V)_{pq}
    # where Phi_{pq} = (exp(i*l_p) - exp(i*l_q)) / (i*(l_p - l_q)), and Phi_{pp} = exp(i*l_p).
    # Let Wt = V^H W_blk V. Then Re Tr(W_blk^H delta U) = Re sum_{pq} conj(Wt_{pq}) * i * Phi_{pq} * (V^H delta A V)_{pq}
    # = Re Tr( [V (conj(i * Phi) * Wt) V^H]^H delta A )!
    Wt = np.einsum("mip,mij,mjq->mpq", evecs.conj(), W_blk, evecs)
    dl = evals[:, :, None] - evals[:, None, :]         # (M, 3, 3): l_p - l_q
    dexp = exp_l[:, :, None] - exp_l[:, None, :]       # exp(i l_p) - exp(i l_q)
    small = np.abs(dl) < 1e-7
    denom = np.where(small, 1.0, 1j * dl)
    mid_exp = np.exp(0.5j * (evals[:, :, None] + evals[:, None, :]))
    Phi = np.where(small, mid_exp, dexp / denom)

    # M_eig_{pq} = conj(i * Phi_{pq}) * Wt_{pq} = (-i * conj(Phi_{pq})) * Wt_{pq}
    # Then Re Tr( (V M_eig V^H)^H delta A ) = Re sum_{ij} conj(G_mat_{ij}) * delta A_{ij}
    # Since delta A is Hermitian, gradient wrt theta_a is (1/3) Re Tr( G_mat^H T_a )!
    M_eig = (-1j * Phi.conj()) * Wt
    G_mat = np.einsum("mip,mpq,mjq->mij", evecs, M_eig, evecs.conj())
    grad = (1.0 / 3.0) * np.real(np.einsum("mij,aij->ma", G_mat.conj(), SU3_T))
    return E_per_color, grad.ravel()


def su3_energy_only(g, x_flat):
    U_links, _, _, _ = su3_expm_and_dk_batch(x_flat.reshape((g.M, 8)))
    B = np.zeros((3 * g.NA, 3 * g.NB), dtype=np.complex128)
    a3 = 3 * g.ea
    b3 = 3 * g.eb
    for i in range(3):
        for j in range(3):
            B[a3 + i, b3 + j] = -U_links[:, i, j]
    s = np.linalg.svd(B, compute_uv=False)
    return -(1.0 / 3.0) * float(np.sum(s))


def su3_plaquette_diagnostics(g, x_flat):
    U_links, _, _, _ = su3_expm_and_dk_batch(x_flat.reshape((g.M, 8)))
    tr_third = np.empty(g.n_plaq, dtype=np.float64)
    by_base_a = [[] for _ in range(g.NA)]
    for p in range(g.n_plaq):
        e0, e1, e2, e3 = g.plaq_edges[p]
        a1, a2 = int(g.ea[e0]), int(g.ea[e1])
        U0, U1, U2, U3 = U_links[e0], U_links[e1], U_links[e2], U_links[e3]
        W_a1 = U0 @ U1.conj().T @ U2 @ U3.conj().T
        W_a2 = U2 @ U3.conj().T @ U0 @ U1.conj().T
        tr_third[p] = float(np.real(np.trace(W_a1))) / 3.0
        by_base_a[a1].append(W_a1)
        by_base_a[a2].append(W_a2)
    comm_vals = []
    for a in range(g.NA):
        wl = by_base_a[a]
        for i in range(len(wl)):
            for j in range(i + 1, len(wl)):
                comm = wl[i] @ wl[j] - wl[j] @ wl[i]
                comm_vals.append(float(np.linalg.norm(comm, ord="fro")) / np.sqrt(3.0))
    arr = np.array(comm_vals) if comm_vals else np.zeros(1)
    return {
        "mean_ReTr_over_3": float(np.mean(tr_third)),
        "mean_c_NA_su3": float(np.mean(arr)),
        "max_c_NA_su3": float(np.max(arr)),
        "frac_nonabelian_gt005": float(np.mean(arr > 0.05)),
    }


def relax_su3(g, n_seeds=2, maxiter=160, seed0=500):
    best_E = 1e30
    best_x = None
    seed_Es = []
    for s in range(n_seeds):
        rng = np.random.default_rng(seed0 + 191 * s)
        x0 = rng.normal(0.0, 0.9, size=8 * g.M)
        res = minimize(
            lambda x: su3_energy_and_grad(g, x),
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-7},
        )
        Ev, _ = su3_energy_and_grad(g, res.x)
        seed_Es.append(float(Ev))
        if Ev < best_E:
            best_E = float(Ev)
            best_x = res.x.copy()
    return best_E, best_x, seed_Es


# =============================================================================
# 3. Spatial Localization of Non-Abelian Commutator c_NA Around Defects / Curvature
# =============================================================================

def vertex_c_na_profile(g, x_su2):
    """Per-A-vertex mean and max gauge-invariant SU(2) commutator c_NA."""
    U_links, _, _ = quat_to_su2_batch(x_su2.reshape((g.M, 4)))
    by_base_a = [[] for _ in range(g.NA)]
    for p in range(g.n_plaq):
        e0, e1, e2, e3 = g.plaq_edges[p]
        a1, a2 = int(g.ea[e0]), int(g.ea[e1])
        U0, U1, U2, U3 = U_links[e0], U_links[e1], U_links[e2], U_links[e3]
        by_base_a[a1].append(U0 @ U1.conj().T @ U2 @ U3.conj().T)
        by_base_a[a2].append(U2 @ U3.conj().T @ U0 @ U1.conj().T)
    v_mean = np.zeros(g.NA)
    v_max = np.zeros(g.NA)
    for a in range(g.NA):
        wl = by_base_a[a]
        cs = []
        for i in range(len(wl)):
            for j in range(i + 1, len(wl)):
                comm = wl[i] @ wl[j] - wl[j] @ wl[i]
                cs.append(float(np.linalg.norm(comm, ord="fro")) / np.sqrt(2.0))
        if cs:
            v_mean[a] = float(np.mean(cs))
            v_max[a] = float(np.max(cs))
    return v_mean, v_max


def bfs_dist_from_set(A, seeds):
    N = A.shape[0]
    dist = np.full(N, -1, dtype=np.int32)
    q = deque()
    for s in seeds:
        dist[s] = 0
        q.append(int(s))
    while q:
        u = q.popleft()
        for v in np.flatnonzero(A[u]):
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(int(v))
    return dist


def main():
    t0 = time.time()
    os.makedirs("results/part44", exist_ok=True)
    print("=== PART 44C: Abelian Instability Test, Single 2D vs 3D Dislocation, SU(3) Ladder & Curvature Correlation ===")

    # Self-test SU(3) Daleckii-Krein gradient vs centered FD + U(1) embedding
    rng = np.random.default_rng(20261230)
    g4 = BipartiteGraph(make_torus_2d(4), "T2_4x4", p0=2)
    x3 = rng.normal(0.0, 0.7, size=8 * g4.M)
    E3_0, g3_a = su3_energy_and_grad(g4, x3)
    eps = 1e-6
    g3_fd = np.zeros_like(x3)
    for k in range(len(x3)):
        xp = x3.copy(); xp[k] += eps
        xm = x3.copy(); xm[k] -= eps
        g3_fd[k] = (su3_energy_only(g4, xp) - su3_energy_only(g4, xm)) / (2.0 * eps)
    su3_grad_err = float(np.max(np.abs(g3_a - g3_fd)))
    assert su3_grad_err < 1e-8, f"SU(3) grad err: {su3_grad_err}"
    print(f"[SELF-TEST] SU(3) Daleckii-Krein FD grad max_err = {su3_grad_err:.2e} -> PASS!")

    results = {"su3_grad_self_test": su3_grad_err}

    # -------------------------------------------------------------------------
    # TEST 1: Rigorous 12-seed U(1) Floor + Direct Tachyonic SU(2) Instability from U(1) Minimum
    # -------------------------------------------------------------------------
    print("\n--- TEST 1: 12-Seed U(1) Floor & Direct Tachyonic Instability of U(1) -> SU(2) ---")
    instab_out = {}
    for name, path, p0 in (
        ("Cryst_2D_N100_best", "results/part39/A_2d_N100_best.npy", 2),
        ("Cryst_3D_N216_best", "results/part39/A_3d_N216_best.npy", 4),
    ):
        g = BipartiteGraph(load_saved_graph(path), name, p0=p0)
        E_u1_12, th_u1_12, _, all_u1 = relax_u1(g, n_seeds=12, maxiter=240, seed0=1000)

        # Embed exact U(1) optimum into SU(2) + tiny 1e-3 non-Abelian kick in (sigma_1, sigma_2)
        q_kick = np.zeros((g.M, 4), dtype=np.float64)
        q_kick[:, 0] = np.cos(th_u1_12)
        q_kick[:, 3] = np.sin(th_u1_12)
        q_kick[:, 1] = rng.normal(0.0, 1e-3, size=g.M)
        q_kick[:, 2] = rng.normal(0.0, 1e-3, size=g.M)
        q_kick /= np.linalg.norm(q_kick, axis=1, keepdims=True)
        E_kicked_init, _ = su2_energy_and_grad(g, q_kick.ravel())

        res_roll = minimize(
            lambda x: su2_energy_and_grad(g, x),
            q_kick.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 240, "ftol": 1e-14, "gtol": 1e-8},
        )
        E_rolled, _ = su2_energy_and_grad(g, res_roll.x)
        diag_roll = su2_plaquette_diagnostics(g, res_roll.x)
        d_roll = E_rolled - E_u1_12
        print(f"  {name:20s} | U(1) best(12)={E_u1_12:10.5f} (range {min(all_u1):.4f}..{max(all_u1):.4f}) | "
              f"kicked_init={E_kicked_init:10.5f} -> rolled_SU2={E_rolled:10.5f} | "
              f"d={d_roll:+9.5f} | <c_NA>={diag_roll['mean_c_NA']:.4f} max={diag_roll['max_c_NA']:.4f}")
        instab_out[name] = {
            "E_u1_best12": float(E_u1_12),
            "E_u1_12_seeds": [float(v) for v in all_u1],
            "E_kicked_init": float(E_kicked_init),
            "E_rolled_su2": float(E_rolled),
            "delta_roll_minus_u1": float(d_roll),
            "rolled_diag": diag_roll,
        }
        if name == "Cryst_3D_N216_best":
            x_su2_3d_best = res_roll.x.copy()
            g_3d_best = g
    results["abelian_instability_test"] = instab_out

    # -------------------------------------------------------------------------
    # TEST 2: Clean Single 2-Swap Dislocation Control: 2D (8x8) vs 3D (4^3 & 6^3)
    # -------------------------------------------------------------------------
    print("\n--- TEST 2: Clean Control — Single Fixed-Valence 2-Swap Dislocation in 2D vs 3D ---")
    disloc_out = {}
    A_2d_sw = make_torus_2d_2swap_dislocation(8)
    A_3d4_sw, core_3d4 = make_torus_3d_2swap_dislocation(4)
    A_3d6_sw, core_3d6 = make_torus_3d_2swap_dislocation(6)

    for label, A, p0, core_verts in (
        ("T2_8x8_1disloc", A_2d_sw, 2, [0, 8, 2, 10]),
        ("T3_4x4x4_1disloc", A_3d4_sw, 4, core_3d4),
        ("T3_6x6x6_1disloc", A_3d6_sw, 4, core_3d6),
    ):
        g = BipartiteGraph(A, label, p0=p0)
        E_u1, th_u1, _, _ = relax_u1(g, n_seeds=5, maxiter=250, seed0=700)
        E_su2, x_su2, _, _ = relax_su2(g, n_seeds=3 if g.N > 120 else 4, maxiter=220 if g.N > 120 else 260, seed0=750)
        diag_su2 = su2_plaquette_diagnostics(g, x_su2)
        v_mean, v_max = vertex_c_na_profile(g, x_su2)
        dists = bfs_dist_from_set(A, core_verts)
        dist_A = dists[g.partA]
        by_dist = {}
        for r in sorted(set(int(d) for d in dist_A)):
            m = (dist_A == r)
            by_dist[str(r)] = {"n_A": int(np.sum(m)), "mean_c_NA": float(np.mean(v_mean[m])), "max_c_NA": float(np.max(v_max[m]))}

        d_s_u = E_su2 - E_u1
        print(f"  {label:18s} (N={g.N:3d}, plaq={g.n_plaq:3d}) | EU1={E_u1:10.5f} ESU2={E_su2:10.5f} | "
              f"d(SU2-U1)={d_s_u:+9.5f} | <c_NA>={diag_su2['mean_c_NA']:.4f} max={diag_su2['max_c_NA']:.4f}")
        d_str = ", ".join(f"r={r}:{by_dist[r]['mean_c_NA']:.4f}(max {by_dist[r]['max_c_NA']:.3f})" for r in sorted(by_dist.keys(), key=int)[:5])
        print(f"     radial c_NA from core: {d_str}")
        disloc_out[label] = {
            "N": g.N, "n_plaq": g.n_plaq, "E_u1": float(E_u1), "E_su2": float(E_su2),
            "delta_su2_minus_u1": float(d_s_u), "su2_diag": diag_su2, "radial_c_NA": by_dist,
        }
    results["single_dislocation_2d_vs_3d"] = disloc_out

    # -------------------------------------------------------------------------
    # TEST 3: SU(3) Color Gauge Group Ladder (U(1) -> SU(2) -> SU(3))
    # -------------------------------------------------------------------------
    print("\n--- TEST 3: Gauge Group Ladder U(1) -> SU(2) -> SU(3) (QCD Color Group!) ---")
    su3_out = {}
    for label, g_obj, E_u1_ref, E_su2_ref, n_sd, mit in (
        ("T3_4x4x4_1disloc", BipartiteGraph(A_3d4_sw, "T3_4x4x4_1disloc", p0=4),
         disloc_out["T3_4x4x4_1disloc"]["E_u1"], disloc_out["T3_4x4x4_1disloc"]["E_su2"], 3, 180),
        ("Cryst_2D_N100_best", BipartiteGraph(load_saved_graph("results/part39/A_2d_N100_best.npy"), "Cryst_2D_N100_best", p0=2),
         instab_out["Cryst_2D_N100_best"]["E_u1_best12"], instab_out["Cryst_2D_N100_best"]["E_rolled_su2"], 2, 160),
        ("Cryst_3D_N216_best", g_3d_best,
         instab_out["Cryst_3D_N216_best"]["E_u1_best12"], instab_out["Cryst_3D_N216_best"]["E_rolled_su2"], 2, 140),
    ):
        E_su3, x_su3, s_es = relax_su3(g_obj, n_seeds=n_sd, maxiter=mit, seed0=880)
        d3 = su3_plaquette_diagnostics(g_obj, x_su3)
        print(f"  {label:20s} | U1={E_u1_ref:10.5f} | SU2={E_su2_ref:10.5f} (d21={E_su2_ref-E_u1_ref:+.5f}) | "
              f"SU3={E_su3:10.5f} (d32={E_su3-E_su2_ref:+.5f}) | <c_NA3>={d3['mean_c_NA_su3']:.4f} max={d3['max_c_NA_su3']:.4f}")
        su3_out[label] = {
            "E_u1": float(E_u1_ref), "E_su2": float(E_su2_ref), "E_su3": float(E_su3),
            "d_su2_minus_u1": float(E_su2_ref - E_u1_ref), "d_su3_minus_su2": float(E_su3 - E_su2_ref),
            "su3_seeds": s_es, "su3_diag": d3,
        }
    results["su3_gauge_ladder"] = su3_out

    # -------------------------------------------------------------------------
    # TEST 4: Spatial Curvature vs Non-Abelian Yang-Mills Correlation on 3D N=216
    # -------------------------------------------------------------------------
    print("\n--- TEST 4: Geometric Curvature err2(u) vs Non-Abelian Yang-Mills c_NA(u) on 3D N=216 ---")
    v_mean_3d, v_max_3d = vertex_c_na_profile(g_3d_best, x_su2_3d_best)
    # Local vertex curvature error: sum of (p_e - 4)^2 and |p_e - 4| over edges incident to vertex a in A
    curv_sq_A = np.zeros(g_3d_best.NA)
    curv_abs_A = np.zeros(g_3d_best.NA)
    p_sum_A = np.zeros(g_3d_best.NA)
    for eid in range(g_3d_best.M):
        ia = int(g_3d_best.ea[eid])
        pe = float(g_3d_best.edge_plaq_count[eid])
        curv_sq_A[ia] += (pe - 4.0) ** 2
        curv_abs_A[ia] += abs(pe - 4.0)
        p_sum_A[ia] += pe
    rho_sq, p_sq = spearmanr(curv_sq_A, v_mean_3d)
    rho_ps, p_ps = spearmanr(p_sum_A, v_mean_3d)
    r_sq = float(np.corrcoef(curv_sq_A, v_mean_3d)[0, 1])
    print(f"  3D N=216 (108 A-sites): Spearman(err2, c_NA) = {rho_sq:+.4f} (p={p_sq:.3g}), Pearson = {r_sq:+.4f}")
    print(f"  3D N=216 (108 A-sites): Spearman(sum p_e, c_NA) = {rho_ps:+.4f} (p={p_ps:.3g})")
    results["curvature_cna_correlation_3d"] = {
        "spearman_err2_cNA": float(rho_sq), "p_err2": float(p_sq), "pearson_err2_cNA": r_sq,
        "spearman_sump_cNA": float(rho_ps), "p_sump": float(p_ps),
    }

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    out_p = "results/part44/part44c_su2_su3_audit_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_p}")


if __name__ == "__main__":
    main()