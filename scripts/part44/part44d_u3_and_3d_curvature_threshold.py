import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part43"))
from part43a_u1_flux_and_induced_maxwell import (
    BipartiteGraph,
    load_saved_graph,
    make_torus_2d,
    make_torus_3d,
    relax_u1,
)
from part43b_jb_phase_diagram_and_xray import check_f2_all_pi_solvable
from part43c_droplet_ceiling_and_defect_mass import make_random_k4_bipartite
from part44b_su2_nonabelian_emergent_space import relax_su2, su2_plaquette_diagnostics
from part44c_su2_instability_single_disloc_and_su3 import SU3_T


# =============================================================================
# 1. Exact General U(Nc) Lie Algebra + Daleckii-Krein Analytic Gradient (Nc=2,3)
# =============================================================================

def build_u_generators(nc):
    """Traceless SU(nc) Hermitian generators PLUS the U(1) hypercharge generator I_nc."""
    if nc == 2:
        T = np.zeros((4, 2, 2), dtype=np.complex128)
        T[0] = [[0, 1], [1, 0]]
        T[1] = [[0, -1j], [1j, 0]]
        T[2] = [[1, 0], [0, -1]]
        T[3] = [[1, 0], [0, 1]]  # U(1) hypercharge
        return T
    elif nc == 3:
        T = np.zeros((9, 3, 3), dtype=np.complex128)
        T[:8] = SU3_T
        T[8] = np.eye(3, dtype=np.complex128)  # U(1) hypercharge -> U(3) = (SU(3) x U(1))/Z3
        return T
    raise ValueError(f"Unsupported nc={nc}")


U_GENS = {2: build_u_generators(2), 3: build_u_generators(3)}


def unc_expm_batch(params, nc):
    T = U_GENS[nc]
    A = np.einsum("ma,aij->mij", params, T)
    evals, evecs = np.linalg.eigh(A)
    exp_l = np.exp(1j * evals)
    U = np.einsum("mik,mk,mjk->mij", evecs, exp_l, evecs.conj())
    return U, evals, evecs, exp_l


def unc_energy_and_grad(g, x_flat, nc):
    ng = nc * nc
    params = x_flat.reshape((g.M, ng))
    U_links, evals, evecs, exp_l = unc_expm_batch(params, nc)

    B = np.zeros((nc * g.NA, nc * g.NB), dtype=np.complex128)
    ac = nc * g.ea
    bc = nc * g.eb
    for i in range(nc):
        for j in range(nc):
            B[ac + i, bc + j] = -U_links[:, i, j]

    u, s, vh = np.linalg.svd(B, full_matrices=False)
    E_per_color = -(1.0 / nc) * float(np.sum(s))
    w_s = np.where(s > 1e-12, 1.0, 0.0)
    W = (u * w_s[None, :]) @ vh

    W_blk = np.empty((g.M, nc, nc), dtype=np.complex128)
    for i in range(nc):
        for j in range(nc):
            W_blk[:, i, j] = W[ac + i, bc + j]

    Wt = np.einsum("mip,mij,mjq->mpq", evecs.conj(), W_blk, evecs)
    dl = evals[:, :, None] - evals[:, None, :]
    dexp = exp_l[:, :, None] - exp_l[:, None, :]
    small = np.abs(dl) < 1e-7
    denom = np.where(small, 1.0, 1j * dl)
    mid_exp = np.exp(0.5j * (evals[:, :, None] + evals[:, None, :]))
    Phi = np.where(small, mid_exp, dexp / denom)

    M_eig = (-1j * Phi.conj()) * Wt
    G_mat = np.einsum("mip,mpq,mjq->mij", evecs, M_eig, evecs.conj())
    grad = (1.0 / nc) * np.real(np.einsum("mij,aij->ma", G_mat.conj(), U_GENS[nc]))
    return E_per_color, grad.ravel()


def unc_energy_only(g, x_flat, nc):
    U_links, _, _, _ = unc_expm_batch(x_flat.reshape((g.M, nc * nc)), nc)
    B = np.zeros((nc * g.NA, nc * g.NB), dtype=np.complex128)
    ac, bc = nc * g.ea, nc * g.eb
    for i in range(nc):
        for j in range(nc):
            B[ac + i, bc + j] = -U_links[:, i, j]
    s = np.linalg.svd(B, compute_uv=False)
    return -(1.0 / nc) * float(np.sum(s))


def unc_plaquette_diagnostics(g, x_flat, nc):
    U_links, _, _, _ = unc_expm_batch(x_flat.reshape((g.M, nc * nc)), nc)
    tr_re = np.empty(g.n_plaq, dtype=np.float64)
    by_base_a = [[] for _ in range(g.NA)]
    for p in range(g.n_plaq):
        e0, e1, e2, e3 = g.plaq_edges[p]
        a1, a2 = int(g.ea[e0]), int(g.ea[e1])
        U0, U1, U2, U3 = U_links[e0], U_links[e1], U_links[e2], U_links[e3]
        W_a1 = U0 @ U1.conj().T @ U2 @ U3.conj().T
        W_a2 = U2 @ U3.conj().T @ U0 @ U1.conj().T
        tr_re[p] = float(np.real(np.trace(W_a1))) / nc
        by_base_a[a1].append(W_a1)
        by_base_a[a2].append(W_a2)
    comm_vals = []
    for a in range(g.NA):
        wl = by_base_a[a]
        for i in range(len(wl)):
            for j in range(i + 1, len(wl)):
                comm = wl[i] @ wl[j] - wl[j] @ wl[i]
                comm_vals.append(float(np.linalg.norm(comm, ord="fro")) / np.sqrt(nc))
    arr = np.array(comm_vals) if comm_vals else np.zeros(1)
    return {
        "mean_ReTr_over_Nc": float(np.mean(tr_re)),
        "pi_center_frac": float(np.mean(tr_re < -0.99)),
        "mean_c_NA": float(np.mean(arr)),
        "max_c_NA": float(np.max(arr)),
        "frac_nonabelian_gt005": float(np.mean(arr > 0.05)),
    }


def relax_unc(g, nc, n_seeds=2, maxiter=160, seed0=900):
    best_E = 1e30
    best_x = None
    seed_Es = []
    ng = nc * nc
    for s in range(n_seeds):
        rng = np.random.default_rng(seed0 + 211 * s)
        x0 = rng.normal(0.0, 0.9, size=ng * g.M)
        res = minimize(
            lambda x: unc_energy_and_grad(g, x, nc),
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-7},
        )
        Ev, _ = unc_energy_and_grad(g, res.x, nc)
        seed_Es.append(float(Ev))
        if Ev < best_E:
            best_E = float(Ev)
            best_x = res.x.copy()
    return best_E, best_x, seed_Es


# =============================================================================
# 2. Progressive 3D Curvature Injection on T3_6x6x6 (n_swap = 0, 1, 2, 4, 8, 16, 32, 64)
# =============================================================================

def inject_k6_bipartite_swaps(A_base, n_swaps, seed=42):
    """Apply exactly n_swaps valid k=6 bipartite 2-swaps on a 3D bipartite graph."""
    rng = np.random.default_rng(seed)
    g0 = BipartiteGraph(A_base, "tmp", p0=4)
    A = A_base.copy()
    partA = g0.partA
    partB = g0.partB
    # Maintain list of A->B edges as (u in A, v in B)
    edges = [(int(partA[g0.ea[e]]), int(partB[g0.eb[e]])) for e in range(g0.M)]
    M = len(edges)
    done = 0
    tries = 0
    while done < n_swaps and tries < 50000:
        tries += 1
        i1 = int(rng.integers(0, M))
        i2 = int(rng.integers(0, M))
        if i1 == i2:
            continue
        u1, v1 = edges[i1]
        u2, v2 = edges[i2]
        if u1 == u2 or v1 == v2:
            continue
        if A[u1, v2] == 0 and A[u2, v1] == 0:
            A[u1, v1] = A[v1, u1] = 0
            A[u2, v2] = A[v2, u2] = 0
            A[u1, v2] = A[v2, u1] = 1
            A[u2, v1] = A[v1, u2] = 1
            edges[i1] = (u1, v2)
            edges[i2] = (u2, v1)
            done += 1
    assert done == n_swaps and np.all(A.sum(axis=1) == 6)
    return A


def main():
    t0 = time.time()
    os.makedirs("results/part44", exist_ok=True)
    print("=== PART 44D: U(2)/U(3) Hypercharge Restoration, 3D Yang-Mills Threshold & Part 44A Negative-HK Closure ===")

    # Self-test U(2) and U(3) FD gradients
    rng = np.random.default_rng(20261230)
    g4 = BipartiteGraph(make_torus_2d(4), "T2_4x4", p0=2)
    for nc in (2, 3):
        x = rng.normal(0.0, 0.7, size=(nc * nc) * g4.M)
        _, ga = unc_energy_and_grad(g4, x, nc)
        eps = 1e-6
        gfd = np.zeros_like(x)
        for k in range(len(x)):
            xp = x.copy(); xp[k] += eps
            xm = x.copy(); xm[k] -= eps
            gfd[k] = (unc_energy_only(g4, xp, nc) - unc_energy_only(g4, xm, nc)) / (2.0 * eps)
        err = float(np.max(np.abs(ga - gfd)))
        assert err < 1e-8, f"U({nc}) grad err: {err}"
        print(f"[SELF-TEST] U({nc}) Daleckii-Krein FD grad max_err = {err:.2e} -> PASS!")

    results = {}

    # -------------------------------------------------------------------------
    # TEST 1: Full Gauge Group Comparison U(1) vs SU(2) vs U(2) vs pure SU(3) vs U(3)
    # -------------------------------------------------------------------------
    print("\n--- TEST 1: Full Gauge Group Ladder on Emerg. 2D (N=100) & Bulk 3D (N=216) ---")
    d44c = json.load(open("results/part44/part44c_su2_su3_audit_results.json", encoding="utf-8"))
    d44b = json.load(open("results/part44/part44b_su2_results.json", encoding="utf-8"))

    ladder = {}
    for name, path, p0, n_sd, mit in (
        ("Cryst_2D_N100_best", "results/part39/A_2d_N100_best.npy", 2, 2, 180),
        ("Cryst_3D_N216_best", "results/part39/A_3d_N216_best.npy", 4, 2, 150),
    ):
        g = BipartiteGraph(load_saved_graph(path), name, p0=p0)
        E_u1 = d44c["abelian_instability_test"][name]["E_u1_best12"]
        E_su2 = d44b["graphs"][name]["E_su2_per_color"]
        E_su3 = d44c["su3_gauge_ladder"][name]["E_su3"]

        E_u2, x_u2, s_u2 = relax_unc(g, nc=2, n_seeds=n_sd, maxiter=mit, seed0=910)
        d_u2 = unc_plaquette_diagnostics(g, x_u2, nc=2)

        E_u3, x_u3, s_u3 = relax_unc(g, nc=3, n_seeds=n_sd, maxiter=mit, seed0=920)
        d_u3 = unc_plaquette_diagnostics(g, x_u3, nc=3)

        print(f"\n  [{name}] (N={g.N}, plaq={g.n_plaq})")
        print(f"    U(1)      : E={E_u1:10.5f} (E/N={E_u1/g.N:.6f})")
        print(f"    SU(2)     : E={E_su2:10.5f} (E/N={E_su2/g.N:.6f}) | d vs U(1) = {E_su2-E_u1:+.5f}")
        print(f"    U(2)      : E={E_u2:10.5f} (E/N={E_u2/g.N:.6f}) | d vs SU(2)= {E_u2-E_su2:+.5f} | ReTr/2={d_u2['mean_ReTr_over_Nc']:+.4f} <cNA>={d_u2['mean_c_NA']:.4f} max={d_u2['max_c_NA']:.4f}")
        print(f"    pure SU(3): E={E_su3:10.5f} (E/N={E_su3/g.N:.6f}) | d vs SU(2)= {E_su3-E_su2:+.5f} (det(-I3)=-1 penalty!)")
        print(f"    U(3)      : E={E_u3:10.5f} (E/N={E_u3/g.N:.6f}) | d vs SU(2)= {E_u3-E_su2:+.5f} | ReTr/3={d_u3['mean_ReTr_over_Nc']:+.4f} <cNA>={d_u3['mean_c_NA']:.4f} max={d_u3['max_c_NA']:.4f} NA>0.05={100*d_u3['frac_nonabelian_gt005']:.1f}%")
        ladder[name] = {
            "E_u1": E_u1, "E_su2": E_su2, "E_u2": E_u2, "E_su3_pure": E_su3, "E_u3": E_u3,
            "d_u2_minus_su2": E_u2 - E_su2, "d_u3_minus_su2": E_u3 - E_su2, "d_u3_minus_u1": E_u3 - E_u1,
            "u2_seeds": s_u2, "u3_seeds": s_u3, "u2_diag": d_u2, "u3_diag": d_u3,
        }
    results["full_gauge_ladder"] = ladder

    # -------------------------------------------------------------------------
    # TEST 2: Exact 3D Curvature Awakening Threshold (n_swap = 0, 1, 2, 4, 8, 16, 32, 64 on 6x6x6)
    # -------------------------------------------------------------------------
    print("\n--- TEST 2: 3D Yang-Mills Awakening Curve vs Curvature Density (T3_6x6x6 + n_swap k=6 2-swaps) ---")
    print("  swaps | err2  plaq | GF2  coker |   E_U1     E_SU2    | d(SU2-U1) | <sinPhi> <c_NA>  max_cNA NA>0.05")
    print("  " + "-" * 98)
    A3_flat = make_torus_3d(6)
    thresh_rows = []
    for n_sw in (0, 1, 2, 4, 8, 16, 32, 64):
        A_cur = A3_flat.copy() if n_sw == 0 else inject_k6_bipartite_swaps(A3_flat, n_sw, seed=2026 + n_sw)
        g = BipartiteGraph(A_cur, f"T3_sw{n_sw}", p0=4)
        err2 = float(np.sum((g.edge_plaq_count - 4) ** 2))
        solv, rank_f2, _, _ = check_f2_all_pi_solvable(g.C)
        coker = int(g.n_plaq - rank_f2)

        E_u1, _, _, _ = relax_u1(g, n_seeds=3, maxiter=200, seed0=400 + n_sw)
        E_su2, x_su2, _, _ = relax_su2(g, n_seeds=2, maxiter=180, seed0=500 + n_sw)
        diag = su2_plaquette_diagnostics(g, x_su2)
        d21 = E_su2 - E_u1
        print(f"  {n_sw:5d} | {err2:5.0f} {g.n_plaq:4d} | {str(solv):5s} {coker:4d} | "
              f"{E_u1:9.4f} {E_su2:9.4f} | {d21:+9.5f} | "
              f"{diag['mean_sin_phi']:8.4f} {diag['mean_c_NA']:7.4f} {diag['max_c_NA']:7.4f} {100*diag['frac_nonabelian_gt005']:6.1f}%")
        thresh_rows.append({
            "n_swaps": n_sw, "err2": err2, "n_plaq": g.n_plaq,
            "gf2_solvable": solv, "gf2_rank": rank_f2, "gf2_coker": coker,
            "E_u1": float(E_u1), "E_su2": float(E_su2), "d_su2_minus_u1": float(d21),
            "su2_diag": diag,
        })
    results["curvature_3d_threshold_curve"] = thresh_rows

    # -------------------------------------------------------------------------
    # TEST 3: Part 44A Popperian Closure — Does Negative Heat Kernel (-alpha * Tr(e^{-s H^2}))
    #         Collapse Into 0-Flux Van Hove Torus or Random k=4 Expander?
    # -------------------------------------------------------------------------
    print("\n--- TEST 3: Part 44A Negative-HK Falsification Check (N=144: pi-T12 vs 0-T12 vs Rand Expander) ---")
    A_t12 = make_torus_2d(12)
    g_t12 = BipartiteGraph(A_t12, "T2_12x12", p0=2)
    B0_t12 = np.zeros((72, 72))
    B0_t12[g_t12.ea, g_t12.eb] = -1.0
    s_t12_0flux = np.linalg.svd(B0_t12, compute_uv=False)

    A_exp_bi = make_random_k4_bipartite(144, np.random.default_rng(777))
    s_exp_0flux = np.linalg.svd(-A_exp_bi, compute_uv=False)
    # Random Z2 signs on expander
    signs = np.random.default_rng(778).choice([-1.0, 1.0], size=A_exp_bi.shape)
    s_exp_z2 = np.linalg.svd(A_exp_bi * signs, compute_uv=False)

    d44a = json.load(open("results/part44/part44a_nanotube_nogo_results.json", encoding="utf-8"))
    pi_t12_e = d44a["bare_and_heat_kernel"]["T2_12x12_pi (2D isotropic, err2=0)"]["E_vac_per_N"]
    pi_t12_hk1 = d44a["bare_and_heat_kernel"]["T2_12x12_pi (2D isotropic, err2=0)"]["heat_kernel_per_N"]["1.0"]

    neg_hk = {}
    for lbl, sv in (
        ("T2_12x12_0flux (Van Hove)", s_t12_0flux),
        ("Rand_k4_Exp_0flux", s_exp_0flux),
        ("Rand_k4_Exp_Z2", s_exp_z2),
    ):
        ev = -float(np.sum(sv)) / 144.0
        hk1 = float(np.mean(np.exp(-1.0 * sv * sv)))
        # At alpha = -0.60, s = 1.0 (where pi-T12 beat Q4 and C24xC6!):
        f_pi = pi_t12_e - 0.60 * pi_t12_hk1
        f_cur = ev - 0.60 * hk1
        print(f"  {lbl:28s} | E/N={ev:9.6f}, HK(s=1.0)={hk1:8.6f} | F(a=-0.60)={f_cur:9.6f} vs pi-T12={f_pi:9.6f} (beats pi-T12? {f_cur < f_pi})")
        neg_hk[lbl] = {"E_vac_per_N": ev, "HK_s1": hk1, "F_a_m060": f_cur, "F_pi_T12_a_m060": f_pi, "beats_pi_T12": bool(f_cur < f_pi)}
    results["part44a_negative_hk_closure"] = neg_hk

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    out_p = "results/part44/part44d_u3_and_threshold_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_p}")


if __name__ == "__main__":
    main()