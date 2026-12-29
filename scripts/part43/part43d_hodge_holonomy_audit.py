import json
import os
import time

import numpy as np

from part43a_u1_flux_and_induced_maxwell import (
    BipartiteGraph,
    compute_hessian,
    load_saved_graph,
    make_torus_2d,
    measure_dirac_string_dipoles,
    relax_u1,
)
from part43b_jb_phase_diagram_and_xray import build_torus_holonomy_vectors
from part43c_droplet_ceiling_and_defect_mass import measure_qed3_polarization_fast


def coordinate_free_hodge_basis(g, tol=1e-9):
    """
    Compute orthonormal basis of harmonic 1-forms H^1 = ker(C) cap ker(G_vert^T)
    purely from graph incidence matrices (ZERO coordinates!).
    Stack M_stack = [C; G_vert^T] of shape ((n_plaq + N) x M); right nullspace = H^1!
    """
    G_vert = np.zeros((g.M, g.N), dtype=np.float64)
    for eid in range(g.M):
        G_vert[eid, g.partA[g.ea[eid]]] = 1.0
        G_vert[eid, g.partB[g.eb[eid]]] = -1.0
    M_stack = np.vstack([g.C, G_vert.T])
    _, s, vt = np.linalg.svd(M_stack, full_matrices=True)
    rank = int(np.sum(s > tol))
    H1_basis = vt[rank:, :].T  # shape (M, dim_H1), orthonormal columns
    if H1_basis.shape[1] > 0:
        assert np.max(np.abs(g.C @ H1_basis)) < 1e-10, "H1 must be curl-free (C h = 0)!"
        assert np.max(np.abs(G_vert.T @ H1_basis)) < 1e-10, "H1 must be div-free (G^T h = 0)!"
    return H1_basis


def main():
    t0 = time.time()
    os.makedirs("results/part43", exist_ok=True)
    print("=== PART 43D: Coordinate-Free Discrete Hodge Holonomy Projection & L=24 QED3 Check ===")

    results = {"hodge_projection": {}, "qed3_L24_check": None}

    # 1. Self-test: on T2_10x10_flat, coordinate-free Hodge basis MUST span the exact same 2D subspace as (vx, vy)
    g10 = BipartiteGraph(make_torus_2d(10), "T2_10x10_flat", p0=2)
    H1_10 = coordinate_free_hodge_basis(g10)
    vx, vy = build_torus_holonomy_vectors(g10, 10)
    P_hodge = H1_10 @ H1_10.T
    P_coord = np.outer(vx, vx) + np.outer(vy, vy)
    proj_err = float(np.max(np.abs(P_hodge - P_coord)))
    assert H1_10.shape[1] == 2 and proj_err < 1e-12, f"Hodge vs coord mismatch: dim={H1_10.shape[1]}, err={proj_err}"
    print(f"[SELF-TEST] T2_10x10 Hodge dim(H^1)={H1_10.shape[1]}, max|P_hodge - P_coord|={proj_err:.2e} PASS")

    # 2. Run coordinate-free Hodge projection on T2_10x10, Cryst_2D_N36_E0, Cryst_2D_N100_best
    targets = [
        ("T2_10x10_flat", make_torus_2d(10)),
        ("Cryst_2D_N36_E0", load_saved_graph("results/part40/A_2d_N36_exact_zero_defect.npy")),
        ("Cryst_2D_N100_best", load_saved_graph("results/part39/A_2d_N100_best.npy")),
    ]
    for name, A in targets:
        g = BipartiteGraph(A, name, p0=2)
        H1 = coordinate_free_hodge_basis(g)
        dim_h1 = int(H1.shape[1])
        P_perp = np.eye(g.M) - (H1 @ H1.T)
        _, th_u1, _, _ = relax_u1(g, n_seeds=4, maxiter=260, seed0=100)

        entry = {"N": g.N, "M": g.M, "n_plaq": g.n_plaq, "b1": g.b1, "dim_H1_hodge": dim_h1, "by_mass": {}}
        print(f"\n  [{name}] N={g.N}, n_plaq={g.n_plaq}, b1={g.b1}, dim(H^1_Hodge)={dim_h1}")
        for mass in (0.0, 0.30, 1.00):
            Hm = compute_hessian(g, th_u1, mass=mass, eps=1e-5)
            H_pure = P_perp @ Hm @ P_perp
            d_raw = measure_dirac_string_dipoles(g, Hm, seed=42)
            d_pure = measure_dirac_string_dipoles(g, H_pure, seed=42)
            entry["by_mass"][f"{mass:.2f}"] = {"raw": d_raw, "hodge_pure": d_pure}
            rs = [str(r) for r in range(1, 9) if str(r) in d_pure["by_r"]]
            s_raw = ", ".join(f"r={r}:{d_raw['by_r'][r]['V_dip_mean']:.5f}" for r in rs[:6])
            s_pur = ", ".join(f"r={r}:{d_pure['by_r'][r]['V_dip_mean']:.5f}" for r in rs[:6])
            print(f"    m={mass:4.2f} RAW  : {s_raw}")
            print(f"    m={mass:4.2f} HODGE: {s_pur}")
        results["hodge_projection"][name] = entry

    # 3. Quick L=24 QED3 continuum convergence check (m=0.00, n=1..3)
    q24 = measure_qed3_polarization_fast(L=24)
    results["qed3_L24_check"] = q24
    m0 = q24["by_mass"]["0.00"]
    print(f"\n--- QED3 Continuum Check on T2_24x24 (N=576, E/N={q24['E_vac_per_N']:.6f}) ---")
    for n in ("1", "2", "3"):
        print(f"  n={n} (q={m0[n]['q']:.4f}): K={m0[n]['K_q']:.5f}, Pi/q={m0[n]['Pi_over_q']:.5f}, Pi/q_lat={m0[n]['Pi_over_q_lat']:.5f} ({100*m0[n]['Pi_over_q_lat']/0.25:.2f}% of 0.25)")

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    out_path = "results/part43/part43d_hodge_audit_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()