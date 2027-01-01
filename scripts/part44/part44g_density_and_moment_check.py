import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part43"))
from part43a_u1_flux_and_induced_maxwell import BipartiteGraph, make_torus_3d, relax_u1
from part43b_jb_phase_diagram_and_xray import check_f2_all_pi_solvable
from part44a_nanotube_and_spectral_nogo import optimal_rect_pi_flux_singular_values
from part44b_su2_nonabelian_emergent_space import relax_su2, su2_plaquette_diagnostics
from part44d_u3_and_3d_curvature_threshold import inject_k6_bipartite_swaps


def make_pg23_incidence():
    """Exact incidence graph of the projective plane PG(2,3) over F_3: N=26 (13 pts, 13 lines), k=4, girth 6!"""
    # Points = 1D subspaces of F_3^3 (normalized so first nonzero coord is 1)
    pts = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                v = (a, b, c)
                if v == (0, 0, 0):
                    continue
                first = next(x for x in v if x != 0)
                if first == 1:
                    pts.append(v)
    assert len(pts) == 13
    # Lines = dual 1D subspaces (same 13 vectors); point p incident to line l iff p.l == 0 (mod 3)
    B = np.zeros((13, 13), dtype=np.float64)
    for i, p in enumerate(pts):
        for j, l in enumerate(pts):
            if (p[0] * l[0] + p[1] * l[1] + p[2] * l[2]) % 3 == 0:
                B[i, j] = 1.0
    assert np.all(B.sum(axis=1) == 4) and np.all(B.sum(axis=0) == 4)
    return B


def main():
    t0 = time.time()
    print("=== PART 44G: 3D Defect-Density Scaling (4^3 vs 6^3), Exact Moments Tr(H^6)/N & PG(2,3) Check ===")

    # 1. Exact moments & commensurability: T2_12x12 vs C18xC8 vs C24xC6 + PG(2,3)
    print("\n--- 1. Exact Moments Tr(H^2m)/N & Commensurability (Ly=6 vs Ly=8 vs Ly=12) ---")
    mom_out = {}
    for Lx, Ly, lbl in ((12, 12, "T2_12x12 (Ly=12, 0 mod 4)"),
                        (18, 8,  "C18_x_C8 (Ly=8,  0 mod 4)"),
                        (24, 6,  "C24_x_C6 (Ly=6,  2 mod 4)")):
        _, s_pi, _, s_0 = optimal_rect_pi_flux_singular_values(Lx, Ly)
        # Note: eigenvalues of H are +/- s_k, so Tr(H^{2m})/N = mean(s_k^{2m})!
        e_pi = -float(np.sum(s_pi)) / (Lx * Ly)
        e_0 = -float(np.sum(s_0)) / (Lx * Ly)
        m2 = float(np.mean(s_pi ** 2))
        m4 = float(np.mean(s_pi ** 4))
        m6 = float(np.mean(s_pi ** 6))
        m8 = float(np.mean(s_pi ** 8))
        print(f"  {lbl:28s} | E_pi/N={e_pi:.6f}, E_0/N={e_0:.6f} | Tr(H^2,4,6,8)/N = ({m2:.4f}, {m4:.4f}, {m6:.6f}, {m8:.6f})")
        mom_out[lbl] = {"E_pi_per_N": e_pi, "E_0_per_N": e_0, "m2": m2, "m4": m4, "m6": m6, "m8": m8}

    B_pg = make_pg23_incidence()
    s_pg = np.linalg.svd(-B_pg, compute_uv=False)
    e_pg = -float(np.sum(s_pg)) / 26.0
    hk1_pg = float(np.mean(np.exp(-1.0 * s_pg * s_pg)))
    e_pg_exact = -(4.0 + 12.0 * np.sqrt(3.0)) / 26.0
    assert abs(e_pg - e_pg_exact) < 1e-12
    print(f"  PG(2,3) (N=26, k=4, 0-flux)  | E_0/N={e_pg:.6f} (exact {e_pg_exact:.6f}), HK(1.0)={hk1_pg:.6f}, F(-0.6,1)={e_pg-0.6*hk1_pg:.6f}")
    mom_out["PG_2_3"] = {"E_0_per_N": e_pg, "HK_s1": hk1_pg, "F_a_m060": e_pg - 0.6 * hk1_pg}

    # 2. 3D Intensive Defect-Density Scaling on T3_4x4x4 (N=64, M=192) vs T3_6x6x6 (N=216, M=648)
    print("\n--- 2. Intensive Defect-Density Scaling on T3_4x4x4 (N=64, M=192) ---")
    print("  swaps | rho=n/M | err2/M | GF2   coker |   E_U1     E_SU2   | d(SU2-U1) | <c_NA>  max_cNA NA>0.05")
    print("  " + "-" * 96)
    A4_flat = make_torus_3d(4)
    rows_4 = []
    for n_sw in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24):
        A_cur = A4_flat.copy() if n_sw == 0 else inject_k6_bipartite_swaps(A4_flat, n_sw, seed=3027 + n_sw)
        g = BipartiteGraph(A_cur, f"T3_4_sw{n_sw}", p0=4)
        # Note on 4x4x4 torus, flat edge has p_e = 5 (because wrap-4 adds 1 extra 4-cycle!),
        # let's record err2 relative to bulk p0=4 and also number of plaquettes
        err2_m = float(np.sum((g.edge_plaq_count - 5.0) ** 2)) / g.M
        solv, rank_f2, _, _ = check_f2_all_pi_solvable(g.C)
        coker = int(g.n_plaq - rank_f2)
        E_u1, _, _, _ = relax_u1(g, n_seeds=4, maxiter=220, seed0=600 + n_sw)
        E_su2, x_su2, _, _ = relax_su2(g, n_seeds=3, maxiter=220, seed0=700 + n_sw)
        diag = su2_plaquette_diagnostics(g, x_su2)
        d21 = E_su2 - E_u1
        rho = n_sw / g.M
        print(f"  {n_sw:5d} | {100*rho:6.2f}% | {err2_m:6.2f} | {str(solv):5s} {coker:5d} | "
              f"{E_u1:8.4f} {E_su2:8.4f} | {d21:+9.5f} | "
              f"{diag['mean_c_NA']:7.4f} {diag['max_c_NA']:7.4f} {100*diag['frac_nonabelian_gt005']:6.1f}%")
        rows_4.append({
            "n_swaps": n_sw, "rho_swap": rho, "err2_per_M_p5": err2_m, "n_plaq": g.n_plaq,
            "gf2_solvable": solv, "gf2_coker": coker,
            "E_u1": float(E_u1), "E_su2": float(E_su2), "d_su2_minus_u1": float(d21),
            "su2_diag": diag,
        })

    # Print side-by-side comparison with T3_6x6x6 (M=648) from part44d
    d44d = json.load(open("results/part44/part44d_u3_and_threshold_results.json", encoding="utf-8"))
    print("\n--- Side-by-Side Comparison by Intensive Density rho = n_swap / M (T3_6x6x6, M=648) ---")
    for r in d44d["curvature_3d_threshold_curve"]:
        rho6 = r["n_swaps"] / 648.0
        print(f"  6^3 swaps={r['n_swaps']:2d} | rho={100*rho6:5.2f}% | d={r['d_su2_minus_u1']:+8.5f} | "
              f"max_cNA={r['su2_diag']['max_c_NA']:.4f} | NA>0.05={100*r['su2_diag']['frac_nonabelian_gt005']:5.1f}%")

    out = {"moments_and_pg23": mom_out, "T3_4x4x4_density_curve": rows_4, "elapsed_sec": time.time() - t0}
    out_p = "results/part44/part44g_density_and_moments_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {out['elapsed_sec']:.1f}s -> saved {out_p}")


if __name__ == "__main__":
    main()