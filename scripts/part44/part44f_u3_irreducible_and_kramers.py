import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part43"))
from part43a_u1_flux_and_induced_maxwell import BipartiteGraph, load_saved_graph, relax_u1
from part44b_su2_nonabelian_emergent_space import quat_to_su2_batch, relax_su2
from part44e_u3_polar_check import (
    polar_plaquette_diagnostics,
    polar_u_batch,
    polar_unc_energy_and_grad,
)


def main():
    t0 = time.time()
    print("=== PART 44F: Direct Stability of SU(2) inside U(2) & SU(2)+U(1) Splitting inside U(3) on 3D N=216 ===")
    rng = np.random.default_rng(20261230)

    g = BipartiteGraph(load_saved_graph("results/part39/A_3d_N216_best.npy"), "Cryst_3D_N216_best", p0=4)

    # Get converged U(1) and SU(2) optima cleanly
    E_u1, th_u1, _, _ = relax_u1(g, n_seeds=4, maxiter=240, seed0=1001)
    E_su2, x_su2, _, _ = relax_su2(g, n_seeds=2, maxiter=240, seed0=300)
    U_su2, _, _ = quat_to_su2_batch(x_su2.reshape((g.M, 4)))
    U_u1 = np.exp(1j * th_u1)
    E_direct_sum_u3 = (2.0 * E_su2 + 1.0 * E_u1) / 3.0

    print(f"  Baselines on 3D N=216: E_U1={E_u1:.5f}, E_SU2={E_su2:.5f}, exact (2/3)SU2+(1/3)U1={E_direct_sum_u3:.5f}")

    # Test 1: U(2) started right at SU(2) + 1e-3 U(1)-det & general complex kick
    M2_init = U_su2 + 1e-3 * (rng.normal(size=(g.M, 2, 2)) + 1j * rng.normal(size=(g.M, 2, 2)))
    U2_init, _, _, _ = polar_u_batch(M2_init)
    x2_0 = np.concatenate([np.real(U2_init).ravel(), np.imag(U2_init).ravel()])
    E2_init, _ = polar_unc_energy_and_grad(g, x2_0, nc=2)
    res2 = minimize(
        lambda x: polar_unc_energy_and_grad(g, x, 2),
        x2_0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 220, "ftol": 1e-14, "gtol": 1e-8},
    )
    E2_fin, _ = polar_unc_energy_and_grad(g, res2.x, 2)
    d2 = polar_plaquette_diagnostics(g, res2.x, 2)
    print(f"\n  [U(2) from SU(2) + 1e-3 kick]")
    print(f"    E_init={E2_init:.6f} -> E_final={E2_fin:.6f} | d(U2 - SU2) = {E2_fin - E_su2:+.6f}")
    print(f"    <cos det>={d2['mean_cos_det']:+.6f}, <|sin det|>={d2['mean_abs_sin_det']:.2e}, <c_NA>={d2['mean_c_NA']:.4f}, max={d2['max_c_NA']:.4f}")

    # Test 2: U(3) started right at SU(2) (+) U(1) + 1e-3 mixing kick (and 0.05 stronger kick!)
    u3_runs = {}
    for eps_lbl, eps_val in (("tiny_1e-3", 1e-3), ("strong_5e-2", 5e-2)):
        M3_init = np.zeros((g.M, 3, 3), dtype=np.complex128)
        M3_init[:, :2, :2] = U_su2
        M3_init[:, 2, 2] = U_u1
        M3_init += eps_val * (rng.normal(size=(g.M, 3, 3)) + 1j * rng.normal(size=(g.M, 3, 3)))
        U3_init, _, _, _ = polar_u_batch(M3_init)
        x3_0 = np.concatenate([np.real(U3_init).ravel(), np.imag(U3_init).ravel()])
        E3_init, _ = polar_unc_energy_and_grad(g, x3_0, nc=3)
        res3 = minimize(
            lambda x: polar_unc_energy_and_grad(g, x, 3),
            x3_0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 220, "ftol": 1e-14, "gtol": 1e-8},
        )
        E3_fin, _ = polar_unc_energy_and_grad(g, res3.x, 3)
        d3 = polar_plaquette_diagnostics(g, res3.x, 3)
        print(f"\n  [U(3) from SU(2) (+) U(1) + {eps_lbl} mixing kick]")
        print(f"    E_init={E3_init:.6f} -> E_final={E3_fin:.6f} | d vs (SU2+U1)={E3_fin - E_direct_sum_u3:+.6f} | d vs pure SU2={E3_fin - E_su2:+.6f}")
        print(f"    <cos det>={d3['mean_cos_det']:+.5f}, <|sin det|>={d3['mean_abs_sin_det']:.4f}, <c_NA>={d3['mean_c_NA']:.4f}, max={d3['max_c_NA']:.4f}, NA>0.05={100*d3['frac_nonabelian_gt005']:.1f}%")
        u3_runs[eps_lbl] = {
            "E_init": float(E3_init), "E_final": float(E3_fin),
            "d_vs_direct_sum": float(E3_fin - E_direct_sum_u3),
            "d_vs_su2": float(E3_fin - E_su2),
            "diag": d3,
        }

    out = {
        "E_u1": float(E_u1), "E_su2": float(E_su2), "E_direct_sum_su2_u1": float(E_direct_sum_u3),
        "u2_from_su2": {"E_init": float(E2_init), "E_final": float(E2_fin), "d_vs_su2": float(E2_fin - E_su2), "diag": d2},
        "u3_from_direct_sum": u3_runs,
        "elapsed_sec": time.time() - t0,
    }
    out_p = "results/part44/part44f_u3_kramers_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {out['elapsed_sec']:.1f}s -> saved {out_p}")


if __name__ == "__main__":
    main()