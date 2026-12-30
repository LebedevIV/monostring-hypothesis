import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part43"))
from part43a_u1_flux_and_induced_maxwell import BipartiteGraph, load_saved_graph, make_torus_2d


def polar_u_batch(M_cplx):
    """Smooth globally cut-locus-free polar projection M = Q S V^H -> U = Q V^H in U(Nc)."""
    Q, s, Vh = np.linalg.svd(M_cplx)
    U = np.einsum("mik,mkj->mij", Q, Vh)
    return U, Q, s, Vh


def polar_unc_energy_and_grad(g, x_flat, nc):
    """
    x_flat: length 2 * M * nc * nc (real & imag parts of unconstrained M_e in C^{nc x nc}).
    Exact vacuum energy PER COLOR COMPONENT: E^(1) = -(1/nc) * sum s_k(B)
    and exact smooth analytic gradient wrt M_e via polar SVD differential:
      G_tilde_{pq} = (W_tilde_{pq} - conj(W_tilde_{qp})) / (sigma_p + sigma_q)
      dE/dM_e = (1/nc) * Q @ G_tilde @ V^H
    """
    half = g.M * nc * nc
    M_cplx = (x_flat[:half] + 1j * x_flat[half:]).reshape((g.M, nc, nc))
    U_links, Q, sig, Vh = polar_u_batch(M_cplx)

    B = np.zeros((nc * g.NA, nc * g.NB), dtype=np.complex128)
    ac, bc = nc * g.ea, nc * g.eb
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

    # W_tilde = Q^H W_blk V (note V = Vh^H -> V_{jq} = conj(Vh_{qj}))
    Wt = np.einsum("mip,mij,mqj->mpq", Q.conj(), W_blk, Vh.conj())
    sig_sum = np.maximum(sig[:, :, None] + sig[:, None, :], 1e-12)
    Gt = (Wt - np.swapaxes(Wt, 1, 2).conj()) / sig_sum
    # G_M = (1/nc) * Q @ Gt @ Vh
    G_M = (1.0 / nc) * np.einsum("mip,mpq,mqj->mij", Q, Gt, Vh)
    grad = np.concatenate([np.real(G_M).ravel(), np.imag(G_M).ravel()])
    return E_per_color, grad


def polar_unc_energy_only(g, x_flat, nc):
    half = g.M * nc * nc
    M_cplx = (x_flat[:half] + 1j * x_flat[half:]).reshape((g.M, nc, nc))
    U_links, _, _, _ = polar_u_batch(M_cplx)
    B = np.zeros((nc * g.NA, nc * g.NB), dtype=np.complex128)
    ac, bc = nc * g.ea, nc * g.eb
    for i in range(nc):
        for j in range(nc):
            B[ac + i, bc + j] = -U_links[:, i, j]
    s = np.linalg.svd(B, compute_uv=False)
    return -(1.0 / nc) * float(np.sum(s))


def polar_plaquette_diagnostics(g, x_flat, nc):
    half = g.M * nc * nc
    M_cplx = (x_flat[:half] + 1j * x_flat[half:]).reshape((g.M, nc, nc))
    U_links, _, _, _ = polar_u_batch(M_cplx)
    tr_re = np.empty(g.n_plaq, dtype=np.float64)
    det_ang = np.empty(g.n_plaq, dtype=np.float64)
    by_base_a = [[] for _ in range(g.NA)]
    for p in range(g.n_plaq):
        e0, e1, e2, e3 = g.plaq_edges[p]
        a1, a2 = int(g.ea[e0]), int(g.ea[e1])
        U0, U1, U2, U3 = U_links[e0], U_links[e1], U_links[e2], U_links[e3]
        W_a1 = U0 @ U1.conj().T @ U2 @ U3.conj().T
        W_a2 = U2 @ U3.conj().T @ U0 @ U1.conj().T
        tr_re[p] = float(np.real(np.trace(W_a1))) / nc
        det_ang[p] = float(np.angle(np.linalg.det(W_a1)))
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
        "mean_abs_sin_det": float(np.mean(np.abs(np.sin(det_ang)))),
        "mean_cos_det": float(np.mean(np.cos(det_ang))),
        "mean_c_NA": float(np.mean(arr)),
        "max_c_NA": float(np.max(arr)),
        "frac_nonabelian_gt005": float(np.mean(arr > 0.05)),
    }


def relax_polar_unc(g, nc, n_seeds=2, maxiter=220, seed0=1100):
    best_E = 1e30
    best_x = None
    seeds = []
    for s in range(n_seeds):
        rng = np.random.default_rng(seed0 + 233 * s)
        # Complex Ginibre random init -> exact Haar-uniform polar projection!
        M0 = rng.normal(size=(g.M, nc, nc)) + 1j * rng.normal(size=(g.M, nc, nc))
        U0, _, _, _ = polar_u_batch(M0)
        x0 = np.concatenate([np.real(U0).ravel(), np.imag(U0).ravel()])
        res = minimize(
            lambda x: polar_unc_energy_and_grad(g, x, nc),
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-8},
        )
        Ev, _ = polar_unc_energy_and_grad(g, res.x, nc)
        seeds.append(float(Ev))
        if Ev < best_E:
            best_E = float(Ev)
            best_x = res.x.copy()
    return best_E, best_x, seeds


def main():
    t0 = time.time()
    print("=== PART 44E: Cut-Locus-Free Polar-SVD U(2) & U(3) Global Optimization (Resolving Artifact #38) ===")

    # FD Self-test for U(2) & U(3) polar gradient
    rng = np.random.default_rng(20261230)
    g4 = BipartiteGraph(make_torus_2d(4), "T2_4x4", p0=2)
    for nc in (2, 3):
        x = rng.normal(size=2 * g4.M * nc * nc)
        _, ga = polar_unc_energy_and_grad(g4, x, nc)
        eps = 1e-6
        gfd = np.zeros_like(x)
        for k in range(len(x)):
            xp = x.copy(); xp[k] += eps
            xm = x.copy(); xm[k] -= eps
            gfd[k] = (polar_unc_energy_only(g4, xp, nc) - polar_unc_energy_only(g4, xm, nc)) / (2.0 * eps)
        err = float(np.max(np.abs(ga - gfd)))
        assert err < 1e-8, f"Polar U({nc}) grad err: {err}"
        print(f"[SELF-TEST] Polar-SVD U({nc}) FD grad max_err = {err:.2e} -> PASS!")

    d44b = json.load(open("results/part44/part44b_su2_results.json", encoding="utf-8"))
    d44c = json.load(open("results/part44/part44c_su2_su3_audit_results.json", encoding="utf-8"))

    out = {}
    for name, path, p0, n_sd, mit in (
        ("Cryst_2D_N100_best", "results/part39/A_2d_N100_best.npy", 2, 2, 220),
        ("Cryst_3D_N216_best", "results/part39/A_3d_N216_best.npy", 4, 2, 220),
    ):
        g = BipartiteGraph(load_saved_graph(path), name, p0=p0)
        E_u1 = d44c["abelian_instability_test"][name]["E_u1_best12"]
        E_su2 = d44b["graphs"][name]["E_su2_per_color"]

        E_u2, x_u2, s_u2 = relax_polar_unc(g, nc=2, n_seeds=n_sd, maxiter=mit, seed0=1100)
        d_u2 = polar_plaquette_diagnostics(g, x_u2, nc=2)

        E_u3, x_u3, s_u3 = relax_polar_unc(g, nc=3, n_seeds=n_sd, maxiter=mit, seed0=1200)
        d_u3 = polar_plaquette_diagnostics(g, x_u3, nc=3)

        print(f"\n  [{name}] (Polar-SVD, cut-locus-free!)")
        print(f"    U(1)       : {E_u1:10.5f} (E/N={E_u1/g.N:.6f})")
        print(f"    SU(2) quat : {E_su2:10.5f} (E/N={E_su2/g.N:.6f}) | d vs U(1)  = {E_su2-E_u1:+.5f}")
        print(f"    U(2) polar : {E_u2:10.5f} (E/N={E_u2/g.N:.6f}) | d vs SU(2) = {E_u2-E_su2:+.5f} | <cNA>={d_u2['mean_c_NA']:.4f} max={d_u2['max_c_NA']:.4f} <cos det>={d_u2['mean_cos_det']:+.3f}")
        print(f"    U(3) polar : {E_u3:10.5f} (E/N={E_u3/g.N:.6f}) | d vs SU(2) = {E_u3-E_su2:+.5f} | <cNA>={d_u3['mean_c_NA']:.4f} max={d_u3['max_c_NA']:.4f} <cos det>={d_u3['mean_cos_det']:+.3f} NA>0.05={100*d_u3['frac_nonabelian_gt005']:.1f}%")
        out[name] = {
            "E_u1": E_u1, "E_su2": E_su2, "E_u2_polar": E_u2, "E_u3_polar": E_u3,
            "d_u2_minus_su2": E_u2 - E_su2, "d_u3_minus_su2": E_u3 - E_su2, "d_u3_minus_u1": E_u3 - E_u1,
            "u2_seeds": s_u2, "u3_seeds": s_u3, "u2_diag": d_u2, "u3_diag": d_u3,
        }

    out["elapsed_sec"] = time.time() - t0
    out_p = "results/part44/part44e_u3_polar_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {out['elapsed_sec']:.1f}s -> saved {out_p}")


if __name__ == "__main__":
    main()