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
    make_complete_bipartite,
    make_hypercube,
    make_torus_2d,
    make_torus_3d,
)


# =============================================================================
# 1. SU(2) Quaternion Parametrization, Exact Hellmann-Feynman Gradient & Loops
# =============================================================================

def quat_to_su2_batch(q_raw):
    """
    q_raw: shape (M, 4) unconstrained real vectors -> normalized unit quaternions q_hat (M, 4)
    and SU(2) matrices U of shape (M, 2, 2):
      U = [[u0 + i*u3,  u2 + i*u1],
           [-u2 + i*u1, u0 - i*u3]]
    """
    norms = np.linalg.norm(q_raw, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-15)
    qh = q_raw / norms
    u0, u1, u2, u3 = qh[:, 0], qh[:, 1], qh[:, 2], qh[:, 3]
    U = np.empty((q_raw.shape[0], 2, 2), dtype=np.complex128)
    U[:, 0, 0] = u0 + 1j * u3
    U[:, 0, 1] = u2 + 1j * u1
    U[:, 1, 0] = -u2 + 1j * u1
    U[:, 1, 1] = u0 - 1j * u3
    return U, qh, norms


def su2_energy_and_grad(g, x_flat):
    """
    Exact half-filled vacuum energy PER COLOR COMPONENT: E^(1) = -0.5 * sum_k s_k(B_SU2)
    and exact analytic gradient wrt unconstrained x_flat (length 4*M).
    """
    q_raw = x_flat.reshape((g.M, 4))
    U_links, qh, norms = quat_to_su2_batch(q_raw)

    B = np.zeros((2 * g.NA, 2 * g.NB), dtype=np.complex128)
    a2 = 2 * g.ea
    b2 = 2 * g.eb
    B[a2, b2] = -U_links[:, 0, 0]
    B[a2, b2 + 1] = -U_links[:, 0, 1]
    B[a2 + 1, b2] = -U_links[:, 1, 0]
    B[a2 + 1, b2 + 1] = -U_links[:, 1, 1]

    u, s, vh = np.linalg.svd(B, full_matrices=False)
    E_per_color = -0.5 * float(np.sum(s))

    w_s = np.where(s > 1e-12, 1.0, 0.0)
    W = (u * w_s[None, :]) @ vh

    w00 = W[a2, b2]
    w01 = W[a2, b2 + 1]
    w10 = W[a2 + 1, b2]
    w11 = W[a2 + 1, b2 + 1]

    g_hat = np.empty((g.M, 4), dtype=np.float64)
    g_hat[:, 0] = 0.5 * np.real(w00 + w11)
    g_hat[:, 1] = 0.5 * np.imag(w01 + w10)
    g_hat[:, 2] = 0.5 * np.real(w01 - w10)
    g_hat[:, 3] = 0.5 * np.imag(w00 - w11)

    # Chain rule through q_hat = q_raw / ||q_raw||
    dot = np.sum(qh * g_hat, axis=1, keepdims=True)
    g_raw = (g_hat - dot * qh) / norms
    return E_per_color, g_raw.ravel()


def su2_energy_only(g, x_flat):
    q_raw = x_flat.reshape((g.M, 4))
    U_links, _, _ = quat_to_su2_batch(q_raw)
    B = np.zeros((2 * g.NA, 2 * g.NB), dtype=np.complex128)
    a2 = 2 * g.ea
    b2 = 2 * g.eb
    B[a2, b2] = -U_links[:, 0, 0]
    B[a2, b2 + 1] = -U_links[:, 0, 1]
    B[a2 + 1, b2] = -U_links[:, 1, 0]
    B[a2 + 1, b2 + 1] = -U_links[:, 1, 1]
    s = np.linalg.svd(B, compute_uv=False)
    return -0.5 * float(np.sum(s))


def su2_plaquette_diagnostics(g, x_flat):
    """
    Compute gauge-invariant SU(2) plaquette Wilson loops W_p and the EXACT
    gauge-invariant non-Abelian commutator order parameter:
      c_NA(p1, p2; a) = || [W_{p1}^{(a)}, W_{p2}^{(a)}] ||_F / sqrt(2)  in [0, 2]
    over all plaquette pairs sharing a common base vertex a in A!
    """
    if g.n_plaq == 0:
        return {"n_plaq": 0}
    U_links, _, _ = quat_to_su2_batch(x_flat.reshape((g.M, 4)))

    # Recall plaq_edges[p] = (e0, e1, e2, e3) = ((a1,b1), (a2,b1), (a2,b2), (a1,b2))
    # Rooted at a1: W_p^{(a1)} = U(a1,b1) @ U(a2,b1)^H @ U(a2,b2) @ U(a1,b2)^H
    # Rooted at a2: W_p^{(a2)} = U(a2,b2) @ U(a1,b2)^H @ U(a1,b1) @ U(a2,b1)^H
    tr_half = np.empty(g.n_plaq, dtype=np.float64)
    by_base_a = [[] for _ in range(g.NA)]

    for p in range(g.n_plaq):
        e0, e1, e2, e3 = g.plaq_edges[p]
        a1 = int(g.ea[e0])
        a2 = int(g.ea[e1])
        U0, U1, U2, U3 = U_links[e0], U_links[e1], U_links[e2], U_links[e3]
        W_a1 = U0 @ U1.conj().T @ U2 @ U3.conj().T
        W_a2 = U2 @ U3.conj().T @ U0 @ U1.conj().T
        t = 0.5 * float(np.real(np.trace(W_a1)))
        tr_half[p] = np.clip(t, -1.0, 1.0)
        by_base_a[a1].append(W_a1)
        by_base_a[a2].append(W_a2)

    sin_phi = np.sqrt(np.maximum(0.0, 1.0 - tr_half * tr_half))
    comm_vals = []
    for a in range(g.NA):
        wlist = by_base_a[a]
        nw = len(wlist)
        if nw < 2:
            continue
        for i in range(nw):
            W1 = wlist[i]
            for j in range(i + 1, nw):
                W2 = wlist[j]
                comm = W1 @ W2 - W2 @ W1
                cn = float(np.linalg.norm(comm, ord="fro")) / np.sqrt(2.0)
                comm_vals.append(cn)

    comm_arr = np.array(comm_vals, dtype=np.float64) if comm_vals else np.zeros(1)
    return {
        "n_plaq": int(g.n_plaq),
        "mean_half_tr": float(np.mean(tr_half)),
        "pi_center_frac": float(np.mean(tr_half < -0.99)),
        "mean_sin_phi": float(np.mean(sin_phi)),
        "max_sin_phi": float(np.max(sin_phi)),
        "n_vertex_plaq_pairs": int(len(comm_vals)),
        "mean_c_NA": float(np.mean(comm_arr)),
        "max_c_NA": float(np.max(comm_arr)),
        "frac_nonabelian_gt005": float(np.mean(comm_arr > 0.05)),
    }


# =============================================================================
# 2. Mechanical Self-Tests (H-005: FD Gradient, U(1) Embedding, Local SU(2) Gauge Invariance)
# =============================================================================

def run_su2_self_tests():
    rng = np.random.default_rng(20261230)
    g = BipartiteGraph(make_torus_2d(4), "T2_4x4", p0=2)
    x = rng.normal(size=4 * g.M)

    # Test 1: Analytic gradient vs centered FD
    E0, ga = su2_energy_and_grad(g, x)
    eps = 1e-6
    gfd = np.zeros_like(x)
    for k in range(len(x)):
        xp = x.copy(); xp[k] += eps
        xm = x.copy(); xm[k] -= eps
        gfd[k] = (su2_energy_only(g, xp) - su2_energy_only(g, xm)) / (2.0 * eps)
    grad_err = float(np.max(np.abs(ga - gfd)))
    assert grad_err < 1e-8, f"SU(2) gradient mismatch: {grad_err}"

    # Test 2: Exact U(1) subset SU(2) embedding (diag(e^{i*th}, e^{-i*th}) -> u0=cos th, u3=sin th)
    th = rng.uniform(-np.pi, np.pi, size=g.M)
    x_u1 = np.zeros((g.M, 4), dtype=np.float64)
    x_u1[:, 0] = np.cos(th)
    x_u1[:, 3] = np.sin(th)
    E_u1_direct = g.energy_only(th, mass=0.0)
    E_su2_embed = su2_energy_only(g, x_u1.ravel())
    diag_embed = su2_plaquette_diagnostics(g, x_u1.ravel())
    assert abs(E_su2_embed - E_u1_direct) < 1e-12, f"U(1) embed energy mismatch: {E_su2_embed} vs {E_u1_direct}"
    assert diag_embed["max_c_NA"] < 1e-12, f"Abelian embedding must have c_NA=0, got {diag_embed['max_c_NA']}"

    # Test 3: Exact local SU(2)^N gauge invariance of E and c_NA!
    OmA, _, _ = quat_to_su2_batch(rng.normal(size=(g.NA, 4)))
    OmB, _, _ = quat_to_su2_batch(rng.normal(size=(g.NB, 4)))
    U_orig, _, _ = quat_to_su2_batch(x.reshape((g.M, 4)))
    x_gt = np.empty((g.M, 4), dtype=np.float64)
    for eid in range(g.M):
        U_new = OmA[g.ea[eid]] @ U_orig[eid] @ OmB[g.eb[eid]].conj().T
        # Extract quaternion from SU(2) matrix
        x_gt[eid, 0] = np.real(U_new[0, 0])
        x_gt[eid, 3] = np.imag(U_new[0, 0])
        x_gt[eid, 2] = np.real(U_new[0, 1])
        x_gt[eid, 1] = np.imag(U_new[0, 1])
    E_gt = su2_energy_only(g, x_gt.ravel())
    d1 = su2_plaquette_diagnostics(g, x)
    d2 = su2_plaquette_diagnostics(g, x_gt.ravel())
    assert abs(E_gt - E0) < 1e-12, f"SU(2) gauge energy drift: {abs(E_gt - E0)}"
    assert abs(d1["mean_c_NA"] - d2["mean_c_NA"]) < 1e-12 and abs(d1["max_c_NA"] - d2["max_c_NA"]) < 1e-12

    return {
        "fd_grad_max_err": grad_err,
        "u1_embed_err": abs(E_su2_embed - E_u1_direct),
        "gauge_inv_E_err": abs(E_gt - E0),
        "gauge_inv_cNA_err": abs(d1["max_c_NA"] - d2["max_c_NA"]),
    }


def relax_su2(g, n_seeds=4, maxiter=260, seed0=200):
    best_E = 1e30
    best_x = None
    best_gnorm = 1e30
    seed_Es = []

    for s in range(n_seeds):
        rng = np.random.default_rng(seed0 + 173 * s)
        # Haar-uniform random unit quaternions on S^3 (Gaussian in R^4)
        q0 = rng.normal(size=(g.M, 4))
        q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
        res = minimize(
            lambda x: su2_energy_and_grad(g, x),
            q0.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-8},
        )
        Ev, gr = su2_energy_and_grad(g, res.x)
        seed_Es.append(float(Ev))
        if Ev < best_E:
            best_E = float(Ev)
            # Re-normalize best quaternions cleanly
            q_best = res.x.reshape((g.M, 4))
            q_best /= np.linalg.norm(q_best, axis=1, keepdims=True)
            best_x = q_best.ravel()
            best_gnorm = float(np.max(np.abs(gr)))
    return best_E, best_x, best_gnorm, seed_Es


def main():
    t0 = time.time()
    os.makedirs("results/part44", exist_ok=True)
    print("=== PART 44B: Non-Abelian SU(2) Yang-Mills Gauge Relaxation on Emergent 2D & 3D Space ===")

    st = run_su2_self_tests()
    print(f"[SELF-TEST] FD_grad={st['fd_grad_max_err']:.2e}, U1_embed={st['u1_embed_err']:.2e}, "
          f"GaugeInv_E={st['gauge_inv_E_err']:.2e}, GaugeInv_cNA={st['gauge_inv_cNA_err']:.2e} -> ALL PASS!")

    # Load exact Part 43A U(1) benchmarks for apples-to-apples comparison
    d43a = json.load(open("results/part43/part43a_u1_maxwell_results.json", encoding="utf-8"))

    suite = [
        ("K23_frustrated", make_complete_bipartite(2, 3), 2),
        ("K44_Hadamard", make_complete_bipartite(4, 4), 2),
        ("Q4_Clifford", make_hypercube(4), 2),
        ("T2_8x8_flat", make_torus_2d(8), 2),
        ("T2_10x10_flat", make_torus_2d(10), 2),
        ("T3_6x6x6_flat", make_torus_3d(6), 4),
        ("Cryst_2D_N36_E0", load_saved_graph("results/part40/A_2d_N36_exact_zero_defect.npy"), 2),
        ("Cryst_2D_N64_err10", load_saved_graph("results/part39/A_crystal_seed4_err10.npy"), 2),
        ("Cryst_2D_N64_best", load_saved_graph("results/part39/A_2d_N64_best.npy"), 2),
        ("Cryst_2D_N100_best", load_saved_graph("results/part39/A_2d_N100_best.npy"), 2),
        ("Cryst_3D_N216_best", load_saved_graph("results/part39/A_3d_N216_best.npy"), 4),
    ]

    hdr = (f"\n{'Graph':20s} | {'EU1/N':9s} {'ESU2/N':9s} | {'d(SU2-U1)':10s} | "
           f"{'<TrW/2>':8s} {'pi%':5s} | {'<c_NA>':7s} {'max_cNA':7s} {'NA>0.05':7s}")
    print(hdr)
    print("-" * len(hdr))

    out = {"self_test": st, "graphs": {}}
    for name, A, p0 in suite:
        g = BipartiteGraph(A, name, p0=p0)
        E_u1 = d43a["graphs"][name]["E_u1"]
        n_seeds = 3 if g.N > 120 else 4
        maxiter = 220 if g.N > 120 else 280
        E_su2, x_su2, gnorm, seed_Es = relax_su2(g, n_seeds=n_seeds, maxiter=maxiter, seed0=300)
        diag = su2_plaquette_diagnostics(g, x_su2)

        d_tot = E_su2 - E_u1
        print(f"{name:20s} | {E_u1/g.N:9.6f} {E_su2/g.N:9.6f} | {d_tot:+10.6f} | "
              f"{diag['mean_half_tr']:+8.4f} {100*diag['pi_center_frac']:5.1f} | "
              f"{diag['mean_c_NA']:7.4f} {diag['max_c_NA']:7.4f} {100*diag['frac_nonabelian_gt005']:6.1f}%")

        out["graphs"][name] = {
            "N": g.N, "M": g.M, "n_plaq": g.n_plaq,
            "E_u1": float(E_u1), "E_u1_per_N": float(E_u1 / g.N),
            "E_su2_per_color": float(E_su2), "E_su2_per_N": float(E_su2 / g.N),
            "delta_E_su2_minus_u1": float(d_tot),
            "su2_seed_energies": seed_Es,
            "grad_max_norm": gnorm,
            "su2_diagnostics": diag,
        }

    elapsed = time.time() - t0
    out["elapsed_sec"] = elapsed
    out_p = "results/part44/part44b_su2_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_p}")


if __name__ == "__main__":
    main()