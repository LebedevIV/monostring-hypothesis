import json
import os
import time
from collections import deque

import numpy as np
from scipy.optimize import minimize

from part43a_u1_flux_and_induced_maxwell import (
    BipartiteGraph,
    compute_hessian,
    load_saved_graph,
    make_torus_2d,
    relax_u1,
)


# =============================================================================
# 1. Forensic X-ray #1: Exact (dx, dy) & Holonomy-Subtracted Maxwell / QED3 Law
# =============================================================================

def build_torus_holonomy_vectors(g, L):
    """
    On a flat LxL torus (vertex u = x*L + y), build the 2 orthonormal global
    Aharonov-Bohm holonomy vectors (uniform A_x on horizontal edges, uniform A_y on vertical edges)
    and check their overlap with the Hessian H_mat.
    """
    vx = np.zeros(g.M, dtype=np.float64)
    vy = np.zeros(g.M, dtype=np.float64)
    for eid in range(g.M):
        u = int(g.partA[g.ea[eid]])
        v = int(g.partB[g.eb[eid]])
        ux, uy = divmod(u, L)
        vx_, vy_ = divmod(v, L)
        dx = (vx_ - ux) % L
        dy = (vy_ - uy) % L
        # Edge orientation in BipartiteGraph is always A(u) -> B(v)
        if dx == 1 and dy == 0:
            vx[eid] = 1.0
        elif dx == L - 1 and dy == 0:
            vx[eid] = -1.0
        elif dx == 0 and dy == 1:
            vy[eid] = 1.0
        elif dx == 0 and dy == L - 1:
            vy[eid] = -1.0
        else:
            raise ValueError(f"Unexpected torus edge ({ux},{uy})->({vx_},{vy_})")
    vx /= np.linalg.norm(vx)
    vy /= np.linalg.norm(vy)
    assert abs(np.dot(vx, vy)) < 1e-12
    assert np.max(np.abs(g.C @ vx)) < 1e-12, "vx must have zero plaquette flux"
    assert np.max(np.abs(g.C @ vy)) < 1e-12, "vy must have zero plaquette flux"
    return vx, vy


def xray_torus_dipoles_and_polarization(L=10):
    A = make_torus_2d(L)
    g = BipartiteGraph(A, f"T2_{L}x{L}", p0=2)
    _, th_u1, _, _ = relax_u1(g, n_seeds=4, maxiter=250, seed0=100)
    vx, vy = build_torus_holonomy_vectors(g, L)

    # Identify each plaquette by its lower-left coordinate (x, y)
    # In make_torus_2d(L), vertices of square (x,y) are (x,y), (x+1,y), (x+1,y+1), (x,y+1)
    plaq_coord = {}
    coord_to_p = {}
    for p in range(g.n_plaq):
        verts = set()
        for k in range(4):
            eid = g.plaq_edges[p, k]
            verts.add(int(g.partA[g.ea[eid]]))
            verts.add(int(g.partB[g.eb[eid]]))
        xs = sorted({u // L for u in verts})
        ys = sorted({u % L for u in verts})
        x0 = L - 1 if (xs == [0, L - 1]) else xs[0]
        y0 = L - 1 if (ys == [0, L - 1]) else ys[0]
        plaq_coord[p] = (x0, y0)
        coord_to_p[(x0, y0)] = p

    # Build straight-L-shaped Dirac string from (0,0) to (dx, dy):
    # First move dx steps in +x (crossing vertical edges (x, 0)-(x, 1) for x=1..dx),
    # then dy steps in +y (crossing horizontal edges (dx, y)-(dx+1, y) for y=1..dy).
    # Build via dual-graph BFS path to be 100% consistent with part43a!
    edge_to_plaqs = [[] for _ in range(g.M)]
    for p in range(g.n_plaq):
        for k in range(4):
            edge_to_plaqs[g.plaq_edges[p, k]].append(p)
    dual_adj = [[] for _ in range(g.n_plaq)]
    for eid in range(g.M):
        p1, p2 = edge_to_plaqs[eid]
        dual_adj[p1].append((p2, eid))
        dual_adj[p2].append((p1, eid))

    p0 = coord_to_p[(0, 0)]
    dist = np.full(g.n_plaq, -1, dtype=np.int32)
    parent_p = np.full(g.n_plaq, -1, dtype=np.int32)
    parent_e = np.full(g.n_plaq, -1, dtype=np.int32)
    dist[p0] = 0
    q = deque([p0])
    while q:
        u = q.popleft()
        for v, eid in dual_adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                parent_p[v] = u
                parent_e[v] = eid
                q.append(v)

    strings = {}
    for dx in range(0, L // 2 + 1):
        for dy in range(0, dx + 1):
            if dx == 0 and dy == 0:
                continue
            pr = coord_to_p[(dx, dy)]
            path_p, path_e = [], []
            cur = pr
            while cur != p0:
                path_p.append(cur)
                path_e.append(int(parent_e[cur]))
                cur = int(parent_p[cur])
            path_p.append(p0)
            path_p.reverse()
            path_e.reverse()

            v_str = np.zeros(g.M, dtype=np.float64)
            e0 = path_e[0]
            v_str[e0] = 1.0 / g.C[path_p[0], e0]
            for idx in range(1, len(path_e)):
                p_mid = path_p[idx]
                inc = g.C[p_mid, path_e[idx - 1]] * v_str[path_e[idx - 1]]
                v_str[path_e[idx]] = -inc / g.C[p_mid, path_e[idx]]
            dphi = g.C @ v_str
            assert np.sum(np.abs(dphi) > 1e-11) == 2
            strings[(dx, dy)] = v_str

    # Also build exact Fourier transverse gauge modes q_n = (2*pi*n/L, 0) for n=1..L//2:
    # A_y(x, y) = cos(q_n * x) -> B(x, y) = A_y(x+1) - A_y(x)
    # Normalization: sum_p B_p^2 = 1 so v^T H v = K(q_n) = Pi(q_n) / (4 sin^2(q_n/2))!
    q_modes = {}
    for n in range(1, L // 2 + 1):
        qn = 2.0 * np.pi * n / L
        v_q = np.zeros(g.M, dtype=np.float64)
        for eid in range(g.M):
            u = int(g.partA[g.ea[eid]])
            v = int(g.partB[g.eb[eid]])
            ux, uy = divmod(u, L)
            vx_, vy_ = divmod(v, L)
            d_x = (vx_ - ux) % L
            d_y = (vy_ - uy) % L
            if d_x == 0 and d_y == 1:
                v_q[eid] = np.cos(qn * ux)
            elif d_x == 0 and d_y == L - 1:
                v_q[eid] = -np.cos(qn * ux)
        b_q = g.C @ v_q
        b_norm = np.linalg.norm(b_q)
        assert b_norm > 1e-10
        v_q /= b_norm
        q_modes[n] = (qn, v_q, float(np.linalg.norm(v_q)))

    out = {"L": L, "by_mass": {}}
    for mass in (0.0, 0.30, 1.00):
        Hm = compute_hessian(g, th_u1, mass=mass, eps=1e-5)
        lam_hx = float(vx @ (Hm @ vx))
        lam_hy = float(vy @ (Hm @ vy))
        # Project out global holonomies
        P_perp = np.eye(g.M) - np.outer(vx, vx) - np.outer(vy, vy)
        H_pure = P_perp @ Hm @ P_perp

        dip_table = {}
        for (dx, dy), v_str in sorted(strings.items(), key=lambda kv: (kv[0][0] + kv[0][1], kv[0][0])):
            v_raw = float(v_str @ (Hm @ v_str))
            v_pure = float(v_str @ (H_pure @ v_str))
            # Check exact holonomy overlap!
            ov_x = float(np.dot(vx, v_str))
            ov_y = float(np.dot(vy, v_str))
            dip_table[f"{dx},{dy}"] = {
                "r_manh": dx + dy,
                "r_eucl": float(np.hypot(dx, dy)),
                "V_raw": v_raw,
                "V_pure_no_hol": v_pure,
                "hol_contrib": v_raw - v_pure,
                "ov_x2_plus_ov_y2": ov_x * ov_x + ov_y * ov_y,
            }

        # Exact momentum-space stiffness K(q) = d^2 E / dB_q^2 and Pi(q) = K(q) * q_lat^2
        pol_table = {}
        for n, (qn, v_q, a_norm) in q_modes.items():
            K_q = float(v_q @ (Hm @ v_q))
            q_lat = 2.0 * np.sin(qn / 2.0)
            Pi_q = K_q * (q_lat ** 2)
            pol_table[str(n)] = {
                "q": float(qn),
                "q_lat": float(q_lat),
                "K_q": K_q,
                "Pi_q": Pi_q,
                "Pi_over_q": Pi_q / qn,
                "Pi_over_q2": Pi_q / (qn ** 2),
            }

        out["by_mass"][f"{mass:.2f}"] = {
            "holonomy_stiffness_x": lam_hx,
            "holonomy_stiffness_y": lam_hy,
            "dipoles": dip_table,
            "polarization": pol_table,
        }
    return out


# =============================================================================
# 2. Forensic X-ray #2: Exact F2 Solvability & Heavy Z2 Simulated Annealing Audit
# =============================================================================

def check_f2_all_pi_solvable(C):
    """
    Exact Gaussian elimination over GF(2) to check if C * x = 1 (mod 2) has ANY solution.
    If UNSOLVABLE, pure Z2 pi-flux on all 4-cycles is algebraically impossible!
    """
    rows, cols = C.shape
    M = (np.abs(C) > 0.5).astype(np.uint8)
    rhs = np.ones(rows, dtype=np.uint8)
    aug = np.concatenate([M, rhs[:, None]], axis=1)

    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if aug[i, c] == 1:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            aug[[r, piv]] = aug[[piv, r]]
        for i in range(rows):
            if i != r and aug[i, c] == 1:
                aug[i] ^= aug[r]
        r += 1
        if r == rows:
            break

    # Check inconsistent rows: all-zero left side with rhs == 1
    inconsistent = int(np.sum((np.sum(aug[:, :cols], axis=1) == 0) & (aug[:, cols] == 1)))
    solvable = (inconsistent == 0)
    x_sol = None
    if solvable:
        # Back-substitute a particular solution
        x_sol = np.zeros(cols, dtype=np.uint8)
        for i in range(r):
            nz = np.flatnonzero(aug[i, :cols])
            if len(nz) > 0:
                x_sol[nz[0]] = aug[i, cols]
    return solvable, int(r), inconsistent, x_sol


def heavy_z2_sa_audit(g, th_u1, n_steps=3000, n_chains=4, seed0=900):
    solvable, rank_f2, n_incons, x_f2 = check_f2_all_pi_solvable(g.C)

    best_E = 1e30
    best_th = None

    # Candidate 0: exact F2 all-pi solution (if it exists!) + SA over nullspace / chords
    init_list = []
    if solvable:
        th_f2 = np.where(x_f2 == 1, np.pi, 0.0)
        E_f2 = g.energy_only(th_f2, mass=0.0)
        best_E, best_th = E_f2, th_f2.copy()
        init_list.append(th_f2)

    # Candidate 1: rounded tree-fixed U(1)
    th_rnd = np.where(np.cos(th_u1) >= 0.0, 0.0, np.pi)
    th_rnd[g.is_tree] = 0.0
    init_list.append(th_rnd)

    chords = g.chord_ids
    n_ch = len(chords)

    for c in range(n_chains):
        rng = np.random.default_rng(seed0 + 53 * c)
        if c < len(init_list):
            th = init_list[c].copy()
        else:
            th = np.zeros(g.M, dtype=np.float64)
            th[chords] = rng.choice([0.0, np.pi], size=n_ch)
        E_cur = g.energy_only(th, mass=0.0)
        if E_cur < best_E:
            best_E, best_th = E_cur, th.copy()

        T_start, T_end = 0.25, 0.002
        for step in range(n_steps):
            T = T_start * ((T_end / T_start) ** (step / max(1, n_steps - 1)))
            eid = chords[rng.integers(0, n_ch)]
            old = th[eid]
            th[eid] = 0.0 if abs(old) > 1.5 else np.pi
            E_new = g.energy_only(th, mass=0.0)
            dE = E_new - E_cur
            if dE <= 0.0 or rng.random() < np.exp(-dE / T):
                E_cur = E_new
                if E_cur < best_E:
                    best_E, best_th = E_cur, th.copy()
            else:
                th[eid] = old

        # Final greedy polish
        for _ in range(10):
            imp = False
            for eid in chords:
                old = th[eid]
                th[eid] = 0.0 if abs(old) > 1.5 else np.pi
                E_new = g.energy_only(th, mass=0.0)
                if E_new < E_cur - 1e-11:
                    E_cur = E_new
                    imp = True
                    if E_cur < best_E:
                        best_E, best_th = E_cur, th.copy()
                else:
                    th[eid] = old
            if not imp:
                break

    flux_z2 = g.plaquette_fluxes(best_th)
    pi_frac_z2 = float(np.mean(np.cos(flux_z2) < -0.99)) if len(flux_z2) > 0 else 0.0
    return {
        "f2_all_pi_solvable": solvable,
        "f2_rank": rank_f2,
        "f2_n_plaq": int(g.n_plaq),
        "f2_inconsistent_eqs": n_incons,
        "E_f2_particular": float(g.energy_only(np.where(x_f2 == 1, np.pi, 0.0))) if solvable else None,
        "E_z2_sa_best": float(best_E),
        "z2_sa_pi_frac": pi_frac_z2,
    }


# =============================================================================
# 3. Part 43B Core: Unified Wilson-Dirac Action F[theta; J_B]
# =============================================================================

def action_and_grad(g, theta, J_B):
    """
    F(theta) = E_vac(theta) + J_B * sum_p (1 - cos(Phi_p))
    Exact analytic gradient = I_vac(e) + J_B * sum_p C_{p,e} * sin(Phi_p)
    """
    E_vac, grad_vac = g.energy_and_grad(theta, mass=0.0)
    if J_B == 0.0 or g.n_plaq == 0:
        return E_vac, grad_vac
    phi = g.C @ theta
    E_wilson = float(J_B * np.sum(1.0 - np.cos(phi)))
    grad_wilson = J_B * (g.C.T @ np.sin(phi))
    return E_vac + E_wilson, grad_vac + grad_wilson


def measure_bond_observables(g, theta, J_B):
    """Compute exact bond energies, persistent vacuum currents I_uv, fluxes, and Casimir contrast."""
    B = np.zeros((g.NA, g.NB), dtype=np.complex128)
    exp_t = np.exp(1j * theta)
    B[g.ea, g.eb] = -exp_t
    u, s, vh = np.linalg.svd(B, full_matrices=False)
    E_vac = -float(np.sum(s))
    w_s = np.where(s > 1e-12, 1.0, 0.0)
    W = (u * w_s[None, :]) @ vh
    Z = np.conj(W[g.ea, g.eb]) * exp_t
    E_bond = np.real(Z)
    I_vac = -np.imag(Z)
    assert abs(float(np.sum(E_bond)) - E_vac) < 1e-10, "Bond energy sum mismatch!"

    phi = g.plaquette_fluxes(theta)
    E_wilson = float(J_B * np.sum(1.0 - np.cos(phi))) if g.n_plaq > 0 else 0.0
    F_tot = E_vac + E_wilson

    # Casimir defect contrast: under-glued (p_e < p0) vs flat (p_e == p0)
    pe = g.edge_plaq_count
    m_flat = (pe == g.p0)
    m_under = (pe < g.p0)
    casimir_pct = None
    e_flat_mean = float(np.mean(np.abs(E_bond[m_flat]))) if np.any(m_flat) else None
    e_under_mean = float(np.mean(np.abs(E_bond[m_under]))) if np.any(m_under) else None
    if e_flat_mean is not None and e_under_mean is not None:
        casimir_pct = 100.0 * (e_under_mean - e_flat_mean) / e_flat_mean

    return {
        "J_B": float(J_B),
        "F_tot": F_tot,
        "E_vac": E_vac,
        "E_wilson": E_wilson,
        "mean_cos_phi": float(np.mean(np.cos(phi))) if len(phi) > 0 else 0.0,
        "mean_abs_sin_phi": float(np.mean(np.abs(np.sin(phi)))) if len(phi) > 0 else 0.0,
        "max_abs_sin_phi": float(np.max(np.abs(np.sin(phi)))) if len(phi) > 0 else 0.0,
        "mean_abs_I": float(np.mean(np.abs(I_vac))),
        "max_abs_I": float(np.max(np.abs(I_vac))),
        "mean_abs_E_flat": e_flat_mean,
        "mean_abs_E_under": e_under_mean,
        "casimir_pct": casimir_pct,
    }


def optimize_jb_sweep(g, jb_grid, seed0=500):
    """
    Bidirectional continuation (0 -> max -> 0) + 2 fresh random starts at each J_B
    to ensure global optimality and detect any first-order hysteresis.
    """
    best_by_jb = {}
    # Pass 1: forward continuation + random starts
    th_prev = None
    for idx, jb in enumerate(jb_grid):
        cands = []
        if th_prev is not None:
            cands.append(th_prev.copy())
        # Also include near-0-flux perturbed seed and random seeds
        rng = np.random.default_rng(seed0 + 31 * idx)
        cands.append(rng.normal(0.0, 0.15, size=g.M))
        cands.append(rng.uniform(-np.pi, np.pi, size=g.M))

        best_F = 1e30
        best_th = None
        for th0 in cands:
            res = minimize(
                lambda x: action_and_grad(g, x, jb),
                th0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 250, "ftol": 1e-13, "gtol": 1e-8},
            )
            Fv, _ = action_and_grad(g, res.x, jb)
            if Fv < best_F:
                best_F = float(Fv)
                best_th = res.x.copy()
        best_by_jb[idx] = (best_F, best_th)
        th_prev = best_th

    # Pass 2: backward continuation (detects any hysteresis / improves low-J_B traps)
    hysteresis_max = 0.0
    th_prev = best_by_jb[len(jb_grid) - 1][1].copy()
    for idx in range(len(jb_grid) - 2, -1, -1):
        jb = jb_grid[idx]
        res = minimize(
            lambda x: action_and_grad(g, x, jb),
            th_prev,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 250, "ftol": 1e-13, "gtol": 1e-8},
        )
        Fv, _ = action_and_grad(g, res.x, jb)
        old_F = best_by_jb[idx][0]
        hysteresis_max = max(hysteresis_max, abs(Fv - old_F))
        if Fv < old_F:
            best_by_jb[idx] = (float(Fv), res.x.copy())
        th_prev = best_by_jb[idx][1].copy()

    rows = []
    for idx, jb in enumerate(jb_grid):
        _, th = best_by_jb[idx]
        obs = measure_bond_observables(g, th, jb)
        rows.append(obs)
    return rows, hysteresis_max


def make_torus_2d_single_bond_defect(L):
    A = make_torus_2d(L)
    # Remove edge between (0,0) and (0,1)
    A[0, 1] = A[1, 0] = 0
    return A


def main():
    t0 = time.time()
    os.makedirs("results/part43", exist_ok=True)
    print("=== PART 43B: X-Ray Audits (Holonomy + F2/Z2 SA) & Unified J_B Phase Diagram ===")

    # Self-test J_B gradient & bond-energy identity
    g_test = BipartiteGraph(make_torus_2d(4), "T2_4x4", p0=2)
    rng = np.random.default_rng(12345)
    th_t = rng.uniform(-np.pi, np.pi, size=g_test.M)
    F0, ga = action_and_grad(g_test, th_t, 0.37)
    eps = 1e-6
    gfd = np.zeros(g_test.M)
    for e in range(g_test.M):
        tp = th_t.copy(); tp[e] += eps
        tm = th_t.copy(); tm[e] -= eps
        gfd[e] = (action_and_grad(g_test, tp, 0.37)[0] - action_and_grad(g_test, tm, 0.37)[0]) / (2 * eps)
    err_jb = float(np.max(np.abs(ga - gfd)))
    assert err_jb < 1e-8, f"J_B grad error {err_jb}"
    _ = measure_bond_observables(g_test, th_t, 0.37)
    print(f"[SELF-TEST] J_B grad max_err={err_jb:.2e}, exact sum(E_bond)==E_vac PASS")

    results = {"xray_holonomy_qed3": {}, "xray_z2_f2_audit": {}, "jb_phase_diagram": {}}

    # -------------------------------------------------------------------------
    # X-RAY #1: Holonomy-subtracted dipoles & momentum polarization on T2_8x8, T2_10x10
    # -------------------------------------------------------------------------
    print("\n--- X-RAY #1: Holonomy Artifact Check & Momentum-Space Polarization Pi(q) ---")
    for L in (8, 10):
        xr = xray_torus_dipoles_and_polarization(L=L)
        results["xray_holonomy_qed3"][f"T2_{L}x{L}"] = xr
        print(f"\n  [T2_{L}x{L}]")
        for m_str in ("0.00", "0.30", "1.00"):
            bm = xr["by_mass"][m_str]
            print(f"    m={m_str} | holonomy_stiff=({bm['holonomy_stiffness_x']:.6f}, {bm['holonomy_stiffness_y']:.6f})")
            # Print representative (dx, dy) dipoles
            dips = bm["dipoles"]
            sample_keys = [k for k in dips.keys() if dips[k]["r_manh"] in (1, 2, 3, L - 2, L - 1, L)]
            parts = [f"({k}):raw={dips[k]['V_raw']:.5f}/pure={dips[k]['V_pure_no_hol']:.5f}" for k in sample_keys[:7]]
            print("      dipoles: " + " | ".join(parts))
            # Print Pi(q)/q and Pi(q)/q^2
            pol = bm["polarization"]
            p_parts = [f"n={n}:K={pol[n]['K_q']:.4f},Pi/q={pol[n]['Pi_over_q']:.4f},Pi/q2={pol[n]['Pi_over_q2']:.4f}"
                       for n in sorted(pol.keys(), key=int)]
            print("      Pi(q)  : " + " | ".join(p_parts))

    # -------------------------------------------------------------------------
    # X-RAY #2: Exact F2 Solvability & Heavy Z2 SA Audit on Emergent Crystals
    # -------------------------------------------------------------------------
    print("\n--- X-RAY #2: Exact GF(2) Solvability & Heavy Z2 SA Audit ---")
    crystals = [
        ("Cryst_2D_N36_E0", load_saved_graph("results/part40/A_2d_N36_exact_zero_defect.npy"), 2, 3000, 4),
        ("Cryst_2D_N64_err10", load_saved_graph("results/part39/A_crystal_seed4_err10.npy"), 2, 3500, 4),
        ("Cryst_2D_N64_best", load_saved_graph("results/part39/A_2d_N64_best.npy"), 2, 3500, 4),
        ("Cryst_2D_N100_best", load_saved_graph("results/part39/A_2d_N100_best.npy"), 2, 3500, 4),
        ("Cryst_3D_N216_best", load_saved_graph("results/part39/A_3d_N216_best.npy"), 4, 1200, 3),
    ]
    cryst_objs = {}
    for name, A, p0, n_st, n_ch in crystals:
        g = BipartiteGraph(A, name, p0=p0)
        cryst_objs[name] = g
        E_u1, th_u1, _, _ = relax_u1(g, n_seeds=3 if g.N > 120 else 5, maxiter=200 if g.N > 120 else 280, seed0=100)
        aud = heavy_z2_sa_audit(g, th_u1, n_steps=n_st, n_chains=n_ch)
        aud["E_u1"] = float(E_u1)
        aud["true_delta_E_u1_minus_z2_sa"] = float(E_u1 - aud["E_z2_sa_best"])
        results["xray_z2_f2_audit"][name] = aud
        print(f"  {name:20s} | GF2_all_pi={str(aud['f2_all_pi_solvable']):5s} "
              f"(rank={aud['f2_rank']:3d}/{aud['f2_n_plaq']:3d}, inc={aud['f2_inconsistent_eqs']:2d}) | "
              f"E_Z2_SA={aud['E_z2_sa_best']:9.5f} (pi={100*aud['z2_sa_pi_frac']:5.1f}%) | "
              f"E_U1={E_u1:9.5f} | true_d(U1-Z2)={aud['true_delta_E_u1_minus_z2_sa']:+8.5f}")

    # -------------------------------------------------------------------------
    # PART 43B CORE: Unified J_B Phase Diagram (pi-flux <-> Chiral <-> 0-flux)
    # -------------------------------------------------------------------------
    print("\n--- PART 43B: Unified Wilson-Dirac Phase Diagram F = E_vac + J_B * sum(1 - cos Phi) ---")
    jb_grid = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.36, 0.50, 0.80]

    g_t8 = BipartiteGraph(make_torus_2d(8), "T2_8x8_flat", p0=2)
    g_t8_def = BipartiteGraph(make_torus_2d_single_bond_defect(8), "T2_8x8_def1", p0=2)

    targets = [
        ("T2_8x8_flat", g_t8),
        ("T2_8x8_def1", g_t8_def),
        ("Cryst_2D_N64_err10", cryst_objs["Cryst_2D_N64_err10"]),
        ("Cryst_2D_N100_best", cryst_objs["Cryst_2D_N100_best"]),
    ]
    for name, g in targets:
        rows, hyst = optimize_jb_sweep(g, jb_grid, seed0=500)
        results["jb_phase_diagram"][name] = {"hysteresis_max_dF": float(hyst), "sweep": rows}

    # Compute single-dislocation rest mass Delta E_1(J_B) & Delta F_1(J_B) from T2_8x8_flat vs T2_8x8_def1
    flat_rows = results["jb_phase_diagram"]["T2_8x8_flat"]["sweep"]
    def_rows = results["jb_phase_diagram"]["T2_8x8_def1"]["sweep"]
    M_flat = g_t8.M  # 128
    mass_rows = []
    for rf, rd in zip(flat_rows, def_rows):
        dE_vac_1 = rd["E_vac"] - ((M_flat - 1) / M_flat) * rf["E_vac"]
        dF_1 = rd["F_tot"] - ((M_flat - 1) / M_flat) * rf["F_tot"]
        mass_rows.append({
            "J_B": rf["J_B"],
            "flat_cos": rf["mean_cos_phi"],
            "flat_sin": rf["mean_abs_sin_phi"],
            "flat_max_I": rf["max_abs_I"],
            "def_max_I": rd["max_abs_I"],
            "dE_vac_1": float(dE_vac_1),
            "dF_1": float(dF_1),
            "def_casimir_pct": rd["casimir_pct"],
        })
    results["jb_phase_diagram"]["T2_8x8_dislocation_mass"] = mass_rows

    print("\n  [T2_8x8 Flat vs 1-Bond Dislocation: Bifurcation, Live Currents, Mass dE_1 & Casimir]")
    print("   J_B  | <cosPhi> <|sin|> | flat_maxI def_maxI |  dE_vac_1    dF_1   | Casimir%")
    print("  " + "-" * 78)
    for r in mass_rows:
        print(f"  {r['J_B']:5.2f} | {r['flat_cos']:+8.4f} {r['flat_sin']:7.4f} | "
              f"{r['flat_max_I']:9.5f} {r['def_max_I']:8.5f} | "
              f"{r['dE_vac_1']:+9.5f} {r['dF_1']:+8.5f} | {r['def_casimir_pct']:+7.2f}%")

    for name in ("Cryst_2D_N64_err10", "Cryst_2D_N100_best"):
        hyst = results["jb_phase_diagram"][name]["hysteresis_max_dF"]
        print(f"\n  [{name}] (max_hysteresis_dF={hyst:.2e})")
        print("   J_B  | <cosPhi> <|sin|> |  <|I|>    max|I|  | Casimir%")
        print("  " + "-" * 58)
        for r in results["jb_phase_diagram"][name]["sweep"]:
            print(f"  {r['J_B']:5.2f} | {r['mean_cos_phi']:+8.4f} {r['mean_abs_sin_phi']:7.4f} | "
                  f"{r['mean_abs_I']:8.5f} {r['max_abs_I']:8.5f} | {r['casimir_pct']:+7.2f}%")

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    out_path = "results/part43/part43b_jb_xray_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()