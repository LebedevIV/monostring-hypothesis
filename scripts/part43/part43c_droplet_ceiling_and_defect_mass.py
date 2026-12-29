import json
import os
import time

import numpy as np
from scipy.optimize import minimize

from part43a_u1_flux_and_induced_maxwell import (
    BipartiteGraph,
    load_saved_graph,
    make_torus_2d,
)
from part43b_jb_phase_diagram_and_xray import (
    action_and_grad,
    measure_bond_observables,
    optimize_jb_sweep,
)


# =============================================================================
# 1. Exact QED3 continuum polarization Pi(q)/q on T2_16x16 (no full Hessian needed!)
# =============================================================================

def measure_qed3_polarization_fast(L=16):
    A = make_torus_2d(L)
    g = BipartiteGraph(A, f"T2_{L}x{L}", p0=2)

    # Exact Landau pi-flux gauge on LxL torus (even L):
    # horizontal edges = 0; vertical edges at column x have phase pi*(x % 2)
    # Plus test the 4 global holonomies (0/pi, 0/pi) to pick exact ground state!
    th_base = np.zeros(g.M, dtype=np.float64)
    edge_info = []
    for eid in range(g.M):
        u = int(g.partA[g.ea[eid]])
        v = int(g.partB[g.eb[eid]])
        ux, uy = divmod(u, L)
        vx_, vy_ = divmod(v, L)
        dx = (vx_ - ux) % L
        dy = (vy_ - uy) % L
        if dx == 1 and dy == 0:
            ori = ("x", ux, uy, 1.0)
        elif dx == L - 1 and dy == 0:
            ori = ("x", vx_, vy_, -1.0)
        elif dx == 0 and dy == 1:
            ori = ("y", ux, uy, 1.0)
        elif dx == 0 and dy == L - 1:
            ori = ("y", vx_, vy_, -1.0)
        else:
            raise ValueError("Bad torus edge")
        edge_info.append(ori)
        if ori[0] == "y" and (ori[1] % 2 == 1):
            th_base[eid] = np.pi

    # Choose optimal global holonomy (hx, hy) in {0, pi}^2
    best_E = 1e30
    best_th = None
    for hx in (0.0, np.pi):
        for hy in (0.0, np.pi):
            th = th_base.copy()
            for eid, (d, x0, y0, sgn) in enumerate(edge_info):
                if d == "x" and x0 == L - 1:
                    th[eid] += sgn * hx
                if d == "y" and y0 == L - 1:
                    th[eid] += sgn * hy
            E = g.energy_only(th, mass=0.0)
            if E < best_E:
                best_E = E
                best_th = th.copy()

    # Verify 100% pi-flux & zero gradient
    flux = g.plaquette_fluxes(best_th)
    assert np.all(np.cos(flux) < -1.0 + 1e-12), "Landau gauge must be exact pi-flux!"
    _, grad0 = g.energy_and_grad(best_th, mass=0.0)
    assert np.max(np.abs(grad0)) < 1e-11

    out = {"L": L, "E_vac_per_N": best_E / g.N, "by_mass": {}}
    eps = 1e-5
    for mass in (0.0, 0.30, 1.00):
        modes = {}
        for n in range(1, L // 2 + 1):
            qn = 2.0 * np.pi * n / L
            v_q = np.zeros(g.M, dtype=np.float64)
            for eid, (d, x0, y0, sgn) in enumerate(edge_info):
                if d == "y":
                    v_q[eid] = sgn * np.cos(qn * x0)
            b_norm = np.linalg.norm(g.C @ v_q)
            v_q /= b_norm
            # Exact directional second derivative v_q^T H v_q via 2 gradient calls!
            _, gp = g.energy_and_grad(best_th + eps * v_q, mass=mass)
            _, gm = g.energy_and_grad(best_th - eps * v_q, mass=mass)
            K_q = float(np.dot(v_q, (gp - gm) / (2.0 * eps)))
            q_lat = 2.0 * np.sin(qn / 2.0)
            Pi_q = K_q * (q_lat ** 2)
            modes[str(n)] = {
                "q": float(qn),
                "q_lat": float(q_lat),
                "K_q": K_q,
                "Pi_q": Pi_q,
                "Pi_over_q": Pi_q / qn,
                "Pi_over_q_lat": Pi_q / q_lat,
                "Pi_over_q2": Pi_q / (qn ** 2),
            }
        out["by_mass"][f"{mass:.2f}"] = modes
    return out


# =============================================================================
# 2. True Fixed-Valence (k = 4 everywhere!) 2-Swap Dislocation Rest Mass vs J_B
# =============================================================================

def make_torus_2d_2swap_dislocation(L):
    """
    Swap two parallel horizontal edges (0,0)-(1,0) and (0,2)-(1,2) -> (0,0)-(1,2) and (0,2)-(1,0).
    Strictly preserves N, M=2N, bipartiteness (A<->B), and exact degree k_u=4 at EVERY site!
    """
    A = make_torus_2d(L)
    u1, v1 = 0 * L + 0, 1 * L + 0
    u2, v2 = 0 * L + 2, 1 * L + 2
    assert A[u1, v1] == 1 and A[u2, v2] == 1
    assert A[u1, v2] == 0 and A[u2, v1] == 0
    A[u1, v1] = A[v1, u1] = 0
    A[u2, v2] = A[v2, u2] = 0
    A[u1, v2] = A[v2, u1] = 1
    A[u2, v1] = A[v1, u2] = 1
    assert np.all(A.sum(axis=1) == 4), "2-swap must preserve k=4 everywhere!"
    return A


# =============================================================================
# 3. Persistent Current Localization Audit on KZ Defect Loops at J_B = 0.50, 0.80
# =============================================================================

def audit_defect_current_localization(g, jb_list=(0.08, 0.28, 0.50, 0.80), n_perm=10000):
    out = {}
    rng = np.random.default_rng(20261229)
    pe = g.edge_plaq_count
    m_under = (pe < g.p0)
    m_flat = (pe == g.p0)

    # Use warm continuation from J_B=0.06 upward to stay cleanly on physical branch
    th_cur = rng.uniform(-np.pi, np.pi, size=g.M)
    for jb_step in [0.00, 0.04, 0.06, 0.08, 0.12, 0.18, 0.28, 0.50, 0.80]:
        best_F = 1e30
        best_th = None
        for init in (th_cur, rng.normal(0.0, 0.15, size=g.M)):
            res = minimize(
                lambda x: action_and_grad(g, x, jb_step),
                init,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 280, "ftol": 1e-13, "gtol": 1e-8},
            )
            Fv, _ = action_and_grad(g, res.x, jb_step)
            if Fv < best_F:
                best_F = float(Fv)
                best_th = res.x.copy()
        th_cur = best_th

        if jb_step in jb_list:
            # Extract per-edge |I_vac|
            B = np.zeros((g.NA, g.NB), dtype=np.complex128)
            exp_t = np.exp(1j * th_cur)
            B[g.ea, g.eb] = -exp_t
            u, s, vh = np.linalg.svd(B, full_matrices=False)
            w_s = np.where(s > 1e-12, 1.0, 0.0)
            W = (u * w_s[None, :]) @ vh
            I_abs = np.abs(-np.imag(np.conj(W[g.ea, g.eb]) * exp_t))

            mean_u = float(np.mean(I_abs[m_under]))
            mean_f = float(np.mean(I_abs[m_flat]))
            ratio = mean_u / max(mean_f, 1e-15)
            # Permutation test on under vs flat edges
            pool = np.concatenate([I_abs[m_under], I_abs[m_flat]])
            nu = int(np.sum(m_under))
            obs_diff = mean_u - mean_f
            ge_cnt = 0
            for _ in range(n_perm):
                perm = rng.permutation(pool)
                if np.mean(perm[:nu]) - np.mean(perm[nu:]) >= obs_diff - 1e-15:
                    ge_cnt += 1
            p_val = (ge_cnt + 1) / (n_perm + 1)
            out[f"{jb_step:.2f}"] = {
                "n_under": nu,
                "n_flat": int(np.sum(m_flat)),
                "mean_I_under": mean_u,
                "mean_I_flat": mean_f,
                "ratio_under_over_flat": ratio,
                "max_I_under": float(np.max(I_abs[m_under])),
                "max_I_flat": float(np.max(I_abs[m_flat])),
                "perm_p_val": float(p_val),
            }
    return out


# =============================================================================
# 4. Hadamard/Clifford Droplet Ceiling Test (ks=0 melting & N=64, 100 assembly)
# =============================================================================

def fast_eval_bipartite_z2(B_real, ks, p0=2):
    """
    B_real is (NA x NB) matrix with entries in {-1, 0, +1}.
    Fast exact E_vac via real SVD + exact plaquette counts p_e via matrix algebra!
    Note: for adjacency A_bi = |B_real| (0/1), common neighbors of (a1, a2) is C_AA = A_bi @ A_bi.T.
    For each edge (a, b) with A_bi[a,b]=1, the number of 4-cycles containing (a,b) is:
      p(a, b) = sum_{a' != a, A_bi[a',b]=1} (C_AA[a, a'] - 1)
              = (C_AA @ A_bi)[a, b] - deg(a) - deg(b) + 1  (WAIT: verify exact formula!)
    Let's derive & assert exact p(a,b):
      (C_AA @ A_bi)[a, b] = sum_{a'} C_AA[a, a'] * A_bi[a', b]
        - term a' = a gives C_AA[a, a] * 1 = deg(a)
        - terms a' != a with A_bi[a', b] = 1 give sum (1 + #(other b' != b common to a,a'))
          = (deg(b) - 1) + p(a, b)
      Therefore: p(a, b) = (C_AA @ A_bi)[a, b] - deg(a) - deg(b) + 1 !!
    """
    s = np.linalg.svd(B_real, compute_uv=False)
    E_vac = -float(np.sum(s))

    A_bi = np.abs(B_real)
    C_AA = A_bi @ A_bi.T
    degA = np.sum(A_bi, axis=1)
    degB = np.sum(A_bi, axis=0)
    P_mat = (C_AA @ A_bi) - degA[:, None] - degB[None, :] + 1.0
    pe = P_mat[A_bi > 0.5]
    n_plaq = int(round(float(np.sum(pe)) / 4.0))
    err2 = float(np.sum((pe - p0) ** 2))
    F = E_vac + ks * err2
    return F, E_vac, err2, n_plaq, pe


def make_random_k4_bipartite(N, rng):
    """Build a random 4-regular simple bipartite graph (NA = NB = N//2) via switching."""
    h = N // 2
    # Start from a 4-circulant bipartite graph (always 4-regular & simple for h >= 4)
    A_bi = np.zeros((h, h), dtype=np.float64)
    for i in range(h):
        for sh in (0, 1, 2, 3):
            A_bi[i, (i + sh) % h] = 1.0
    # Randomize thoroughly via 10*N valid 2-swaps
    edges = np.argwhere(A_bi > 0.5)
    M = len(edges)
    for _ in range(15 * N):
        i1 = int(rng.integers(0, M))
        i2 = int(rng.integers(0, M))
        if i1 == i2:
            continue
        a1, b1 = edges[i1]
        a2, b2 = edges[i2]
        if a1 == a2 or b1 == b2:
            continue
        if A_bi[a1, b2] == 0.0 and A_bi[a2, b1] == 0.0:
            A_bi[a1, b1] = 0.0; A_bi[a2, b2] = 0.0
            A_bi[a1, b2] = 1.0; A_bi[a2, b1] = 1.0
            edges[i1] = (a1, b2)
            edges[i2] = (a2, b1)
    return A_bi


def torus_to_bipartite_pi_B(L):
    """Convert flat LxL torus to (NA x NB) exact pi-flux real B matrix in {-1, 0, +1}."""
    A = make_torus_2d(L)
    g = BipartiteGraph(A, f"T2_{L}x{L}", p0=2)
    B = np.zeros((g.NA, g.NB), dtype=np.float64)
    for eid in range(g.M):
        u = int(g.partA[g.ea[eid]])
        v = int(g.partB[g.eb[eid]])
        ux, uy = divmod(u, L)
        vx_, vy_ = divmod(v, L)
        dx = (vx_ - ux) % L
        dy = (vy_ - uy) % L
        sgn = 1.0
        if dx == 0 and (dy == 1 or dy == L - 1):
            x0 = ux
            if x0 % 2 == 1:
                sgn = -1.0
            # Antiperiodic boundary for L=8 optimal holonomy
            y0 = uy if dy == 1 else vy_
            if L % 4 == 0 and y0 == L - 1:
                sgn *= -1.0
        elif dy == 0:
            x0 = ux if dx == 1 else vx_
            if L % 4 == 0 and x0 == L - 1:
                sgn *= -1.0
        B[g.ea[eid], g.eb[eid]] = -sgn
    return B


def count_connected_components_bi(A_bi):
    h = A_bi.shape[0]
    N = 2 * h
    vis = np.zeros(N, dtype=bool)
    comps = []
    for s in range(N):
        if vis[s]:
            continue
        cnt = 0
        stack = [s]
        vis[s] = True
        while stack:
            u = stack.pop()
            cnt += 1
            if u < h:
                for b in np.flatnonzero(A_bi[u] > 0.5):
                    v = h + b
                    if not vis[v]:
                        vis[v] = True
                        stack.append(v)
            else:
                b = u - h
                for a in np.flatnonzero(A_bi[:, b] > 0.5):
                    if not vis[a]:
                        vis[a] = True
                        stack.append(a)
        comps.append(cnt)
    return len(comps), max(comps) / N


def anneal_z2_graph(B_init, ks, n_steps=3500, T_start=0.12, T_end=0.002, seed=42):
    rng = np.random.default_rng(seed)
    B = B_init.copy()
    h = B.shape[0]
    N = 2 * h
    edges = np.argwhere(np.abs(B) > 0.5)
    M = len(edges)

    F_cur, E_cur, err2_cur, npl_cur, pe_cur = fast_eval_bipartite_z2(B, ks)
    best_F, best_B = F_cur, B.copy()
    best_stats = (E_cur, err2_cur, npl_cur, pe_cur.copy())

    acc_swap = 0
    acc_flip = 0
    for step in range(n_steps):
        T = T_start * ((T_end / T_start) ** (step / max(1, n_steps - 1)))
        if rng.random() < 0.45:
            # Z2 sign flip on a random edge
            i = int(rng.integers(0, M))
            a, b = edges[i]
            B[a, b] = -B[a, b]
            F_new, E_new, err2_new, npl_new, pe_new = fast_eval_bipartite_z2(B, ks)
            dF = F_new - F_cur
            if dF <= 0.0 or rng.random() < np.exp(-dF / T):
                F_cur, E_cur, err2_cur, npl_cur, pe_cur = F_new, E_new, err2_new, npl_new, pe_new
                acc_flip += 1
                if F_cur < best_F:
                    best_F, best_B = F_cur, B.copy()
                    best_stats = (E_cur, err2_cur, npl_cur, pe_cur.copy())
            else:
                B[a, b] = -B[a, b]
        else:
            # Fixed-valence k=4 bipartite 2-swap + random Z2 signs on new edges
            i1 = int(rng.integers(0, M))
            i2 = int(rng.integers(0, M))
            if i1 == i2:
                continue
            a1, b1 = edges[i1]
            a2, b2 = edges[i2]
            if a1 == a2 or b1 == b2:
                continue
            if B[a1, b2] != 0.0 or B[a2, b1] != 0.0:
                continue
            s1_old, s2_old = B[a1, b1], B[a2, b2]
            s1_new = 1.0 if rng.random() < 0.5 else -1.0
            s2_new = 1.0 if rng.random() < 0.5 else -1.0
            B[a1, b1] = 0.0; B[a2, b2] = 0.0
            B[a1, b2] = s1_new; B[a2, b1] = s2_new

            F_new, E_new, err2_new, npl_new, pe_new = fast_eval_bipartite_z2(B, ks)
            dF = F_new - F_cur
            if dF <= 0.0 or rng.random() < np.exp(-dF / T):
                F_cur, E_cur, err2_cur, npl_cur, pe_cur = F_new, E_new, err2_new, npl_new, pe_new
                edges[i1] = (a1, b2)
                edges[i2] = (a2, b1)
                acc_swap += 1
                if F_cur < best_F:
                    best_F, best_B = F_cur, B.copy()
                    best_stats = (E_cur, err2_cur, npl_cur, pe_cur.copy())
            else:
                B[a1, b2] = 0.0; B[a2, b1] = 0.0
                B[a1, b1] = s1_old; B[a2, b2] = s2_old

    E_b, err2_b, npl_b, pe_b = best_stats
    A_bi = np.abs(best_B)
    n_comp, gcc_frac = count_connected_components_bi(A_bi)
    # Count pi-flux fraction on 4-cycles of best_B
    pi_cnt = 0
    tot_pl = 0
    for a1 in range(h):
        for a2 in range(a1 + 1, h):
            common = np.flatnonzero((A_bi[a1] > 0.5) & (A_bi[a2] > 0.5))
            nc = len(common)
            if nc < 2:
                continue
            for ii in range(nc):
                b1 = common[ii]
                for jj in range(ii + 1, nc):
                    b2 = common[jj]
                    prod = best_B[a1, b1] * best_B[a2, b1] * best_B[a2, b2] * best_B[a1, b2]
                    tot_pl += 1
                    if prod < 0:
                        pi_cnt += 1
    assert tot_pl == npl_b, f"Plaquette formula check failed: {tot_pl} vs {npl_b}"

    return {
        "ks": float(ks),
        "N": N,
        "F_best": float(best_F),
        "E_vac_per_N": float(E_b / N),
        "err2": float(err2_b),
        "n_plaq": int(npl_b),
        "pi_frac": float(pi_cnt / tot_pl) if tot_pl > 0 else 0.0,
        "pe_mean": float(np.mean(pe_b)),
        "pe_std": float(np.std(pe_b)),
        "pe_max": int(np.max(pe_b)),
        "frac_over_glued": float(np.mean(pe_b > 2.5)),
        "n_components": int(n_comp),
        "gcc_frac": float(gcc_frac),
        "acc_swap": int(acc_swap),
        "acc_flip": int(acc_flip),
    }


def main():
    t0 = time.time()
    os.makedirs("results/part43", exist_ok=True)
    print("=== PART 43C: QED3 Continuum Limit, True k=4 Dislocation Mass, Current Localization & Droplet Ceiling ===")

    # Quick self-test of fast_eval_bipartite_z2 on T2_8x8
    B_t8 = torus_to_bipartite_pi_B(8)
    F0, E0, err0, npl0, pe0 = fast_eval_bipartite_z2(B_t8, ks=0.10)
    assert abs(E0 / 64.0 - (-0.961939766)) < 1e-6 and err0 == 0.0 and npl0 == 64
    print(f"[SELF-TEST] T2_8x8 fast_eval: E/N={E0/64:.6f}, err2={err0:.1f}, n_plaq={npl0} PASS")

    results = {}

    # -------------------------------------------------------------------------
    # 1. Continuum QED3 polarization Pi(q)/q on T2_16x16
    # -------------------------------------------------------------------------
    print("\n--- 1. Exact Continuum QED3 Polarization Check on T2_16x16 (Target Pi/q -> 0.2500) ---")
    qed16 = measure_qed3_polarization_fast(L=16)
    results["qed3_T2_16x16"] = qed16
    print(f"  T2_16x16 pi-flux E_vac/N = {qed16['E_vac_per_N']:.6f}")
    for m_str in ("0.00", "0.30", "1.00"):
        modes = qed16["by_mass"][m_str]
        parts = [f"n={n}(q={modes[n]['q']:.2f}):K={modes[n]['K_q']:.4f},Pi/q={modes[n]['Pi_over_q']:.4f}"
                 for n in ("1", "2", "3", "4", "8")]
        print(f"    m={m_str}: " + " | ".join(parts))

    # -------------------------------------------------------------------------
    # 2. True Fixed-Valence (k=4 everywhere) 2-Swap Dislocation Rest Mass vs J_B
    # -------------------------------------------------------------------------
    print("\n--- 2. True Fixed-Valence (k=4) 2-Swap Dislocation Rest Mass Delta E_1(J_B) ---")
    jb_grid = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30, 0.50, 0.80]
    g_f8 = BipartiteGraph(make_torus_2d(8), "T2_8x8_flat", p0=2)
    g_d8 = BipartiteGraph(make_torus_2d_2swap_dislocation(8), "T2_8x8_2swap", p0=2)
    g_f10 = BipartiteGraph(make_torus_2d(10), "T2_10x10_flat", p0=2)
    g_d10 = BipartiteGraph(make_torus_2d_2swap_dislocation(10), "T2_10x10_2swap", p0=2)

    disloc_results = {}
    for label, gf, gd in (("T2_8x8", g_f8, g_d8), ("T2_10x10", g_f10, g_d10)):
        rf_list, _ = optimize_jb_sweep(gf, jb_grid, seed0=610)
        rd_list, _ = optimize_jb_sweep(gd, jb_grid, seed0=620)
        rows = []
        print(f"\n  [{label}: flat ({gf.n_plaq} plaq) vs k=4 2-swap ({gd.n_plaq} plaq)]")
        print("   J_B  | <cosPhi> <|sin|> | dE_vac_2swap   dF_2swap | Casimir% | def_max|I|")
        print("  " + "-" * 74)
        for rf, rd in zip(rf_list, rd_list):
            dE = rd["E_vac"] - rf["E_vac"]
            dF = rd["F_tot"] - rf["F_tot"]
            row = {
                "J_B": rf["J_B"],
                "flat_cos": rf["mean_cos_phi"],
                "flat_sin": rf["mean_abs_sin_phi"],
                "dE_vac_2swap": float(dE),
                "dF_2swap": float(dF),
                "def_casimir_pct": rd["casimir_pct"],
                "def_max_I": rd["max_abs_I"],
            }
            rows.append(row)
            print(f"  {row['J_B']:5.2f} | {row['flat_cos']:+8.4f} {row['flat_sin']:7.4f} | "
                  f"{row['dE_vac_2swap']:+12.5f} {row['dF_2swap']:+10.5f} | "
                  f"{row['def_casimir_pct']:+7.2f}% | {row['def_max_I']:8.5f}")
        disloc_results[label] = rows
    results["fixed_valence_2swap_mass"] = disloc_results

    # -------------------------------------------------------------------------
    # 3. Persistent Current Localization on KZ Defect Loops at J_B = 0.08..0.80
    # -------------------------------------------------------------------------
    print("\n--- 3. Persistent Current Localization on KZ Defect Loops (Defect vs Flat Bulk) ---")
    loc_results = {}
    for name, path in (("Cryst_2D_N64_err10", "results/part39/A_crystal_seed4_err10.npy"),
                       ("Cryst_2D_N100_best", "results/part39/A_2d_N100_best.npy")):
        g = BipartiteGraph(load_saved_graph(path), name, p0=2)
        loc = audit_defect_current_localization(g)
        loc_results[name] = loc
        print(f"  [{name}]")
        for jb_s, d in loc.items():
            print(f"    J_B={jb_s}: <|I|_under>={d['mean_I_under']:.5f} vs <|I|_flat>={d['mean_I_flat']:.5f} "
                  f"(ratio={d['ratio_under_over_flat']:.2f}x, p={d['perm_p_val']:.4g})")
    results["defect_current_localization"] = loc_results

    # -------------------------------------------------------------------------
    # 4. Hadamard/Clifford Droplet Ceiling: Flat Torus Melting & Random Assembly
    # -------------------------------------------------------------------------
    print("\n--- 4A. Flat 2D pi-Torus (T2_8x8) Melting Audit vs ks (Analytic Threshold ks_c = 0.0210) ---")
    melt_rows = []
    for ks in (0.00, 0.005, 0.015, 0.025, 0.05, 0.15):
        r = anneal_z2_graph(B_t8, ks=ks, n_steps=3500, T_start=0.06, T_end=0.001, seed=800 + int(ks * 1000))
        melt_rows.append(r)
        print(f"  ks={ks:5.3f} | E/N={r['E_vac_per_N']:8.5f} | err2={r['err2']:6.1f} | "
              f"plaq={r['n_plaq']:3d} (pi={100*r['pi_frac']:5.1f}%) | "
              f"p_std={r['pe_std']:.2f} p_max={r['pe_max']:2d} over={100*r['frac_over_glued']:4.1f}% | "
              f"comp={r['n_components']} GCC={100*r['gcc_frac']:5.1f}%")
    results["torus_melting_vs_ks"] = melt_rows

    print("\n--- 4B. Self-Assembly from Random k=4 Graph at N=64 and N=100 (ks=0.00 vs 0.10 vs 0.50) ---")
    asm_rows = []
    rng_asm = np.random.default_rng(20261229)
    for N, n_steps in ((64, 5500), (100, 4500)):
        A_rand = make_random_k4_bipartite(N, rng_asm)
        signs = rng_asm.choice([-1.0, 1.0], size=A_rand.shape)
        B_rand = A_rand * signs
        for ks in (0.00, 0.10, 0.50):
            r = anneal_z2_graph(B_rand, ks=ks, n_steps=n_steps, T_start=0.14, T_end=0.002, seed=900 + N + int(ks * 100))
            asm_rows.append(r)
            print(f"  N={N:3d} ks={ks:4.2f} | E/N={r['E_vac_per_N']:8.5f} | err2={r['err2']:6.1f} | "
                  f"plaq={r['n_plaq']:3d} (pi={100*r['pi_frac']:5.1f}%) | "
                  f"p_std={r['pe_std']:.2f} p_max={r['pe_max']:2d} over={100*r['frac_over_glued']:4.1f}% | "
                  f"comp={r['n_components']} GCC={100*r['gcc_frac']:5.1f}%")
    results["random_assembly_scaling"] = asm_rows

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    out_path = "results/part43/part43c_droplet_and_dislocation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()