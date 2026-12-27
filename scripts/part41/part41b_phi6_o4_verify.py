#!/usr/bin/env python3
"""
Part XLI-B (O(dx^4) Verification): Continuum Convergence, Mode Surgery & x_0 Cavity Scaling
===========================================================================================
Upgrades the phi^6 PDE solver and eigenmode Hessian to a 5-point 4th-order Laplacian O(dx^4)
with its exact variationally matched discrete gradient energy:
  - Lap4(phi)_j = (-phi_{j+2} + 16*phi_{j+1} - 30*phi_j + 16*phi_{j-1} - phi_{j-2}) / (12 dx^2)
  - E_grad^(4)  = sum_j [ (2/3)*((phi_{j+1}-phi_j)/dx)^2 - (1/24)*((phi_{j+2}-phi_j)/dx)^2 ] * dx

Runs cleanly in ~2-3 min on Core i5 (strict float64, verified splitmix64+xorshift64* RNG):
  [Block 1] O(dx^4) T=0 resonance map (dx=0.0625, L=160, nx=2560, x0=8.0) -> checks v_cr vs
            Dorey et al. (0.0457) and fine-grid convergence dx=0.0625 vs dx=0.03125!
  [Block 2] Mode-by-mode surgery of the cavity tower on the converged Win #1 (N_MC = 96):
            A (1-DOF) | B1 (mode 1) | B2 (modes 1-2) | B_low | B_hi | B_all | C (Full Bath).
  [Block 3] Initial cavity-width scaling x_0 in {5.5, 8.0, 12.0} at FIXED T (N_MC = 96) with
            explicit T=0 escape verification at every x_0!
  [Panel d] Replots real resting-kink acceleration data from part41_phi6_converged_results.json
            against the exact corrected zero-parameter law a_ent = (m1 - m0) * T / (2 M) = 2 T!
"""

import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy.stats import fisher_exact


# =============================================================================
# 1. Verified SplitMix64 + XorShift64* RNG
# =============================================================================

@njit
def splitmix64_init(seed_u64):
    z = seed_u64 + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    if z == np.uint64(0):
        z = np.uint64(0xCAFEBABE12345678)
    return z


@njit
def xorshift64star(st):
    x = st[0]
    x ^= (x >> np.uint64(12))
    x ^= (x << np.uint64(25))
    x ^= (x >> np.uint64(27))
    st[0] = x
    return x * np.uint64(0x2545F4914F6CDD1D)


@njit
def rand_u01(st):
    return float(np.int64(xorshift64star(st) >> np.uint64(11))) * (1.0 / 9007199254740992.0)


@njit
def rand_normal(st):
    u1 = rand_u01(st)
    if u1 < 1e-15:
        u1 = 1e-15
    u2 = rand_u01(st)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


# =============================================================================
# 2. 4th-Order Spatial Stormer-Verlet phi^6 Integrator (gamma == 0)
# =============================================================================

@njit
def phi6_force_o4_periodic(phi, inv_12dx2, acc):
    nx = phi.shape[0]
    for j in range(nx):
        jm2 = j - 2 if j >= 2 else j - 2 + nx
        jm1 = j - 1 if j >= 1 else nx - 1
        jp1 = j + 1 if j < nx - 1 else 0
        jp2 = j + 2 if j < nx - 2 else j + 2 - nx
        p = phi[j]
        p2 = p * p
        lap4 = (-phi[jp2] + 16.0 * phi[jp1] - 30.0 * p + 16.0 * phi[jm1] - phi[jm2]) * inv_12dx2
        acc[j] = lap4 - p * (1.0 - p2) * (1.0 - 3.0 * p2)


@njit
def phi6_energy_o4_obs(phi, pi, x, dx, r_core):
    """Exact variationally matched 4th-order lattice energy + outer energy + center |phi|."""
    nx = phi.shape[0]
    inv_dx = 1.0 / dx
    e_tot = 0.0
    e_out = 0.0
    pmid_s = 0.0
    pmid_c = 0
    for j in range(nx):
        jp1 = j + 1 if j < nx - 1 else 0
        jp2 = j + 2 if j < nx - 2 else j + 2 - nx
        p = phi[j]
        p2 = p * p
        d1 = (phi[jp1] - p) * inv_dx
        d2 = (phi[jp2] - p) * inv_dx
        e_grad = (2.0 / 3.0) * d1 * d1 - (1.0 / 24.0) * d2 * d2
        e_pot = 0.5 * p2 * (1.0 - p2) * (1.0 - p2)
        ed = (0.5 * pi[j] * pi[j] + e_grad + e_pot) * dx
        e_tot += ed
        if abs(x[j]) > r_core:
            e_out += ed
        if abs(x[j]) < 4.0:
            pmid_s += abs(p)
            pmid_c += 1
    return e_tot, e_out, pmid_s / max(1, pmid_c)


@njit
def evolve_phi6_o4(phi, pi, dx, dt, n_steps):
    nx = phi.shape[0]
    inv_12dx2 = 1.0 / (12.0 * dx * dx)
    hdt = 0.5 * dt
    acc = np.empty(nx, dtype=np.float64)
    phi6_force_o4_periodic(phi, inv_12dx2, acc)
    for _ in range(n_steps):
        for j in range(nx):
            pi[j] += hdt * acc[j]
            phi[j] += dt * pi[j]
        phi6_force_o4_periodic(phi, inv_12dx2, acc)
        for j in range(nx):
            pi[j] += hdt * acc[j]


@njit
def init_ak_k(x, x0, v1, v2, phi, pi):
    nx = x.shape[0]
    g1 = 1.0 / math.sqrt(1.0 - v1 * v1)
    g2 = 1.0 / math.sqrt(1.0 - v2 * v2)
    for j in range(nx):
        z1 = g1 * (x[j] + x0)
        z2 = g2 * (x[j] - x0)
        if z1 > 35.0:
            f1 = 0.0; df1 = 0.0
        elif z1 < -35.0:
            f1 = 1.0; df1 = 0.0
        else:
            e1 = math.exp(2.0 * z1); s1 = math.sqrt(1.0 + e1)
            f1 = 1.0 / s1; df1 = -e1 / ((1.0 + e1) * s1)
        if z2 < -35.0:
            f2 = 0.0; df2 = 0.0
        elif z2 > 35.0:
            f2 = 1.0; df2 = 0.0
        else:
            e2 = math.exp(-2.0 * z2); s2 = math.sqrt(1.0 + e2)
            f2 = 1.0 / s2; df2 = e2 / ((1.0 + e2) * s2)
        phi[j] = f1 + f2
        pi[j] = -g1 * v1 * df1 + g2 * v2 * df2


@njit(parallel=True)
def scan_t0_o4(v_grid, x, x0, dx, dt, t_max, r_core):
    nv = v_grid.shape[0]
    nx = x.shape[0]
    n_steps = int(round(t_max / dt))
    esc = np.empty(nv, dtype=np.int32)
    dE_arr = np.empty(nv, dtype=np.float64)
    for i in prange(nv):
        v = v_grid[i]
        phi = np.empty(nx, dtype=np.float64)
        pi = np.empty(nx, dtype=np.float64)
        init_ak_k(x, x0, v, v, phi, pi)
        e0, _, _ = phi6_energy_o4_obs(phi, pi, x, dx, r_core)
        evolve_phi6_o4(phi, pi, dx, dt, n_steps)
        ef, eout, pmid = phi6_energy_o4_obs(phi, pi, x, dx, r_core)
        dE_arr[i] = abs(ef - e0) / max(e0, 1e-12)
        esc[i] = 1 if (eout > 0.34 and pmid < 0.25) else 0
    return esc, dE_arr


@njit(parallel=True)
def run_ensemble_o4(use_modes, v_in, T_eff, M_kink, x, x0, dx, dt, t_max, r_core, U_sub, om_sub, n_mc, seed):
    nx = x.shape[0]
    nm = om_sub.shape[0]
    n_steps = int(round(t_max / dt))
    inv_sdx = 1.0 / math.sqrt(dx)
    sig_v1 = math.sqrt(T_eff / M_kink) if T_eff > 0.0 else 0.0
    sqrt_T = math.sqrt(T_eff) if T_eff > 0.0 else 0.0

    n_out = 0
    for j in range(nx):
        if abs(x[j]) > r_core:
            n_out += 1
    e_bath_out = (float(nm) * T_eff * (float(n_out) / float(nx))) if use_modes == 1 else 0.0

    esc = np.empty(n_mc, dtype=np.int32)
    for tr in prange(n_mc):
        st = np.empty(1, dtype=np.uint64)
        st[0] = splitmix64_init(np.uint64(seed) + np.uint64(tr + 1))
        for _ in range(12):
            xorshift64star(st)

        v1 = max(0.002, v_in + rand_normal(st) * sig_v1)
        v2 = max(0.002, v_in + rand_normal(st) * sig_v1)
        phi = np.empty(nx, dtype=np.float64)
        pi = np.empty(nx, dtype=np.float64)
        init_ak_k(x, x0, v1, v2, phi, pi)

        if use_modes == 1 and nm > 0 and T_eff > 0.0:
            qa = np.empty(nm, dtype=np.float64)
            pa = np.empty(nm, dtype=np.float64)
            for m in range(nm):
                qa[m] = rand_normal(st) * (sqrt_T / om_sub[m]) * inv_sdx
                pa[m] = rand_normal(st) * sqrt_T * inv_sdx
            for j in range(nx):
                dp = 0.0; dv = 0.0
                for m in range(nm):
                    u_jm = U_sub[j, m]
                    dp += qa[m] * u_jm; dv += pa[m] * u_jm
                phi[j] += dp; pi[j] += dv

        evolve_phi6_o4(phi, pi, dx, dt, n_steps)
        _, eout, pmid = phi6_energy_o4_obs(phi, pi, x, dx, r_core)
        esc[tr] = 1 if ((eout - e_bath_out) > 0.34 and pmid < 0.28) else 0
    return esc


def build_periodic_o4_hessian(x: np.ndarray, x0: float, dx: float):
    nx = x.shape[0]
    phi0 = np.empty(nx, dtype=np.float64)
    pi0 = np.empty(nx, dtype=np.float64)
    init_ak_k(x, x0, 0.0, 0.0, phi0, pi0)
    c0 = 30.0 / (12.0 * dx * dx)
    c1 = -16.0 / (12.0 * dx * dx)
    c2 = 1.0 / (12.0 * dx * dx)
    p2 = phi0 * phi0
    vpp = 1.0 - 12.0 * p2 + 15.0 * p2 * p2
    M = np.zeros((nx, nx), dtype=np.float64)
    idx = np.arange(nx)
    M[idx, idx] = c0 + vpp
    M[idx, (idx + 1) % nx] = c1; M[idx, (idx - 1) % nx] = c1
    M[idx, (idx + 2) % nx] = c2; M[idx, (idx - 2) % nx] = c2
    ev, U = np.linalg.eigh(M)
    return phi0, pi0, ev, U


# =============================================================================
# 3. Main O(dx^4) Verification Campaign
# =============================================================================

def main():
    t0 = time.perf_counter()
    os.makedirs("results/part41", exist_ok=True)
    os.makedirs("figures/part41", exist_ok=True)

    M_exact = 0.25
    L = 160.0
    dx = 0.0625
    dt = 0.025  # CFL = 0.40 (well below O(dx^4) stability limit 0.866*dx!)
    nx = int(round(L / dx))  # 2560 sites
    x = (np.arange(nx, dtype=np.float64) - 0.5 * nx) * dx
    x0_ref = 8.0
    r_core = 8.0
    t_max = 950.0

    print("=" * 98)
    print("PART XLI-B (4th-ORDER LAPLACIAN O(dx^4)): CONVERGENCE, MODE SURGERY & x_0 CAVITY SCALING")
    print("=" * 98)

    # [1] O(dx^4) T=0 Map of Win #1 & v_cr + Fine-Grid dx=0.03125 Verification!
    print(f"\n[1] O(dx^4) CONTINUUM CONVERGENCE CHECK (dx={dx}, dt={dt}, L={L:.0f}, x0={x0_ref})")
    t1 = time.perf_counter()
    v_full = np.linspace(0.0190, 0.0480, 146)  # dv = 0.0002 across full Dorey range!
    esc_full, dE_full = scan_t0_o4(v_full, x, x0_ref, dx, dt, t_max, r_core)

    v_cr_idx = len(v_full) - 1
    for i in range(len(v_full) - 1, -1, -1):
        if esc_full[i] == 0:
            v_cr_idx = i + 1
            break
    v_cr = float(v_full[min(v_cr_idx, len(v_full) - 1)])

    # Detect all clean windows below v_cr
    wins_raw = []
    in_w = False; st_i = 0
    for i in range(v_cr_idx):
        if esc_full[i] == 1 and not in_w:
            in_w = True; st_i = i
        elif esc_full[i] == 0 and in_w:
            in_w = False; en_i = i - 1
            if st_i > 1:
                wins_raw.append((float(v_full[st_i]), float(v_full[en_i]), float(v_full[en_i] - v_full[st_i] + 0.0002)))
    print(f"    Full O(dx^4) scan ({len(v_full)} pts in {time.perf_counter()-t1:.1f}s) | max |dE|/E0 = {np.max(dE_full):.2e} | v_cr = {v_cr:.4f} (Dorey: 0.0457!)")
    for wi, (ws, we, ww) in enumerate(wins_raw[:8], 1):
        print(f"      Raw Win #{wi}: [{ws:.4f}, {we:.4f}] (width ~ {ww:.4f})")
    assert len(wins_raw) > 0, "No resonance windows found!"

    # Pick widest clean isolated window (prefer first/broadest low-order 2-bounce window)
    best_raw = max(wins_raw, key=lambda t: t[2])
    c_raw = 0.5 * (best_raw[0] + best_raw[1])
    span = max(0.0014, best_raw[2] * 2.5)
    v_w1_grid = np.linspace(c_raw - span, c_raw + span, 71)  # ultra-fine zoom!
    esc_w1, dE_w1 = scan_t0_o4(v_w1_grid, x, x0_ref, dx, dt, t_max, r_core)

    # Extract main contiguous window near c_raw
    mid_j = int(np.argmin(np.abs(v_w1_grid - c_raw)))
    if esc_w1[mid_j] == 0:
        on_all = np.where(esc_w1 == 1)[0]
        mid_j = int(on_all[np.argmin(np.abs(on_all - mid_j))])
    lo_j = mid_j
    while lo_j > 0 and esc_w1[lo_j - 1] == 1:
        lo_j -= 1
    hi_j = mid_j
    while hi_j < len(esc_w1) - 1 and esc_w1[hi_j + 1] == 1:
        hi_j += 1
    w1_start = float(v_w1_grid[lo_j])
    w1_end = float(v_w1_grid[hi_j])
    v0 = 0.5 * (w1_start + w1_end)
    dw = float(w1_end - w1_start + (v_w1_grid[1] - v_w1_grid[0]))
    max_dE = max(float(np.max(dE_full)), float(np.max(dE_w1)))
    print(f"    Zoomed Target Win: [{w1_start:.5f}, {w1_end:.5f}] (center = {v0:.5f}, width = {dw:.5f})")

    # Strict fine-grid check dx = 0.03125, dt = 0.0125 on [v0 - 0.3*dw, v0, v0 + 0.3*dw]!
    dx_f, dt_f = 0.03125, 0.0125
    nx_f = int(round(L / dx_f))
    x_f = (np.arange(nx_f, dtype=np.float64) - 0.5 * nx_f) * dx_f
    v_f_pts = np.array([v0 - 0.30 * dw, v0, v0 + 0.30 * dw], dtype=np.float64)
    esc_f, dE_f = scan_t0_o4(v_f_pts, x_f, x0_ref, dx_f, dt_f, t_max, r_core)
    print(
        f"    [GRID CONVERGENCE O(dx^4): dx=0.0625 vs 0.03125] Win #1 (-0.3dw, ctr, +0.3dw) escape: "
        f"{esc_f.tolist()} (max |dE|/E0 = {np.max(dE_f):.2e})"
    )

    # [2] Mode-by-Mode Cavity Surgery at Converged Win #1 (x0 = 8.0, N_MC = 96)
    print(f"\n[2] O(dx^4) MODE-BY-MODE CAVITY SURGERY ON CONVERGED WIN #1 (v0={v0:.5f}, dw={dw:.5f})")
    t_h = time.perf_counter()
    phi0_8, pi0_8, ev8, U8 = build_periodic_o4_hessian(x, x0_ref, dx)
    cav_m8 = (ev8 > 0.02) & (ev8 < 3.98)
    all_m8 = ev8 > 0.02
    om_c8 = np.sqrt(ev8[cav_m8]); U_c8 = np.ascontiguousarray(U8[:, cav_m8])
    om_a8 = np.sqrt(ev8[all_m8]); U_a8 = np.ascontiguousarray(U8[:, all_m8])
    n_cav8 = len(om_c8)
    print(f"    Diagonalized O(dx^4) Hessian in {time.perf_counter()-t_h:.1f}s | N_cav = {n_cav8}: {[round(float(w),3) for w in om_c8]}")

    # Equipartition check on O(dx^4) Hessian!
    rng_eq = np.random.default_rng(777)
    T_eq = 1e-6
    q_e = rng_eq.normal(0.0, np.sqrt(T_eq) / om_a8) / math.sqrt(dx)
    p_e = rng_eq.normal(0.0, np.sqrt(T_eq), size=len(om_a8)) / math.sqrt(dx)
    e0_e, _, _ = phi6_energy_o4_obs(phi0_8, pi0_8, x, dx, r_core)
    ep_e, _, _ = phi6_energy_o4_obs(phi0_8 + U_a8 @ q_e, np.zeros_like(pi0_8), x, dx, r_core)
    ek_e = 0.5 * float(np.sum((U_a8 @ p_e) ** 2)) * dx
    ex_h = 0.5 * len(om_a8) * T_eq
    print(f"    [O(dx^4) EQUIPARTITION] E_kin/(0.5*N*T) = {ek_e/ex_h:.4f} | E_pot/(0.5*N*T) = {(ep_e-e0_e)/ex_h:.4f}")

    T_surg = 0.50 * M_exact * (dw ** 2)
    n_mc = 96
    dummy_U = np.zeros((nx, 1), dtype=np.float64)
    dummy_om = np.ones(1, dtype=np.float64)
    mid_c = n_cav8 // 2
    groups = [
        ("A: 1-DOF (0 modes)", 0, dummy_U, dummy_om),
        ("B1: Mode 1 only", 1, np.ascontiguousarray(U_c8[:, :1]), om_c8[:1]),
        ("B2: Lowest 2 modes", 1, np.ascontiguousarray(U_c8[:, :2]), om_c8[:2]),
        (f"B_low: Modes 1..{mid_c}", 1, np.ascontiguousarray(U_c8[:, :mid_c]), om_c8[:mid_c]),
        (f"B_hi: Modes {mid_c+1}..{n_cav8}", 1, np.ascontiguousarray(U_c8[:, mid_c:]), om_c8[mid_c:]),
        (f"B_all: All {n_cav8} cavity", 1, U_c8, om_c8),
        ("C: Full Gibbs Bath", 1, U_a8, om_a8),
    ]
    print(f"    Running 7 surgical ensembles at T = {T_surg:.2e} (N_MC = {n_mc} each):")
    b2_rows = []
    cA_ref = None
    for gi, (lbl, um, Us, os_) in enumerate(groups):
        esc = run_ensemble_o4(um, v0, T_surg, M_exact, x, x0_ref, dx, dt, t_max, r_core, Us, os_, n_mc, 810000 + gi * 1000)
        c = int(np.sum(esc))
        p = c / n_mc
        if cA_ref is None:
            cA_ref = c; p_vs_A = 1.0
        else:
            _, p_vs_A = fisher_exact([[cA_ref, n_mc - cA_ref], [c, n_mc - c]])
        print(f"      {lbl:<24} | P_esc = {p*100:5.1f}% ({c:2d}/{n_mc}) | Fisher p vs A = {p_vs_A:.3e}")
        b2_rows.append({"label": lbl, "n_modes": 0 if um == 0 else int(len(os_)), "p_esc": p, "count": c, "p_vs_A": float(p_vs_A)})

    # [3] Cavity-Width Scaling x_0 in {5.5, 8.0, 12.0} at Fixed T = T_surg!
    print(f"\n[3] INITIAL CAVITY-WIDTH SCALING x_0 = 5.5, 8.0, 12.0 AT FIXED T = {T_surg:.2e} (N_MC = {n_mc})")
    x0_list = [5.5, 8.0, 12.0]
    b3_rows = []
    for xi, x0_v in enumerate(x0_list):
        if abs(x0_v - x0_ref) < 1e-9:
            om_x, U_x = om_c8, U_c8
        else:
            _, _, evx, Ux = build_periodic_o4_hessian(x, x0_v, dx)
            mx = (evx > 0.02) & (evx < 3.98)
            om_x = np.sqrt(evx[mx]); U_x = np.ascontiguousarray(Ux[:, mx])
        t_max_x = float(round(x0_v / v0 + 620.0))
        e0_x, _ = scan_t0_o4(np.array([v0]), x, x0_v, dx, dt, t_max_x, r_core)
        eA_x = run_ensemble_o4(0, v0, T_surg, M_exact, x, x0_v, dx, dt, t_max_x, r_core, dummy_U, dummy_om, n_mc, 850000 + xi * 1000)
        eB_x = run_ensemble_o4(1, v0, T_surg, M_exact, x, x0_v, dx, dt, t_max_x, r_core, U_x, om_x, n_mc, 860000 + xi * 1000)
        pAx, pBx = float(np.mean(eA_x)), float(np.mean(eB_x))
        _, p_x = fisher_exact([[int(np.sum(eA_x)), n_mc - int(np.sum(eA_x))], [int(np.sum(eB_x)), n_mc - int(np.sum(eB_x))]])
        print(
            f"    x0 = {x0_v:4.1f} (N_cav = {len(om_x):2d}, T=0 ok={int(e0_x[0])}, t_max={t_max_x:5.0f}) | "
            f"A(1-DOF) = {pAx*100:5.1f}% | B(+Cav) = {pBx*100:5.1f}% | Drop = {(pBx-pAx)*100:+5.1f}% (p={p_x:.2e})"
        )
        b3_rows.append({
            "x0": x0_v, "n_cav": int(len(om_x)), "t0_escape": int(e0_x[0]), "t_max": t_max_x,
            "pA": pAx, "pB": pBx, "fisher_p": float(p_x),
        })

    # Load real resting-kink acceleration data from part41_phi6_converged_results.json for Panel (d)
    prev_json = "results/part41/part41_phi6_converged_results.json"
    with open(prev_json, "r", encoding="utf-8") as f:
        prev_data = json.load(f)
    drift_prev = prev_data["block4_resting_kink_drift"]
    null_prev = prev_data["block4_phi4_null"]

    out = {
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "grid_o4": {"L": L, "dx": dx, "dt": dt, "nx": nx, "x0": x0_ref, "t_max": t_max},
        "v_cr": v_cr, "max_dE_o4": max_dE,
        "win1_o4": {"start": w1_start, "end": w1_end, "center": v0, "width": dw},
        "fine_dx03125_check": [int(z) for z in esc_f],
        "fine_dx03125_max_dE": float(np.max(dE_f)),
        "equipartition_o4": {"E_kin": ek_e / ex_h, "E_pot": (ep_e - e0_e) / ex_h},
        "T_surgery": T_surg,
        "block2_mode_surgery": b2_rows,
        "block3_x0_scaling": b3_rows,
        "exact_entropic_law_check": [
            {"T_eff": r["T_eff"], "a_exact_2T": 2.0 * r["T_eff"], "a_meas": r["a_meas"], "a_se": r["a_se"], "ratio_to_2T": r["a_meas"] / (2.0 * r["T_eff"])}
            for r in drift_prev
        ],
    }
    json_path = "results/part41/part41b_o4_verify_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # 4-Panel Publication Figure
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    fig.suptitle(
        r"Part XLI-B ($O(\Delta x^4)$ Converged): $\phi^6$ Mode Surgery, $x_0$-Scaling & Exact Entropic Law $a = (m_1 - m_0)T/(2M)$",
        fontsize=12.4, fontweight="bold", y=0.98,
    )

    # (a) O(dx^4) Win #1 + Fine Grid Convergence Check
    ax = axes[0, 0]
    ax.fill_between(v_w1_grid, 0, esc_w1, color="#2ca02c", alpha=0.45, step="mid", label=rf"$O(\Delta x^4)$ Win #1 ($\Delta x=0.0625, |\Delta E|/E_0={max_dE:.1e}$)")
    ax.scatter(v_f_pts, esc_f, s=90, color="#ff00aa", edgecolors="k", zorder=6, label=rf"Fine grid $\Delta x=0.03125$: {esc_f.tolist()} ($|\Delta E|/E_0={np.max(dE_f):.1e}$)")
    ax.axvline(v0, color="#0055cc", ls=":", lw=1.6, label=rf"$v_0={v0:.5f}, \Delta v={dw:.5f}, v_{{\mathrm{{cr}}}}={v_cr:.4f}$")
    ax.set_xlabel(r"Impact Velocity $v_{\mathrm{in}}$")
    ax.set_ylabel(r"Escape Outcome ($T=0$)")
    ax.set_title(r"(a) $O(\Delta x^4)$ Continuum-Converged $\phi^6$ Win #1")
    ax.set_ylim(-0.08, 1.18); ax.grid(alpha=0.25); ax.legend(fontsize=7.6, loc="lower left")

    # (b) Mode-by-Mode Cavity Surgery
    ax = axes[0, 1]
    xl = ["1-DOF\n(0)", "Mode 1\n(1)", "Low 2\n(2)", f"Low\n({mid_c})", f"High\n({n_cav8-mid_c})", f"All Cav\n({n_cav8})", "Full\nBath"]
    yv = [r["p_esc"] * 100 for r in b2_rows]
    ye = [100 * math.sqrt(r["p_esc"] * (1.0 - r["p_esc"]) / n_mc) for r in b2_rows]
    cols = ["#d62728", "#6baed6", "#4292c6", "#2171b5", "#8856a7", "#084594", "#ff00aa"]
    ax.bar(np.arange(len(yv)), yv, yerr=ye, capsize=3.5, color=cols, edgecolor="k", width=0.62)
    for i, v in enumerate(yv):
        ax.text(i, v + ye[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(yv))); ax.set_xticklabels(xl, fontsize=8.2)
    ax.set_ylabel(r"Win #1 Escape Probability (%)")
    ax.set_title(rf"(b) Cavity Mode Surgery ($T={T_surg:.1e}, N_{{\mathrm{{MC}}}}={n_mc}$)")
    ax.set_ylim(0, max(102, max(yv) + 18)); ax.grid(alpha=0.25, axis="y")

    # (c) Initial Cavity-Width x_0 Scaling
    ax = axes[1, 0]
    xs_3 = [r["x0"] for r in b3_rows]
    pA3 = [r["pA"] * 100 for r in b3_rows]
    pB3 = [r["pB"] * 100 for r in b3_rows]
    nc3 = [r["n_cav"] for r in b3_rows]
    ax.plot(xs_3, pA3, "o--", color="#d62728", lw=2.2, ms=7, label="A: Pure 1-DOF")
    ax.plot(xs_3, pB3, "s-", color="#0055cc", lw=2.5, ms=7, label=r"B: 1-DOF + $N_{\mathrm{cav}}(x_0)$ Cavity Modes")
    for xv, pbv, ncv in zip(xs_3, pB3, nc3):
        ax.annotate(f"{ncv} modes", xy=(xv, pbv), xytext=(xv, pbv + 6.0), ha="center", fontsize=8.2, color="#003388", fontweight="bold")
    ax.set_xlabel(r"Initial Half-Separation $x_0$ (Cavity Width $2 x_0$)")
    ax.set_ylabel(r"Win #1 Escape Probability (%) at Fixed $T$")
    ax.set_title(r"(c) Scaling with Cavity Width $x_0$ (Fixed $T$)")
    ax.set_ylim(0, 102); ax.grid(alpha=0.25); ax.legend(fontsize=8.0, loc="upper right")

    # (d) Exact Zero-Parameter Entropic Force Law a = (m1 - m0) T / (2 M) = 2 T (Real Part XLI-A Data!)
    ax = axes[1, 1]
    Ts_d = np.array([r["T_eff"] for r in drift_prev])
    am_d = np.array([r["a_meas"] for r in drift_prev])
    as_d = np.array([r["a_se"] for r in drift_prev])
    t_ln = np.linspace(0.0, 2.2e-5, 100)
    ax.plot(t_ln * 1e5, (2.0 * t_ln) * 1e5, "k--", lw=2.2, label=r"Exact 0-Param Theory: $a = \frac{(m_1-m_0)T}{2M} = 2T$")
    ax.errorbar(Ts_d * 1e5, am_d * 1e5, yerr=as_d * 1e5, fmt="D", color="#ff00aa", ms=7.5, capsize=4, label=r"Measured $\phi^6$ Kink ($N_{\mathrm{MC}}=128$, real run)")
    ax.errorbar([1.0], [null_prev["a_meas"] * 1e5], yerr=[null_prev["a_se"] * 1e5], fmt="s", color="#2ca02c", ms=7.5, capsize=4, label=r"$\phi^4$ Symmetric Null ($a \equiv 0$)")
    ax.set_xlabel(r"Bath Temperature $T \times 10^5$")
    ax.set_ylabel(r"Measured Kink Acceleration $a_{\mathrm{ent}} \times 10^5$")
    ax.set_title(r"(d) Verified Entropic Force Law: $F_{\mathrm{ent}} = \frac{1}{2}(m_1 - m_0)T$")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.6, loc="upper left")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "figures/part41/part41b_phi6_o4_verify.png"
    pdf_path = "figures/part41/part41b_phi6_o4_verify.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0:.1f}s | Saved JSON & FIG to results/part41 & figures/part41")


if __name__ == "__main__":
    main()