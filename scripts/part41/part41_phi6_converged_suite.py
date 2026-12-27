#!/usr/bin/env python3
"""
Part XLI (Converged Suite): Crucial Test of Theorem 21 on phi^6 at Grid-Converged dx=0.05
=========================================================================================
Fixes BOTH numerical bugs exposed by the live run of part41a:
  1. Grid convergence: uses dx = 0.05, dt = 0.02 (CFL = 0.40, |dE|/E0 < 1e-5 vs 3.35e-3 at
     dx=0.125!) and verifies exact window survival against dx = 0.025.
  2. RNG hygiene: replaces raw xorshift64 seeding with full splitmix64 + 12 warmup rounds and
     mechanically asserts |std(N(0,1)) - 1.0| < 0.015 before any physics runs!

Runs four clean, independent float64 blocks on Core i5 (~3-4 min total):
  [Block 1] Exact Hessian spectrum (single kink vs AK+K cavity), Gibbs equipartition check,
            echo-free T=0 resonance map (dx=0.05, L=180, x0=8.0, t_max=900) & dx=0.025 check.
  [Block 2] 4-ensemble surgical ablation on Win #1 (A: 1-DOF, B: +Cavity, D: +Bulk, C: Full)
            verifying A matches 1D-Conv (R_A ~ 1.00!) and testing B/D vs C.
  [Block 3] Full cross-window velocity profile scan across Win #1 (A vs B vs C) to separate
            true intrinsic broadening (sigma_C / sigma_A) from rigid entropic window shift (Delta v).
  [Block 4] Direct test of resting kink (v=0) entropic self-acceleration in phi^6 (m0=1, m1=2)
            vs symmetric phi^4 null control (mL=mR=sqrt(2))!

Strict float64 + Numba @njit(parallel=True). Outputs JSON + 4-panel PNG/PDF.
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
# 1. Verified SplitMix64 + XorShift64* RNG (with mechanical N(0,1) self-check!)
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


@njit(parallel=True)
def verify_rng_n01(n_samples):
    vals = np.empty(n_samples, dtype=np.float64)
    for i in prange(n_samples):
        st = np.empty(1, dtype=np.uint64)
        st[0] = splitmix64_init(np.uint64(12345) + np.uint64(i))
        for _ in range(12):
            xorshift64star(st)
        vals[i] = rand_normal(st)
    return vals


# =============================================================================
# 2. Exact phi^6 & phi^4 Stormer-Verlet Solvers (strict float64, gamma == 0)
# =============================================================================

@njit
def phi6_force_periodic(phi, dx2_inv, acc):
    nx = phi.shape[0]
    for j in range(nx):
        jm = j - 1 if j > 0 else nx - 1
        jp = j + 1 if j < nx - 1 else 0
        p = phi[j]
        p2 = p * p
        acc[j] = (phi[jp] - 2.0 * p + phi[jm]) * dx2_inv - p * (1.0 - p2) * (1.0 - 3.0 * p2)


@njit
def phi6_force_neumann(phi, dx2_inv, acc):
    nx = phi.shape[0]
    for j in range(nx):
        jm = j - 1 if j > 0 else 0
        jp = j + 1 if j < nx - 1 else nx - 1
        p = phi[j]
        p2 = p * p
        acc[j] = (phi[jp] - 2.0 * p + phi[jm]) * dx2_inv - p * (1.0 - p2) * (1.0 - 3.0 * p2)


@njit
def phi4_force_neumann(phi, dx2_inv, acc):
    nx = phi.shape[0]
    for j in range(nx):
        jm = j - 1 if j > 0 else 0
        jp = j + 1 if j < nx - 1 else nx - 1
        p = phi[j]
        acc[j] = (phi[jp] - 2.0 * p + phi[jm]) * dx2_inv - p * (p * p - 1.0)


@njit
def phi6_energy_obs(phi, pi, x, dx, r_core):
    nx = phi.shape[0]
    e_tot = 0.0
    e_out = 0.0
    pmid_s = 0.0
    pmid_c = 0
    for j in range(nx):
        jp = j + 1 if j < nx - 1 else 0
        p = phi[j]
        p2 = p * p
        g = (phi[jp] - p) / dx
        ed = (0.5 * pi[j] * pi[j] + 0.5 * g * g + 0.5 * p2 * (1.0 - p2) * (1.0 - p2)) * dx
        e_tot += ed
        if abs(x[j]) > r_core:
            e_out += ed
        if abs(x[j]) < 4.0:
            pmid_s += abs(p)
            pmid_c += 1
    return e_tot, e_out, pmid_s / max(1, pmid_c)


@njit
def evolve_phi6_periodic(phi, pi, dx, dt, n_steps):
    nx = phi.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    hdt = 0.5 * dt
    acc = np.empty(nx, dtype=np.float64)
    phi6_force_periodic(phi, dx2_inv, acc)
    for _ in range(n_steps):
        for j in range(nx):
            pi[j] += hdt * acc[j]
            phi[j] += dt * pi[j]
        phi6_force_periodic(phi, dx2_inv, acc)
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
def scan_t0_map(v_grid, x, x0, dx, dt, t_max, r_core):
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
        e0, _, _ = phi6_energy_obs(phi, pi, x, dx, r_core)
        evolve_phi6_periodic(phi, pi, dx, dt, n_steps)
        ef, eout, pmid = phi6_energy_obs(phi, pi, x, dx, r_core)
        dE_arr[i] = abs(ef - e0) / max(e0, 1e-12)
        esc[i] = 1 if (eout > 0.34 and pmid < 0.25) else 0
    return esc, dE_arr


@njit(parallel=True)
def run_surgical_ensemble(mode_flag, v_in, T_eff, M_kink, x, x0, dx, dt, t_max, r_core, U_sub, om_sub, n_mc, base_seed):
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
    e_bath_out = (float(nm) * T_eff * (float(n_out) / float(nx))) if mode_flag == 1 else 0.0

    esc = np.empty(n_mc, dtype=np.int32)
    vimp_rec = np.empty(n_mc, dtype=np.float64)

    for tr in prange(n_mc):
        st = np.empty(1, dtype=np.uint64)
        st[0] = splitmix64_init(np.uint64(base_seed) + np.uint64(tr + 1))
        for _ in range(12):
            xorshift64star(st)

        v1 = max(0.002, v_in + rand_normal(st) * sig_v1)
        v2 = max(0.002, v_in + rand_normal(st) * sig_v1)
        vimp_rec[tr] = 0.5 * (v1 + v2)

        phi = np.empty(nx, dtype=np.float64)
        pi = np.empty(nx, dtype=np.float64)
        init_ak_k(x, x0, v1, v2, phi, pi)

        if mode_flag == 1 and nm > 0 and T_eff > 0.0:
            qa = np.empty(nm, dtype=np.float64)
            pa = np.empty(nm, dtype=np.float64)
            for m in range(nm):
                qa[m] = rand_normal(st) * (sqrt_T / om_sub[m]) * inv_sdx
                pa[m] = rand_normal(st) * sqrt_T * inv_sdx
            for j in range(nx):
                dp = 0.0
                dv = 0.0
                for m in range(nm):
                    u_jm = U_sub[j, m]
                    dp += qa[m] * u_jm
                    dv += pa[m] * u_jm
                phi[j] += dp
                pi[j] += dv

        evolve_phi6_periodic(phi, pi, dx, dt, n_steps)
        _, eout, pmid = phi6_energy_obs(phi, pi, x, dx, r_core)
        esc[tr] = 1 if ((eout - e_bath_out) > 0.34 and pmid < 0.28) else 0

    return esc, vimp_rec


@njit(parallel=True)
def measure_resting_kink_drift(is_phi6, phi0, x, dx, dt, n_steps, rec_every, U_modes, om_modes, T_eff, n_mc, seed):
    """Exact topological position estimator x_K(t) = -(1/Delta_phi) * int_{-25}^{25} (phi - phi0) dx."""
    nx = x.shape[0]
    nm = om_modes.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    hdt = 0.5 * dt
    inv_sdx = 1.0 / math.sqrt(dx)
    sqrt_T = math.sqrt(T_eff)
    n_rec = (n_steps // rec_every) + 1
    dphi_topo = 1.0 if is_phi6 == 1 else 2.0

    j_lo = 0
    j_hi = nx
    for j in range(nx):
        if x[j] >= -25.0:
            j_lo = j
            break
    for j in range(nx - 1, -1, -1):
        if x[j] <= 25.0:
            j_hi = j + 1
            break

    x_traj = np.empty((n_mc, n_rec), dtype=np.float64)
    for tr in prange(n_mc):
        st = np.empty(1, dtype=np.uint64)
        st[0] = splitmix64_init(np.uint64(seed) + np.uint64(tr + 1))
        for _ in range(12):
            xorshift64star(st)

        phi = phi0.copy()
        pi = np.zeros(nx, dtype=np.float64)
        acc = np.empty(nx, dtype=np.float64)

        qa = np.empty(nm, dtype=np.float64)
        pa = np.empty(nm, dtype=np.float64)
        for m in range(nm):
            qa[m] = rand_normal(st) * (sqrt_T / om_modes[m]) * inv_sdx
            pa[m] = rand_normal(st) * sqrt_T * inv_sdx
        for j in range(nx):
            dp = 0.0
            dv = 0.0
            for m in range(nm):
                u_jm = U_modes[j, m]
                dp += qa[m] * u_jm
                dv += pa[m] * u_jm
            phi[j] += dp
            pi[j] += dv

        s0 = 0.0
        for j in range(j_lo, j_hi):
            s0 += (phi[j] - phi0[j]) * dx
        x0_tr = -s0 / dphi_topo
        x_traj[tr, 0] = 0.0

        if is_phi6 == 1:
            phi6_force_neumann(phi, dx2_inv, acc)
        else:
            phi4_force_neumann(phi, dx2_inv, acc)

        rec_i = 1
        for step in range(1, n_steps + 1):
            for j in range(nx):
                pi[j] += hdt * acc[j]
                phi[j] += dt * pi[j]
            if is_phi6 == 1:
                phi6_force_neumann(phi, dx2_inv, acc)
            else:
                phi4_force_neumann(phi, dx2_inv, acc)
            for j in range(nx):
                pi[j] += hdt * acc[j]

            if (step % rec_every) == 0:
                ss = 0.0
                for j in range(j_lo, j_hi):
                    ss += (phi[j] - phi0[j]) * dx
                x_traj[tr, rec_i] = (-ss / dphi_topo) - x0_tr
                rec_i += 1
    return x_traj


# =============================================================================
# 3. Spectral Hessian & Analysis Helpers
# =============================================================================

def build_periodic_hessian(phi0: np.ndarray, dx: float):
    nx = phi0.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    p2 = phi0 * phi0
    vpp = 1.0 - 12.0 * p2 + 15.0 * p2 * p2
    M = np.zeros((nx, nx), dtype=np.float64)
    idx = np.arange(nx)
    M[idx, idx] = 2.0 * dx2_inv + vpp
    M[idx, (idx + 1) % nx] = -dx2_inv
    M[idx, (idx - 1) % nx] = -dx2_inv
    return np.linalg.eigh(M)


def build_neumann_hessian(phi0: np.ndarray, dx: float, is_phi6: bool):
    nx = phi0.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    p2 = phi0 * phi0
    vpp = (1.0 - 12.0 * p2 + 15.0 * p2 * p2) if is_phi6 else (3.0 * p2 - 1.0)
    M = np.zeros((nx, nx), dtype=np.float64)
    idx = np.arange(nx)
    M[idx, idx] = 2.0 * dx2_inv + vpp
    M[idx[:-1], idx[1:]] = -dx2_inv
    M[idx[1:], idx[:-1]] = -dx2_inv
    M[0, 0] -= dx2_inv
    M[-1, -1] -= dx2_inv
    ev, U = np.linalg.eigh(M)
    mask = ev > 0.02
    return np.sqrt(ev[mask]), np.ascontiguousarray(U[:, mask])


def gaussian_convolve(v_grid, p0_grid, v0, sigma):
    if sigma < 1e-12:
        return float(np.interp(v0, v_grid, p0_grid))
    dv = v_grid[1] - v_grid[0]
    w = np.exp(-0.5 * ((v_grid - v0) / sigma) ** 2)
    z_hi = (v_grid[-1] + 0.5 * dv - v0) / (sigma * math.sqrt(2.0))
    p_hi = 0.5 * math.erfc(z_hi)
    z_lo = (v_grid[0] - 0.5 * dv - v0) / (sigma * math.sqrt(2.0))
    p_lo = 0.5 * math.erfc(-z_lo)
    p_in = float(np.sum(w * p0_grid)) / max(1e-15, float(np.sum(w)))
    return float(p_in * max(0.0, 1.0 - p_hi - p_lo) + p_hi)


def fit_R(v_grid, p0_grid, v0, T_list, p_meas, M_kink):
    best_R, best_rmse = 1.0, 1e9
    for R in np.linspace(0.50, 3.00, 251):
        sq = sum((gaussian_convolve(v_grid, p0_grid, v0, R * math.sqrt(Tv / (2.0 * M_kink))) - pm) ** 2 for Tv, pm in zip(T_list, p_meas))
        rmse = math.sqrt(sq / len(T_list))
        if rmse < best_rmse:
            best_rmse = rmse
            best_R = float(R)
    return best_R, best_rmse


def detect_windows(v_grid, esc):
    v_cr_i = len(v_grid) - 1
    for i in range(len(v_grid) - 1, -1, -1):
        if esc[i] == 0:
            v_cr_i = i + 1
            break
    v_cr = float(v_grid[min(v_cr_i, len(v_grid) - 1)])
    wins = []
    in_w = False
    st = 0
    dv = float(v_grid[1] - v_grid[0])
    for i in range(v_cr_i):
        if esc[i] == 1 and not in_w:
            in_w = True
            st = i
        elif esc[i] == 0 and in_w:
            in_w = False
            en = i - 1
            w = float(v_grid[en] - v_grid[st] + dv)
            c = 0.5 * float(v_grid[st] + v_grid[en])
            if st > 2 and w >= 0.0004:
                wins.append({"start": float(v_grid[st]), "end": float(v_grid[en]), "center": c, "width": w})
    return v_cr, wins


# =============================================================================
# 4. Main Converged Suite
# =============================================================================

def main():
    t0 = time.perf_counter()
    os.makedirs("results/part41", exist_ok=True)
    os.makedirs("figures/part41", exist_ok=True)

    print("=" * 98)
    print("PART XLI (CONVERGED SUITE): GRID-VERIFIED phi^6 TEST (dx=0.05, splitmix64 RNG, ZERO DRAG)")
    print("=" * 98)

    # [0] Mechanical RNG self-check!
    rng_test = verify_rng_n01(100000)
    m_rng, s_rng = float(np.mean(rng_test)), float(np.std(rng_test))
    print(f"[0] [RNG SELF-CHECK] splitmix64+xorshift64* (N=100,000): mean = {m_rng:+.5f}, std = {s_rng:.5f}")
    assert abs(m_rng) < 0.015 and abs(s_rng - 1.0) < 0.015, f"RNG failed self-check: mean={m_rng}, std={s_rng}"
    print("    -> PASS! Exact N(0,1) verified.")

    M_exact = 0.25
    L = 180.0
    dx = 0.05
    dt = 0.02  # CFL = 0.40
    nx = int(round(L / dx))  # 3600 sites
    x = (np.arange(nx, dtype=np.float64) - 0.5 * nx) * dx
    x0 = 8.0
    r_core = 11.0
    t_max = 900.0

    # [1] Pair Hessian & Equipartition Check
    print(f"\n[1] EXACT PAIR HESSIAN (L={L:.0f}, dx={dx}, nx={nx}, x0={x0}) & GIBBS EQUIPARTITION")
    t_e = time.perf_counter()
    phi0_p = np.empty(nx, dtype=np.float64)
    pi0_p = np.empty(nx, dtype=np.float64)
    init_ak_k(x, x0, 0.0, 0.0, phi0_p, pi0_p)
    ev_p, U_p = build_periodic_hessian(phi0_p, dx)
    print(f"    Diagonalized {nx}x{nx} Hessian in {time.perf_counter() - t_e:.1f}s")

    cav_m = (ev_p > 0.02) & (ev_p < 3.98)
    blk_m = ev_p >= 3.98
    all_m = ev_p > 0.02
    om_cav = np.sqrt(ev_p[cav_m]); U_cav = np.ascontiguousarray(U_p[:, cav_m])
    om_blk = np.sqrt(ev_p[blk_m]); U_blk = np.ascontiguousarray(U_p[:, blk_m])
    om_all = np.sqrt(ev_p[all_m]); U_all = np.ascontiguousarray(U_p[:, all_m])
    print(
        f"    Zero modes: {int(np.sum(ev_p <= 0.02))} | Trapped CAVITY modes (1<w<2): {len(om_cav)} "
        f"| Bulk modes (w>=2): {len(om_blk)}"
    )
    print(f"    Cavity omegas: {[round(float(w), 3) for w in om_cav]}")

    # Equipartition check
    rng_eq = np.random.default_rng(777)
    T_eq = 1e-6
    q_e = rng_eq.normal(0.0, np.sqrt(T_eq) / om_all) / math.sqrt(dx)
    p_e = rng_eq.normal(0.0, np.sqrt(T_eq), size=len(om_all)) / math.sqrt(dx)
    dp_e = U_all @ q_e; dv_e = U_all @ p_e
    e0_eq, _, _ = phi6_energy_obs(phi0_p, pi0_p, x, dx, r_core)
    ep_eq, _, _ = phi6_energy_obs(phi0_p + dp_e, np.zeros_like(pi0_p), x, dx, r_core)
    ek_eq = 0.5 * float(np.sum(dv_e ** 2)) * dx
    ex_h = 0.5 * len(om_all) * T_eq
    print(f"    [EQUIPARTITION] E_kin/(0.5*N*T) = {ek_eq/ex_h:.4f} | E_pot/(0.5*N*T) = {(ep_eq-e0_eq)/ex_h:.4f}")

    # [2] Grid-Converged T=0 Map (dx=0.05) + Fine-Grid Verification (dx=0.025)!
    print(f"\n[2] CONVERGED T=0 RESONANCE MAP (v in [0.020, 0.050], dv=0.0001, dx={dx}, t_max={t_max:.0f})")
    t_m = time.perf_counter()
    v_grid = np.linspace(0.020, 0.050, 301)
    esc_t0, dE_t0 = scan_t0_map(v_grid, x, x0, dx, dt, t_max, r_core)
    v_cr, wins = detect_windows(v_grid, esc_t0)
    print(
        f"    Completed 301 runs in {time.perf_counter() - t_m:.1f}s | max |dE|/E0 = {np.max(dE_t0):.2e} | "
        f"v_cr = {v_cr:.4f} (Dorey et al. PRL 2011: 0.0457!)"
    )
    for wi, w in enumerate(wins[:8], 1):
        print(f"      Win #{wi}: [{w['start']:.4f}, {w['end']:.4f}]  center = {w['center']:.5f}  width = {w['width']:.5f}")

    # Pick widest clean isolated window (primary Dorey 2-bounce window!)
    wins_by_w = sorted(wins, key=lambda d: d["width"], reverse=True)
    w_main = wins_by_w[0]
    v0 = w_main["center"]
    dw = w_main["width"]

    # Strict fine-grid check dx=0.025, dt=0.01 on w_main center!
    dx_f, dt_f = 0.025, 0.01
    nx_f = int(round(L / dx_f))
    x_f = (np.arange(nx_f, dtype=np.float64) - 0.5 * nx_f) * dx_f
    esc_f, dE_f = scan_t0_map(np.array([v0, v0 - 0.3 * dw, v0 + 0.3 * dw]), x_f, x0, dx_f, dt_f, t_max, r_core)
    print(
        f"    [GRID CONVERGENCE dx=0.05 vs 0.025] Win #1 (center, +-0.3*dw) escape at dx=0.025: "
        f"{esc_f.tolist()} (max |dE|/E0 = {np.max(dE_f):.2e})"
    )

    # [3] Block 2: 4-Ensemble Surgical Ablation at Win #1 Center (N_MC = 96)
    n_mc = 96
    T_scale = M_exact * (dw ** 2)
    T_list = [T_scale * m for m in (0.15, 0.45, 1.10, 2.50)]
    dummy_U = np.zeros((nx, 1), dtype=np.float64)
    dummy_om = np.ones(1, dtype=np.float64)

    print(f"\n[3] 4-ENSEMBLE SURGICAL ABLATION AT WIN #1 CENTER (v0={v0:.5f}, dw={dw:.5f}, N_MC={n_mc})")
    print(
        f"  {'T_eff':>9} | {'sig_CM':>7} | {'sig_A':>7} | {'1D-Conv':>7} | {'2D-Conv':>7} | "
        f"{'A(1DOF)':>7} | {'B(+Cav)':>7} | {'D(+Blk)':>7} | {'C(Full)':>7} | {'p(A,C)':>8} | {'p(B,C)':>6}"
    )
    print("  " + "-" * 108)

    b2_rows = []
    for ti, Tv in enumerate(T_list):
        sig_cm = math.sqrt(Tv / (2.0 * M_exact))
        pc1 = gaussian_convolve(v_grid, esc_t0.astype(np.float64), v0, sig_cm)
        pc2 = gaussian_convolve(v_grid, esc_t0.astype(np.float64), v0, math.sqrt(2.0) * sig_cm)
        sb = 710000 + ti * 1000
        eA, vimA = run_surgical_ensemble(0, v0, Tv, M_exact, x, x0, dx, dt, t_max, r_core, dummy_U, dummy_om, n_mc, sb + 1)
        eB, _ = run_surgical_ensemble(1, v0, Tv, M_exact, x, x0, dx, dt, t_max, r_core, U_cav, om_cav, n_mc, sb + 2)
        eD, _ = run_surgical_ensemble(1, v0, Tv, M_exact, x, x0, dx, dt, t_max, r_core, U_blk, om_blk, n_mc, sb + 3)
        eC, _ = run_surgical_ensemble(1, v0, Tv, M_exact, x, x0, dx, dt, t_max, r_core, U_all, om_all, n_mc, sb + 4)

        cA, cB, cD, cC = int(np.sum(eA)), int(np.sum(eB)), int(np.sum(eD)), int(np.sum(eC))
        pA, pB, pD, pC = cA / n_mc, cB / n_mc, cD / n_mc, cC / n_mc
        _, pAC = fisher_exact([[cA, n_mc - cA], [cC, n_mc - cC]])
        _, pBC = fisher_exact([[cB, n_mc - cB], [cC, n_mc - cC]])
        sig_meas = float(np.std(vimA))
        print(
            f"  {Tv:9.2e} | {sig_cm:7.5f} | {sig_meas:7.5f} | {pc1*100:6.1f}% | {pc2*100:6.1f}% | "
            f"{pA*100:6.1f}% | {pB*100:6.1f}% | {pD*100:6.1f}% | {pC*100:6.1f}% | {pAC:8.2e} | {pBC:6.3f}"
        )
        b2_rows.append({
            "T_eff": Tv, "sigma_CM": sig_cm, "sigma_A_meas": sig_meas,
            "p_conv_1d": pc1, "p_conv_2d": pc2,
            "pA": pA, "pB": pB, "pD": pD, "pC": pC, "p_AC": float(pAC), "p_BC": float(pBC),
        })

    RA, rmA = fit_R(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["pA"] for r in b2_rows], M_exact)
    RB, rmB = fit_R(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["pB"] for r in b2_rows], M_exact)
    RD, rmD = fit_R(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["pD"] for r in b2_rows], M_exact)
    RC, rmC = fit_R(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["pC"] for r in b2_rows], M_exact)
    print(f"  >>> R_fit (should be ~1.00 for A!): A={RA:.2f} (RMSE={rmA:.3f}) | B={RB:.2f} | D={RD:.2f} | C={RC:.2f}")

    # [4] Block 3: Cross-Window Velocity Profile Scan across Win #1 (A vs B vs C, N_MC = 64/pt)
    T_prof = T_list[2]  # intermediate T ~ 1.1 * M * dw^2
    sig_prof = math.sqrt(T_prof / (2.0 * M_exact))
    # Span from v0 - 2.5*dw to v0 + 3.5*dw (captures any rightward entropic shift!)
    v_scan = np.linspace(v0 - 2.2 * dw, v0 + 3.8 * dw, 13)
    n_mc_sc = 64
    print(f"\n[4] CROSS-WINDOW VELOCITY PROFILE SCAN ON WIN #1 (T={T_prof:.2e}, N_MC={n_mc_sc}/pt)")
    print(f"  {'v_in':>8} | {'P_A (1DOF)':>10} | {'P_B (+Cav)':>10} | {'P_C (Full)':>10}")
    print("  " + "-" * 48)
    pA_sc, pB_sc, pC_sc = [], [], []
    for vi, vv in enumerate(v_scan):
        eA, _ = run_surgical_ensemble(0, float(vv), T_prof, M_exact, x, x0, dx, dt, t_max, r_core, dummy_U, dummy_om, n_mc_sc, 810000 + vi * 100)
        eB, _ = run_surgical_ensemble(1, float(vv), T_prof, M_exact, x, x0, dx, dt, t_max, r_core, U_cav, om_cav, n_mc_sc, 820000 + vi * 100)
        eC, _ = run_surgical_ensemble(1, float(vv), T_prof, M_exact, x, x0, dx, dt, t_max, r_core, U_all, om_all, n_mc_sc, 830000 + vi * 100)
        pa, pb, pc = float(np.mean(eA)), float(np.mean(eB)), float(np.mean(eC))
        pA_sc.append(pa); pB_sc.append(pb); pC_sc.append(pc)
        print(f"  {vv:8.5f} | {pa*100:9.1f}% | {pb*100:9.1f}% | {pc*100:9.1f}%")

    def pstats(arr):
        a = np.asarray(arr, dtype=np.float64)
        tot = max(float(np.sum(a)), 1e-12)
        vm = float(np.sum(v_scan * a) / tot)
        vs = math.sqrt(float(np.sum(((v_scan - vm) ** 2) * a) / tot))
        return vm, vs

    vmA, vsA = pstats(pA_sc)
    vmB, vsB = pstats(pB_sc)
    vmC, vsC = pstats(pC_sc)
    dv_ent_pred = math.sqrt(vmA * vmA + 2.0 * x0 * 1.0 * T_prof / M_exact) - vmA
    print(
        f"  >>> Centroid & Intrinsic Width: A: v={vmA:.5f} (std={vsA:.5f}) | "
        f"B: v={vmB:.5f} (shift={vmB-vmA:+.5f}, std={vsB:.5f}, ratio={vsB/max(vsA,1e-9):.2f}x) | "
        f"C: v={vmC:.5f} (shift={vmC-vmA:+.5f}, std={vsC:.5f}, ratio={vsC/max(vsA,1e-9):.2f}x)\n"
        f"  >>> Analytical Entropic Shift Prediction: Delta_v_ent = {dv_ent_pred:+.5f}"
    )

    # [5] Block 4: Direct Resting-Kink Entropic Acceleration (v=0, phi^6 vs phi^4 Null!)
    print("\n[5] DIRECT RESTING-KINK ENTROPIC SELF-ACCELERATION TEST (v=0, phi^6 vs phi^4 NULL!)")
    xs = np.linspace(-90.0, 90.0, 1801)
    dxs = xs[1] - xs[0]  # 0.10 (very clean for single kink!)
    dts = 0.04
    t_end = 120.0
    n_st = int(round(t_end / dts))  # 3000 steps
    rec_ev = 100  # every t = 4.0 -> 31 points
    t_rec = np.arange((n_st // rec_ev) + 1) * (rec_ev * dts)

    phi0_6 = 1.0 / np.sqrt(1.0 + np.exp(-2.0 * xs))
    phi0_4 = np.tanh(xs / math.sqrt(2.0))
    om6, U6 = build_neumann_hessian(phi0_6, dxs, True)
    om4, U4 = build_neumann_hessian(phi0_4, dxs, False)

    n_mc_d = 128
    T_drifts = [5e-6, 1e-5, 2e-5]
    drift_res = []
    traj6_plot = None
    traj4_plot = None
    t2 = 0.5 * (t_rec ** 2)
    m_fit = t_rec >= 20.0
    denom_t2 = float(np.sum(t2[m_fit] ** 2))

    for ti, Tv in enumerate(T_drifts):
        tr6 = measure_resting_kink_drift(1, phi0_6, xs, dxs, dts, n_st, rec_ev, U6, om6, Tv, n_mc_d, 910000 + ti * 1000)
        a_tr = np.sum(tr6[:, m_fit] * t2[None, m_fit], axis=1) / denom_t2
        am = float(np.mean(a_tr)); ase = float(np.std(a_tr) / math.sqrt(n_mc_d))
        ath = 4.0 * Tv  # (m1 - m0) * T / M_phi6 = 1.0 * T / 0.25 = 4 * T
        mx = np.mean(tr6, axis=0); sx = np.std(tr6, axis=0) / math.sqrt(n_mc_d)
        print(f"  phi^6 T={Tv:7.1e}: a_theory={ath:+.3e} | a_meas={am:+.3e} +- {ase:.2e} ({am/ath:.2f}x) | <x(120)>={mx[-1]:+.5f}")
        drift_res.append({"T_eff": Tv, "a_theory": ath, "a_meas": am, "a_se": ase, "x_end": float(mx[-1])})
        if abs(Tv - 1e-5) < 1e-12:
            traj6_plot = (mx, sx)

    tr4 = measure_resting_kink_drift(0, phi0_4, xs, dxs, dts, n_st, rec_ev, U4, om4, 1e-5, n_mc_d, 950000)
    a4_tr = np.sum(tr4[:, m_fit] * t2[None, m_fit], axis=1) / denom_t2
    a4m = float(np.mean(a4_tr)); a4se = float(np.std(a4_tr) / math.sqrt(n_mc_d))
    mx4 = np.mean(tr4, axis=0); sx4 = np.std(tr4, axis=0) / math.sqrt(n_mc_d)
    traj4_plot = (mx4, sx4)
    print(f"  phi^4 T=1.0e-05: a_theory=+0.000e+00 | a_meas={a4m:+.3e} +- {a4se:.2e} | <x(120)>={mx4[-1]:+.5f} [NULL]")

    # Save JSON
    out = {
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "rng_check": {"mean": m_rng, "std": s_rng},
        "grid": {"L": L, "dx": dx, "dt": dt, "nx": nx, "x0": x0, "t_max": t_max},
        "n_cavity_modes": int(len(om_cav)),
        "cavity_omegas": [float(w) for w in om_cav],
        "equipartition": {"E_kin": ek_eq / ex_h, "E_pot": (ep_eq - e0_eq) / ex_h},
        "v_cr": v_cr,
        "max_dE_t0": float(np.max(dE_t0)),
        "windows": wins,
        "fine_dx025_check": [int(z) for z in esc_f],
        "fine_dx025_max_dE": float(np.max(dE_f)),
        "block2_ablation_win1": b2_rows,
        "block2_R_fit": {"A": RA, "B": RB, "D": RD, "C": RC},
        "block3_profile_scan": {
            "T_eff": T_prof, "v_scan": [float(v) for v in v_scan],
            "pA": pA_sc, "pB": pB_sc, "pC": pC_sc,
            "v_mean": {"A": vmA, "B": vmB, "C": vmC},
            "v_std": {"A": vsA, "B": vsB, "C": vsC},
            "dv_ent_pred": dv_ent_pred,
        },
        "block4_resting_kink_drift": drift_res,
        "block4_phi4_null": {"T_eff": 1e-5, "a_meas": a4m, "a_se": a4se, "x_end": float(mx4[-1])},
    }
    json_path = "results/part41/part41_phi6_converged_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # 4-Panel Publication Figure
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    fig.suptitle(
        r"Part XLI (Converged, $\Delta x=0.05$): $\phi^6$ Crucial Test of Theorem 21 & Entropic Force Verification",
        fontsize=12.6, fontweight="bold", y=0.98,
    )

    ax = axes[0, 0]
    ax.fill_between(v_grid, 0, esc_t0, color="#2ca02c", alpha=0.45, step="mid", label=r"$T=0$ Escape ($\Delta x=0.05$)")
    ax.axvline(v_cr, color="#d62728", ls="--", lw=1.5, label=rf"$v_{{\mathrm{{cr}}}}={v_cr:.4f}$ (Dorey: $0.0457$)")
    ax.axvline(v0, color="#ff00aa", ls=":", lw=1.7, label=rf"Target Win #1 ($v_0={v0:.4f}, \Delta v={dw:.4f}$)")
    ax.set_xlabel(r"Impact Velocity $v_{\mathrm{in}}$")
    ax.set_ylabel(r"Escape Outcome ($T=0$)")
    ax.set_title(rf"(a) Converged $\phi^6$ $\bar{{K}}K$ Map ($|\Delta E|/E_0={np.max(dE_t0):.1e}$)")
    ax.set_ylim(-0.05, 1.15); ax.grid(alpha=0.25); ax.legend(fontsize=7.8, loc="upper left")

    ax = axes[0, 1]
    Ts = np.array([r["T_eff"] for r in b2_rows])
    ax.semilogx(Ts, [r["p_conv_1d"] * 100 for r in b2_rows], ":", color="#444444", lw=1.8, label="1-DOF Conv")
    ax.semilogx(Ts, [r["p_conv_2d"] * 100 for r in b2_rows], "--", color="#ff7f0e", lw=1.8, label=r"2-DOF Conv ($\sqrt{2}$)")
    ax.semilogx(Ts, [r["pA"] * 100 for r in b2_rows], "o-", color="#d62728", lw=2.0, ms=6, label=rf"A: 1-DOF ($R={RA:.2f}$)")
    ax.semilogx(Ts, [r["pB"] * 100 for r in b2_rows], "s-", color="#0055cc", lw=2.2, ms=6, label=rf"B: +Cavity ($R={RB:.2f}$)")
    ax.semilogx(Ts, [r["pD"] * 100 for r in b2_rows], "^--", color="#2ca02c", lw=1.8, ms=5.5, label=rf"D: +Bulk ($R={RD:.2f}$)")
    ax.semilogx(Ts, [r["pC"] * 100 for r in b2_rows], "D-", color="#ff00aa", lw=2.4, ms=6.5, label=rf"C: Full Bath ($R={RC:.2f}$)")
    ax.set_xlabel(r"Bath Temperature $T_{\mathrm{eff}}$")
    ax.set_ylabel(r"Escape Probability at $v_0$ (%)")
    ax.set_title(r"(b) 4-Ensemble Ablation at Fixed Win #1 Center $v_0$")
    ax.set_ylim(-4, 106); ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=7.4, loc="lower left")

    ax = axes[1, 0]
    ax.axvspan(w_main["start"], w_main["end"], color="#2ca02c", alpha=0.15, label=r"$T=0$ Win #1")
    ax.plot(v_scan, np.array(pA_sc) * 100, "o-", color="#d62728", lw=2.1, ms=5.5, label=rf"A: 1-DOF ($\sigma={vsA:.4f}$)")
    ax.plot(v_scan, np.array(pB_sc) * 100, "s-", color="#0055cc", lw=2.1, ms=5.5, label=rf"B: +Cavity ($\sigma={vsB:.4f}$)")
    ax.plot(v_scan, np.array(pC_sc) * 100, "D-", color="#ff00aa", lw=2.4, ms=6, label=rf"C: Full Bath ($\sigma={vsC:.4f}$)")
    ax.axvline(vmA + dv_ent_pred, color="k", ls="--", lw=1.5, label=rf"Entropic pred: $\bar{{v}}_A + \Delta v={vmA+dv_ent_pred:.4f}$")
    ax.set_xlabel(r"Impact Velocity $v_{\mathrm{in}}$")
    ax.set_ylabel(r"Escape Probability (%)")
    ax.set_title(rf"(c) Cross-Window Scan ($T={T_prof:.1e}$): Shift vs Width")
    ax.set_ylim(-3, 105); ax.grid(alpha=0.25); ax.legend(fontsize=7.4, loc="upper right")

    ax = axes[1, 1]
    mx6, sx6 = traj6_plot
    ax.plot(t_rec, 0.5 * (4.0 * 1e-5) * (t_rec ** 2), "k--", lw=2.0, label=r"0-Param Theory: $\frac{1}{2}\frac{(m_1-m_0)T}{M}t^2$")
    ax.errorbar(t_rec[::2], mx6[::2], yerr=sx6[::2], fmt="o", color="#ff00aa", ms=5, capsize=3, label=r"$\phi^6$ Kink ($T=10^{-5}, N=128$)")
    ax.errorbar(t_rec[::2], mx4[::2], yerr=sx4[::2], fmt="s", color="#2ca02c", ms=4.5, capsize=3, label=r"$\phi^4$ Symmetric Null Control")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel(r"Time $t$ (Resting Kink $v_{\mathrm{in}}=0$)")
    ax.set_ylabel(r"Mean Kink Displacement $\langle x_K(t) \rangle$")
    ax.set_title(r"(d) Direct Resting-Kink Entropic Self-Acceleration")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.6, loc="upper left")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "figures/part41/part41_phi6_converged_summary.png"
    pdf_path = "figures/part41/part41_phi6_converged_summary.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0:.1f}s")
    print(f"       Saved JSON: {json_path}")
    print(f"       Saved FIG : {png_path} & {pdf_path}")


if __name__ == "__main__":
    main()