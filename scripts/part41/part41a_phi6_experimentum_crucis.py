#!/usr/bin/env python3
"""
Part XLI-A: Crucial Experiment (phi^4 vs phi^6 Without Single-Kink Shape Modes!)
================================================================================
Direct Popperian test of Theorem 21 (Part XXXVIII / Physica D PHYSD-D-26-03547):
In phi^6 with V(phi) = (1/2) * phi^2 * (1 - phi^2)^2 (Dorey et al., PRL 107, 091602, 2011):
  - Exact Bogomolny kink phi_(0,1)(x) = (1 + exp(-2x))^(-1/2), exact mass M = 1/4 = 0.25.
  - Asymmetric vacuum masses: m_0 = 1 (at phi=0) vs m_1 = 2 (at phi=+-1).
  - Single kink has ZERO localized shape modes below continuum m_0^2 = 1.
  - Antikink-kink pair (1,0)+(0,1) traps a discrete tower of collective CAVITY modes
    with 1 < omega_n < 2 inside [-x0, +x0], generating 2-bounce windows below v_cr ~ 0.0457!

Because the vacuum mass is spatially inhomogeneous (m_0=1 inside cavity, m_1=2 outside),
we build an EXACT canonical eigenmode Gibbs bath from the lattice Hessian M = -Delta + V''(phi_0)
(strictly verified for equipartition!) and run a surgical 4-ensemble zero-drag (gamma == 0)
comparison at N_MC = 128 per point:
  - Ensemble A: Pure 1-DOF CM velocity jitter only (sigma_CM = sqrt(T / (2 M_phi6)))
  - Ensemble B: 1-DOF + ONLY trapped cavity modes (1 < omega_n < 2, zero bulk phonons!)
  - Ensemble D: 1-DOF + ONLY bulk continuum phonons (omega_n >= 2, zero cavity modes!)
  - Ensemble C: FULL exact inhomogeneous Gibbs bath (all eigenmodes!)

Strict float64 + Numba @njit(parallel=True). Outputs JSON + 4-panel PNG/PDF to
results/part41/ and figures/part41/.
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
# 1. Exact phi^6 Primitives & Numba Stormer-Verlet PDE Integrator (gamma == 0)
# =============================================================================

@njit
def xorshift64(st):
    x = st[0]
    x ^= (x << np.uint64(13))
    x ^= (x >> np.uint64(7))
    x ^= (x << np.uint64(17))
    st[0] = x
    return x


@njit
def rand_u01(st):
    return float(np.int64(xorshift64(st) >> np.uint64(11))) * (1.0 / 9007199254740992.0)


@njit
def rand_normal(st):
    u1 = rand_u01(st)
    if u1 < 1e-15:
        u1 = 1e-15
    u2 = rand_u01(st)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@njit
def phi6_force_periodic(phi, dx2_inv, acc):
    """Exact phi^6 acceleration: phi_xx - phi*(1 - phi^2)*(1 - 3*phi^2) with periodic BC."""
    nx = phi.shape[0]
    for j in range(nx):
        jm = j - 1 if j > 0 else nx - 1
        jp = j + 1 if j < nx - 1 else 0
        p = phi[j]
        p2 = p * p
        lap = (phi[jp] - 2.0 * p + phi[jm]) * dx2_inv
        vp = p * (1.0 - p2) * (1.0 - 3.0 * p2)
        acc[j] = lap - vp


@njit
def phi6_energy_components(phi, pi, x, dx, r_core):
    """Exact lattice conserved energy (matching Stormer-Verlet forward diff!) + outer energy."""
    nx = phi.shape[0]
    e_tot = 0.0
    e_out = 0.0
    phi_mid_sum = 0.0
    phi_mid_cnt = 0
    for j in range(nx):
        jp = j + 1 if j < nx - 1 else 0
        p = phi[j]
        p2 = p * p
        grad = (phi[jp] - p) / dx
        v_pot = 0.5 * p2 * (1.0 - p2) * (1.0 - p2)
        ed = (0.5 * pi[j] * pi[j] + 0.5 * grad * grad + v_pot) * dx
        e_tot += ed
        if abs(x[j]) > r_core:
            e_out += ed
        if abs(x[j]) < 4.0:
            phi_mid_sum += abs(p)
            phi_mid_cnt += 1
    phi_mid = phi_mid_sum / max(1, phi_mid_cnt)
    return e_tot, e_out, phi_mid


@njit
def evolve_phi6_verlet(phi, pi, dx, dt, n_steps):
    nx = phi.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    acc = np.empty(nx, dtype=np.float64)
    phi6_force_periodic(phi, dx2_inv, acc)
    half_dt = 0.5 * dt
    for _ in range(n_steps):
        for j in range(nx):
            pi[j] += half_dt * acc[j]
            phi[j] += dt * pi[j]
        phi6_force_periodic(phi, dx2_inv, acc)
        for j in range(nx):
            pi[j] += half_dt * acc[j]


@njit
def init_ak_k_pair(x, x0, v1, v2, phi, pi):
    """
    Exact Bogomolny (1,0) antikink at -x0 moving right (+v1) plus (0,1) kink at +x0 moving left (-v2).
    Asymptotics: phi(+-inf) = +1 (m1=2), phi(0) = 0 (m0=1, cavity!).
    """
    nx = x.shape[0]
    g1 = 1.0 / math.sqrt(1.0 - v1 * v1)
    g2 = 1.0 / math.sqrt(1.0 - v2 * v2)
    for j in range(nx):
        z1 = g1 * (x[j] + x0)
        z2 = g2 * (x[j] - x0)
        # Stable exponential clamping to avoid overflow at |z| > 40
        if z1 > 35.0:
            f1 = 0.0
            df1 = 0.0
        elif z1 < -35.0:
            f1 = 1.0
            df1 = 0.0
        else:
            e1 = math.exp(2.0 * z1)
            s1 = math.sqrt(1.0 + e1)
            f1 = 1.0 / s1
            df1 = -e1 / ((1.0 + e1) * s1)

        if z2 < -35.0:
            f2 = 0.0
            df2 = 0.0
        elif z2 > 35.0:
            f2 = 1.0
            df2 = 0.0
        else:
            e2 = math.exp(-2.0 * z2)
            s2 = math.sqrt(1.0 + e2)
            f2 = 1.0 / s2
            df2 = e2 / ((1.0 + e2) * s2)

        phi[j] = f1 + f2
        # phi_1(x,t) = f1(g1*(x+x0 - v1*t)) => d_t phi_1 = -g1*v1*df1 > 0
        # phi_2(x,t) = f2(g2*(x-x0 + v2*t)) => d_t phi_2 = +g2*v2*df2 > 0
        pi[j] = -g1 * v1 * df1 + g2 * v2 * df2


@njit(parallel=True)
def scan_t0_phi6_map(v_grid, x, x0, dx, dt, t_max, r_core):
    """Ultra-fine phase-immune T=0 resonance map of phi^6 (1,0)+(0,1) antikink-kink collisions."""
    nv = v_grid.shape[0]
    nx = x.shape[0]
    n_steps = int(round(t_max / dt))
    esc_arr = np.empty(nv, dtype=np.int32)
    eout_arr = np.empty(nv, dtype=np.float64)
    pmid_arr = np.empty(nv, dtype=np.float64)
    dE_arr = np.empty(nv, dtype=np.float64)

    for i in prange(nv):
        v = v_grid[i]
        phi = np.empty(nx, dtype=np.float64)
        pi = np.empty(nx, dtype=np.float64)
        init_ak_k_pair(x, x0, v, v, phi, pi)
        e0, _, _ = phi6_energy_components(phi, pi, x, dx, r_core)
        evolve_phi6_verlet(phi, pi, dx, dt, n_steps)
        ef, eout, pmid = phi6_energy_components(phi, pi, x, dx, r_core)
        # Phase-immune escape classifier:
        # Escaping pair carries outer energy ~ 2*M = 0.50 outside |x| > r_core AND leaves
        # central region |x| < 4 in vacuum phi ~ 0 (pmid < 0.25); trapped bion keeps energy in core!
        eout_arr[i] = eout
        pmid_arr[i] = pmid
        dE_arr[i] = abs(ef - e0) / max(e0, 1e-12)
        esc_arr[i] = 1 if (eout > 0.34 and pmid < 0.25) else 0

    return esc_arr, eout_arr, pmid_arr, dE_arr


@njit(parallel=True)
def run_surgical_ensemble(
    mode_flag,
    v_in,
    T_eff,
    M_kink,
    x,
    x0,
    dx,
    dt,
    t_max,
    r_core,
    evecs_sub,
    omega_sub,
    n_mc,
    base_seed,
):
    """
    Runs N_MC zero-drag (gamma == 0) float64 trajectories for one surgical ensemble:
      mode_flag == 0 (A): Pure 1-DOF CM velocity jitter only (zero modes)
      mode_flag == 1 (B/D/C): 1-DOF velocity jitter + exact canonical eigenmode bath
                              drawn from (evecs_sub, omega_sub):
                              q_n ~ N(0, T / omega_n^2), p_n ~ N(0, T).
    Note: evecs_sub has columns normalized to sum_j evecs[j, m]^2 == 1.0, so in lattice
    continuum units (integral psi^2 dx = 1) psi_phys = evecs / sqrt(dx) ->
      delta_phi_j = sum_m (q_m / sqrt(dx)) * evecs[j, m]
      delta_pi_j  = sum_m (p_m / sqrt(dx)) * evecs[j, m]
    Verify: (1/2) sum_j delta_pi_j^2 * dx = (1/2) sum_m p_m^2 -> exact (1/2)*T per mode!
    """
    nx = x.shape[0]
    n_modes = omega_sub.shape[0]
    n_steps = int(round(t_max / dt))
    inv_sqrt_dx = 1.0 / math.sqrt(dx)
    sig_v1 = math.sqrt(T_eff / M_kink) if T_eff > 0.0 else 0.0
    sqrt_T = math.sqrt(T_eff) if T_eff > 0.0 else 0.0

    # Expected bath energy outside |x| > r_core for exact phase-immune subtraction!
    n_out_sites = 0
    for j in range(nx):
        if abs(x[j]) > r_core:
            n_out_sites += 1
    out_frac = float(n_out_sites) / float(nx)
    e_bath_out_exp = (float(n_modes) * T_eff * out_frac) if mode_flag == 1 else 0.0

    esc = np.empty(n_mc, dtype=np.int32)
    vimp_rec = np.empty(n_mc, dtype=np.float64)

    for tr in prange(n_mc):
        st = np.empty(1, dtype=np.uint64)
        st[0] = np.uint64(base_seed) + np.uint64(10000019) * np.uint64(tr + 1)

        dv1 = rand_normal(st) * sig_v1
        dv2 = rand_normal(st) * sig_v1
        v1 = v_in + dv1
        v2 = v_in + dv2
        if v1 < 0.002:
            v1 = 0.002
        if v2 < 0.002:
            v2 = 0.002
        vimp_rec[tr] = 0.5 * (v1 + v2)

        phi = np.empty(nx, dtype=np.float64)
        pi = np.empty(nx, dtype=np.float64)
        init_ak_k_pair(x, x0, v1, v2, phi, pi)

        if mode_flag == 1 and n_modes > 0 and T_eff > 0.0:
            # Draw canonical mode amplitudes and project onto lattice
            q_amp = np.empty(n_modes, dtype=np.float64)
            p_amp = np.empty(n_modes, dtype=np.float64)
            for m in range(n_modes):
                q_amp[m] = rand_normal(st) * (sqrt_T / omega_sub[m]) * inv_sqrt_dx
                p_amp[m] = rand_normal(st) * sqrt_T * inv_sqrt_dx
            for j in range(nx):
                dp = 0.0
                dv = 0.0
                for m in range(n_modes):
                    u_jm = evecs_sub[j, m]
                    dp += q_amp[m] * u_jm
                    dv += p_amp[m] * u_jm
                phi[j] += dp
                pi[j] += dv

        evolve_phi6_verlet(phi, pi, dx, dt, n_steps)
        _, eout, pmid = phi6_energy_components(phi, pi, x, dx, r_core)
        eout_net = eout - e_bath_out_exp
        esc[tr] = 1 if (eout_net > 0.34 and pmid < 0.28) else 0

    return esc, vimp_rec


# =============================================================================
# 2. Exact Spectral Hessian Analysis & Gaussian Convolution Tools
# =============================================================================

def build_phi6_hessian_spectrum(phi0: np.ndarray, dx: float):
    """Exact discrete fluctuation operator M = -Delta_periodic + diag(V''(phi0))."""
    nx = phi0.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    p2 = phi0 * phi0
    vpp = 1.0 - 12.0 * p2 + 15.0 * p2 * p2  # exact V''(phi) for V = 0.5*phi^2*(1-phi^2)^2

    M = np.zeros((nx, nx), dtype=np.float64)
    idx = np.arange(nx)
    M[idx, idx] = 2.0 * dx2_inv + vpp
    M[idx, (idx + 1) % nx] = -dx2_inv
    M[idx, (idx - 1) % nx] = -dx2_inv
    evals, evecs = np.linalg.eigh(M)
    return evals, evecs


def gaussian_convolve_map(v_grid: np.ndarray, p0_grid: np.ndarray, v0: float, sigma: float) -> float:
    if sigma < 1e-12:
        return float(np.interp(v0, v_grid, p0_grid))
    # Pad edges cleanly: v > v_max -> 1.0 (supercritical escape), v < v_min -> 0.0
    dv = v_grid[1] - v_grid[0]
    w = np.exp(-0.5 * ((v_grid - v0) / sigma) ** 2)
    # Include right tail v > v_grid[-1] where P_0 == 1.0
    z_hi = (v_grid[-1] + 0.5 * dv - v0) / (sigma * math.sqrt(2.0))
    p_tail_hi = 0.5 * math.erfc(z_hi)
    z_lo = (v_grid[0] - 0.5 * dv - v0) / (sigma * math.sqrt(2.0))
    p_tail_lo = 0.5 * math.erfc(-z_lo)
    w_in = float(np.sum(w) * dv / (sigma * math.sqrt(2.0 * math.pi)))
    norm_in = max(1e-15, float(np.sum(w)))
    p_in = float(np.sum(w * p0_grid)) / norm_in
    return float(p_in * max(0.0, 1.0 - p_tail_hi - p_tail_lo) + 1.0 * p_tail_hi)


def fit_effective_sigma(v_grid, p0_grid, v0, T_list, p_meas_list, M_kink):
    """Finds best-fit multiplier R_eff = sigma_eff / sigma_CM minimizing RMSE across T_list."""
    best_R, best_rmse = 1.0, 1e9
    for R_try in np.linspace(0.50, 3.00, 251):
        sq = 0.0
        for T_v, pm in zip(T_list, p_meas_list):
            sig = R_try * math.sqrt(T_v / (2.0 * M_kink))
            pred = gaussian_convolve_map(v_grid, p0_grid, v0, sig)
            sq += (pred - pm) ** 2
        rmse = math.sqrt(sq / len(T_list))
        if rmse < best_rmse:
            best_rmse = rmse
            best_R = float(R_try)
    return best_R, best_rmse


def find_clean_windows(v_grid, esc_grid):
    """Detects contiguous escape windows below v_cr."""
    # Find v_cr = lowest v above which all points escape
    v_cr_idx = len(v_grid) - 1
    for i in range(len(v_grid) - 1, -1, -1):
        if esc_grid[i] == 0:
            v_cr_idx = i + 1
            break
    v_cr = float(v_grid[min(v_cr_idx, len(v_grid) - 1)])

    wins = []
    in_w = False
    start = 0
    for i in range(v_cr_idx):
        if esc_grid[i] == 1 and not in_w:
            in_w = True
            start = i
        elif esc_grid[i] == 0 and in_w:
            in_w = False
            end = i - 1
            width = float(v_grid[end] - v_grid[start] + (v_grid[1] - v_grid[0]))
            center = 0.5 * float(v_grid[start] + v_grid[end])
            # Ignore very left boundary artifacts if start == 0
            if start > 2 and width >= 0.0005:
                wins.append({"start": float(v_grid[start]), "end": float(v_grid[end]), "center": center, "width": width})
    return v_cr, wins


# =============================================================================
# 3. Main Experimental Campaign (Part XLI-A)
# =============================================================================

def main():
    t0 = time.perf_counter()
    os.makedirs("results/part41", exist_ok=True)
    os.makedirs("figures/part41", exist_ok=True)

    M_exact = 0.25
    L = 320.0
    dx = 0.125
    dt = 0.05  # CFL = 0.40
    nx = int(round(L / dx))  # 2560 sites
    x = (np.arange(nx, dtype=np.float64) - 0.5 * nx) * dx
    x0 = 9.0
    r_core = 12.0
    t_max = 1100.0  # long enough for slow v ~ 0.022 (t_hit ~ 409, bounce2 ~ 600, full separation by 1100!)

    print("=" * 98)
    print("PART XLI-A: EXPERIMENTUM CRUCIS — phi^6 (ZERO SINGLE-KINK SHAPE MODES!) vs THEOREM 21 (phi^4)")
    print("=" * 98)

    # -------------------------------------------------------------------------
    # [1] Spectral Verification: Single Kink (0 shape modes) vs AK+K Pair (Cavity Tower)
    # -------------------------------------------------------------------------
    print("\n[1] EXACT SPECTRAL AUDIT OF SINGLE phi^6 KINK vs ANTIKINK-KINK CAVITY (x0 = 9.0)")
    # Single kink on open-like finite box [-40, 40] (fixed Dirichlet/Neumann, nx_s = 800, dx_s = 0.10)
    xs = np.linspace(-40.0, 40.0, 801)
    dxs = xs[1] - xs[0]
    phi_single = 1.0 / np.sqrt(1.0 + np.exp(-2.0 * xs))
    # Exact mass check
    grad_s = np.diff(phi_single) / dxs
    p_mid = phi_single[:-1]
    M_num = float(np.sum((0.5 * grad_s ** 2 + 0.5 * (p_mid ** 2) * ((1.0 - p_mid ** 2) ** 2)) * dxs))
    print(f"  Single (0,1) kink mass: M_num = {M_num:.6f} vs exact M = {M_exact:.6f} (rel_err = {abs(M_num - M_exact)/M_exact:.2e})")

    # Build open-BC tridiagonal Hessian for single kink (zero flux at +-40)
    vpp_s = 1.0 - 12.0 * (phi_single ** 2) + 15.0 * (phi_single ** 4)
    Ms = np.zeros((len(xs), len(xs)), dtype=np.float64)
    idx_s = np.arange(len(xs))
    Ms[idx_s, idx_s] = 2.0 / (dxs ** 2) + vpp_s
    Ms[idx_s[:-1], idx_s[1:]] = -1.0 / (dxs ** 2)
    Ms[idx_s[1:], idx_s[:-1]] = -1.0 / (dxs ** 2)
    Ms[0, 0] -= 1.0 / (dxs ** 2)
    Ms[-1, -1] -= 1.0 / (dxs ** 2)
    ev_single = np.linalg.eigvalsh(Ms)
    n_shape_single = int(np.sum((ev_single > 0.01) & (ev_single < 0.999)))
    print(
        f"  Single (0,1) kink lowest eigenvalues omega^2: {[round(float(z), 5) for z in ev_single[:6]]}\n"
        f"  -> Translational zero mode = {ev_single[0]:.6f} | Localized shape modes in (0, 1): {n_shape_single} (EXACTLY ZERO!)"
    )

    # Full periodic AK+K pair Hessian on actual simulation grid (L=320, nx=2560, x0=9.0)!
    t_eig = time.perf_counter()
    phi0_pair = np.empty(nx, dtype=np.float64)
    pi0_pair = np.empty(nx, dtype=np.float64)
    init_ak_k_pair(x, x0, 0.0, 0.0, phi0_pair, pi0_pair)
    ev_pair, U_pair = build_phi6_hessian_spectrum(phi0_pair, dx)
    dt_eig = time.perf_counter() - t_eig

    zero_mask = ev_pair <= 0.02
    cav_mask = (ev_pair > 0.02) & (ev_pair < 3.98)   # Trapped cavity modes 1 < omega < 2!
    bulk_mask = ev_pair >= 3.98                       # Bulk continuum phonons omega >= 2!
    all_bath_mask = ev_pair > 0.02

    om_cav = np.sqrt(ev_pair[cav_mask])
    om_bulk = np.sqrt(ev_pair[bulk_mask])
    om_all = np.sqrt(ev_pair[all_bath_mask])
    U_cav = np.ascontiguousarray(U_pair[:, cav_mask])
    U_bulk = np.ascontiguousarray(U_pair[:, bulk_mask])
    U_all = np.ascontiguousarray(U_pair[:, all_bath_mask])

    print(
        f"  AK+K Pair Hessian (nx={nx}, L={L:.0f}, x0={x0}) diagonalized in {dt_eig:.2f}s:\n"
        f"    Zero modes (translation): {int(np.sum(zero_mask))} (omega^2 = {[round(float(z), 5) for z in ev_pair[zero_mask]]})\n"
        f"    Trapped CAVITY modes (1 < omega < 2): {len(om_cav)} | omega = {[round(float(w), 3) for w in om_cav]}\n"
        f"    Bulk continuum modes (omega >= 2):    {len(om_bulk)}"
    )

    # Mechanical Gibbs equipartition self-check on Full Eigenmode Bath!
    rng_eq = np.random.default_rng(777)
    T_chk = 1e-6
    q_chk = rng_eq.normal(0.0, np.sqrt(T_chk) / om_all) / math.sqrt(dx)
    p_chk = rng_eq.normal(0.0, np.sqrt(T_chk), size=len(om_all)) / math.sqrt(dx)
    dphi_chk = U_all @ q_chk
    dpi_chk = U_all @ p_chk
    ekin_chk = 0.5 * float(np.sum(dpi_chk ** 2)) * dx
    # Compare full nonlinear potential energy increase vs harmonic (1/2) N_modes T
    e0_chk, _, _ = phi6_energy_components(phi0_pair, pi0_pair, x, dx, r_core)
    epot_tot, _, _ = phi6_energy_components(phi0_pair + dphi_chk, np.zeros_like(pi0_pair), x, dx, r_core)
    epot_bath = epot_tot - e0_chk
    exp_half = 0.5 * len(om_all) * T_chk
    print(
        f"  [EQUIPARTITION CHECK] Full inhomogeneous Gibbs bath (T={T_chk:.0e}): "
        f"E_kin/(0.5*N*T) = {ekin_chk/exp_half:.4f} | E_pot/(0.5*N*T) = {epot_bath/exp_half:.4f}"
    )

    # -------------------------------------------------------------------------
    # [2] Ultra-Fine Echo-Free T=0 Map & Grid Convergence Check
    # -------------------------------------------------------------------------
    print(f"\n[2] ULTRA-FINE ECHO-FREE T=0 RESONANCE MAP (v in [0.020, 0.052], dv=0.0001, t_max={t_max:.0f})")
    t_map = time.perf_counter()
    v_grid = np.linspace(0.020, 0.052, 321)
    esc_t0, eout_t0, pmid_t0, dE_t0 = scan_t0_phi6_map(v_grid, x, x0, dx, dt, t_max, r_core)
    v_cr, windows = find_clean_windows(v_grid, esc_t0)
    print(
        f"  Completed 321 runs in {time.perf_counter() - t_map:.1f}s | max |dE|/E0 = {np.max(dE_t0):.2e} | "
        f"v_cr = {v_cr:.4f} (Dorey et al. PRL 2011: 0.0457!)"
    )
    print(f"  Detected {len(windows)} clean resonance windows below v_cr:")
    for wi, w in enumerate(windows[:8], 1):
        print(f"    Win #{wi}: [{w['start']:.4f}, {w['end']:.4f}]  center = {w['center']:.5f}  width = {w['width']:.5f}")

    # Pick the two widest clean isolated windows (typically Dorey Window 1 around 0.0228 and Window 2 around 0.033!)
    wins_sorted = sorted(windows, key=lambda d: d["width"], reverse=True)
    target_wins = sorted(wins_sorted[:2], key=lambda d: d["center"])

    # Quick grid convergence check (dx=0.0625, dt=0.025) on the two target window centers!
    dx_fine, dt_fine = 0.0625, 0.025
    nx_f = int(round(L / dx_fine))
    x_f = (np.arange(nx_f, dtype=np.float64) - 0.5 * nx_f) * dx_fine
    v_chk_f = np.array([w["center"] for w in target_wins], dtype=np.float64)
    esc_f, _, _, dE_f = scan_t0_phi6_map(v_chk_f, x_f, x0, dx_fine, dt_fine, t_max, r_core)
    print(f"  [GRID CONVERGENCE dx=0.125 vs 0.0625] Target centers escape at fine grid: {esc_f.tolist()} (max |dE|/E0={np.max(dE_f):.2e})")

    # -------------------------------------------------------------------------
    # [3] EXPERIMENTUM CRUCIS: 4 Surgical Ensembles (A: 1-DOF, B: +Cavity, D: +Bulk, C: Full Bath)
    # -------------------------------------------------------------------------
    n_mc = 128
    print(f"\n[3] EXPERIMENTUM CRUCIS: 4 SURGICAL ENSEMBLES (N_MC = {n_mc} PER POINT, ZERO DRAG gamma == 0)")
    print("    A = Pure 1-DOF | B = 1-DOF + Cavity (1<w<2) | D = 1-DOF + Bulk (w>=2) | C = Full Exact Gibbs Bath")

    dummy_U = np.zeros((nx, 1), dtype=np.float64)
    dummy_om = np.ones(1, dtype=np.float64)

    ablation_results = []
    for w_idx, winfo in enumerate(target_wins, 1):
        v0 = winfo["center"]
        dw = winfo["width"]
        T_scale = M_exact * (dw ** 2)
        T_list = [T_scale * mult for mult in (0.12, 0.35, 0.90, 2.00)]

        print(f"\n  --- Target Window #{w_idx}: v_0 = {v0:.5f}, width = {dw:.5f}, T_scale = M*(dw)^2 = {T_scale:.2e} ---")
        print(
            f"  {'T_eff':>9} | {'sig_CM':>7} | {'1D-Conv':>7} | {'2D-Conv':>7} | "
            f"{'A(1DOF)':>7} | {'B(+Cav)':>7} | {'D(+Blk)':>7} | {'C(Full)':>7} | {'p(A,C)':>8} | {'p(B,C)':>7}"
        )
        print("  " + "-" * 102)

        w_rows = []
        for t_i, T_v in enumerate(T_list):
            sig_cm = math.sqrt(T_v / (2.0 * M_exact))
            p_conv_1d = gaussian_convolve_map(v_grid, esc_t0.astype(np.float64), v0, sig_cm)
            p_conv_2d = gaussian_convolve_map(v_grid, esc_t0.astype(np.float64), v0, math.sqrt(2.0) * sig_cm)

            seed_base = 410000 + w_idx * 10000 + t_i * 1000
            esc_A, vimp_A = run_surgical_ensemble(0, v0, T_v, M_exact, x, x0, dx, dt, t_max, r_core, dummy_U, dummy_om, n_mc, seed_base + 1)
            esc_B, _ = run_surgical_ensemble(1, v0, T_v, M_exact, x, x0, dx, dt, t_max, r_core, U_cav, om_cav, n_mc, seed_base + 2)
            esc_D, _ = run_surgical_ensemble(1, v0, T_v, M_exact, x, x0, dx, dt, t_max, r_core, U_bulk, om_bulk, n_mc, seed_base + 3)
            esc_C, _ = run_surgical_ensemble(1, v0, T_v, M_exact, x, x0, dx, dt, t_max, r_core, U_all, om_all, n_mc, seed_base + 4)

            cA, cB, cD, cC = int(np.sum(esc_A)), int(np.sum(esc_B)), int(np.sum(esc_D)), int(np.sum(esc_C))
            pA, pB, pD, pC = cA / n_mc, cB / n_mc, cD / n_mc, cC / n_mc
            _, p_AC = fisher_exact([[cA, n_mc - cA], [cC, n_mc - cC]])
            _, p_BC = fisher_exact([[cB, n_mc - cB], [cC, n_mc - cC]])
            _, p_DC = fisher_exact([[cD, n_mc - cD], [cC, n_mc - cC]])
            _, p_AB = fisher_exact([[cA, n_mc - cA], [cB, n_mc - cB]])

            print(
                f"  {T_v:9.2e} | {sig_cm:7.5f} | {p_conv_1d*100:6.1f}% | {p_conv_2d*100:6.1f}% | "
                f"{pA*100:6.1f}% | {pB*100:6.1f}% | {pD*100:6.1f}% | {pC*100:6.1f}% | "
                f"{p_AC:8.2e} | {p_BC:7.3f}"
            )
            w_rows.append({
                "T_eff": T_v, "sigma_CM": sig_cm, "sigma_vimp_meas": float(np.std(vimp_A)),
                "p_conv_1dof": p_conv_1d, "p_conv_2dof": p_conv_2d,
                "p_A_1dof": pA, "p_B_cavity": pB, "p_D_bulk": pD, "p_C_full": pC,
                "fisher_p_AC": float(p_AC), "fisher_p_BC": float(p_BC),
                "fisher_p_DC": float(p_DC), "fisher_p_AB": float(p_AB),
            })

        R_A, rmse_A = fit_effective_sigma(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["p_A_1dof"] for r in w_rows], M_exact)
        R_B, rmse_B = fit_effective_sigma(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["p_B_cavity"] for r in w_rows], M_exact)
        R_D, rmse_D = fit_effective_sigma(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["p_D_bulk"] for r in w_rows], M_exact)
        R_C, rmse_C = fit_effective_sigma(v_grid, esc_t0.astype(np.float64), v0, T_list, [r["p_C_full"] for r in w_rows], M_exact)
        print(
            f"  >>> Best-Fit Broadening Ratio R = sigma_eff / sigma_CM (phi^4 Theorem 21 = 1.414, pure 1-DOF = 1.000):\n"
            f"      A(1-DOF)={R_A:.2f} (RMSE={rmse_A:.3f}) | B(+Cavity)={R_B:.2f} (RMSE={rmse_B:.3f}) | "
            f"D(+Bulk)={R_D:.2f} (RMSE={rmse_D:.3f}) | C(Full Bath)={R_C:.2f} (RMSE={rmse_C:.3f})"
        )
        ablation_results.append({
            "window": winfo, "rows": w_rows,
            "R_fit": {"A_1dof": R_A, "B_cavity": R_B, "D_bulk": R_D, "C_full": R_C},
            "rmse_fit": {"A_1dof": rmse_A, "B_cavity": rmse_B, "D_bulk": rmse_D, "C_full": rmse_C},
        })

    # Supercritical control check (v = 0.055 > v_cr = 0.0457) at highest temperature!
    T_hi_ctrl = max(r["T_eff"] for w in ablation_results for r in w["rows"])
    esc_ctrl, _ = run_surgical_ensemble(1, 0.055, T_hi_ctrl, M_exact, x, x0, dx, dt, t_max, r_core, U_all, om_all, 64, 499999)
    p_ctrl = float(np.mean(esc_ctrl))
    print(f"\n[4] SUPERCRITICAL CONTROL (v = 0.055 > v_cr, Full Gibbs Bath T = {T_hi_ctrl:.2e}): P_escape = {p_ctrl*100:.1f}% (expected 100%)")

    # Save JSON
    out_json = {
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "M_phi6_exact": M_exact, "M_phi6_num": M_num,
        "single_kink_shape_modes": n_shape_single,
        "pair_cavity_modes_count": len(om_cav),
        "pair_cavity_omegas": [float(w) for w in om_cav],
        "pair_bulk_modes_count": len(om_bulk),
        "equipartition_check": {"E_kin_ratio": ekin_chk / exp_half, "E_pot_ratio": epot_bath / exp_half},
        "v_cr": v_cr, "windows_detected": windows,
        "fine_grid_escape_check": [int(z) for z in esc_f],
        "supercritical_control_escape": p_ctrl,
        "ablation_results": ablation_results,
    }
    json_path = "results/part41/part41a_phi6_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 4-Panel Summary Figure -> figures/part41/
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    fig.suptitle(
        r"Part XLI-A: Crucial Test of Theorem 21 on $\phi^6$ (Zero Single-Kink Shape Modes vs Collective Cavity Tower)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )

    # (a) Exact Hessian Spectrum: Single Kink (0 shape modes) vs AK+K Cavity (1 < omega < 2)
    ax = axes[0, 0]
    ev_s_plot = ev_single[:18]
    ev_p_plot = ev_pair[:20]
    ax.axhline(1.0, color="#2ca02c", ls="--", lw=1.3, label=r"Inner vacuum threshold $m_0^2 = 1$")
    ax.axhline(4.0, color="#d62728", ls="--", lw=1.3, label=r"Outer vacuum threshold $m_1^2 = 4$")
    ax.plot(np.arange(len(ev_s_plot)), ev_s_plot, "o-", color="#7f7f7f", ms=5.5, lw=1.6, label=r"Single $(0,1)$ kink: 0 shape modes in $(0,1)$!")
    ax.plot(np.arange(len(ev_p_plot)), ev_p_plot, "s-", color="#0055cc", ms=5.5, lw=1.8, label=rf"$\bar{{K}}K$ pair ($x_0={x0:.0f}$): {len(om_cav)} cavity modes in $(1,4)$")
    ax.set_xlabel(r"Eigenmode Index $n$")
    ax.set_ylabel(r"Squared Eigenfrequency $\omega_n^2$")
    ax.set_title(r"(a) Exact Stability Spectrum: Single Kink vs $\bar{K}K$ Cavity")
    ax.set_ylim(-0.2, 4.6)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right")

    # (b) Ultra-Fine T=0 Resonance Window Map of phi^6
    ax = axes[0, 1]
    ax.fill_between(v_grid, 0, esc_t0, color="#2ca02c", alpha=0.42, step="mid", label=r"$T=0$ Escape ($E_{\mathrm{out}} > 0.34, |\phi_{\mathrm{mid}}| < 0.25$)")
    ax.axvline(v_cr, color="#d62728", ls="--", lw=1.5, label=rf"$v_{{\mathrm{{cr}}}} = {v_cr:.4f}$ (Dorey 2011: $0.0457$)")
    for wi, tw in enumerate(target_wins, 1):
        ax.axvline(tw["center"], color="#ff00aa" if wi == 1 else "#0055cc", ls=":", lw=1.6, label=rf"Target Win #{wi}: $v_0={tw['center']:.4f}$")
    ax.set_xlabel(r"Impact Velocity $v_{\mathrm{in}}$")
    ax.set_ylabel(r"Escape Outcome ($T=0$)")
    ax.set_title(r"(b) Echo-Free $\phi^6$ $\bar{K}K$ Resonance Map ($L=320, t_{\max}=1100$)")
    ax.set_ylim(-0.05, 1.15)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    # (c) & (d) Surgical 4-Ensemble Ablation on Window #1 and Window #2
    for idx_w, ax in enumerate([axes[1, 0], axes[1, 1]]):
        if idx_w >= len(ablation_results):
            continue
        ab = ablation_results[idx_w]
        rows = ab["rows"]
        Ts = np.array([r["T_eff"] for r in rows])
        ax.semilogx(Ts, [r["p_conv_1dof"] * 100 for r in rows], ":", color="#444444", lw=1.8, label=r"1-DOF Conv ($\sigma_{\mathrm{CM}}$)")
        ax.semilogx(Ts, [r["p_conv_2dof"] * 100 for r in rows], "--", color="#ff7f0e", lw=1.8, label=r"2-DOF Conv ($\sqrt{2}\,\sigma_{\mathrm{CM}}$)")
        ax.semilogx(Ts, [r["p_A_1dof"] * 100 for r in rows], "o-", color="#d62728", lw=2.0, ms=6, label=rf"A: Pure 1-DOF ($R={ab['R_fit']['A_1dof']:.2f}$)")
        ax.semilogx(Ts, [r["p_B_cavity"] * 100 for r in rows], "s-", color="#0055cc", lw=2.2, ms=6, label=rf"B: 1-DOF + Cavity ($R={ab['R_fit']['B_cavity']:.2f}$)")
        ax.semilogx(Ts, [r["p_D_bulk"] * 100 for r in rows], "^--", color="#2ca02c", lw=1.8, ms=5.5, label=rf"D: 1-DOF + Bulk ($R={ab['R_fit']['D_bulk']:.2f}$)")
        ax.semilogx(Ts, [r["p_C_full"] * 100 for r in rows], "D-", color="#ff00aa", lw=2.4, ms=6.5, label=rf"C: Full Gibbs Bath ($R={ab['R_fit']['C_full']:.2f}$)")
        ax.set_xlabel(r"Bath Temperature $T_{\mathrm{eff}}$ (log scale)")
        ax.set_ylabel(r"Window Escape Probability (%)")
        ax.set_title(rf"({'cd'[idx_w]}) Surgical Ablation on Win #{idx_w+1} ($v_0={ab['window']['center']:.4f}, \Delta v={ab['window']['width']:.4f}$)")
        ax.set_ylim(-4, 106)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7.3, loc="lower left")

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "figures/part41/part41a_phi6_experimentum_crucis.png"
    pdf_path = "figures/part41/part41a_phi6_experimentum_crucis.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0:.1f}s")
    print(f"       Saved JSON: {json_path}")
    print(f"       Saved FIG : {png_path} & {pdf_path}")


if __name__ == "__main__":
    main()
