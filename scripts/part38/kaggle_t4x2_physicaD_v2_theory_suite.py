#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Physica D / Physical Review E v2 — Extra-High Forensic & Theoretical Suite (Kaggle T4 x2, FP64)
================================================================================================
Closes ALL five critical theoretical & referee gaps identified after PHYSD-D-26-03430 desk reject:

  Test 1: Ultra-fine T=0 fractal map (global dv=2e-4 + local dv=2e-5 around 0.1135, 0.1160,
          0.1370, 0.1700) to resolve true sub-window structure and bounce counts.
  Test 2: Direct single-kink thermal diffusion & exact wobble-mode projection sigma_v(T),
          sigma_x(T), sigma_A(T), <E_w(T)> vs. analytical equipartition sqrt(T / M_kink).
  Test 3: Zero-drag DSG ensemble (periodic L=260, gamma=0) + quantitative Gaussian-convolution
          fit P_conv(v, T) yielding the exact thermal amplification factor R(T) = sigma_eff / sigma_eq.
  Test 4A: Equi-binding-energy integrable SG breather controls (w_b = 0.02, 0.05, 0.10, 0.25;
           Delta E_bind down to 0.0032 = 0.02% of 2*M_SG) with apogee-safe outer detector |x| > 15.
  Test 4B: Aged/relaxed DSG bion test (t_age = 0, 60, 100, 160 with measured E_core - 2*M_kink)
           distinguishing pre-radiative scattering rerouting from ground-state bion dissociation,
           plus t_max = 220 vs 440 time-horizon stability on L = 480.
  Test 5A: Rayleigh-Jeans UV-cutoff sweep k_cut in [2, 4, 8, 16, 31.4] at T_eff = 5e-5.
  Test 5B: Narrowband phonon-frequency spectroscopy across 4 bands (including exact 2nd harmonic
           of wobble mode 2*omega_shape = 2.5445) under BOTH fixed energy density E_0 and
           fixed RMS field variance <phi^2>.

Hardware: Kaggle GPU T4 x2 (strict torch.float64, periodic reflection-free domain L=260 / 480).
Authors: Igor V. Lebedev & Google Gemini (AI Research Co-Author)
"""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar
import torch

torch.set_default_dtype(torch.float64)

ETA_DSG = 0.75
M_EFF_DSG = math.sqrt(1.0 + 4.0 * ETA_DSG)  # 2.000000 exactly


def check_gpus():
    n_gpu = torch.cuda.device_count()
    print(f"Detected CUDA GPUs: {n_gpu}")
    for i in range(n_gpu):
        p = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} -> {p.name} ({p.total_memory / 1e9:.1f} GB)")
    if n_gpu == 0:
        raise RuntimeError("No CUDA GPU detected! Select Accelerator -> GPU T4 x2.")
    return n_gpu


# ============================================================================
# EXACT ANALYTICAL SPECTRUM & WOBBLE EIGENMODE (CPU SETUP, ~0.05s)
# ============================================================================

def exact_dsg_kink_mass(eta=ETA_DSG):
    cs = np.linspace(0.0, 1.0, 20001)
    integrand = 8.0 * np.sqrt(1.0 + 4.0 * eta * cs * cs)
    return float(np.trapezoid(integrand, cs))


def compute_exact_wobble_mode(eta=ETA_DSG, L_loc=40.0, N_loc=400):
    """Exact discrete wobble eigenfunction chi_w(x) via eigh_tridiagonal."""
    dx = L_loc / N_loc
    x = np.linspace(-0.5 * L_loc, 0.5 * L_loc, N_loc, endpoint=False)
    m_eff = math.sqrt(1.0 + 4.0 * eta)
    phi_k = np.pi + 2.0 * np.arctan(np.sinh(m_eff * x) / m_eff)
    v2 = np.cos(phi_k) + 4.0 * eta * np.cos(2.0 * phi_k)
    diag = (2.0 / (dx * dx)) + v2
    off = np.full(N_loc - 1, -1.0 / (dx * dx))
    ev, evec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 2))
    w0 = math.sqrt(max(0.0, float(ev[0])))
    w1 = math.sqrt(float(ev[1]))
    chi = evec[:, 1]
    # Normalize: integral chi(x)^2 dx = 1
    chi = chi / math.sqrt(float(np.sum(chi * chi) * dx))
    # Fix sign positive at center
    if chi[N_loc // 2] < 0:
        chi = -chi
    return w0, w1, x, chi, dx


# ============================================================================
# EXACT CANONICAL PERIODIC GIBBS PHONON BATH (WITH OPTIONAL K/OMEGA MASK)
# ============================================================================

def generate_gibbs_bath_gpu(
    B, N, dx, m_eff, T_eff, device, seed,
    k_cut=None, omega_band=None, target_e_density=None, target_phi_var=None
):
    """
    Generates exact periodic canonical Gibbs vacuum (phi_b, pi_b) using rfft.
    Supports exact UV cutoff k_cut and narrowband frequency masks omega_band=(w_lo, w_hi)
    normalized to either target_e_density or target_phi_var.
    """
    dev = torch.device(device)
    if T_eff <= 0.0 and target_e_density is None and target_phi_var is None:
        return (torch.zeros((B, N), dtype=torch.float64, device=dev),
                torch.zeros((B, N), dtype=torch.float64, device=dev),
                {"E_density": 0.0, "phi_var": 0.0, "n_modes": 0})

    L = N * dx
    n_r = N // 2 + 1
    m = torch.arange(n_r, dtype=torch.float64, device=dev)
    k = 2.0 * math.pi * m / L
    w2 = (m_eff * m_eff) + (4.0 / (dx * dx)) * (torch.sin(math.pi * m / N) ** 2)
    omega = torch.sqrt(w2)

    mask = torch.ones(n_r, dtype=torch.bool, device=dev)
    if k_cut is not None:
        mask = mask & (k <= k_cut + 1e-12)
    if omega_band is not None:
        mask = mask & (omega >= omega_band[0]) & (omega <= omega_band[1])

    c_deg = torch.full((n_r,), 2.0, dtype=torch.float64, device=dev)
    c_deg[0] = 1.0
    if N % 2 == 0:
        c_deg[-1] = 1.0

    W_modes = float(torch.sum(c_deg[mask]).item())
    if W_modes < 1.0:
        raise ValueError(f"Empty phonon mask! k_cut={k_cut}, omega_band={omega_band}")

    # Determine per-mode effective temperature T_mode
    if target_e_density is not None:
        T_mode = (L * target_e_density) / W_modes
    elif target_phi_var is not None:
        inv_w2_sum = float(torch.sum(c_deg[mask] / w2[mask]).item())
        T_mode = (L * target_phi_var) / inv_w2_sum
    else:
        T_mode = float(T_eff)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    # Real & imag Gaussian draws for rfft coefficients
    std_phi_c = torch.sqrt(torch.where(mask, (N * T_mode) / (2.0 * dx * w2), torch.zeros_like(w2)))
    std_pi_c = torch.sqrt(torch.where(mask, torch.full_like(w2, (N * T_mode) / (2.0 * dx)), torch.zeros_like(w2)))

    ar = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_phi_c
    ai = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_phi_c
    pr = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_pi_c
    pi_im = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_pi_c

    # DC (m=0) and Nyquist (m=N/2) are purely real with sqrt(2) larger std
    s2 = math.sqrt(2.0)
    ar[:, 0] *= s2; ai[:, 0] = 0.0
    pr[:, 0] *= s2; pi_im[:, 0] = 0.0
    if N % 2 == 0:
        ar[:, -1] *= s2; ai[:, -1] = 0.0
        pr[:, -1] *= s2; pi_im[:, -1] = 0.0

    phi_b = torch.fft.irfft(torch.complex(ar, ai), n=N, dim=1)
    pi_b = torch.fft.irfft(torch.complex(pr, pi_im), n=N, dim=1)

    # Exact theoretical metadata
    e_dens_th = (W_modes * T_mode) / L
    phi_var_th = (float(torch.sum(c_deg[mask] / w2[mask]).item()) * T_mode) / L
    return phi_b, pi_b, {"E_density": e_dens_th, "phi_var": phi_var_th, "T_mode": T_mode, "n_modes": int(W_modes)}


# ============================================================================
# EXACT INITIAL CONDITIONS & ZERO-DRAG PERIODIC STORMER-VERLET GPU SOLVER
# ============================================================================

def init_dsg_kak_gpu(v_tensor, N, dx, eta=ETA_DSG, x0=5.0, device="cuda:0"):
    """Exact analytical Bogomolny DSG kink-antikink pair on periodic domain [-L/2, L/2)."""
    dev = torch.device(device)
    L = N * dx
    m_eff = math.sqrt(1.0 + 4.0 * eta)
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=dev)[None, :]  # (1, N)
    v = v_tensor[:, None].to(dev)  # (B, 1)
    gam = 1.0 / torch.sqrt(1.0 - v * v)

    xi1 = torch.clamp(m_eff * gam * (x + x0), -30.0, 30.0)
    xi2 = torch.clamp(m_eff * gam * (x - x0), -30.0, 30.0)
    s1, c1 = torch.sinh(xi1), torch.cosh(xi1)
    s2, c2 = torch.sinh(xi2), torch.cosh(xi2)

    k1 = math.pi + 2.0 * torch.atan(s1 / m_eff)
    k2 = math.pi + 2.0 * torch.atan(s2 / m_eff)
    dk1 = (2.0 * m_eff * m_eff * c1) / (m_eff * m_eff + s1 * s1)
    dk2 = (2.0 * m_eff * m_eff * c2) / (m_eff * m_eff + s2 * s2)

    phi = k1 - k2
    pi = -v * gam * (dk1 + dk2)
    return phi, pi


def init_dsg_single_kink_gpu(B, v_in, N, dx, eta=ETA_DSG, x0=-5.0, device="cuda:0"):
    dev = torch.device(device)
    L = N * dx
    m_eff = math.sqrt(1.0 + 4.0 * eta)
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=dev)[None, :]
    gam = 1.0 / math.sqrt(1.0 - v_in * v_in)
    xi = torch.clamp(m_eff * gam * (x - x0), -30.0, 30.0)
    sh, ch = torch.sinh(xi), torch.cosh(xi)
    phi = (math.pi + 2.0 * torch.atan(sh / m_eff)).repeat(B, 1)
    dk = (2.0 * m_eff * m_eff * ch) / (m_eff * m_eff + sh * sh)
    pi = (-v_in * gam * dk).repeat(B, 1)
    return phi, pi


def init_sg_breather_gpu(B, omega_b, N, dx, device="cuda:0"):
    """Exact stationary integrable SG breather at t=0 (phi=0, pi=4*sqrt(1-wb^2)*sech(sqrt(1-wb^2)*x))."""
    dev = torch.device(device)
    L = N * dx
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=dev)[None, :]
    gam_b = math.sqrt(1.0 - omega_b * omega_b)
    phi = torch.zeros((B, N), dtype=torch.float64, device=dev)
    pi = (4.0 * gam_b / torch.cosh(torch.clamp(gam_b * x, -35.0, 35.0))).repeat(B, 1)
    return phi, pi


def compute_acc_periodic_inplace(phi, acc, inv_dx2, eta):
    # In-place 2nd-order periodic Laplacian - V'(phi)
    acc[:, 1:-1].copy_(phi[:, 2:]).add_(phi[:, :-2]).add_(phi[:, 1:-1], alpha=-2.0).mul_(inv_dx2)
    acc[:, 0].copy_(phi[:, 1]).add_(phi[:, -1]).add_(phi[:, 0], alpha=-2.0).mul_(inv_dx2)
    acc[:, -1].copy_(phi[:, 0]).add_(phi[:, -2]).add_(phi[:, -1], alpha=-2.0).mul_(inv_dx2)
    acc.sub_(torch.sin(phi))
    if eta != 0.0:
        acc.sub_(torch.sin(2.0 * phi), alpha=2.0 * eta)


def evolve_zero_drag_gpu(phi, pi, dx, dt, n_steps, eta=ETA_DSG, track_bounces=False, snapshots=None):
    """Strictly Hamiltonian (gamma == 0) periodic Stormer-Verlet propagator in native FP64."""
    inv_dx2 = 1.0 / (dx * dx)
    acc = torch.empty_like(phi)
    compute_acc_periodic_inplace(phi, acc, inv_dx2, eta)

    B, N = phi.shape
    mid = N // 2
    snap_out = {}
    if snapshots is not None and 0 in snapshots:
        snap_out[0] = (phi.clone(), pi.clone())

    if track_bounces:
        # Count distinct center-field excursions above pi after t > 25 (bounces of K-AK pair)
        bounces = torch.zeros(B, dtype=torch.int32, device=phi.device)
        above = torch.zeros(B, dtype=torch.bool, device=phi.device)
        last_b_step = torch.full((B,), -1000, dtype=torch.int32, device=phi.device)
        min_gap_steps = int(4.0 / dt)

    half_dt = 0.5 * dt
    for s in range(1, n_steps + 1):
        pi.add_(acc, alpha=half_dt)
        phi.add_(pi, alpha=dt)
        compute_acc_periodic_inplace(phi, acc, inv_dx2, eta)
        pi.add_(acc, alpha=half_dt)

        if track_bounces and s > int(20.0 / dt):
            now_above = phi[:, mid] > 2.6
            rising = now_above & (~above) & ((s - last_b_step) > min_gap_steps)
            bounces += rising.to(torch.int32)
            last_b_step = torch.where(rising, torch.full_like(last_b_step, s), last_b_step)
            above = now_above

        if snapshots is not None and s in snapshots:
            snap_out[s] = (phi.clone(), pi.clone())

    if track_bounces:
        return phi, pi, bounces, snap_out
    return phi, pi, snap_out


def detect_asymptotic_escape(phi, dx, r_cut=15.0, thresh=1.20):
    """High-SNR (SNR > 100:1) asymptotic outer-zone topological detector |x| > r_cut."""
    B, N = phi.shape
    L = N * dx
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=phi.device)
    outer = torch.abs(x) > r_cut
    s4 = torch.sin(0.5 * phi[:, outer]) ** 4
    sig_outer = torch.sum(s4, dim=1) * dx
    escaped = sig_outer > thresh
    return escaped, sig_outer


def core_excess_energy(phi, pi, dx, eta, m_kink, r_core=18.0):
    """Exact total field energy inside |x| < r_core minus 2*M_kink."""
    N = phi.shape[1]
    L = N * dx
    x = np.linspace(-0.5 * L, 0.5 * L - dx, N)
    p = phi[0].cpu().numpy()
    q = pi[0].cpu().numpy()
    dpx = (np.roll(p, -1) - np.roll(p, 1)) / (2.0 * dx)
    V = (1.0 - np.cos(p)) + eta * (1.0 - np.cos(2.0 * p))
    ed = 0.5 * q * q + 0.5 * dpx * dpx + V
    mask = np.abs(x) < r_core
    return float(np.sum(ed[mask]) * dx - 2.0 * m_kink)


def eval_escape_batch(
    v_in, T_eff, B, N, dx, dt, n_steps, eta, device, seed,
    r_cut=15.0, thresh=1.20, k_cut=None, omega_band=None,
    target_e_density=None, target_phi_var=None, chunk=128
):
    """Runs B independent realizations in chunks and returns exact escape fraction & SE."""
    n_esc = 0
    done = 0
    bath_meta = None
    while done < B:
        cur = min(chunk, B - done)
        v_t = torch.full((cur,), float(v_in), dtype=torch.float64, device=device)
        phi, pi = init_dsg_kak_gpu(v_t, N, dx, eta=eta, x0=5.0, device=device)
        pb, qb, bath_meta = generate_gibbs_bath_gpu(
            cur, N, dx, math.sqrt(1.0 + 4.0 * eta), T_eff, device, seed + done,
            k_cut=k_cut, omega_band=omega_band,
            target_e_density=target_e_density, target_phi_var=target_phi_var
        )
        phi.add_(pb); pi.add_(qb)
        del pb, qb
        phi, pi, _ = evolve_zero_drag_gpu(phi, pi, dx, dt, n_steps, eta=eta)
        esc, _ = detect_asymptotic_escape(phi, dx, r_cut=r_cut, thresh=thresh)
        n_esc += int(torch.sum(esc).item())
        done += cur
    p = n_esc / B
    se = math.sqrt(p * (1.0 - p) / B)
    return {"p_esc": p, "se": se, "n_esc": n_esc, "n_mc": B, "bath_meta": bath_meta}


# ============================================================================
# ANALYTICAL GAUSSIAN CONVOLUTION FIT (TEST 3)
# ============================================================================

def gaussian_conv_prediction(v_fine, p0_fine, v_targets, sigma_v):
    """P_conv(v) = integral P_0(v') * N(v'; v, sigma_v^2) dv'."""
    preds = []
    if sigma_v < 1e-9:
        for vt in v_targets:
            preds.append(float(np.interp(vt, v_fine, p0_fine)))
        return np.array(preds)
    dv = np.diff(v_fine)
    w_trap = np.zeros_like(v_fine)
    w_trap[:-1] += 0.5 * dv
    w_trap[1:] += 0.5 * dv
    for vt in v_targets:
        kern = np.exp(-0.5 * ((v_fine - vt) / sigma_v) ** 2)
        num = float(np.sum(p0_fine * kern * w_trap))
        den = float(np.sum(kern * w_trap))
        preds.append(num / max(den, 1e-18))
    return np.array(preds)


def main():
    t_start = time.time()
    n_gpu = check_gpus()
    dev0 = "cuda:0"
    dev1 = "cuda:1" if n_gpu >= 2 else "cuda:0"

    N, dx, dt = 2600, 0.10, 0.025  # L = 260.0 periodic, reflection-free past t = 220!
    n_steps_220 = int(round(220.0 / dt))  # 8800
    M_kink = exact_dsg_kink_mass(ETA_DSG)
    w0, w_shape, x_wob, chi_wob, dx_wob = compute_exact_wobble_mode(ETA_DSG)
    print(f"\nExact DSG Bogomolny specs (eta={ETA_DSG}): m_eff={M_EFF_DSG:.5f}, M_kink={M_kink:.5f}, "
          f"omega_0={w0:.4f}, omega_shape={w_shape:.5f}, 2*omega_shape={2*w_shape:.5f}")

    # Built-in exact Gibbs bath equipartition certificate
    pb_chk, qb_chk, _ = generate_gibbs_bath_gpu(64, N, dx, M_EFF_DSG, 1e-3, dev0, seed=999)
    pi_eq = float((dx * torch.mean(qb_chk * qb_chk)).item()) / 1e-3
    dphi_chk = (pb_chk - torch.roll(pb_chk, 1, dims=1)) / dx
    pot_eq = float((dx * torch.mean(dphi_chk * dphi_chk + M_EFF_DSG * M_EFF_DSG * pb_chk * pb_chk)).item()) / 1e-3
    print(f"[Equipartition Audit] dx*<pi^2>/T = {pi_eq:.4f} (ideal 1.000) | dx*<(dphi)^2 + m^2*phi^2>/T = {pot_eq:.4f} (ideal 1.000)")
    assert 0.96 < pi_eq < 1.04 and 0.96 < pot_eq < 1.04, "Gibbs equipartition check failed!"
    del pb_chk, qb_chk, dphi_chk

    results = {
        "specs": {
            "eta": ETA_DSG, "m_eff": M_EFF_DSG, "M_kink": M_kink,
            "omega_shape": w_shape, "two_omega_shape": 2.0 * w_shape,
            "L": N * dx, "N": N, "dx": dx, "dt": dt,
            "equipartition_pi_ratio": pi_eq, "equipartition_pot_ratio": pot_eq,
        }
    }

    def save_ckpt():
        with open("kaggle_t4x2_physicaD_v2_theory_suite.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # ------------------------------------------------------------------
    # TEST 1: ULTRA-FINE T=0 FRACTAL MAP (GLOBAL + 4 LOCAL WINDOWS)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 1] Ultra-Fine T=0 Fractal Map (global dv=2e-4 + local dv=2e-5)")
    print("=" * 78)
    t1 = time.time()

    def run_t0_scan(v_arr, dev):
        esc_all, bnc_all = [], []
        chunk = 160
        for i in range(0, len(v_arr), chunk):
            vc = torch.tensor(v_arr[i:i + chunk], dtype=torch.float64, device=dev)
            phi, pi = init_dsg_kak_gpu(vc, N, dx, eta=ETA_DSG, x0=5.0, device=dev)
            phi, pi, bnc, _ = evolve_zero_drag_gpu(phi, pi, dx, dt, n_steps_220, eta=ETA_DSG, track_bounces=True)
            esc, _ = detect_asymptotic_escape(phi, dx, r_cut=15.0, thresh=1.20)
            esc_all.extend([int(x) for x in esc.cpu().numpy()])
            bnc_all.extend([int(x) for x in bnc.cpu().numpy()])
        return esc_all, bnc_all

    v_global = np.round(np.arange(0.1060, 0.2241, 0.0002), 6)  # 591 points
    v_loc_1 = np.round(np.arange(0.1105, 0.1185, 0.00002), 6)  # 401 points (covers 0.1135 & 0.1160!)
    v_loc_2 = np.round(np.arange(0.1345, 0.1415, 0.00002), 6)  # 351 points (covers 0.1370 & 0.1390!)
    v_loc_3 = np.round(np.arange(0.1665, 0.1735, 0.00002), 6)  # 351 points (covers 0.1700!)

    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        f_g = ex.submit(run_t0_scan, v_global, dev0)
        f_l1 = ex.submit(run_t0_scan, v_loc_1, dev1)
        eg, bg = f_g.result()
        e1, b1 = f_l1.result()
        f_l2 = ex.submit(run_t0_scan, v_loc_2, dev0)
        f_l3 = ex.submit(run_t0_scan, v_loc_3, dev1)
        e2, b2 = f_l2.result()
        e3, b3 = f_l3.result()

    # Check exact status at our key velocities!
    def lookup_v(v_arr, e_arr, b_arr, v_q):
        idx = int(np.argmin(np.abs(v_arr - v_q)))
        return float(v_arr[idx]), int(e_arr[idx]), int(b_arr[idx])

    for vq in [0.1130, 0.1135, 0.1140, 0.1160]:
        print(f"  Local1 v={vq:.4f} -> exact({lookup_v(v_loc_1, e1, b1, vq)})")
    for vq in [0.1370, 0.1390]:
        print(f"  Local2 v={vq:.4f} -> exact({lookup_v(v_loc_2, e2, b2, vq)})")
    print(f"  Local3 v=0.1700 -> exact({lookup_v(v_loc_3, e3, b3, 0.1700)})")
    print(f"  Global total escaped fraction: {np.mean(eg):.3f} | Time: {time.time() - t1:.1f}s")

    # Build merged ultra-fine map for Gaussian convolution
    v_comb = np.concatenate([v_global, v_loc_1, v_loc_2, v_loc_3])
    e_comb = np.concatenate([eg, e1, e2, e3]).astype(np.float64)
    _, uniq_idx = np.unique(v_comb, return_index=True)
    v_fine = v_comb[uniq_idx]
    p0_fine = e_comb[uniq_idx]

    results["test1_ultrafine_t0_map"] = {
        "global": {"v": v_global.tolist(), "esc": eg, "bounces": bg},
        "local_0114": {"v": v_loc_1.tolist(), "esc": e1, "bounces": b1},
        "local_0137": {"v": v_loc_2.tolist(), "esc": e2, "bounces": b2},
        "local_0170": {"v": v_loc_3.tolist(), "esc": e3, "bounces": b3},
    }
    save_ckpt()

    # ------------------------------------------------------------------
    # TEST 2: SINGLE-KINK THERMAL DIFFUSION & WOBBLE-MODE EXCITATION
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 2] Direct Single-Kink Thermal Diffusion & Wobble Projection vs Equipartition")
    print("=" * 78)
    t2 = time.time()
    T_kink_list = [1e-6, 1e-5, 5e-5, 2e-4]
    chi_t = torch.tensor(chi_wob, dtype=torch.float64, device=dev0)
    x_grid = torch.linspace(-0.5 * N * dx, 0.5 * N * dx - dx, N, dtype=torch.float64, device=dev0)

    kink_diff = []
    n_k_steps_20 = int(round(20.0 / dt))
    n_k_steps_40 = int(round(40.0 / dt))
    v_test_k = 0.1370

    for T_val in T_kink_list:
        B_k = 128
        phi, pi = init_dsg_single_kink_gpu(B_k, v_test_k, N, dx, eta=ETA_DSG, x0=-5.0, device=dev0)
        pb, qb, _ = generate_gibbs_bath_gpu(B_k, N, dx, M_EFF_DSG, T_val, dev0, seed=5000 + int(T_val * 1e7))
        phi.add_(pb); pi.add_(qb)
        del pb, qb

        phi, pi, snaps = evolve_zero_drag_gpu(phi, pi, dx, dt, n_k_steps_40, eta=ETA_DSG, snapshots={n_k_steps_20, n_k_steps_40})

        def measure_kink_pos(phi_arr):
            # High-SNR tracking via sin^4(phi/2) within global domain [-25, 25]
            mask = torch.abs(x_grid) < 25.0
            w = torch.sin(0.5 * phi_arr[:, mask]) ** 4
            return torch.sum(w * x_grid[None, mask], dim=1) / torch.sum(w, dim=1)

        x20 = measure_kink_pos(snaps[n_k_steps_20][0])
        x40 = measure_kink_pos(snaps[n_k_steps_40][0])
        v_meas = ((x40 - x20) / 20.0).cpu().numpy()
        x40_np = x40.cpu().numpy()

        # Project residual field (phi - phi_K(x - x40), pi - pi_K) onto exact wobble eigenmode chi_w!
        gam_k = 1.0 / math.sqrt(1.0 - v_test_k * v_test_k)
        A_w_list, dA_w_list = [], []
        p_np = snaps[n_k_steps_40][0].cpu().numpy()
        q_np = snaps[n_k_steps_40][1].cpu().numpy()
        xg_np = x_grid.cpu().numpy()
        for b in range(B_k):
            xc = x40_np[b]
            xi_loc = np.clip(M_EFF_DSG * gam_k * (xg_np - xc), -30.0, 30.0)
            phi_id = np.pi + 2.0 * np.arctan(np.sinh(xi_loc) / M_EFF_DSG)
            dk_id = (2.0 * M_EFF_DSG * M_EFF_DSG * np.cosh(xi_loc)) / (M_EFF_DSG * M_EFF_DSG + np.sinh(xi_loc) ** 2)
            pi_id = -v_test_k * gam_k * dk_id
            # Interpolate exact eigenmode chi_w at rest-frame coordinate gam_k*(x - xc)
            xr = gam_k * (xg_np - xc)
            chi_interp = np.interp(xr, x_wob, chi_wob, left=0.0, right=0.0)
            A_w_list.append(float(np.sum((p_np[b] - phi_id) * chi_interp) * dx))
            dA_w_list.append(float(np.sum((q_np[b] - pi_id) * chi_interp) * dx))

        sig_v = float(np.std(v_meas))
        sig_v_eq = math.sqrt(T_val / M_kink)
        sig_x = float(np.std(x40_np))
        e_wob_mean = float(0.5 * (np.mean(np.array(dA_w_list) ** 2) + (w_shape ** 2) * np.mean(np.array(A_w_list) ** 2)))
        kink_diff.append({
            "T_eff": T_val,
            "v_mean": float(np.mean(v_meas)),
            "sigma_v_measured": sig_v,
            "sigma_v_equipartition": sig_v_eq,
            "ratio_sv_over_eq": float(sig_v / sig_v_eq),
            "sigma_x_at_t40": sig_x,
            "sigma_A_wobble": float(np.std(A_w_list)),
            "mean_wobble_energy_Ew": e_wob_mean,
            "ratio_Ew_over_T": float(e_wob_mean / T_val),
        })
        print(f"  T={T_val:8.1e} | sv_meas={sig_v:.2e} vs eq={sig_v_eq:.2e} (ratio={sig_v/sig_v_eq:.2f}) "
              f"| sig_x={sig_x:.2e} | <E_w>/T={e_wob_mean/T_val:.2f}")

    results["test2_single_kink_diffusion"] = kink_diff
    save_ckpt()

    # ------------------------------------------------------------------
    # TEST 3: ZERO-DRAG ENSEMBLE + GAUSSIAN CONVOLUTION THEORY FIT
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 3] Gaussian-Convolution Theory P_conv(v,T) vs Zero-Drag GPU Data")
    print("=" * 78)
    t3 = time.time()
    v_t3 = [0.1135, 0.1160, 0.1370, 0.1700]
    T_t3 = [1e-6, 1e-5, 5e-5, 2e-4]

    tasks_t3 = []
    idx_c = 0
    for Tv in T_t3:
        for vv in v_t3:
            tasks_t3.append((vv, Tv, dev0 if (idx_c % 2 == 0) else dev1, 8000 + idx_c * 300))
            idx_c += 1

    def _run_t3(args):
        vv, Tv, dv, sd = args
        r = eval_escape_batch(vv, Tv, 128, N, dx, dt, n_steps_220, ETA_DSG, dv, sd)
        return {"v": vv, "T_eff": Tv, "p_esc": r["p_esc"], "se": r["se"]}

    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        t3_data = list(ex.map(_run_t3, tasks_t3))

    conv_fits = []
    for Tv in T_t3:
        pts = [d for d in t3_data if d["T_eff"] == Tv]
        vs = [d["v"] for d in pts]
        p_obs = np.array([d["p_esc"] for d in pts])
        # Fit single parameter sigma_eff to minimize MSE against exact Gaussian convolution of Test 1 T=0 map!
        def mse(sig):
            pr = gaussian_conv_prediction(v_fine, p0_fine, vs, sig)
            return float(np.mean((pr - p_obs) ** 2))
        opt = minimize_scalar(mse, bounds=(1e-5, 0.010), method="bounded")
        sig_eff = float(opt.x)
        sig_eq = math.sqrt(Tv / M_kink)
        p_pred_eff = gaussian_conv_prediction(v_fine, p0_fine, vs, sig_eff)
        p_pred_eq = gaussian_conv_prediction(v_fine, p0_fine, vs, sig_eq)
        conv_fits.append({
            "T_eff": Tv,
            "sigma_v_equipartition": sig_eq,
            "sigma_eff_fitted": sig_eff,
            "amplification_R_eff_over_eq": float(sig_eff / sig_eq),
            "rmse_fitted": float(math.sqrt(opt.fun)),
            "rmse_pure_equipartition": float(math.sqrt(np.mean((p_pred_eq - p_obs) ** 2))),
            "v": vs,
            "p_obs_gpu": p_obs.tolist(),
            "p_conv_fitted": p_pred_eff.tolist(),
            "p_conv_pure_eq": p_pred_eq.tolist(),
        })
        print(f"  T={Tv:8.1e} | sig_eq={sig_eq:.2e} | sig_eff={sig_eff:.2e} | R={sig_eff/sig_eq:.2f}x "
              f"| RMSE(fit)={math.sqrt(opt.fun):.3f} vs RMSE(eq)={math.sqrt(np.mean((p_pred_eq - p_obs)**2)):.3f}")
        print(f"      obs={[round(x,3) for x in p_obs]} | fit={[round(x,3) for x in p_pred_eff]} | eq={[round(x,3) for x in p_pred_eq]}")

    results["test3_gaussian_convolution_theory"] = conv_fits
    save_ckpt()

    # ------------------------------------------------------------------
    # TEST 4A: EQUI-BINDING-ENERGY INTEGRABLE SG BREATHER CONTROLS
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 4A] Equi-Binding-Energy Integrable SG Breather Controls (eta = 0)")
    print("=" * 78)
    t4a = time.time()
    wb_list = [0.02, 0.05, 0.10, 0.25]
    T_sg_list = [1e-5, 5e-5, 2e-4, 1e-3, 5e-3, 2e-2]
    tasks_sg = []
    cnt = 0
    for wb in wb_list:
        for Tv in T_sg_list:
            tasks_sg.append((wb, Tv, dev0 if (cnt % 2 == 0) else dev1, 15000 + cnt * 100))
            cnt += 1

    def _run_sg(args):
        wb, Tv, dv, sd = args
        B_sg = 64
        phi, pi = init_sg_breather_gpu(B_sg, wb, N, dx, device=dv)
        pb, qb, _ = generate_gibbs_bath_gpu(B_sg, N, dx, 1.0, Tv, dv, sd)
        phi.add_(pb); pi.add_(qb)
        del pb, qb
        phi, pi, _ = evolve_zero_drag_gpu(phi, pi, dx, dt, n_steps_220, eta=0.0)
        esc, _ = detect_asymptotic_escape(phi, dx, r_cut=15.0, thresh=1.50)
        n_esc = int(torch.sum(esc).item())
        return {
            "omega_b": wb,
            "E_bind": float(16.0 * (1.0 - math.sqrt(1.0 - wb * wb))),
            "T_eff": Tv, "p_esc": n_esc / B_sg, "n_esc": n_esc, "n_mc": B_sg
        }

    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        sg_res = list(ex.map(_run_sg, tasks_sg))

    for wb in wb_list:
        eb = 16.0 * (1.0 - math.sqrt(1.0 - wb * wb))
        row = [f"{r['p_esc']*100:4.1f}%" for r in sg_res if r["omega_b"] == wb]
        print(f"  SG omega_b={wb:.2f} (E_bind={eb:.5f}): T=[1e-5..2e-2] -> {row}")

    results["test4A_equibinding_SG_breathers"] = sg_res
    save_ckpt()

    # ------------------------------------------------------------------
    # TEST 4B: AGED/RELAXED DSG BION + TIME HORIZON t_max = 440 (L = 480)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 4B] Aged/Relaxed DSG Bion (t_age=0,60,100,160) & Horizon t_max=440")
    print("=" * 78)
    # First obtain exact T=0 snapshots of v = 0.1160 colliding bion
    t_ages = [0, 60, 100, 160]
    snap_steps = {int(round(ta / dt)) for ta in t_ages}
    phi0, pi0 = init_dsg_kak_gpu(torch.tensor([0.1160], dtype=torch.float64, device=dev0), N, dx, eta=ETA_DSG, x0=5.0, device=dev0)
    _, _, bion_snaps = evolve_zero_drag_gpu(phi0, pi0, dx, dt, max(snap_steps), eta=ETA_DSG, snapshots=snap_steps)

    aged_res = []
    for ta in t_ages:
        st_idx = int(round(ta / dt))
        ps, qs = bion_snaps[st_idx]
        e_ex = core_excess_energy(ps, qs, dx, ETA_DSG, M_kink)
        print(f"  t_age={ta:3d} -> E_core - 2*M_kink = {e_ex:+.5f} ({'ABOVE threshold' if e_ex > 0 else 'SUB-THRESHOLD BOUND!'})")
        for Tv in [1e-5, 5e-5, 2e-4, 1e-3, 5e-3]:
            B_ag = 64
            phi = ps.repeat(B_ag, 1).clone()
            pi = qs.repeat(B_ag, 1).clone()
            pb, qb, _ = generate_gibbs_bath_gpu(B_ag, N, dx, M_EFF_DSG, Tv, dev0, seed=22000 + ta * 10 + int(math.log10(Tv) + 10))
            phi.add_(pb); pi.add_(qb)
            del pb, qb
            phi, pi, _ = evolve_zero_drag_gpu(phi, pi, dx, dt, n_steps_220, eta=ETA_DSG)
            esc, _ = detect_asymptotic_escape(phi, dx, r_cut=15.0, thresh=1.20)
            n_esc = int(torch.sum(esc).item())
            aged_res.append({"t_age": ta, "E_excess_above_2M": e_ex, "T_eff": Tv, "p_esc": n_esc / B_ag, "n_esc": n_esc, "n_mc": B_ag})
        row = [f"{r['p_esc']*100:4.1f}%" for r in aged_res if r["t_age"] == ta]
        print(f"      breakup at T=[1e-5, 5e-5, 2e-4, 1e-3, 5e-3] -> {row}")

    # Horizon check: t_max = 440 on L = 480, N = 4800 (reflection-free!)
    print("  Horizon Stability Check (t_max = 440 on L = 480, N = 4800, N_MC = 64):")
    N_long = 4800
    n_steps_440 = int(round(440.0 / dt))
    horizon_res = []
    for vv in [0.1135, 0.1160, 0.1370]:
        for Tv in [0.0, 1e-5, 5e-5, 2e-4]:
            r_l = eval_escape_batch(vv, Tv, 64, N_long, dx, dt, n_steps_440, ETA_DSG, dev1, seed=30000 + int(vv * 1e4) + int(Tv * 1e6), chunk=64)
            horizon_res.append({"v": vv, "T_eff": Tv, "t_max": 440.0, "p_esc": r_l["p_esc"], "se": r_l["se"]})
        row = [f"{r['p_esc']*100:4.1f}%" for r in horizon_res if r["v"] == vv]
        print(f"    v={vv:.4f} at t=440, T=[0, 1e-5, 5e-5, 2e-4] -> {row}")

    results["test4B_aged_bion_and_horizon"] = {"aged_bion_v01160": aged_res, "horizon_t440": horizon_res}
    save_ckpt()

    # ------------------------------------------------------------------
    # TEST 5A: RAYLEIGH-JEANS UV-CUTOFF SWEEP (k_cut = 2, 4, 8, 16, 31.4)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 5A] UV-Cutoff Convergence Audit (k_cut sweep at T_eff = 5e-5)")
    print("=" * 78)
    k_cuts = [2.0, 4.0, 8.0, 16.0, 31.4159]
    uv_res = []
    for kc in k_cuts:
        r_w = eval_escape_batch(0.1370, 5e-5, 128, N, dx, dt, n_steps_220, ETA_DSG, dev0, seed=40000 + int(kc * 100), k_cut=kc)
        r_b = eval_escape_batch(0.1160, 5e-5, 128, N, dx, dt, n_steps_220, ETA_DSG, dev1, seed=41000 + int(kc * 100), k_cut=kc)
        uv_res.append({"k_cut": kc, "win_01370": r_w, "bion_01160": r_b})
        print(f"  k_cut={kc:5.2f} (modes={r_w['bath_meta']['n_modes']:4d}, E_dens={r_w['bath_meta']['E_density']:.2e}) "
              f"| Window(0.1370)={100*r_w['p_esc']:5.1f}% | Bion_SR(0.1160)={100*r_b['p_esc']:5.1f}%")

    results["test5A_uv_cutoff_audit"] = uv_res
    save_ckpt()

    # ------------------------------------------------------------------
    # TEST 5B: NARROWBAND PHONON-FREQUENCY SPECTROSCOPY (2 * omega_shape!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"[TEST 5B] Narrowband Phonon Spectroscopy (2*omega_shape = {2*w_shape:.4f})")
    print("=" * 78)
    bands = [
        ("edge_IR_2.00_2.25", (2.00, 2.25)),
        ("RESONANT_2w_2.42_2.67", (2.42, 2.67)),
        ("mid_offres_3.10_3.35", (3.10, 3.35)),
        ("high_UV_5.50_5.75", (5.50, 5.75)),
    ]
    spec_res = []
    target_E0 = 5e-5      # Fixed energy density per unit length across ALL bands
    target_pv = 1.25e-5   # Fixed RMS <phi^2> matching full-spectrum T_eff = 5e-5

    for b_name, wband in bands:
        rw_E = eval_escape_batch(0.1370, 0.0, 128, N, dx, dt, n_steps_220, ETA_DSG, dev0, seed=50000 + len(b_name) * 17, omega_band=wband, target_e_density=target_E0)
        rb_E = eval_escape_batch(0.1160, 0.0, 128, N, dx, dt, n_steps_220, ETA_DSG, dev1, seed=51000 + len(b_name) * 17, omega_band=wband, target_e_density=target_E0)
        rw_P = eval_escape_batch(0.1370, 0.0, 128, N, dx, dt, n_steps_220, ETA_DSG, dev0, seed=52000 + len(b_name) * 17, omega_band=wband, target_phi_var=target_pv)
        rb_P = eval_escape_batch(0.1160, 0.0, 128, N, dx, dt, n_steps_220, ETA_DSG, dev1, seed=53000 + len(b_name) * 17, omega_band=wband, target_phi_var=target_pv)
        spec_res.append({
            "band": b_name, "omega_range": list(wband),
            "fixed_E_density": {"win_01370": rw_E, "bion_01160": rb_E},
            "fixed_phi_var": {"win_01370": rw_P, "bion_01160": rb_P},
        })
        print(f"  [{b_name:22s} | modes={rw_E['bath_meta']['n_modes']:2d}]")
        print(f"     Fixed E_0={target_E0:.1e}: Win(0.1370)={100*rw_E['p_esc']:5.1f}% | SR(0.1160)={100*rb_E['p_esc']:5.1f}%")
        print(f"     Fixed <phi^2>={target_pv:.1e}: Win(0.1370)={100*rw_P['p_esc']:5.1f}% | SR(0.1160)={100*rb_P['p_esc']:5.1f}%")

    results["test5B_narrowband_spectroscopy"] = spec_res
    results["total_runtime_seconds"] = float(time.time() - t_start)
    save_ckpt()
    print(f"\nALL 5 EXTRA-HIGH TESTS COMPLETE in {time.time() - t_start:.1f}s! Saved kaggle_t4x2_physicaD_v2_theory_suite.json")


if __name__ == "__main__":
    main()