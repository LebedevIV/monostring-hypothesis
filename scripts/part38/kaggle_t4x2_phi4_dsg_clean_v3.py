#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean Phase-Immune v3 Gold-Standard Suite: phi^4 & DSG (Kaggle GPU T4 x2, FP64)
================================================================================
100% immune to Artifact #33 (oscillon-breathing phase aliasing of sin^4(phi/2))!
Uses exact topological plateau + bath-subtracted conserved energy E_outer detectors.

  Test 1 (T=0 Ultra-Fine Maps):
    - Classic phi^4: global [0.180, 0.270] (dv=2e-4) + fine [0.190, 0.205] & [0.220, 0.260] (dv=5e-5)
    - DSG (eta=0.75): exact 4-channel map (TRUE_K+AK / 2-OSC / 3-OSC / BION) [0.080, 0.240] (dv=5e-4)
  Test 2 (phi^4 Single-Kink Thermal Diffusion & Exact Poschl-Teller Shape Mode):
    - Measures exact sigma_v(T), sigma_x(T), and shape-mode energy <E_shape>/T vs sqrt(T/M_kink).
  Test 3 (phi^4 Zero-Drag Window Decoherence, Escape Enhancement & Convolution Law):
    - 8 key velocities (windows + adjacent bions + v>v_cr control) x 8 T_eff x N_MC=128.
    - Fits exact Gaussian convolution P_conv(v, T) yielding amplification R(T) = sigma_eff / sigma_eq.
  Test 4 (phi^4 Dense 2D Phase Diagram, 45 x 6 x 64 = 17,280 runs):
    - Maps true K+AK escape probability across v in [0.184, 0.272] and T in [0, 2e-4].
  Test 5 (phi^4 Rigor Checks):
    - 5A: Rayleigh-Jeans UV-cutoff audit k_cut in [1.5, 3.0, 6.0, 12.0, 31.4].
    - 5B: Narrowband phonon spectroscopy (incl. EXACT 2*omega_shape = sqrt(6) = 2.4495)
          at BOTH fixed energy density E_0 and fixed RMS <phi^2>.
    - 5C: Grid convergence dx=0.10 vs dx=0.05 (matched k_cut=31.4) + horizon t_max=220 vs 340.
  Test 6 (DSG eta=0.75 True 4-Channel Noise-Induced Branching, Phase-Immune):
    - Measures exact probabilities of TRUE_K+AK / 2-OSC / 3-OSC / BION across T in [0, 1e-3].

Hardware: Kaggle GPU T4 x2 (strict torch.float64, periodic reflection-free domains).
Authors: Igor V. Lebedev & Google Gemini (AI Research Co-Author)
"""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import fisher_exact
import torch

torch.set_default_dtype(torch.float64)

# Exact analytical constants
M_PHI4 = 2.0 * math.sqrt(2.0) / 3.0        # 0.94280904
MEFF_PHI4 = math.sqrt(2.0)                  # 1.41421356
WSHAPE_PHI4 = math.sqrt(1.5)                # 1.22474487
TWO_WSHAPE_PHI4 = math.sqrt(6.0)            # 2.44948974

ETA_DSG = 0.75
MEFF_DSG = math.sqrt(1.0 + 4.0 * ETA_DSG)   # 2.00000000
M_DSG = float(np.trapezoid(8.0 * np.sqrt(1.0 + 4.0 * ETA_DSG * np.linspace(0, 1, 20001) ** 2),
                           np.linspace(0, 1, 20001)))  # 11.04138399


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
# CANONICAL PERIODIC GIBBS PHONON BATH (WITH OPTIONAL k_cut / omega_band)
# ============================================================================

def make_gibbs_bath_gpu(
    B, N, dx, m_eff, T_eff, device, seed,
    k_cut=None, omega_band=None, target_e_density=None, target_phi_var=None
):
    dev = torch.device(device)
    if T_eff <= 0.0 and target_e_density is None and target_phi_var is None:
        return (torch.zeros((B, N), dtype=torch.float64, device=dev),
                torch.zeros((B, N), dtype=torch.float64, device=dev),
                {"E_density": 0.0, "phi_var": 0.0, "T_mode": 0.0, "n_modes": 0})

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
        raise ValueError(f"Empty phonon mask: k_cut={k_cut}, omega_band={omega_band}")

    if target_e_density is not None:
        T_mode = (L * target_e_density) / W_modes
    elif target_phi_var is not None:
        inv_w2_sum = float(torch.sum(c_deg[mask] / w2[mask]).item())
        T_mode = (L * target_phi_var) / inv_w2_sum
    else:
        T_mode = float(T_eff)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    std_phi = torch.sqrt(torch.where(mask, (N * T_mode) / (2.0 * dx * w2), torch.zeros_like(w2)))
    std_pi = torch.sqrt(torch.where(mask, torch.full_like(w2, (N * T_mode) / (2.0 * dx)), torch.zeros_like(w2)))

    ar = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_phi
    ai = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_phi
    pr = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_pi
    pim = torch.randn((B, n_r), generator=gen, device=dev, dtype=torch.float64) * std_pi

    s2 = math.sqrt(2.0)
    ar[:, 0] *= s2; ai[:, 0] = 0.0
    pr[:, 0] *= s2; pim[:, 0] = 0.0
    if N % 2 == 0:
        ar[:, -1] *= s2; ai[:, -1] = 0.0
        pr[:, -1] *= s2; pim[:, -1] = 0.0

    phi_b = torch.fft.irfft(torch.complex(ar, ai), n=N, dim=1)
    pi_b = torch.fft.irfft(torch.complex(pr, pim), n=N, dim=1)
    e_dens = (W_modes * T_mode) / L
    phi_var = (float(torch.sum(c_deg[mask] / w2[mask]).item()) * T_mode) / L
    return phi_b, pi_b, {"E_density": e_dens, "phi_var": phi_var, "T_mode": T_mode, "n_modes": int(W_modes)}


# ============================================================================
# EXACT INITIALIZATIONS & PERIODIC ZERO-DRAG STORMER-VERLET SOLVER
# ============================================================================

def init_phi4_kak_gpu(v_tensor, N, dx, x0=8.0, device="cuda:0"):
    dev = torch.device(device)
    L = N * dx
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=dev)[None, :]
    v = v_tensor[:, None].to(dev)
    gam = 1.0 / torch.sqrt(1.0 - v * v)
    inv_rt2 = 1.0 / math.sqrt(2.0)
    xi1 = torch.clamp(gam * (x + x0) * inv_rt2, -30.0, 30.0)
    xi2 = torch.clamp(gam * (x - x0) * inv_rt2, -30.0, 30.0)
    # K(-1 -> +1) at -x0 moving right, AK(+1 -> -1) at +x0 moving left; interior = +1, outer = -1
    phi = torch.tanh(xi1) - torch.tanh(xi2) - 1.0
    dk1 = (gam * inv_rt2) / (torch.cosh(xi1) ** 2)
    dk2 = (gam * inv_rt2) / (torch.cosh(xi2) ** 2)
    pi = -v * (dk1 + dk2)
    return phi, pi


def init_phi4_single_kink_gpu(B, v_in, N, dx, x0=-8.0, device="cuda:0"):
    dev = torch.device(device)
    L = N * dx
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=dev)[None, :]
    gam = 1.0 / math.sqrt(1.0 - v_in * v_in)
    inv_rt2 = 1.0 / math.sqrt(2.0)
    xi = torch.clamp(gam * (x - x0) * inv_rt2, -30.0, 30.0)
    phi = torch.tanh(xi).repeat(B, 1)
    pi = (-v_in * gam * inv_rt2 / (torch.cosh(xi) ** 2)).repeat(B, 1)
    return phi, pi


def init_dsg_kak_gpu(v_tensor, N, dx, eta=ETA_DSG, x0=6.0, device="cuda:0"):
    dev = torch.device(device)
    L = N * dx
    m_eff = math.sqrt(1.0 + 4.0 * eta)
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=dev)[None, :]
    v = v_tensor[:, None].to(dev)
    gam = 1.0 / torch.sqrt(1.0 - v * v)
    xi1 = torch.clamp(m_eff * gam * (x + x0), -30.0, 30.0)
    xi2 = torch.clamp(m_eff * gam * (x - x0), -30.0, 30.0)
    s1, c1 = torch.sinh(xi1), torch.cosh(xi1)
    s2, c2 = torch.sinh(xi2), torch.cosh(xi2)
    k1 = math.pi + 2.0 * torch.atan(s1 / m_eff)
    k2 = math.pi + 2.0 * torch.atan(s2 / m_eff)
    dk1 = (2.0 * m_eff * m_eff * c1) / (m_eff * m_eff + s1 * s1)
    dk2 = (2.0 * m_eff * m_eff * c2) / (m_eff * m_eff + s2 * s2)
    return k1 - k2, -v * gam * (dk1 + dk2)


def compute_acc_inplace(phi, acc, inv_dx2, model, eta=ETA_DSG):
    acc[:, 1:-1].copy_(phi[:, 2:]).add_(phi[:, :-2]).add_(phi[:, 1:-1], alpha=-2.0).mul_(inv_dx2)
    acc[:, 0].copy_(phi[:, 1]).add_(phi[:, -1]).add_(phi[:, 0], alpha=-2.0).mul_(inv_dx2)
    acc[:, -1].copy_(phi[:, 0]).add_(phi[:, -2]).add_(phi[:, -1], alpha=-2.0).mul_(inv_dx2)
    if model == "phi4":
        acc.sub_(phi * (phi * phi - 1.0))
    else:
        acc.sub_(torch.sin(phi))
        if eta != 0.0:
            acc.sub_(torch.sin(2.0 * phi), alpha=2.0 * eta)


def evolve_gpu(phi, pi, dx, dt, n_steps, model="phi4", eta=ETA_DSG, snapshots=None, track_bounces=False):
    inv_dx2 = 1.0 / (dx * dx)
    acc = torch.empty_like(phi)
    compute_acc_inplace(phi, acc, inv_dx2, model, eta)
    B, N = phi.shape
    mid = N // 2
    snaps = {}
    if snapshots is not None and 0 in snapshots:
        snaps[0] = (phi.clone(), pi.clone())

    if track_bounces:
        bounces = torch.zeros(B, dtype=torch.int32, device=phi.device)
        in_dip = torch.zeros(B, dtype=torch.bool, device=phi.device)
        last_b = torch.full((B,), -1000, dtype=torch.int32, device=phi.device)
        min_gap = int(4.0 / dt)

    half_dt = 0.5 * dt
    for s in range(1, n_steps + 1):
        pi.add_(acc, alpha=half_dt)
        phi.add_(pi, alpha=dt)
        compute_acc_inplace(phi, acc, inv_dx2, model, eta)
        pi.add_(acc, alpha=half_dt)

        if track_bounces and s > int(20.0 / dt):
            now_dip = (phi[:, mid] < 0.0) if model == "phi4" else (phi[:, mid] > 2.5)
            rising = now_dip & (~in_dip) & ((s - last_b) > min_gap)
            bounces += rising.to(torch.int32)
            last_b = torch.where(rising, torch.full_like(last_b, s), last_b)
            in_dip = now_dip

        if snapshots is not None and s in snapshots:
            snaps[s] = (phi.clone(), pi.clone())

    if track_bounces:
        return phi, pi, bounces, snaps
    return phi, pi, snaps


# ============================================================================
# 100% PHASE-IMMUNE TOPOLOGICAL & ENERGY-BASED CLASSIFIERS
# ============================================================================

def classify_phi4_escape(phi, pi, dx, e_bath_dens=0.0, r_cut=8.0):
    """
    Phase-immune K+AK escape detector for phi^4:
    Requires BOTH:
      (1) Net conserved outer energy E_out - E_bath_out > 1.25 * M_kink (|x| > r_cut)
      (2) Clean interior +1 vacuum plateau mean(phi[|x| < 5.0]) > +0.65
      (3) Clean outer -1 vacuum at |x| > L/2 - 30.0 (|x| > 100 for L=260; mean < -0.65)
    """
    B, N = phi.shape
    L = N * dx
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=phi.device)
    dpx = (torch.roll(phi, -1, dims=1) - phi) / dx
    V = 0.25 * (phi * phi - 1.0) ** 2
    ed = 0.5 * pi * pi + 0.5 * dpx * dpx + V

    outer = torch.abs(x) > r_cut
    inner = torch.abs(x) < 5.0
    far = torch.abs(x) > (0.5 * L - 30.0)

    L_out = float(torch.sum(outer).item()) * dx
    e_out_net = torch.sum(ed[:, outer], dim=1) * dx - e_bath_dens * L_out
    mid_mean = torch.mean(phi[:, inner], dim=1)
    far_mean = torch.mean(phi[:, far], dim=1)

    esc = (e_out_net > 1.25 * M_PHI4) & (mid_mean > 0.65) & (far_mean < -0.65)
    return esc, e_out_net, mid_mean


def classify_dsg_4channel(phi, pi, dx, eta=ETA_DSG, e_bath_dens=0.0, r_cut=12.0):
    """
    Exact phase-immune 4-channel classifier for DSG (codes: 0=BION, 1=TRUE_K+AK, 2=2-OSC, 3=3-OSC).
    Uses bath-subtracted conserved energy + local boxcar-smoothed |phi| excursion!
    """
    B, N = phi.shape
    L = N * dx
    x = torch.linspace(-0.5 * L, 0.5 * L - dx, N, dtype=torch.float64, device=phi.device)
    dpx = (torch.roll(phi, -1, dims=1) - phi) / dx
    V = (1.0 - torch.cos(phi)) + eta * (1.0 - torch.cos(2.0 * phi))
    ed = 0.5 * pi * pi + 0.5 * dpx * dpx + V

    outer = torch.abs(x) > r_cut
    core = ~outer
    L_out = float(torch.sum(outer).item()) * dx
    L_core = float(torch.sum(core).item()) * dx

    e_out_net = torch.sum(ed[:, outer], dim=1) * dx - e_bath_dens * L_out
    e_core_net = torch.sum(ed[:, core], dim=1) * dx - e_bath_dens * L_core

    # Light smoothing (window=11 -> width 1.1) suppresses phonon spikes without flattening kinks
    phi_sm = torch.nn.functional.avg_pool1d(phi[:, None, :], kernel_size=11, stride=1, padding=5)[:, 0, :]
    max_abs_sm = torch.max(torch.abs(phi_sm), dim=1).values

    # Priority classification
    is_kak = (e_out_net > 1.50 * M_DSG) & (e_core_net < 0.45 * M_DSG) & (max_abs_sm > 4.5)
    is_2osc = (~is_kak) & (e_out_net > 0.90 * M_DSG) & (e_core_net < 0.45 * M_DSG)
    is_3osc = (~is_kak) & (~is_2osc) & (e_out_net > 0.35 * M_DSG) & (e_core_net > 0.35 * M_DSG)

    code = torch.zeros(B, dtype=torch.int32, device=phi.device)
    code = torch.where(is_kak, torch.full_like(code, 1), code)
    code = torch.where(is_2osc, torch.full_like(code, 2), code)
    code = torch.where(is_3osc, torch.full_like(code, 3), code)
    return code, e_out_net, e_core_net


def eval_phi4_batch(
    v_in, T_eff, B, N, dx, dt, n_steps, device, seed,
    k_cut=None, omega_band=None, target_e_density=None, target_phi_var=None, chunk=128
):
    n_esc = 0
    done = 0
    meta = None
    while done < B:
        cur = min(chunk, B - done)
        vt = torch.full((cur,), float(v_in), dtype=torch.float64, device=device)
        phi, pi = init_phi4_kak_gpu(vt, N, dx, x0=8.0, device=device)
        pb, qb, meta = make_gibbs_bath_gpu(
            cur, N, dx, MEFF_PHI4, T_eff, device, seed + done,
            k_cut=k_cut, omega_band=omega_band,
            target_e_density=target_e_density, target_phi_var=target_phi_var
        )
        phi.add_(pb); pi.add_(qb)
        del pb, qb
        phi, pi, _ = evolve_gpu(phi, pi, dx, dt, n_steps, model="phi4")
        esc, _, _ = classify_phi4_escape(phi, pi, dx, e_bath_dens=meta["E_density"], r_cut=8.0)
        n_esc += int(torch.sum(esc).item())
        done += cur
    p = n_esc / B
    return {"p_esc": p, "se": math.sqrt(p * (1.0 - p) / B), "n_esc": n_esc, "n_mc": B, "bath_meta": meta}


def gaussian_conv(v_fine, p0_fine, v_targets, sigma_v):
    if sigma_v < 1e-9:
        return np.array([float(np.interp(vt, v_fine, p0_fine)) for vt in v_targets])
    dv = np.diff(v_fine)
    w = np.zeros_like(v_fine)
    w[:-1] += 0.5 * dv
    w[1:] += 0.5 * dv
    out = []
    for vt in v_targets:
        kern = np.exp(-0.5 * ((v_fine - vt) / sigma_v) ** 2)
        out.append(float(np.sum(p0_fine * kern * w) / max(np.sum(kern * w), 1e-18)))
    return np.array(out)


def main():
    t0 = time.time()
    n_gpu = check_gpus()
    dev0 = "cuda:0"
    dev1 = "cuda:1" if n_gpu >= 2 else "cuda:0"

    N, dx, dt = 2600, 0.10, 0.025  # L = 260.0 periodic, reflection-free past t = 220!
    n_steps = int(round(220.0 / dt))  # 8800

    # Certify exact phi^4 Gibbs bath equipartition
    pb, qb, _ = make_gibbs_bath_gpu(64, N, dx, MEFF_PHI4, 1e-4, dev0, seed=111)
    pi_eq = float((dx * torch.mean(qb * qb)).item()) / 1e-4
    dp = (pb - torch.roll(pb, 1, dims=1)) / dx
    pot_eq = float((dx * torch.mean(dp * dp + MEFF_PHI4 * MEFF_PHI4 * pb * pb)).item()) / 1e-4
    print(f"[phi^4 Equipartition Audit] pi={pi_eq:.4f} | pot={pot_eq:.4f} (ideal 1.000)")
    assert 0.96 < pi_eq < 1.04 and 0.96 < pot_eq < 1.04
    del pb, qb, dp

    results = {
        "specs": {
            "phi4": {"M_kink": M_PHI4, "m_eff": MEFF_PHI4, "omega_shape": WSHAPE_PHI4, "two_omega_shape": TWO_WSHAPE_PHI4},
            "dsg": {"eta": ETA_DSG, "M_kink": M_DSG, "m_eff": MEFF_DSG},
            "L": N * dx, "N": N, "dx": dx, "dt": dt, "t_max": 220.0,
            "equipartition_pi": pi_eq, "equipartition_pot": pot_eq,
        }
    }
    out_path = "kaggle_t4x2_phi4_dsg_clean_v3.json"
    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # ------------------------------------------------------------------
    # TEST 1: ULTRA-FINE T=0 MAPS (phi^4 + DSG 4-channel)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 1] Ultra-Fine T=0 Phase-Immune Maps: phi^4 & DSG (eta=0.75)")
    print("=" * 78)
    t1 = time.time()

    def scan_phi4_t0(v_arr, dev):
        escs, bncs = [], []
        for i in range(0, len(v_arr), 160):
            vc = torch.tensor(v_arr[i:i + 160], dtype=torch.float64, device=dev)
            phi, pi = init_phi4_kak_gpu(vc, N, dx, x0=8.0, device=dev)
            phi, pi, bnc, _ = evolve_gpu(phi, pi, dx, dt, n_steps, model="phi4", track_bounces=True)
            esc, _, _ = classify_phi4_escape(phi, pi, dx, e_bath_dens=0.0, r_cut=8.0)
            escs.extend([int(x) for x in esc.cpu().numpy()])
            bncs.extend([int(x) for x in bnc.cpu().numpy()])
        return escs, bncs

    def scan_dsg_t0(v_arr, dev):
        codes, eouts, ecores = [], [], []
        for i in range(0, len(v_arr), 160):
            vc = torch.tensor(v_arr[i:i + 160], dtype=torch.float64, device=dev)
            phi, pi = init_dsg_kak_gpu(vc, N, dx, eta=ETA_DSG, x0=6.0, device=dev)
            phi, pi, _ = evolve_gpu(phi, pi, dx, dt, n_steps, model="dsg", eta=ETA_DSG)
            cd, eo, ec = classify_dsg_4channel(phi, pi, dx, eta=ETA_DSG, e_bath_dens=0.0, r_cut=12.0)
            codes.extend([int(x) for x in cd.cpu().numpy()])
            eouts.extend([float(x) for x in eo.cpu().numpy()])
            ecores.extend([float(x) for x in ec.cpu().numpy()])
        return codes, eouts, ecores

    v_p4_glob = np.round(np.arange(0.1800, 0.2721, 0.0002), 6)   # 461 pts
    v_p4_f1 = np.round(np.arange(0.1900, 0.2051, 0.00005), 6)    # 301 pts
    v_p4_f2 = np.round(np.arange(0.2200, 0.2601, 0.00005), 6)    # 801 pts
    v_dsg_g = np.round(np.arange(0.0800, 0.2401, 0.0005), 6)     # 321 pts

    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        fg = ex.submit(scan_phi4_t0, v_p4_glob, dev0)
        ff1 = ex.submit(scan_phi4_t0, v_p4_f1, dev1)
        eg, bg = fg.result()
        ef1, bf1 = ff1.result()
        ff2 = ex.submit(scan_phi4_t0, v_p4_f2, dev0)
        fd = ex.submit(scan_dsg_t0, v_dsg_g, dev1)
        ef2, bf2 = ff2.result()
        cd_d, eo_d, ec_d = fd.result()

    # Merge ultra-fine phi^4 map for exact Gaussian convolution
    vc_all = np.concatenate([v_p4_glob, v_p4_f1, v_p4_f2])
    ec_all = np.concatenate([eg, ef1, ef2]).astype(np.float64)
    _, uidx = np.unique(vc_all, return_index=True)
    v_fine = vc_all[uidx]
    p0_fine = ec_all[uidx]

    # Identify exact contiguous TRUE K+AK windows in phi^4 fine scans
    def find_windows(va, ea, ba):
        wins = []
        in_w = False
        s_i = 0
        for i, e in enumerate(ea):
            if e == 1 and not in_w:
                in_w = True; s_i = i
            elif e == 0 and in_w:
                in_w = False
                if i - s_i >= 2:
                    wins.append((float(va[s_i]), float(va[i - 1]), round(float(va[i - 1] - va[s_i]), 5), int(ba[s_i])))
        return wins

    w1 = find_windows(v_p4_f1, ef1, bf1)
    w2 = find_windows(v_p4_f2, ef2, bf2)
    print(f"  phi^4 1st-band windows [0.190..0.205]: {w1}")
    print(f"  phi^4 2nd-band windows [0.220..0.260]: {w2[:10]}")
    d_counts = {k: cd_d.count(i) for i, k in enumerate(["BION", "TRUE_K+AK", "2-OSC", "3-OSC"])}
    print(f"  DSG eta=0.75 (321 pts) exact 4-channel counts: {d_counts} | Time={time.time() - t1:.1f}s")

    # Automatically pick rock-solid probe velocities strictly inside / beside measured phi^4 windows!
    w_main1 = max(w1, key=lambda t: t[2]) if w1 else (0.193, 0.201, 0.008, 2)
    w_main2 = max(w2, key=lambda t: t[2]) if w2 else (0.225, 0.229, 0.004, 2)
    v_w1_c = round(0.5 * (w_main1[0] + w_main1[1]), 5)
    v_w1_l = round(w_main1[0] - 0.0015, 5)
    v_w1_r = round(w_main1[1] + 0.0015, 5)
    v_w2_c = round(0.5 * (w_main2[0] + w_main2[1]), 5)
    v_w2_r = round(w_main2[1] + 0.0015, 5)
    # Also pick a narrow 3-bounce window if present in w2, else w2's next window
    w_narrow = [w for w in w2 if w[2] < 0.003 and w[0] > 0.232]
    v_w3_c = round(0.5 * (w_narrow[0][0] + w_narrow[0][1]), 5) if w_narrow else 0.2380
    probes = {
        "win1_2b_center": v_w1_c,
        "bion1_left_edge": v_w1_l,
        "bion1_right_edge": v_w1_r,
        "win2_2b_center": v_w2_c,
        "bion2_right_edge": v_w2_r,
        "win3_narrow_center": v_w3_c,
        "deep_bion_0210": 0.2100,
        "above_vcr_control": 0.2750,
    }
    print(f"  Auto-selected exact phi^4 probe velocities: {probes}")

    results["test1_t0_maps"] = {
        "phi4_global": {"v": v_p4_glob.tolist(), "esc": eg, "bounces": bg},
        "phi4_fine1": {"v": v_p4_f1.tolist(), "esc": ef1, "bounces": bf1},
        "phi4_fine2": {"v": v_p4_f2.tolist(), "esc": ef2, "bounces": bf2},
        "phi4_windows_band1": w1,
        "phi4_windows_band2": w2,
        "selected_probes": probes,
        "dsg_eta075": {"v": v_dsg_g.tolist(), "code": cd_d, "E_out": eo_d, "E_core": ec_d, "counts": d_counts},
    }
    save()

    # ------------------------------------------------------------------
    # TEST 2: phi^4 SINGLE-KINK THERMAL DIFFUSION & EXACT SHAPE MODE
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 2] phi^4 Single-Kink Thermal Diffusion & Exact Poschl-Teller Shape Mode")
    print("=" * 78)
    xg = torch.linspace(-0.5 * N * dx, 0.5 * N * dx - dx, N, dtype=torch.float64, device=dev0)
    xg_np = xg.cpu().numpy()
    inv_rt2 = 1.0 / math.sqrt(2.0)
    norm_chi = math.sqrt(1.5 / math.sqrt(2.0))
    n20, n40 = int(round(20.0 / dt)), int(round(40.0 / dt))
    kink_diff = []
    for Tv in [1e-7, 1e-6, 1e-5, 5e-5, 2e-4]:
        Bk = 128
        phi, pi = init_phi4_single_kink_gpu(Bk, v_w1_c, N, dx, x0=-8.0, device=dev0)
        pb, qb, _ = make_gibbs_bath_gpu(Bk, N, dx, MEFF_PHI4, Tv, dev0, seed=5000 + int(Tv * 1e8))
        phi.add_(pb); pi.add_(qb)
        del pb, qb
        phi, pi, sn = evolve_gpu(phi, pi, dx, dt, n40, model="phi4", snapshots={n20, n40})

        def track_kink(p_arr):
            # Weight = sech^4 ~ (1 - phi^2)^2 clipped, zero sensitivity to background!
            mask = torch.abs(xg) < 30.0
            w = torch.clamp(1.0 - p_arr[:, mask] ** 2, min=0.0) ** 2
            return torch.sum(w * xg[None, mask], dim=1) / torch.sum(w, dim=1)

        x20 = track_kink(sn[n20][0])
        x40 = track_kink(sn[n40][0])
        vm = ((x40 - x20) / 20.0).cpu().numpy()
        x40_np = x40.cpu().numpy()
        p_np, q_np = sn[n40][0].cpu().numpy(), sn[n40][1].cpu().numpy()

        gam = 1.0 / math.sqrt(1.0 - v_w1_c * v_w1_c)
        As, dAs = [], []
        for b in range(Bk):
            xc = x40_np[b]
            xr = gam * (xg_np - xc)
            u = np.clip(xr * inv_rt2, -30.0, 30.0)
            phi_id = np.tanh(u)
            pi_id = -v_w1_c * gam * inv_rt2 / (np.cosh(u) ** 2)
            chi_s = norm_chi * np.tanh(u) / np.cosh(u)
            As.append(float(np.sum((p_np[b] - phi_id) * chi_s) * dx))
            dAs.append(float(np.sum((q_np[b] - pi_id) * chi_s) * dx))
        sv = float(np.std(vm))
        sv_eq = math.sqrt(Tv / M_PHI4)
        e_sh = float(0.5 * (np.mean(np.array(dAs) ** 2) + (WSHAPE_PHI4 ** 2) * np.mean(np.array(As) ** 2)))
        kink_diff.append({
            "T_eff": Tv, "v_mean": float(np.mean(vm)),
            "sigma_v_meas": sv, "sigma_v_eq": sv_eq, "ratio_sv_over_eq": sv / sv_eq,
            "mean_E_shape": e_sh, "ratio_Eshape_over_T": e_sh / Tv,
        })
        print(f"  T={Tv:7.1e} | sv={sv:.2e} vs eq={sv_eq:.2e} ({sv/sv_eq:.2f}x) | <E_shape>/T={e_sh/Tv:.2f}")
    results["test2_phi4_single_kink_diffusion"] = kink_diff
    save()

    # ------------------------------------------------------------------
    # TEST 3: phi^4 ZERO-DRAG ENSEMBLE (8 PROBES x 8 T x 128) + CONVOLUTION LAW
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 3] phi^4 Zero-Drag Window Decoherence, Escape Peaks & Convolution Fit")
    print("=" * 78)
    T_t3 = [0.0, 1e-7, 5e-7, 2e-6, 1e-5, 5e-5, 2e-4, 5e-4]
    probe_items = list(probes.items())
    tasks_t3 = []
    c = 0
    for pname, pv in probe_items:
        for Tv in T_t3:
            tasks_t3.append((pname, pv, Tv, dev0 if (c % 2 == 0) else dev1, 10000 + c * 200))
            c += 1

    def _run_t3(args):
        pn, pv, Tv, dv, sd = args
        r = eval_phi4_batch(pv, Tv, 128, N, dx, dt, n_steps, dv, sd)
        return {"name": pn, "v": pv, "T_eff": Tv, "p_esc": r["p_esc"], "se": r["se"]}

    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        t3_data = list(ex.map(_run_t3, tasks_t3))

    for pname, pv in probe_items:
        row = [f"{r['p_esc']*100:5.1f}%" for r in t3_data if r["name"] == pname]
        print(f"  {pname:20s} (v={pv:.5f}): {row}")

    # Exact Gaussian-convolution fit on the 7 sub-v_cr probes!
    sub_names = [k for k in probes if k != "above_vcr_control"]
    sub_vs = [probes[k] for k in sub_names]
    conv_fits = []
    print("\n  Gaussian Convolution Law P_conv(v, T) vs Exact Zero-Drag GPU Data:")
    for Tv in T_t3[1:]:
        p_obs = np.array([next(r["p_esc"] for r in t3_data if r["name"] == k and r["T_eff"] == Tv) for k in sub_names])
        sig_1d = math.sqrt(Tv / (2.0 * M_PHI4))  # True CM impact velocity spread (1-DOF)
        sig_2d = math.sqrt(Tv / M_PHI4)          # Two-DOF (CM + shape mode) spread = sqrt(2)*sig_1d
        def mse(sig):
            return float(np.mean((gaussian_conv(v_fine, p0_fine, sub_vs, sig) - p_obs) ** 2))
        opt = minimize_scalar(mse, bounds=(1e-5, 0.040), method="bounded")
        sig_eff = float(opt.x)
        p_1d = gaussian_conv(v_fine, p0_fine, sub_vs, sig_1d)
        p_2d = gaussian_conv(v_fine, p0_fine, sub_vs, sig_2d)
        p_fit = gaussian_conv(v_fine, p0_fine, sub_vs, sig_eff)
        rmse_1d = float(math.sqrt(np.mean((p_1d - p_obs) ** 2)))
        rmse_2d = float(math.sqrt(np.mean((p_2d - p_obs) ** 2)))
        rmse_fit = float(math.sqrt(opt.fun))
        r_true = sig_eff / sig_1d
        conv_fits.append({
            "T_eff": Tv, "sigma_cm_1dof": sig_1d, "sigma_2dof": sig_2d, "sigma_eff": sig_eff,
            "R_true_over_cm": r_true, "rmse_1d": rmse_1d, "rmse_2d": rmse_2d, "rmse_fit": rmse_fit,
            "v": sub_vs, "p_obs": p_obs.tolist(), "p_1d": p_1d.tolist(), "p_2d": p_2d.tolist(), "p_fit": p_fit.tolist()
        })
        print(f"    T={Tv:7.1e} | sig_CM={sig_1d:.2e} | sig_eff={sig_eff:.2e} | R_true={r_true:.2f}x | RMSE(1D)={rmse_1d:.3f} -> RMSE(2D)={rmse_2d:.3f} (fit={rmse_fit:.3f})")

    results["test3_phi4_zero_drag_and_convolution"] = {"probes_data": t3_data, "convolution_fits": conv_fits}
    save()

    # ------------------------------------------------------------------
    # TEST 4: phi^4 DENSE 2D PHASE DIAGRAM (45 x 6 x 64 = 17,280 runs)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 4] phi^4 Dense 2D Phase Diagram (45 x 6 x 64 = 17,280 FP64 runs)")
    print("=" * 78)
    t4 = time.time()
    v_2d = np.round(np.arange(0.184, 0.273, 0.002), 4).tolist()  # 45 velocities
    T_2d = [0.0, 5e-7, 2e-6, 1e-5, 5e-5, 2e-4]

    def run_t2d_row(args):
        Tv, dv, sd0 = args
        row = []
        for j, vv in enumerate(v_2d):
            r = eval_phi4_batch(vv, Tv, 64, N, dx, dt, n_steps, dv, sd0 + j * 97, chunk=64)
            row.append(r["p_esc"])
        return Tv, row

    tasks_2d = [(Tv, dev0 if (i % 2 == 0) else dev1, 30000 + i * 5000) for i, Tv in enumerate(T_2d)]
    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        rows_2d = dict(ex.map(run_t2d_row, tasks_2d))
    mat_2d = [rows_2d[Tv] for Tv in T_2d]
    print(f"  2D map complete in {time.time() - t4:.1f}s! Control v=0.272 across T: {[round(mat_2d[i][-1], 3) for i in range(len(T_2d))]}")
    results["test4_phi4_2d_phase_diagram"] = {"v": v_2d, "T_eff": T_2d, "p_esc_matrix": mat_2d}
    save()

    # ------------------------------------------------------------------
    # TEST 5: UV-CUTOFF, PHONON SPECTROSCOPY (2*w_shape!), GRID & HORIZON
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"[TEST 5] phi^4 UV Cutoff, Spectroscopy (2*w_shape={TWO_WSHAPE_PHI4:.4f}), Grid & Horizon")
    print("=" * 78)
    # 5A: UV cutoff sweep at T_eff = 2e-5 (middle of crossover!)
    T_spec = 2e-5
    uv_res = []
    for kc in [1.5, 3.0, 6.0, 12.0, 31.4159]:
        rw = eval_phi4_batch(v_w1_c, T_spec, 128, N, dx, dt, n_steps, dev0, 60000 + int(kc * 100), k_cut=kc)
        rb = eval_phi4_batch(v_w1_r, T_spec, 128, N, dx, dt, n_steps, dev1, 61000 + int(kc * 100), k_cut=kc)
        uv_res.append({"k_cut": kc, "win1": rw, "bion1_r": rb})
        print(f"  [UV k_cut={kc:5.2f} | modes={rw['bath_meta']['n_modes']:4d}] Win1={100*rw['p_esc']:5.1f}% | Bion1R={100*rb['p_esc']:5.1f}%")

    # 5B: Narrowband phonon spectroscopy (mass m_eff = sqrt(2) = 1.414; 2*w_shape = 2.4495!)
    bands = [
        ("edge_IR_1.42_1.67", (1.42, 1.67)),
        ("RESONANT_2w_2.32_2.57", (2.32, 2.57)),
        ("mid_offres_3.10_3.35", (3.10, 3.35)),
        ("high_UV_5.50_5.75", (5.50, 5.75)),
    ]
    spec_res = []
    # Match full-spectrum T_spec = 2e-5 RMS field variance <phi^2> = T/(2*m_eff) = 7.07e-6, and E0 = 2e-5
    e0_t, pv_t = 2e-5, 7.07e-6
    for bn, wb in bands:
        rwE = eval_phi4_batch(v_w1_c, 0.0, 128, N, dx, dt, n_steps, dev0, 70000 + len(bn) * 19, omega_band=wb, target_e_density=e0_t)
        rbE = eval_phi4_batch(v_w1_r, 0.0, 128, N, dx, dt, n_steps, dev1, 71000 + len(bn) * 19, omega_band=wb, target_e_density=e0_t)
        rwP = eval_phi4_batch(v_w1_c, 0.0, 128, N, dx, dt, n_steps, dev0, 72000 + len(bn) * 19, omega_band=wb, target_phi_var=pv_t)
        rbP = eval_phi4_batch(v_w1_r, 0.0, 128, N, dx, dt, n_steps, dev1, 73000 + len(bn) * 19, omega_band=wb, target_phi_var=pv_t)
        spec_res.append({"band": bn, "omega_range": list(wb),
                         "fixed_E0": {"win1": rwE, "bion1_r": rbE},
                         "fixed_phi_var": {"win1": rwP, "bion1_r": rbP}})
        print(f"  [Spec {bn:21s} | m={rwE['bath_meta']['n_modes']:2d}] E0: W={100*rwE['p_esc']:5.1f}%, B={100*rbE['p_esc']:5.1f}% | <phi2>: W={100*rwP['p_esc']:5.1f}%, B={100*rbP['p_esc']:5.1f}%")

    # 5C: Grid convergence (dx=0.10 N=2600 vs dx=0.05 N=5200, matched k_cut=31.4159) + Horizon t_max=340
    print("  Grid Convergence (dx=0.10 vs dx=0.05, matched k_cut=31.42, N_MC=128):")
    grid_res = []
    for lbl, vv, Tv in [("win1_T1e-5", v_w1_c, 1e-5), ("bion1R_T1e-5", v_w1_r, 1e-5), ("win2_T5e-6", v_w2_c, 5e-6)]:
        rc = eval_phi4_batch(vv, Tv, 128, 2600, 0.10, 0.025, 8800, dev0, 80000 + int(vv * 1e4), k_cut=31.4159)
        rf = eval_phi4_batch(vv, Tv, 128, 5200, 0.05, 0.0125, 17600, dev1, 81000 + int(vv * 1e4), k_cut=31.4159, chunk=64)
        _, pval = fisher_exact([[rc["n_esc"], 128 - rc["n_esc"]], [rf["n_esc"], 128 - rf["n_esc"]]])
        grid_res.append({"label": lbl, "v": vv, "T_eff": Tv, "coarse": rc, "fine": rf, "fisher_p": float(pval)})
        print(f"    [{lbl:14s}] dx=0.10: {100*rc['p_esc']:5.1f}% vs dx=0.05: {100*rf['p_esc']:5.1f}% (Fisher p={pval:.3f})")

    print("  Horizon Stability (t_max=220 vs t_max=340 on L=380, N_MC=64):")
    hor_res = []
    for lbl, vv, Tv in [("win1_T0", v_w1_c, 0.0), ("win1_T1e-5", v_w1_c, 1e-5), ("bion1R_T1e-5", v_w1_r, 1e-5)]:
        r220 = eval_phi4_batch(vv, Tv, 64, 2600, 0.10, 0.025, 8800, dev0, 85000 + int(vv * 1e4) + int(Tv * 1e7), chunk=64)
        r340 = eval_phi4_batch(vv, Tv, 64, 3800, 0.10, 0.025, 13600, dev1, 86000 + int(vv * 1e4) + int(Tv * 1e7), chunk=64)
        _, pval = fisher_exact([[r220["n_esc"], 64 - r220["n_esc"]], [r340["n_esc"], 64 - r340["n_esc"]]])
        hor_res.append({"label": lbl, "t220": r220, "t340": r340, "fisher_p": float(pval)})
        print(f"    [{lbl:14s}] t=220: {100*r220['p_esc']:5.1f}% vs t=340: {100*r340['p_esc']:5.1f}% (Fisher p={pval:.3f})")

    results["test5_phi4_rigor"] = {"uv_cutoff": uv_res, "spectroscopy": spec_res, "grid_conv": grid_res, "horizon": hor_res}
    save()

    # ------------------------------------------------------------------
    # TEST 6: DSG (eta=0.75) TRUE 4-CHANNEL NOISE-INDUCED BRANCHING
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[TEST 6] DSG (eta=0.75) Phase-Immune 4-Channel Branching (K+AK / 2-OSC / 3-OSC / BION)")
    print("=" * 78)
    dsg_vs = [0.116, 0.150, 0.185, 0.193, 0.210, 0.215, 0.225]
    dsg_Ts = [0.0, 1e-6, 1e-5, 5e-5, 2e-4, 1e-3]
    dsg_branch = []
    for vv in dsg_vs:
        for Tv in dsg_Ts:
            B_d = 64
            vt = torch.full((B_d,), vv, dtype=torch.float64, device=dev0)
            phi, pi = init_dsg_kak_gpu(vt, N, dx, eta=ETA_DSG, x0=6.0, device=dev0)
            pb, qb, meta = make_gibbs_bath_gpu(B_d, N, dx, MEFF_DSG, Tv, dev0, seed=90000 + int(vv * 1e4) + int(Tv * 1e7))
            phi.add_(pb); pi.add_(qb)
            del pb, qb
            phi, pi, _ = evolve_gpu(phi, pi, dx, dt, n_steps, model="dsg", eta=ETA_DSG)
            cd, _, _ = classify_dsg_4channel(phi, pi, dx, eta=ETA_DSG, e_bath_dens=meta["E_density"], r_cut=12.0)
            c_np = cd.cpu().numpy()
            fracs = {nm: float(np.mean(c_np == i)) for i, nm in enumerate(["BION", "TRUE_K+AK", "2-OSC", "3-OSC"])}
            dsg_branch.append({"v": vv, "T_eff": Tv, "fracs": fracs})
        r_kak = [f"{r['fracs']['TRUE_K+AK']*100:4.0f}%" for r in dsg_branch if r["v"] == vv]
        r_2o = [f"{r['fracs']['2-OSC']*100:4.0f}%" for r in dsg_branch if r["v"] == vv]
        r_3o = [f"{r['fracs']['3-OSC']*100:4.0f}%" for r in dsg_branch if r["v"] == vv]
        print(f"  DSG v={vv:.3f} T=[0..1e-3] | K+AK={r_kak} | 2-OSC={r_2o} | 3-OSC={r_3o}")

    results["test6_dsg_4channel_branching"] = dsg_branch
    results["total_runtime_seconds"] = float(time.time() - t0)
    save()
    print(f"\nALL CLEAN PHASE-IMMUNE v3 TESTS COMPLETE in {time.time() - t0:.1f}s! Saved {out_path}")


if __name__ == "__main__":
    main()