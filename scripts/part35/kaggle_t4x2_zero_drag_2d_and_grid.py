#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final Zero-Drag (gamma = 0) 2D Phase Diagram & Continuum Grid Convergence (Kaggle T4 x2)
========================================================================================
Completes the 100% artifact-free dataset for Physica D (Paper #1):
  1) Continuum Spatial Grid Convergence (dx = 0.10, N=2400 vs. dx = 0.05, N=4800, N_MC=128)
     with identical physical UV phonon cutoff k_cut = pi / l_corr (l_corr = 0.10) right at:
       - Stochastic Resonance Peak (v=0.1160, T=5e-5)
       - 3-Bounce Window Decoherence (v=0.1370, T=5e-5)
       - Deep Bion Wobble Fission (v=0.1930, T=1e-3, where SG=0.0%)
  2) Zero-Drag (gamma = 0) Dense 2D Phase Diagram P_escape(v_in, T_eff) across
     45 velocities x 7 temperatures x 64 MC trajectories.
"""

import time
import json
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.stats import fisher_exact


def get_cuda_devices():
    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        devs = [torch.device("cuda:0"), torch.device("cuda:1")]
        print(f"Dual-GPU mode: 2x {torch.cuda.get_device_name(0)} (Zero-Drag gamma=0, float64)")
    elif n_gpu == 1:
        devs = [torch.device("cuda:0")]
    else:
        devs = [torch.device("cpu")]
    return devs


@torch.no_grad()
def generate_gibbs_vacuum_cutoff(B, N, L, m_eff, temp_eff, l_corr, device, generator):
    """Канонический вакуум Гиббса со строго фиксированным физическим УФ-срезом k <= pi / l_corr."""
    dx = L / N
    if temp_eff <= 0.0:
        z = torch.zeros((B, N), dtype=torch.float64, device=device)
        return z, z.clone()

    n_rfft = N // 2 + 1
    n_cut = min(n_rfft - 1, int(round(L / (2.0 * l_corr))))
    k_idx = torch.arange(n_rfft, dtype=torch.float64, device=device)
    omega_sq = (m_eff ** 2) + (4.0 / (dx * dx)) * (torch.sin(math.pi * k_idx / N) ** 2)

    phi_re = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)
    phi_im = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)
    pi_re  = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)
    pi_im  = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)

    phi_re[:, 0] = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / (dx * omega_sq[0].item()))
    pi_re[:, 0]  = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / dx)

    end_c = n_cut if (n_cut == n_rfft - 1 and N % 2 == 0) else n_cut + 1
    if end_c > 1:
        std_phi = torch.sqrt(temp_eff / (2.0 * dx * omega_sq[1:end_c]))
        std_pi  = math.sqrt(temp_eff / (2.0 * dx))
        phi_re[:, 1:end_c] = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_phi
        phi_im[:, 1:end_c] = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_phi
        pi_re[:, 1:end_c]  = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_pi
        pi_im[:, 1:end_c]  = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_pi

    if n_cut == n_rfft - 1 and N % 2 == 0:
        phi_re[:, -1] = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / (dx * omega_sq[-1].item()))
        pi_re[:, -1]  = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / dx)

    phi_vac = torch.fft.irfft(torch.complex(phi_re, phi_im), n=N, norm="ortho")
    pi_vac  = torch.fft.irfft(torch.complex(pi_re, pi_im), n=N, norm="ortho")
    phi_vac[:, 0] = 0.0; phi_vac[:, -1] = 0.0
    pi_vac[:, 0]  = 0.0; pi_vac[:, -1]  = 0.0
    return phi_vac, pi_vac


@torch.no_grad()
def _worker_zd(v_batch, eta, temp_eff, L, N, dt, n_steps, device, seed, x0=5.0, l_corr=0.10):
    B = len(v_batch)
    dx = L / N
    inv_dx2 = 1.0 / (dx * dx)
    m_eff = math.sqrt(1.0 + 4.0 * eta)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    phi_vac, pi_vac = generate_gibbs_vacuum_cutoff(B, N, L, m_eff, temp_eff, l_corr, device, gen)

    x = torch.linspace(0.0, L - dx, N, dtype=torch.float64, device=device).unsqueeze(0)
    v_t = torch.tensor(v_batch, dtype=torch.float64, device=device).unsqueeze(1)
    gamma_rel = 1.0 / torch.sqrt(1.0 - torch.clamp(v_t * v_t, max=0.98))

    c_mid = 0.5 * L
    xi1 = torch.clamp(m_eff * gamma_rel * (x - (c_mid - x0)), -32.0, 32.0)
    xi2 = torch.clamp(m_eff * gamma_rel * (x - (c_mid + x0)), -32.0, 32.0)

    sh1, ch1 = torch.sinh(xi1), torch.cosh(xi1)
    sh2, ch2 = torch.sinh(-xi2), torch.cosh(-xi2)

    k1 = math.pi + 2.0 * torch.atan(sh1 / m_eff)
    k2 = math.pi + 2.0 * torch.atan(sh2 / m_eff)

    dk1_dx = (m_eff * gamma_rel) * (2.0 * m_eff * ch1) / (m_eff * m_eff + sh1 * sh1)
    dk2_dx = (-m_eff * gamma_rel) * (2.0 * m_eff * ch2) / (m_eff * m_eff + sh2 * sh2)

    phi = (k1 + k2 - 2.0 * math.pi) + phi_vac
    pi_f = (-v_t * dk1_dx) + (v_t * dk2_dx) + pi_vac
    phi[:, 0] = 0.0; phi[:, -1] = 0.0
    pi_f[:, 0] = 0.0; pi_f[:, -1] = 0.0

    n_inner = N - 2
    f_det   = torch.zeros((B, N), dtype=torch.float64, device=device)
    lap_buf = torch.empty((B, n_inner), dtype=torch.float64, device=device)
    dv_buf  = torch.empty((B, n_inner), dtype=torch.float64, device=device)
    tmp_buf = torch.empty((B, n_inner), dtype=torch.float64, device=device)

    def compute_f():
        torch.add(phi[:, 2:], phi[:, :-2], out=lap_buf)
        lap_buf.add_(phi[:, 1:-1], alpha=-2.0)
        lap_buf.mul_(inv_dx2)
        torch.sin(phi[:, 1:-1], out=dv_buf)
        torch.mul(phi[:, 1:-1], 2.0, out=tmp_buf)
        torch.sin_(tmp_buf)
        dv_buf.add_(tmp_buf, alpha=2.0 * eta)
        torch.sub(lap_buf, dv_buf, out=f_det[:, 1:-1])

    compute_f()
    half_dt = 0.5 * dt
    for _ in range(n_steps):
        pi_f[:, 1:-1].add_(f_det[:, 1:-1], alpha=half_dt)
        phi[:, 1:-1].add_(pi_f[:, 1:-1], alpha=dt)
        compute_f()
        pi_f[:, 1:-1].add_(f_det[:, 1:-1], alpha=half_dt)

    sin4 = torch.sin(0.5 * phi) ** 4
    mid_idx = N // 2
    core_w = int(round(12.0 / dx))
    s_core  = sin4[:, mid_idx - core_w : mid_idx + core_w + 1].sum(dim=1) * dx
    s_total = sin4[:, 1:-1].sum(dim=1) * dx
    s_outer = s_total - s_core
    return ((s_outer > 1.15) & (s_outer > 3.0 * s_core)).to(torch.int32).cpu().numpy()


def run_dual(v_batch, eta, temp_eff, L, N, dt, n_steps, devices, seed):
    if len(devices) == 1 or len(v_batch) < 4:
        return _worker_zd(v_batch, eta, temp_eff, L, N, dt, n_steps, devices[0], seed, 5.0, 0.10)
    mid = len(v_batch) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(_worker_zd, v_batch[:mid], eta, temp_eff, L, N, dt, n_steps, devices[0], seed, 5.0, 0.10)
        f1 = ex.submit(_worker_zd, v_batch[mid:], eta, temp_eff, L, N, dt, n_steps, devices[1], seed + 77711, 5.0, 0.10)
        return np.concatenate([f0.result(), f1.result()])


def main():
    devices = get_cuda_devices()
    t0 = time.time()
    eta = 0.75
    L = 240.0

    # 1. Zero-Drag Continuum Grid Convergence (dx=0.10 vs dx=0.05, N_MC=128)
    print("\n--- Part 1: Zero-Drag Continuum Grid Convergence (dx=0.10 vs dx=0.05, N_MC=128) ---")
    n_mc_g = 128
    grid_cases = [
        ("StochRes_Peak_v01160_T5e-5",  0.1160, 5e-5),
        ("3Bounce_Decoh_v01370_T5e-5",  0.1370, 5e-5),
        ("DeepBion_Fiss_v01930_T1e-3",  0.1930, 1e-3),
    ]
    grid_res = []
    for idx, (lbl, v_g, t_g) in enumerate(grid_cases):
        ts = time.time()
        ec = run_dual([v_g]*n_mc_g, eta, t_g, L, 2400, 0.025, 8800, devices, 30000 + idx)
        ef = run_dual([v_g]*n_mc_g, eta, t_g, L, 4800, 0.0125, 17600, devices, 40000 + idx)
        kc, kf = int(np.sum(ec)), int(np.sum(ef))
        pc, pf = kc / n_mc_g, kf / n_mc_g
        sec = math.sqrt(max(1e-7, pc*(1-pc)) / n_mc_g)
        sef = math.sqrt(max(1e-7, pf*(1-pf)) / n_mc_g)
        _, p_f = fisher_exact([[kc, n_mc_g - kc], [kf, n_mc_g - kf]])
        grid_res.append({
            "case": lbl, "v_in": v_g, "T_eff": t_g, "n_mc": n_mc_g,
            "P_dx010": round(pc, 4), "SE_dx010": round(sec, 4),
            "P_dx005": round(pf, 4), "SE_dx005": round(sef, 4),
            "fisher_p": round(float(p_f), 4)
        })
        print(f"  [{lbl:28s}] ({time.time()-ts:4.1f}s) | dx=0.10: {100*pc:5.1f}%±{100*sec:3.1f}% vs dx=0.05: {100*pf:5.1f}%±{100*sef:3.1f}% | Fisher p = {p_f:.3f}")

    # 2. Zero-Drag Dense 2D Phase Diagram (45 velocities x 7 temperatures x 64 MC)
    print("\n--- Part 2: Zero-Drag Dense 2D Phase Diagram (45 velocities x 7 T_eff x 64 MC) ---")
    v_grid = [round(float(v), 4) for v in np.linspace(0.106, 0.226, 49)]
    t_grid = [0.0, 1e-5, 5e-5, 2e-4, 1e-3, 5e-3, 0.06]
    n_mc_2d = 64
    p_mat = {}

    for it, t_val in enumerate(t_grid):
        ts = time.time()
        if t_val == 0.0:
            e0 = run_dual(v_grid, eta, 0.0, L, 2400, 0.025, 8800, devices, 42)
            probs = [float(x) for x in e0]
        else:
            probs = []
            for i0 in range(0, len(v_grid), 8):
                sub_v = v_grid[i0 : i0 + 8]
                v_rep = [v for v in sub_v for _ in range(n_mc_2d)]
                e = run_dual(v_rep, eta, t_val, L, 2400, 0.025, 8800, devices, 60000 + it*1000 + i0)
                e2 = e.reshape(len(sub_v), n_mc_2d)
                probs.extend([round(float(np.mean(r)), 4) for r in e2])
        p_mat[str(t_val)] = probs
        print(f"  [Zero-Drag 2D | T_eff = {t_val:7.5f}] ({time.time()-ts:4.1f}s) | v=0.226 P_esc={100*probs[-1]:5.1f}% | sub-v_cr mean={100*np.mean(probs[:-4]):4.1f}%")

    out = {
        "study": "Zero-Drag (gamma=0) 2D Phase Diagram & Grid Convergence (Exact Bogomolny DSG, eta=0.75)",
        "runtime_sec": round(time.time() - t0, 2),
        "grid_convergence": grid_res,
        "phase_2d": {"v_grid": v_grid, "T_grid": t_grid, "n_mc": n_mc_2d, "P_matrix": p_mat}
    }
    with open("kaggle_zero_drag_2d_and_grid.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Saved: kaggle_zero_drag_2d_and_grid.json")


if __name__ == "__main__":
    main()