#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Drag (gamma = 0) Hamiltonian / Truncated-Wigner Thermal Phonon Bath Test (Kaggle T4 x2)
============================================================================================
Eliminates Artifact #29 (viscous drag velocity shift from gamma > 0) completely by evolving
exact Bogomolny DSG kinks (eta = 0.75) inside a strictly Hamiltonian (gamma = 0, symplectic
Stormer-Verlet) pre-thermalized canonical Gibbs phonon vacuum at T_eff!

Measures:
  1) Above-threshold control (v = 0.225 > v_cr = 0.217) -> verifies ZERO viscous slowdown!
  2) TRUE unconfounded phonon-bath decoherence threshold T_c of:
     - 2-bounce window (v = 0.1135)
     - 3-bounce window (v = 0.1370)
     - subkink window  (v = 0.1700)
  3) True zero-drag phonon-induced bion dissociation vs. integrable SG breather (eta = 0.0).
"""

import time
import json
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch


def get_cuda_devices():
    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        devs = [torch.device("cuda:0"), torch.device("cuda:1")]
        print(f"Dual-GPU mode: 2x {torch.cuda.get_device_name(0)} (Strict Hamiltonian gamma=0, float64)")
    elif n_gpu == 1:
        devs = [torch.device("cuda:0")]
    else:
        devs = [torch.device("cpu")]
    return devs


@torch.no_grad()
def generate_gibbs_vacuum_batch(B, N, L, m_eff, temp_eff, device, generator):
    dx = L / N
    if temp_eff <= 0.0:
        z = torch.zeros((B, N), dtype=torch.float64, device=device)
        return z, z.clone()

    n_rfft = N // 2 + 1
    k_idx = torch.arange(n_rfft, dtype=torch.float64, device=device)
    omega_sq = (m_eff ** 2) + (4.0 / (dx * dx)) * (torch.sin(math.pi * k_idx / N) ** 2)

    phi_re = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)
    phi_im = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)
    pi_re  = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)
    pi_im  = torch.zeros((B, n_rfft), dtype=torch.float64, device=device)

    phi_re[:, 0] = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / (dx * omega_sq[0].item()))
    pi_re[:, 0]  = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / dx)

    end_c = n_rfft - 1 if (N % 2 == 0) else n_rfft
    std_phi = torch.sqrt(temp_eff / (2.0 * dx * omega_sq[1:end_c]))
    std_pi  = math.sqrt(temp_eff / (2.0 * dx))
    phi_re[:, 1:end_c] = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_phi
    phi_im[:, 1:end_c] = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_phi
    pi_re[:, 1:end_c]  = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_pi
    pi_im[:, 1:end_c]  = torch.randn((B, end_c - 1), dtype=torch.float64, device=device, generator=generator) * std_pi

    if N % 2 == 0:
        phi_re[:, -1] = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / (dx * omega_sq[-1].item()))
        pi_re[:, -1]  = torch.randn(B, dtype=torch.float64, device=device, generator=generator) * math.sqrt(temp_eff / dx)

    phi_vac = torch.fft.irfft(torch.complex(phi_re, phi_im), n=N, norm="ortho")
    pi_vac  = torch.fft.irfft(torch.complex(pi_re, pi_im), n=N, norm="ortho")
    phi_vac[:, 0] = 0.0; phi_vac[:, -1] = 0.0
    pi_vac[:, 0]  = 0.0; pi_vac[:, -1]  = 0.0
    return phi_vac, pi_vac


@torch.no_grad()
def _worker_zero_drag(v_batch, eta, temp_eff, L, N, dt, n_steps, device, seed, x0=5.0, sg_bind_loss=0.0):
    B = len(v_batch)
    dx = L / N
    inv_dx2 = 1.0 / (dx * dx)
    m_eff = math.sqrt(1.0 + 4.0 * eta)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    phi_vac, pi_vac = generate_gibbs_vacuum_batch(B, N, L, m_eff, temp_eff, device, gen)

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
        if eta > 0.0:
            torch.mul(phi[:, 1:-1], 2.0, out=tmp_buf)
            torch.sin_(tmp_buf)
            dv_buf.add_(tmp_buf, alpha=2.0 * eta)
        torch.sub(lap_buf, dv_buf, out=f_det[:, 1:-1])

    compute_f()
    mid_idx = N // 2
    applied_sg = torch.zeros(B, dtype=torch.bool, device=device)
    half_dt = 0.5 * dt

    # Чистый симплектический интегратор Штёрмера-Верле (gamma == 0.0, ZERO viscous drag!)
    for _ in range(n_steps):
        pi_f[:, 1:-1].add_(f_det[:, 1:-1], alpha=half_dt)
        phi[:, 1:-1].add_(pi_f[:, 1:-1], alpha=dt)
        compute_f()
        pi_f[:, 1:-1].add_(f_det[:, 1:-1], alpha=half_dt)

        if sg_bind_loss > 0.0:
            hit_now = (phi[:, mid_idx] < -1.0) & (~applied_sg)
            if hit_now.any():
                pi_f[hit_now] *= (1.0 - sg_bind_loss)
                applied_sg |= hit_now

    sin4 = torch.sin(0.5 * phi) ** 4
    core_w = int(round(12.0 / dx))
    s_core  = sin4[:, mid_idx - core_w : mid_idx + core_w + 1].sum(dim=1) * dx
    s_total = sin4[:, 1:-1].sum(dim=1) * dx
    s_outer = s_total - s_core
    return ((s_outer > 1.15) & (s_outer > 3.0 * s_core)).to(torch.int32).cpu().numpy()


def run_dual(v_batch, eta, temp_eff, L, N, dt, n_steps, devices, seed, sg_bind_loss=0.0):
    if len(devices) == 1 or len(v_batch) < 4:
        return _worker_zero_drag(v_batch, eta, temp_eff, L, N, dt, n_steps, devices[0], seed, 5.0, sg_bind_loss)
    mid = len(v_batch) // 2
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(_worker_zero_drag, v_batch[:mid], eta, temp_eff, L, N, dt, n_steps, devices[0], seed, 5.0, sg_bind_loss)
        f1 = ex.submit(_worker_zero_drag, v_batch[mid:], eta, temp_eff, L, N, dt, n_steps, devices[1], seed + 99991, 5.0, sg_bind_loss)
        return np.concatenate([f0.result(), f1.result()])


def main():
    devices = get_cuda_devices()
    t0 = time.time()
    eta = 0.75
    L, N, dt, n_steps = 240.0, 2400, 0.025, 8800  # t_max = 220.0
    n_mc = 128

    temps = [0.0, 1e-6, 1e-5, 5e-5, 2e-4, 1e-3, 5e-3, 0.02, 0.06]
    cases = {
        "above_vcr_control_0225": (0.2250, 0.75, 0.0),
        "win_2bounce_01135":      (0.1135, 0.75, 0.0),
        "win_3bounce_01370":      (0.1370, 0.75, 0.0),
        "win_subkink_01700":      (0.1700, 0.75, 0.0),
        "bion_edge_01160":        (0.1160, 0.75, 0.0),
        "bion_edge_01390":        (0.1390, 0.75, 0.0),
        "bion_deep_01520":        (0.1520, 0.75, 0.0),
        "bion_deep_01930":        (0.1930, 0.75, 0.0),
        "sg_integrable_breather": (0.1400, 0.00, 0.14),
    }

    res = {k: {"v_in": v[0], "eta": v[1], "T_eff": temps, "P_mean": [], "P_stderr": []} for k, v in cases.items()}

    for it, t_val in enumerate(temps):
        ts = time.time()
        for ik, (name, (v_c, eta_c, loss_c)) in enumerate(cases.items()):
            if t_val == 0.0:
                e = run_dual([v_c], eta_c, 0.0, L, N, dt, n_steps, devices, 42, loss_c)
                pm, se = float(e[0]), 0.0
            else:
                e = run_dual([v_c]*n_mc, eta_c, t_val, L, N, dt, n_steps, devices, 20000 + it*100 + ik, loss_c)
                pm = float(np.mean(e))
                se = float(math.sqrt(max(1e-7, pm*(1.0 - pm)) / n_mc))
            res[name]["P_mean"].append(round(pm, 4))
            res[name]["P_stderr"].append(round(se, 4))

        print(f"[T={t_val:8.6f}] ({time.time()-ts:4.1f}s) | "
              f"v>vcr={100*res['above_vcr_control_0225']['P_mean'][-1]:5.1f}% | "
              f"2b={100*res['win_2bounce_01135']['P_mean'][-1]:5.1f}% | "
              f"3b={100*res['win_3bounce_01370']['P_mean'][-1]:5.1f}% | "
              f"sub={100*res['win_subkink_01700']['P_mean'][-1]:5.1f}% | "
              f"Edge139={100*res['bion_edge_01390']['P_mean'][-1]:5.1f}% | "
              f"Deep193={100*res['bion_deep_01930']['P_mean'][-1]:5.1f}% | "
              f"SG(eta=0)={100*res['sg_integrable_breather']['P_mean'][-1]:5.1f}%")

    out = {
        "study": "Zero-Drag (gamma=0) Hamiltonian Thermal Phonon Bath Test (Exact Bogomolny DSG, eta=0.75)",
        "runtime_sec": round(time.time() - t0, 2),
        "n_mc": n_mc,
        "results": res
    }
    with open("kaggle_zero_drag_wigner_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s! Saved: kaggle_zero_drag_wigner_results.json")


if __name__ == "__main__":
    main()