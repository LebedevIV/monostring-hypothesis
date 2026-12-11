#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXVII: Non-Markovian Local "Monostring" (Active Polaron Walk) vs Euclidean QFT
===================================================================================
Tests whether replacing the random-site Metropolis updater of Part XXI with a
physically continuous local trajectory X(tau) on the lattice (diffusive,
gradient-driven polaron, or ballistic-resonant walk breaking detailed balance)
can alter the UV/IR power spectrum slope from the Klein-Gordon value (-2.00 / -1.885)
and close the CMB spectral gap (1.85).
"""

import time
import json
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


@njit
def local_delta_action(phi, idx, phi_new, m_sq):
    """Вычисляет изменение евклидова действия Клейна-Гордона при обновлении узла idx."""
    N = len(phi)
    ip = (idx + 1) % N
    im = (idx - 1 + N) % N
    phi_old = phi[idx]
    
    s_old = 0.5 * ((phi[ip] - phi_old) ** 2 + (phi_old - phi[im]) ** 2 + m_sq * (phi_old ** 2))
    s_new = 0.5 * ((phi[ip] - phi_new) ** 2 + (phi_new - phi[im]) ** 2 + m_sq * (phi_new ** 2))
    return s_new - s_old


@njit
def run_be_lattice_simulation(mode_id, N, m_sq, temp, n_sweeps, warmup_sweeps, step_sigma, seed):
    """
    mode_id = 0: Standard_Metropolis_Random (Part XXI control: random site teleportation)
    mode_id = 1: Local_Diffusive_Walk_BE    (continuous walk X -> X +/- 1, symmetric)
    mode_id = 2: Active_Gradient_Polaron_BE (walk biased by field gradient + directional kick)
    mode_id = 3: Ballistic_Resonant_BE      (inertial sweep reversing on action barriers)
    """
    np.random.seed(seed)
    phi = np.random.normal(0.0, 0.5, N)
    
    n_modes = N // 2 - 1
    psd_accum = np.zeros(n_modes, dtype=np.float64)
    n_samples = 0
    
    x_cur = N // 2
    v_dir = 1
    accepted = 0
    total_steps = (warmup_sweeps + n_sweeps) * N
    warmup_steps = warmup_sweeps * N
    sample_interval = N * 5
    net_current = 0
    
    for step in range(total_steps):
        if mode_id == 0:
            x_cur = np.random.randint(0, N)
        elif mode_id == 1:
            step_dir = 1 if np.random.random() < 0.5 else -1
            x_cur = (x_cur + step_dir + N) % N
            net_current += step_dir
        elif mode_id == 2:
            ip = (x_cur + 1) % N
            im = (x_cur - 1 + N) % N
            grad_right = (phi[ip] - phi[x_cur]) ** 2
            grad_left = (phi[x_cur] - phi[im]) ** 2
            beta_walk = 1.5
            diff_g = max(-20.0, min(20.0, beta_walk * (grad_right - grad_left)))
            p_right = 1.0 / (1.0 + np.exp(-diff_g))
            step_dir = 1 if np.random.random() < p_right else -1
            x_cur = (x_cur + step_dir + N) % N
            net_current += step_dir
            v_dir = step_dir
        else:
            ip = (x_cur + v_dir + N) % N
            local_stress = 0.5 * ((phi[ip] - phi[x_cur]) ** 2)
            if local_stress > 1.2 * temp and np.random.random() < 0.65:
                v_dir = -v_dir
            x_cur = (x_cur + v_dir + N) % N
            net_current += v_dir

        kick = 0.0
        if mode_id == 2:
            kick = 0.08 * v_dir * step_sigma
        elif mode_id == 3:
            kick = 0.05 * v_dir * step_sigma
            
        phi_new = phi[x_cur] + np.random.normal(kick, step_sigma)
        dS = local_delta_action(phi, x_cur, phi_new, m_sq)
        
        if dS <= 0.0 or np.random.random() < np.exp(-dS / temp):
            phi[x_cur] = phi_new
            accepted += 1
            
        if step >= warmup_steps and (step - warmup_steps) % sample_interval == 0:
            n_samples += 1
            for k in range(1, n_modes + 1):
                re = 0.0
                im_part = 0.0
                angle_step = 2.0 * np.pi * k / N
                for j in range(N):
                    ang = angle_step * j
                    re += phi[j] * np.cos(ang)
                    im_part -= phi[j] * np.sin(ang)
                psd_accum[k - 1] += (re * re + im_part * im_part) / (N * N)
                
    psd_mean = psd_accum / max(1, n_samples)
    acc_rate = accepted / float(total_steps)
    drift_rate = abs(net_current) / float(total_steps)
    return psd_mean, acc_rate, drift_rate


def fit_spectral_slopes(psd, N):
    n_modes = len(psd)
    k_vals = np.arange(1, n_modes + 1, dtype=np.float64)
    f_k = k_vals / float(N)
    sin_fk = np.sin(np.pi * f_k) / np.pi
    
    mask = (k_vals >= 4) & (k_vals <= n_modes - 4) & (psd > 1e-15)
    alpha_raw, _ = np.polyfit(np.log(f_k[mask]), np.log(psd[mask]), 1)
    alpha_corr, _ = np.polyfit(np.log(sin_fk[mask]), np.log(psd[mask]), 1)
    return float(alpha_raw), float(alpha_corr)


def run_part27_experiment(n_trials=6):
    print("=" * 78)
    print("PART XXVII: NON-MARKOVIAN LOCAL BE WALK VS EUCLIDEAN KLEIN-GORDON QFT")
    print(f"Numba JIT enabled: {HAS_NUMBA} | Testing if local trajectory breaks Part XXI theorem")
    print("=" * 78)
    
    N = 128
    m_mass = 0.08
    m_sq = m_mass ** 2
    temp = 1.0
    n_sweeps = 2500
    warmup_sweeps = 600
    step_sigma = 0.65
    cmb_target_slope = -0.035
    
    modes = [
        ("Standard_Metropolis_Random", 0),
        ("Local_Diffusive_Walk_BE",    1),
        ("Active_Gradient_Polaron_BE", 2),
        ("Ballistic_Resonant_BE",      3),
    ]
    
    rng = np.random.default_rng(20261212)
    report = {}
    t0_all = time.time()
    
    for name, mode_id in modes:
        t0 = time.time()
        raw_slopes = []
        corr_slopes = []
        acc_rates = []
        drifts = []
        
        for tr in range(n_trials):
            seed = int(rng.integers(1, 10_000_000))
            psd, acc, drift = run_be_lattice_simulation(
                mode_id, N, m_sq, temp, n_sweeps, warmup_sweeps, step_sigma, seed
            )
            a_raw, a_corr = fit_spectral_slopes(psd, N)
            raw_slopes.append(a_raw)
            corr_slopes.append(a_corr)
            acc_rates.append(acc)
            drifts.append(drift)
            
        el = time.time() - t0
        raw_m, raw_s = np.mean(raw_slopes), np.std(raw_slopes)
        cor_m, cor_s = np.mean(corr_slopes), np.std(corr_slopes)
        cmb_gap = abs(raw_m - cmb_target_slope)
        
        report[name] = {
            "mode_id": mode_id,
            "raw_lattice_slope_mean": float(raw_m),
            "raw_lattice_slope_std": float(raw_s),
            "continuum_corrected_slope_mean": float(cor_m),
            "continuum_corrected_slope_std": float(cor_s),
            "remaining_CMB_gap": float(cmb_gap),
            "acceptance_rate": float(np.mean(acc_rates)),
            "net_cursor_drift": float(np.mean(drifts)),
            "closes_CMB_gap_below_05": bool(cmb_gap < 0.5)
        }
        
        print(f"[{name:26s}] ({el:4.1f}s) | "
              f"Slope(raw) = {raw_m:+.3f}±{raw_s:.3f} | "
              f"Slope(corr) = {cor_m:+.3f}±{cor_s:.3f} | "
              f"CMB gap = {cmb_gap:.2f}")

    out = {
        "experiment": "Part XXVII: Non-Markovian Local BE Walk vs Euclidean QFT Spectrum",
        "lattice_N": N,
        "mass_m": m_mass,
        "temperature_T": temp,
        "n_sweeps": n_sweeps,
        "n_trials": n_trials,
        "total_time_sec": time.time() - t0_all,
        "results": report
    }
    with open("part27_nonmarkovian_be_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved detailed JSON report to: part27_nonmarkovian_be_results.json")

if __name__ == "__main__":
    run_part27_experiment(n_trials=6)