#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXVIII: Quantum/Thermal Survival of DSG Bounce Windows & Stochastic Bion Fission
=====================================================================================
Tests:
  (A) Whether the multi-bounce resonance windows (N_bounces >= 2) of Double Sine-Gordon
      (Part XXIV) survive small thermal/quantum noise T_eff << M_kink, or whether phase
      decoherence of the wobble mode destroys them.
  (B) Whether low-temperature noise can induce "Wobble-Assisted Bion Fission"
      (breaking a captured bion with v_in < v_cr into two free kinks), bypassing
      the exp(-M/T) vacuum nucleation bottleneck of Part XXIV.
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


# =====================================================================
# 1. ЯДРО СТОЛКНОВЕНИЯ КИНК-АНТИКИНК DSG С ТЕРМОСТАТОМ ЛАНЖЕВЕНА
# =====================================================================

@njit
def dsg_dV(phi, eta):
    # Потенциал Part XXIV: V(phi) = (1 - cos(phi)) + eta * (1 - cos(2*phi))
    return np.sin(phi) + 2.0 * eta * np.sin(2.0 * phi)

@njit
def simulate_kink_antikink_collision(v_in, eta, temp_eff, gamma_damp, L, N, dt, n_steps, seed):
    """
    Запускает лобовое столкновение кинка и антикинка DSG со скоростью v_in
    в присутствии ланжевеновского шума при температуре temp_eff.
    Возвращает:
      escaped (0 или 1): разлетелись ли кинки на большое расстояние к концу симуляции
      n_bounces (int):   число сближений (отскоков) центрального поля phi(x=0, t)
      min_center_phi:    минимальное значение phi(0, t) (индикатор прохождения сквозь / отражения)
    """
    np.random.seed(seed)
    dx = L / N
    inv_dx2 = 1.0 / (dx * dx)
    m_eff = np.sqrt(1.0 + 4.0 * eta)
    gamma_rel = 1.0 / np.sqrt(1.0 - v_in * v_in)
    
    phi = np.empty(N, dtype=np.float64)
    pi_f = np.empty(N, dtype=np.float64)
    
    x0_sep = 6.0 / m_eff
    c_mid = 0.5 * L
    x1 = c_mid - x0_sep
    x2 = c_mid + x0_sep
    
    for i in range(N):
        x = i * dx
        xi1 = m_eff * gamma_rel * (x - x1)
        xi2 = m_eff * gamma_rel * (x - x2)
        
        k1 = 4.0 * np.arctan(np.exp(xi1))
        k2 = 4.0 * np.arctan(np.exp(-xi2))
        phi[i] = k1 + k2 - 2.0 * np.pi
        
        dphi1 = 2.0 * m_eff * gamma_rel / np.cosh(xi1)
        dphi2 = -2.0 * m_eff * gamma_rel / np.cosh(xi2)
        pi_f[i] = (-v_in * dphi1) + (v_in * dphi2)
        
    noise_coef = np.sqrt(2.0 * gamma_damp * temp_eff / (dx * dt)) if temp_eff > 0.0 else 0.0
    mid_idx = N // 2
    
    # Отслеживаем число отскоков по переходам центрального поля phi(L/2, t) через порог
    n_bounces = 0
    in_collision = False
    
    # Velocity-Verlet + Langevin шаг
    acc = np.empty(N, dtype=np.float64)
    for i in range(1, N - 1):
        lap = (phi[i + 1] - 2.0 * phi[i] + phi[i - 1]) * inv_dx2
        acc[i] = lap - dsg_dV(phi[i], eta)
    acc[0] = 0.0
    acc[N - 1] = 0.0
    
    for step in range(n_steps):
        for i in range(1, N - 1):
            pi_f[i] += 0.5 * dt * acc[i]
            phi[i] += dt * pi_f[i]
            
        # Фиксированные вакуумные края (phi = 0 на границах для кинк-антикинковой пары)
        phi[0] = 0.0
        phi[N - 1] = 0.0
        
        for i in range(1, N - 1):
            lap = (phi[i + 1] - 2.0 * phi[i] + phi[i - 1]) * inv_dx2
            force = lap - dsg_dV(phi[i], eta) - gamma_damp * pi_f[i]
            if noise_coef > 0.0:
                force += noise_coef * np.random.normal(0.0, 1.0)
            acc[i] = force
            pi_f[i] += 0.5 * dt * acc[i]
            
        # Детектор соударений в центре (в начале phi(mid) ~ +2*pi, при ударе падает ниже -1.5)
        phi_c = phi[mid_idx]
        if not in_collision and phi_c < -1.2:
            in_collision = True
            n_bounces += 1
        elif in_collision and phi_c > 1.2:
            in_collision = False
            
    # Критерий разлёта (escaped) к концу симуляции:
    # Если кинк и антикинк разлетелись (или отразились), в центральной зоне [L/2 - 4/m, L/2 + 4/m]
    # плотность градиентной энергии близка к нулю, а сама пара ушла к краям (или отразилась в вакуум).
    core_window = int(4.5 / (m_eff * dx))
    core_grad_energy = 0.0
    outer_grad_energy = 0.0
    for i in range(1, N - 1):
        g = 0.5 * ((phi[i + 1] - phi[i - 1]) / (2.0 * dx)) ** 2
        if abs(i - mid_idx) <= core_window:
            core_grad_energy += g * dx
        else:
            outer_grad_energy += g * dx
            
    # Если > 70% градиентной энергии кинков ушло из центра во внешнюю область -> пара разлетелась!
    escaped = 1 if (outer_grad_energy > 2.2 * core_grad_energy and outer_grad_energy > 4.0) else 0
    return escaped, n_bounces, float(core_grad_energy), float(outer_grad_energy)


# =====================================================================
# 2. СКАНИРОВАНИЕ РЕЗОНАНСНЫХ ОКОН И СТОХАСТИЧЕСКОГО ДЕЛЕНИЯ БИОНОВ
# =====================================================================

def run_part28_experiment():
    print("=" * 78)
    print("PART XXVIII: QUANTUM/THERMAL SURVIVAL OF DSG RESONANCE WINDOWS & BION FISSION")
    print(f"Numba JIT enabled: {HAS_NUMBA} | Coupling Part XXI (Stochastic) + Part XXIV (DSG)")
    print("=" * 78)
    
    eta = 0.35
    L = 60.0
    N = 600
    dt = 0.025
    n_steps = 4800   # t_max = 120.0
    gamma_damp = 0.002
    
    # 1. Сначала при T = 0 сканируем сетку скоростей v_in от 0.10 до 0.24,
    # чтобы найти точное положение резонансного окна (2-bounce escape при v < v_cr) и порога v_cr.
    v_grid = np.linspace(0.11, 0.23, 25)
    t0_all = time.time()
    
    print("\n--- Phase 1: Baseline T = 0 velocity scan (locating v_cr and bounce windows) ---")
    t0_scan = []
    resonance_v_candidates = []
    captured_bion_v_candidates = []
    
    for v_in in v_grid:
        esc, n_b, e_core, e_out = simulate_kink_antikink_collision(
            float(v_in), eta, temp_eff=0.0, gamma_damp=0.0,
            L=L, N=N, dt=dt, n_steps=n_steps, seed=42
        )
        t0_scan.append({
            "v_in": round(float(v_in), 4),
            "escaped": int(esc),
            "n_bounces": int(n_b)
        })
        if esc == 1 and n_b >= 2 and v_in < 0.20:
            resonance_v_candidates.append(float(v_in))
        elif esc == 0 and n_b >= 2 and 0.14 <= v_in <= 0.185:
            captured_bion_v_candidates.append(float(v_in))
            
    # Определяем v_cr (скорость, выше которой всегда происходит 1-bounce отражение/разлёт)
    one_bounce_escapes = [d["v_in"] for d in t0_scan if d["escaped"] == 1 and d["n_bounces"] == 1]
    v_cr_measured = min(one_bounce_escapes) if one_bounce_escapes else 0.195
    
    # Выбираем точку внутри multi-bounce резонансного окна (или вблизи порога) и точку захваченного биона
    v_res = resonance_v_candidates[0] if resonance_v_candidates else (v_cr_measured - 0.015)
    v_bion = captured_bion_v_candidates[-1] if captured_bion_v_candidates else (v_cr_measured - 0.025)
    
    print(f"  Measured critical capture velocity v_cr (T=0): {v_cr_measured:.4f}")
    print(f"  Selected resonance window test velocity v_res: {v_res:.4f}")
    print(f"  Selected weakly-bound bion test velocity v_bion: {v_bion:.4f}")
    
    # 2. Тестируем выживаемость резонанса и стохастический распад биона при росте шума T_eff
    print("\n--- Phase 2: Thermal/Quantum Noise Scan (T_eff << M_kink ~ 11.2) ---")
    temps = [0.0, 0.0005, 0.002, 0.01, 0.03, 0.08]
    n_mc = 16
    rng = np.random.default_rng(20261213)
    
    thermal_results = []
    for temp in temps:
        t0 = time.time()
        res_escapes = 0
        bion_fissions = 0
        mean_bounces_bion = []
        
        for tr in range(n_mc):
            s1 = int(rng.integers(1, 10_000_000))
            s2 = int(rng.integers(1, 10_000_000))
            
            esc_res, nb_res, _, _ = simulate_kink_antikink_collision(
                v_res, eta, temp, gamma_damp if temp > 0 else 0.0, L, N, dt, n_steps, s1
            )
            esc_bion, nb_bion, _, _ = simulate_kink_antikink_collision(
                v_bion, eta, temp, gamma_damp if temp > 0 else 0.0, L, N, dt, n_steps, s2
            )
            res_escapes += esc_res
            bion_fissions += esc_bion
            mean_bounces_bion.append(nb_bion)
            
        el = time.time() - t0
        p_res_survive = res_escapes / float(n_mc)
        p_bion_fission = bion_fissions / float(n_mc)
        
        row = {
            "T_eff": temp,
            "T_over_Mkink_ratio": round(temp / 11.2, 6),
            "resonance_escape_probability": float(p_res_survive),
            "stochastic_bion_fission_probability": float(p_bion_fission),
            "mean_bion_bounces": float(np.mean(mean_bounces_bion))
        }
        thermal_results.append(row)
        print(f"  [T_eff = {temp:6.4f} (T/M = {row['T_over_Mkink_ratio']:.5f})] ({el:4.1f}s) | "
              f"P(res_escape) = {p_res_survive:5.2f} | "
              f"P(bion_fission) = {p_bion_fission:5.2f} | "
              f"<bounces> = {row['mean_bion_bounces']:.1f}")

    out = {
        "experiment": "Part XXVIII: DSG Thermal/Quantum Resonance Survival & Bion Fission",
        "eta": eta,
        "v_cr_measured_T0": float(v_cr_measured),
        "v_res_tested": float(v_res),
        "v_bion_tested": float(v_bion),
        "n_mc_trials_per_T": n_mc,
        "total_time_sec": time.time() - t0_all,
        "T0_velocity_scan": t0_scan,
        "thermal_noise_scan": thermal_results
    }
    with open("part28_dsg_thermal_resonance_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved detailed JSON report to: part28_dsg_thermal_resonance_results.json")

if __name__ == "__main__":
    run_part28_experiment()