#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXVI: Cosmological Equation of State w(z) of Double Sine-Gordon Soliton Gas
================================================================================
Tests whether the surviving non-integrable soliton dynamics from Part XXIV
(Double Sine-Gordon kinks, bions captured at v < v_cr ~ 0.19, and wobble modes)
can dynamically generate a Dark Energy equation of state (w ~ -1, w(z) != -1
as claimed in Part XXII for DESI 2024) when evolved in an expanding FRW
background with Hubble friction, or whether it relaxes to dust (w -> 0).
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
# 1. ПОТЕНЦИАЛЫ И ПРОИЗВОДНЫЕ DOUBLE SINE-GORDON
# =====================================================================
# model_id = 0: Standard Sine-Gordon: V = 1 - cos(phi)
# model_id = 1: Degenerate Wobble DSG (Part XXIV): V = (1 - cos(phi)) + eta*(1 - cos(2*phi))
# model_id = 2: False-Vacuum DSG: V = (1 - cos(phi)) + eps*(1 - cos(phi/2))

@njit
def potential_V(phi, model_id, param):
    if model_id == 0:
        return 1.0 - np.cos(phi)
    elif model_id == 1:
        return (1.0 - np.cos(phi)) + param * (1.0 - np.cos(2.0 * phi))
    else:
        return (1.0 - np.cos(phi)) + param * (1.0 - np.cos(0.5 * phi))

@njit
def potential_dV(phi, model_id, param):
    if model_id == 0:
        return np.sin(phi)
    elif model_id == 1:
        return np.sin(phi) + 2.0 * param * np.sin(2.0 * phi)
    else:
        return np.sin(phi) + 0.5 * param * np.sin(0.5 * phi)


# =====================================================================
# 2. ИНИЦИАЛИЗАЦИЯ ГАЗА КИНКОВ, БИОНОВ (v < v_cr) И WOBBLE-МОД
# =====================================================================

def init_soliton_gas(x, L, model_id, param, rng):
    """
    Создаёт ансамбль сталкивающихся кинк-антикинковых пар (бионов с v < v_cr ~ 0.19),
    топологических кинков и возбуждённых внутренних wobble-мод.
    """
    N = len(x)
    dx = x[1] - x[0]
    phi = np.zeros(N, dtype=np.float64)
    pi_field = np.zeros(N, dtype=np.float64)

    # Эффективная ширина кинка
    m_eff = np.sqrt(1.0 + (4.0 * param if model_id == 1 else 0.25 * param if model_id == 2 else 0.0))

    # 1. Размещаем 4 бионные пары (кинк + антикинк, летящие навстречу со скоростью v < v_cr = 0.19)
    pair_centers = np.linspace(0.15 * L, 0.85 * L, 4)
    for c in pair_centers:
        v_in = rng.uniform(0.05, 0.17)  # Строго в зоне захвата v < v_cr ~ 0.19 из Part XXIV!
        gamma = 1.0 / np.sqrt(1.0 - v_in ** 2)
        d_sep = rng.uniform(5.0, 8.0) / m_eff
        wobble_amp = rng.uniform(0.10, 0.25)  # Возбуждение внутренней wobble-моды формы

        x1 = c - 0.5 * d_sep
        x2 = c + 0.5 * d_sep

        xi1 = m_eff * gamma * (x - x1)
        xi2 = m_eff * gamma * (x - x2)

        # Профиль кинк + антикинк - 2*pi
        k1 = 4.0 * np.arctan(np.exp(xi1))
        k2 = 4.0 * np.arctan(np.exp(-xi2))
        phi_pair = k1 + k2 - 2.0 * np.pi

        # Добавка внутренней wobble-моды (нечётная мода деформации профиля sech*tanh)
        wobble1 = wobble_amp * np.tanh(xi1) / np.cosh(xi1)
        wobble2 = -wobble_amp * np.tanh(xi2) / np.cosh(xi2)
        phi += phi_pair + wobble1 + wobble2

        # Точная релятивистская инициализация импульса: pi = -v * d_x phi (с учётом знака скорости)
        dphi1_dx = 2.0 * m_eff * gamma / np.cosh(xi1)
        dphi2_dx = -2.0 * m_eff * gamma / np.cosh(xi2)
        pi_field += (-v_in * dphi1_dx) + (v_in * dphi2_dx)

    # 2. Добавляем 2 топологических кинка на краях (чтобы топологический заряд Q != 0 не мог аннигилировать в 0)
    # Для периодических граничных условий добавляем широкую пару кинк-антикинк с плато 2*pi
    plateau_width = 0.18 * L
    xi_left = m_eff * (x - 0.08 * L)
    xi_right = m_eff * (x - (0.08 * L + plateau_width))
    phi += 4.0 * np.arctan(np.exp(xi_left)) - 4.0 * np.arctan(np.exp(xi_right))

    return phi, pi_field


# =====================================================================
# 3. РЕЛЯТИВИСТСКИЙ RK4-ИНТЕГРАТОР В МЕТРИКЕ FRW С ХАББЛОВСКИМ ТРЕНИЕМ
# =====================================================================

@njit
def compute_rhs(phi, pi_field, dx, h_hubble, model_id, param):
    N = len(phi)
    dphi_dt = pi_field
    dpi_dt = np.empty(N, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)

    for i in range(N):
        ip = (i + 1) % N
        im = (i - 1 + N) % N
        lap = (phi[ip] - 2.0 * phi[i] + phi[im]) * inv_dx2
        dv = potential_dV(phi[i], model_id, param)
        # Уравнение поля в FRW: phi_tt + 3*H*phi_t - nabla^2 phi + V'(phi) = 0
        dpi_dt[i] = lap - dv - 3.0 * h_hubble * pi_field[i]

    return dphi_dt, dpi_dt

@njit
def measure_thermodynamics(phi, pi_field, dx, model_id, param):
    """
    Вычисляет средние плотности:
      K = <1/2 * pi^2>       (кинетическая)
      G = <1/2 * (d_x phi)^2> (градиентная)
      U = <V(phi)>           (потенциальная)
    И уравнения состояния:
      w_1D = (K + G - U) / (K + G + U)  -- вириальное 1+1D уравнение состояния (для статического кинка G=U => w_1D=0)
      w_3D = (K - G/3 - U) / (K + G + U) -- ковариантное 3D уравнение состояния струнной/доменной сети
    """
    N = len(phi)
    k_sum = 0.0
    g_sum = 0.0
    u_sum = 0.0
    inv_2dx = 0.5 / dx

    for i in range(N):
        ip = (i + 1) % N
        im = (i - 1 + N) % N
        dphi_dx = (phi[ip] - phi[im]) * inv_2dx

        k_sum += 0.5 * (pi_field[i] ** 2)
        g_sum += 0.5 * (dphi_dx ** 2)
        u_sum += potential_V(phi[i], model_id, param)

    K = k_sum / N
    G = g_sum / N
    U = u_sum / N
    rho = K + G + U + 1e-15

    p_1d = K + G - U
    p_3d = K - (1.0 / 3.0) * G - U

    w_1d = p_1d / rho
    w_3d = p_3d / rho
    return K, G, U, rho, w_1d, w_3d

@njit
def evolve_frw_pde(phi_init, pi_init, dx, dt, n_steps, h0_hubble, model_id, param, sample_every):
    phi = phi_init.copy()
    pi_field = pi_init.copy()

    n_samples = n_steps // sample_every
    a_hist = np.empty(n_samples, dtype=np.float64)
    rho_hist = np.empty(n_samples, dtype=np.float64)
    w1d_hist = np.empty(n_samples, dtype=np.float64)
    w3d_hist = np.empty(n_samples, dtype=np.float64)
    virial_ratio_hist = np.empty(n_samples, dtype=np.float64) # G / U (для кинков -> 1.0)

    a_scale = 1.0
    sample_idx = 0

    for step in range(n_steps):
        t = step * dt
        # Расширение FRW: H(t) = H0 / (1 + 1.5 * H0 * t) (пылевая/радиационная фоновая космология)
        h_t = h0_hubble / (1.0 + 1.5 * h0_hubble * t)
        a_scale *= np.exp(h_t * dt)

        # Шаг RK4
        k1_phi, k1_pi = compute_rhs(phi, pi_field, dx, h_t, model_id, param)

        phi2 = phi + 0.5 * dt * k1_phi
        pi2 = pi_field + 0.5 * dt * k1_pi
        k2_phi, k2_pi = compute_rhs(phi2, pi2, dx, h_t, model_id, param)

        phi3 = phi + 0.5 * dt * k2_phi
        pi3 = pi_field + 0.5 * dt * k2_pi
        k3_phi, k3_pi = compute_rhs(phi3, pi3, dx, h_t, model_id, param)

        phi4 = phi + dt * k3_phi
        pi4 = pi_field + dt * k3_pi
        k4_phi, k4_pi = compute_rhs(phi4, pi4, dx, h_t, model_id, param)

        phi += (dt / 6.0) * (k1_phi + 2.0 * k2_phi + 2.0 * k3_phi + k4_phi)
        pi_field += (dt / 6.0) * (k1_pi + 2.0 * k2_pi + 2.0 * k3_pi + k4_pi)

        if (step + 1) % sample_every == 0 and sample_idx < n_samples:
            K, G, U, rho, w_1d, w_3d = measure_thermodynamics(phi, pi_field, dx, model_id, param)
            a_hist[sample_idx] = a_scale
            rho_hist[sample_idx] = rho
            w1d_hist[sample_idx] = w_1d
            w3d_hist[sample_idx] = w_3d
            virial_ratio_hist[sample_idx] = G / (U + 1e-15)
            sample_idx += 1

    return a_hist, rho_hist, w1d_hist, w3d_hist, virial_ratio_hist


# =====================================================================
# 4. ЗАПУСК ЭКСПЕРИМЕНТА PART XXVI
# =====================================================================

def run_part26_experiment(n_trials=8):
    print("=" * 78)
    print("PART XXVI: COSMOLOGICAL EQUATION OF STATE w(z) OF DOUBLE SINE-GORDON SOLITONS")
    print(f"Numba JIT enabled: {HAS_NUMBA} | Testing connection: Part XXIV (DSG) -> Part XXII (DESI DE)")
    print("=" * 78)

    L = 120.0
    N = 1200
    dx = L / N
    dt = 0.025
    n_steps = 6000       # t_max = 150.0 (множественные столкновения и релаксация бионов)
    sample_every = 30
    h0_hubble = 0.018    # Космологическое хаббловское затухание

    x = np.linspace(0.0, L - dx, N)
    rng = np.random.default_rng(20261211)

    models = [
        ("SG_Integrable_Control",   0, 0.00),
        ("DSG_Wobble_Bions_Part24", 1, 0.35),
        ("DSG_FalseVacuum_Bags",    2, 0.15),
    ]

    report = {}
    t0_all = time.time()

    for name, m_id, param in models:
        t0 = time.time()
        w1d_early, w1d_late = [], []
        w3d_early, w3d_late = [], []
        virial_late = []

        for tr in range(n_trials):
            phi0, pi0 = init_soliton_gas(x, L, m_id, param, rng)
            a_h, rho_h, w1d_h, w3d_h, vir_h = evolve_frw_pde(
                phi0, pi0, dx, dt, n_steps, h0_hubble, m_id, param, sample_every
            )
            # Ранняя эпоха (активные столкновения бионов и излучение) vs Поздняя эпоха (после релаксации, z -> 0)
            w1d_early.append(float(np.mean(w1d_h[:30])))
            w1d_late.append(float(np.mean(w1d_h[-50:])))
            w3d_early.append(float(np.mean(w3d_h[:30])))
            w3d_late.append(float(np.mean(w3d_h[-50:])))
            virial_late.append(float(np.mean(vir_h[-50:])))

        el = time.time() - t0
        w1_m, w1_s = np.mean(w1d_late), np.std(w1d_late)
        w3_m, w3_s = np.mean(w3d_late), np.std(w3d_late)
        vir_m = np.mean(virial_late)

        # Критерий Тёмной Энергии (DESI 2024: w0 ~ -0.82 +/- 0.06, минимум для ускорения w < -0.333)
        is_de_1d = w1_m < -0.333
        is_de_3d = w3_m < -0.333

        report[name] = {
            "model_id": m_id,
            "param": param,
            "w1d_early_mean": float(np.mean(w1d_early)),
            "w1d_late_mean": float(w1_m),
            "w1d_late_std": float(w1_s),
            "w3d_late_mean": float(w3_m),
            "w3d_late_std": float(w3_s),
            "late_virial_G_over_U": float(vir_m),
            "accelerating_DE_in_1D_virial": bool(is_de_1d),
            "accelerating_DE_in_3D_network": bool(is_de_3d),
            "DESI_2024_compatible_w_around_minus_08": bool(-1.15 <= w1_m <= -0.65 or -1.15 <= w3_m <= -0.65)
        }

        print(f"[{name:24s}] ({el:4.1f}s) | "
              f"w_1D(late) = {w1_m:+.4f}±{w1_s:.4f} | "
              f"w_3D(late) = {w3_m:+.4f}±{w3_s:.4f} | "
              f"Virial G/U = {vir_m:.3f} | "
              f"DESI DE match: {report[name]['DESI_2024_compatible_w_around_minus_08']}")

    print("\n" + "=" * 78)
    print("PHYSICAL VERDICT ON PART XXII (BH/Soliton -> Dark Energy w(z) != -1):")
    print("=" * 78)
    for name, d in report.items():
        print(f"  * {name:24s}: w_1D -> {d['w1d_late_mean']:+.3f} (Dust=0.0, DE=-1.0), "
              f"w_3D -> {d['w3d_late_mean']:+.3f} (Monopole/Kink gas=-0.67 if static, DESI=-0.82)")

    out = {
        "experiment": "Part XXVI: Double Sine-Gordon FRW Equation of State Test",
        "grid_N": N,
        "box_L": L,
        "t_max": n_steps * dt,
        "h0_hubble": h0_hubble,
        "n_trials": n_trials,
        "total_time_sec": time.time() - t0_all,
        "results": report
    }
    with open("part26_dsg_frw_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved detailed JSON report to: part26_dsg_frw_results.json")

if __name__ == "__main__":
    run_part26_experiment(n_trials=8)
