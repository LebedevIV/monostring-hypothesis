#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forensic Verification Audit for Paper #1 (Physica D / PRE)
==========================================================
Replaces the rescaled-SG approximation with the EXACT analytical Bogomolny DSG kink:
    phi_K(x)  = pi + 2 * arctan( sinh(m_eff * x) / m_eff )
    phi_K'(x) = 2 * m_eff^2 * cosh(m_eff * x) / (m_eff^2 + sinh^2(m_eff * x))
where m_eff = sqrt(1 + 4*eta) for V(phi) = (1 - cos(phi)) + eta * (1 - cos(2*phi)).

Performs:
  1) Exact spectral diagonalization of H_stab = -d^2/dx^2 + V''(phi_K(x)) across
     eta in {0.0, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50} to extract exact M_kink(eta)
     and exact discrete internal wobble-mode eigenvalues omega_shape(eta) < m_eff.
  2) Verification of static kink stability (zero spurious pre-collision ringing)
     and exact BAOAB Langevin thermostat equipartition <pi^2>*l_corr == T_eff.
  3) Reflection-free (L = 160, N = 1600, t_max = 140) T = 0 velocity scan to locate
     TRUE Campbell-Peyrard bounce windows and v_cr for exact DSG kinks.
  4) Exact BAOAB finite-temperature verification (N_MC = 48) on the true 2-bounce
     window and true captured bion to confirm whether the dual decoherence / fission
     effect survives completely artifact-free!
"""

import time
import json
import numpy as np
from scipy.linalg import eigh_tridiagonal

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    prange = range
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


# =====================================================================
# 1. ТОЧНЫЙ АНАЛИТИЧЕСКИЙ КИНК БОГОМОЛЬНОГО И СПЕКТР УСТОЙЧИВОСТИ
# =====================================================================

def exact_dsg_kink_profile(x, eta):
    """Точное статическое решение уравнения phi_xx = sin(phi) + 2*eta*sin(2*phi)."""
    m = np.sqrt(1.0 + 4.0 * eta)
    u = np.clip(m * x, -35.0, 35.0)
    sh = np.sinh(u)
    ch = np.cosh(u)
    phi = np.pi + 2.0 * np.arctan(sh / m)
    dphi_dx = (2.0 * m * m * ch) / (m * m + sh * sh)
    return phi, dphi_dx


def analyze_exact_kink_spectrum(eta, L_spec=40.0, N_spec=800):
    """
    Диагонализует точный оператор Шрёдингера устойчивости H_stab = -d^2/dx^2 + V''(phi_K(x))
    для извлечения точной массы Богомольного M_kink и всех дискретных внутренних мод < m_eff^2.
    """
    x = np.linspace(-0.5 * L_spec, 0.5 * L_spec, N_spec)
    dx = x[1] - x[0]
    m_eff = np.sqrt(1.0 + 4.0 * eta)

    phi, dphi = exact_dsg_kink_profile(x, eta)

    # Проверка статической невязки: -phi_xx + V'(phi) == 0
    lap_phi = (np.roll(phi, -1) - 2.0 * phi + np.roll(phi, 1)) / (dx * dx)
    dv_phi = np.sin(phi) + 2.0 * eta * np.sin(2.0 * phi)
    static_residual = float(np.max(np.abs(-lap_phi[2:-2] + dv_phi[2:-2])))

    # Точная масса кинка (численно по сетке и аналитически)
    v_pot = (1.0 - np.cos(phi)) + eta * (1.0 - np.cos(2.0 * phi))
    m_kink_num = float(np.sum((0.5 * dphi * dphi + v_pot) * dx))

    # Потенциал устойчивости U_stab(x) = V''(phi_K(x)) = cos(phi) + 4*eta*cos(2*phi)
    u_stab = np.cos(phi) + 4.0 * eta * np.cos(2.0 * phi)

    # Трёхдиагональная матрица H_stab = -d^2/dx^2 + U_stab(x)
    main_diag = (2.0 / (dx * dx)) + u_stab
    off_diag = np.full(N_spec - 1, -1.0 / (dx * dx), dtype=np.float64)
    evals, _ = eigh_tridiagonal(main_diag, off_diag, select='i', select_range=(0, 5))

    # Все дискретные моды ниже порога континуума m_eff^2 = 1 + 4*eta (с запасом 1e-3)
    bound_modes_sq = [float(ev) for ev in evals if ev < (m_eff * m_eff - 0.01)]
    omega_zero_sq = bound_modes_sq[0] if len(bound_modes_sq) >= 1 else np.nan
    has_wobble = len(bound_modes_sq) >= 2 and bound_modes_sq[1] > 1e-4
    omega_shape = float(np.sqrt(bound_modes_sq[1])) if has_wobble else None

    return {
        "eta": eta,
        "m_eff_continuum": round(float(m_eff), 5),
        "M_kink_exact": round(m_kink_num, 5),
        "static_PDE_residual": round(static_residual, 6),
        "zero_mode_omega0_sq": round(omega_zero_sq, 6),
        "has_discrete_wobble_mode": bool(has_wobble),
        "omega_shape_exact": round(omega_shape, 5) if omega_shape is not None else None,
        "wobble_ratio_omega_over_m": round(omega_shape / m_eff, 5) if omega_shape is not None else 1.0,
        "all_bound_omega_sq": [round(v, 5) for v in bound_modes_sq]
    }


# =====================================================================
# 2. ТОЧНЫЙ СИМПЛЕКТИЧЕСКИЙ BAOAB-ЛАНЖЕВЕН СОЛВЕР С ТОЧНЫМ КИНКОМ DSG
# =====================================================================

@njit
def xorshift64_u(state):
    x = state
    x ^= (x << np.uint64(13))
    x ^= (x >> np.uint64(7))
    x ^= (x << np.uint64(17))
    u = float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    if u <= 1e-15:
        u = 1e-15
    return u, x


@njit
def randn_thread(state):
    u1, state = xorshift64_u(state)
    u2, state = xorshift64_u(state)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2), state


@njit
def exact_kink_val_and_deriv(xi, m_eff):
    u = xi
    if u > 32.0:
        return 2.0 * np.pi, 0.0
    if u < -32.0:
        return 0.0, 0.0
    sh = np.sinh(u)
    ch = np.cosh(u)
    phi = np.pi + 2.0 * np.arctan(sh / m_eff)
    # Производная по аргументу xi (dphi / dxi)
    dphi_dxi = (2.0 * m_eff * ch) / (m_eff * m_eff + sh * sh)
    return phi, dphi_dxi


@njit
def dsg_dv(phi, eta):
    return np.sin(phi) + 2.0 * eta * np.sin(2.0 * phi)


@njit
def compute_total_energy(phi, pi_f, eta, dx):
    N = len(phi)
    e_sum = 0.0
    for i in range(1, N - 1):
        dphi_dx = (phi[i + 1] - phi[i - 1]) / (2.0 * dx)
        v_p = (1.0 - np.cos(phi[i])) + eta * (1.0 - np.cos(2.0 * phi[i]))
        e_sum += (0.5 * pi_f[i] * pi_f[i] + 0.5 * dphi_dx * dphi_dx + v_p) * dx
    return e_sum


@njit
def run_exact_baoab_collision(v_in, eta, temp_eff, gamma_damp, L, N, dt, n_steps, seed_u64, x0_half_sep=10.0, l_corr=0.10):
    """
    Симплектический интегратор BAOAB (Leimkuhler-Matthews 2013) с ТОЧНЫМ аналитическим
    кинком Богомольного phi_K(x) = pi + 2*arctan(sinh(m*x)/m) на большом ящике без отражений (L=160).
    Возвращает:
      escaped (0/1), n_bounces, rel_energy_drift (при T=0), measured_temp_vac (вдали от кинков)
    """
    dx = L / N
    inv_dx2 = 1.0 / (dx * dx)
    m_eff = np.sqrt(1.0 + 4.0 * eta)
    gamma_rel = 1.0 / np.sqrt(1.0 - min(0.98, v_in * v_in))

    phi = np.empty(N, dtype=np.float64)
    pi_f = np.empty(N, dtype=np.float64)
    c_mid = 0.5 * L
    x1 = c_mid - x0_half_sep
    x2 = c_mid + x0_half_sep

    for i in range(N):
        x = i * dx
        xi1 = m_eff * gamma_rel * (x - x1)
        xi2 = m_eff * gamma_rel * (x - x2)

        k1, dk1_dxi = exact_kink_val_and_deriv(xi1, m_eff)
        # Антикинк: phi_AK(x) = 2*pi - phi_K(x - x2) = phi_K(-(x - x2))
        k2, dk2_dxi = exact_kink_val_and_deriv(-xi2, m_eff)

        phi[i] = k1 + k2 - 2.0 * np.pi
        # Точный релятивистский импульс pi = -v_1 * d(k1)/dx - v_2 * d(k2)/dx
        # где v_1 = +v_in, v_2 = -v_in, d(k1)/dx = m*gamma*dk1_dxi, d(k2)/dx = -m*gamma*dk2_dxi
        dk1_dx = m_eff * gamma_rel * dk1_dxi
        dk2_dx = -m_eff * gamma_rel * dk2_dxi
        pi_f[i] = (-v_in * dk1_dx) + (v_in * dk2_dx)

    e_init = compute_total_energy(phi, pi_f, eta, dx)

    # Коэффициенты точного Орнштейна-Уленбека (шаг O в BAOAB)
    use_thermostat = (temp_eff > 0.0 and gamma_damp > 0.0)
    ou_c1 = np.exp(-gamma_damp * dt) if use_thermostat else 1.0
    ou_c2 = np.sqrt((temp_eff / l_corr) * (1.0 - ou_c1 * ou_c1)) if use_thermostat else 0.0
    cell_group = max(1, int(round(l_corr / dx)))

    rng_state = np.uint64(seed_u64) if seed_u64 > 0 else np.uint64(135792468)
    mid_idx = N // 2
    n_bounces = 0
    in_coll = False

    # Предвычисляем детерминированную силу F_det(phi)
    f_det = np.empty(N, dtype=np.float64)
    for i in range(1, N - 1):
        lap = (phi[i + 1] - 2.0 * phi[i] + phi[i - 1]) * inv_dx2
        f_det[i] = lap - dsg_dv(phi[i], eta)
    f_det[0] = 0.0
    f_det[N - 1] = 0.0

    temp_vac_accum = 0.0
    temp_vac_count = 0

    for step in range(n_steps):
        # B: pi += 0.5 * dt * F_det
        # A: phi += 0.5 * dt * pi
        for i in range(1, N - 1):
            pi_f[i] += 0.5 * dt * f_det[i]
            phi[i] += 0.5 * dt * pi_f[i]

        # O: Точный шаг термостата Орнштейна-Уленбека (сохраняет равнораспределение <pi^2>*l_corr = T_eff)
        if use_thermostat:
            z_cur = 0.0
            for i in range(1, N - 1):
                if (i - 1) % cell_group == 0:
                    z_cur, rng_state = randn_thread(rng_state)
                pi_f[i] = ou_c1 * pi_f[i] + ou_c2 * z_cur

        # A: phi += 0.5 * dt * pi
        for i in range(1, N - 1):
            phi[i] += 0.5 * dt * pi_f[i]
        phi[0] = 0.0
        phi[N - 1] = 0.0

        # Пересчёт силы F_det и шаг B: pi += 0.5 * dt * F_det
        for i in range(1, N - 1):
            lap = (phi[i + 1] - 2.0 * phi[i] + phi[i - 1]) * inv_dx2
            f_val = lap - dsg_dv(phi[i], eta)
            f_det[i] = f_val
            pi_f[i] += 0.5 * dt * f_val

        # Детектор соударений в центре
        phi_c = phi[mid_idx]
        if not in_coll and phi_c < -1.0:
            in_coll = True
            n_bounces += 1
        elif in_coll and phi_c > 1.0:
            in_coll = False

        # Измеряем температуру вакуума вдали от кинков (узлы 40..140) во второй половине симуляции
        if use_thermostat and step > n_steps // 2 and step % 40 == 0:
            sq_sum = 0.0
            for i in range(40, 140):
                sq_sum += pi_f[i] * pi_f[i]
            temp_vac_accum += (sq_sum / 100.0) * l_corr
            temp_vac_count += 1

    e_final = compute_total_energy(phi, pi_f, eta, dx)
    rel_e_drift = abs(e_final - e_init) / (e_init + 1e-12)
    t_vac_meas = (temp_vac_accum / temp_vac_count) if temp_vac_count > 0 else 0.0

    # Строгий асимптотический критерий разлёта на большом ящике (core_window = 10.0 единиц от центра!)
    core_window = int(10.0 / dx)
    core_grad = 0.0
    outer_grad = 0.0
    for i in range(1, N - 1):
        g = 0.5 * ((phi[i + 1] - phi[i - 1]) / (2.0 * dx)) ** 2
        if abs(i - mid_idx) <= core_window:
            core_grad += g * dx
        else:
            outer_grad += g * dx

    escaped = 1 if (outer_grad > 2.5 * core_grad and outer_grad > 4.0) else 0
    return escaped, n_bounces, rel_e_drift, t_vac_meas


@njit(parallel=True)
def run_parallel_exact_baoab(v_in, eta, temp_eff, gamma_damp, L, N, dt, n_steps, seeds_arr, x0_half_sep=10.0):
    n_mc = len(seeds_arr)
    esc = np.empty(n_mc, dtype=np.int32)
    bnc = np.empty(n_mc, dtype=np.int32)
    drf = np.empty(n_mc, dtype=np.float64)
    tv  = np.empty(n_mc, dtype=np.float64)
    g_eff = gamma_damp if temp_eff > 0.0 else 0.0

    for k in prange(n_mc):
        e_k, b_k, d_k, t_k = run_exact_baoab_collision(
            v_in, eta, temp_eff, g_eff, L, N, dt, n_steps, seeds_arr[k], x0_half_sep, 0.10
        )
        esc[k] = e_k
        bnc[k] = b_k
        drf[k] = d_k
        tv[k]  = t_k
    return esc, bnc, drf, tv


# =====================================================================
# 3. ЗАПУСК СУДЕБНОГО АУДИТА
# =====================================================================

def run_forensic_audit():
    print("=" * 88)
    print("FORENSIC AUDIT: EXACT BOGOMOLNY DSG KINK + REFLECTION-FREE L=160 + BAOAB THERMOSTAT")
    print("=" * 88)
    t0_all = time.time()

    # 1. Точный спектральный анализ оператора устойчивости H_stab для разных eta
    print("\n--- Step 1: Exact Spectral Analysis of H_stab = -d^2/dx^2 + V''(phi_K_exact(x)) ---")
    eta_candidates = [0.0, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50]
    spec_table = []
    for e_val in eta_candidates:
        sp = analyze_exact_kink_spectrum(e_val)
        spec_table.append(sp)
        w_str = f"{sp['omega_shape_exact']:.4f} (w/m={sp['wobble_ratio_omega_over_m']:.3f})" if sp['has_discrete_wobble_mode'] else "NONE (no bound shape mode!)"
        print(f"  [eta = {e_val:4.2f}] M_kink = {sp['M_kink_exact']:7.4f} | m_eff = {sp['m_eff_continuum']:.4f} | "
              f"Residual = {sp['static_PDE_residual']:.1e} | Wobble mode: {w_str}")

    # Прогрев JIT
    _ = run_parallel_exact_baoab(0.20, 0.75, 0.0, 0.0, 160.0, 1600, 0.025, 20, np.array([1], dtype=np.uint64), 10.0)

    # 2. Точный T=0 скан скоростей на ящике L=160, N=1600, t_max=140 (без эха от стенок!)
    # Проверяем eta = 0.35, 0.75, 1.50 чтобы увидеть истинные резонансные окна точных кинков!
    print("\n--- Step 2: Reflection-Free T=0 Velocity Scans (L=160, N=1600, t_max=140) ---")
    v_grid = np.linspace(0.06, 0.36, 61)
    scans_t0 = {}
    chosen_eta = 0.75
    best_win_v = None
    best_bion_v = None

    for eta_test in [0.35, 0.75, 1.50]:
        t_s = time.time()
        v_list = []
        windows_found = []
        bions_found = []
        max_drift = 0.0
        v_cr_found = None

        for v_c in v_grid:
            esc, bnc, drf, _ = run_parallel_exact_baoab(
                float(v_c), eta_test, 0.0, 0.0, 160.0, 1600, 0.025, 5600, np.array([42], dtype=np.uint64), 10.0
            )
            e_i, b_i, d_i = int(esc[0]), int(bnc[0]), float(drf[0])
            max_drift = max(max_drift, d_i)
            v_list.append({"v": round(float(v_c), 4), "esc": e_i, "bounces": b_i})

        # Ищем истинный v_cr (самая малая скорость, выше которой всегда 1-bounce escape)
        for idx in range(len(v_list) - 1, -1, -1):
            if v_list[idx]["esc"] == 0:
                if idx + 1 < len(v_list):
                    v_cr_found = v_list[idx + 1]["v"]
                break
        if v_cr_found is None:
            v_cr_found = 0.06

        for row in v_list:
            if row["v"] < v_cr_found:
                if row["esc"] == 1 and row["bounces"] >= 2:
                    windows_found.append((row["v"], row["bounces"]))
                elif row["esc"] == 0 and row["bounces"] >= 2:
                    bions_found.append((row["v"], row["bounces"]))

        scans_t0[str(eta_test)] = {
            "v_cr_exact": v_cr_found,
            "max_energy_drift_T0": round(max_drift, 6),
            "n_windows_found": len(windows_found),
            "windows_v_and_bounces": windows_found,
            "n_bion_points": len(bions_found),
            "scan": v_list
        }
        print(f"  [eta = {eta_test:4.2f}] ({time.time()-t_s:4.1f}s) | v_cr = {v_cr_found:.3f} | "
              f"Max dE/E0 = {max_drift:.2e} | True Multi-Bounce Windows: {windows_found[:8]}")

        if len(windows_found) > 0 and best_win_v is None:
            chosen_eta = eta_test
            best_win_v = windows_found[0][0]
            # Выбираем ближайший захваченный бион к окну
            nearest_b = min(bions_found, key=lambda x: abs(x[0] - best_win_v))[0] if bions_found else (v_cr_found - 0.015)
            best_bion_v = nearest_b

    # 3. Если нашлись истинные окна, проверяем на них BAOAB-термостат (N_MC = 48)
    baoab_audit = {}
    if best_win_v is not None:
        print(f"\n--- Step 3: Exact BAOAB Langevin Verification at eta = {chosen_eta} "
              f"(True Window v={best_win_v}, True Bion v={best_bion_v}, N_MC=48) ---")
        rng = np.random.default_rng(20261216)
        temps_audit = [0.0, 0.0005, 0.002, 0.01, 0.03, 0.06]
        n_mc_a = 48
        rows_a = []
        for t_a in temps_audit:
            t_st = time.time()
            seeds_w = rng.integers(1, 10**12, size=n_mc_a, dtype=np.uint64)
            seeds_b = rng.integers(1, 10**12, size=n_mc_a, dtype=np.uint64)
            ew, _, _, tv_w = run_parallel_exact_baoab(best_win_v, chosen_eta, t_a, 0.002, 160.0, 1600, 0.025, 5600, seeds_w, 10.0)
            eb, _, _, tv_b = run_parallel_exact_baoab(best_bion_v, chosen_eta, t_a, 0.002, 160.0, 1600, 0.025, 5600, seeds_b, 10.0)
            pw = float(np.mean(ew))
            pb = float(np.mean(eb))
            t_meas = float(np.mean(tv_w)) if t_a > 0 else 0.0
            rows_a.append({
                "T_eff": t_a,
                "T_vac_measured_equipartition": round(t_meas, 5),
                "P_true_window_survival": round(pw, 4),
                "P_true_bion_fission": round(pb, 4)
            })
            print(f"  [T_eff = {t_a:6.4f} | T_meas = {t_meas:6.4f}] ({time.time()-t_st:4.1f}s) | "
                  f"True Window Survive = {100*pw:5.1f}% | True Bion Fission = {100*pb:5.1f}%")
        baoab_audit = {
            "eta_tested": chosen_eta,
            "v_window_exact": best_win_v,
            "v_bion_exact": best_bion_v,
            "n_mc": n_mc_a,
            "scan": rows_a
        }

    out = {
        "audit": "Forensic Verification: Exact Bogomolny DSG Kink + Reflection-Free L=160 + BAOAB",
        "total_time_sec": round(time.time() - t0_all, 2),
        "step1_exact_kink_spectrum": spec_table,
        "step2_exact_T0_scans_L160": scans_t0,
        "step3_exact_baoab_verification": baoab_audit
    }
    with open("audit_exact_dsg_kink_baoab_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nForensic audit finished in {time.time()-t0_all:.1f}s. Saved to: audit_exact_dsg_kink_baoab_results.json")


if __name__ == "__main__":
    run_forensic_audit()