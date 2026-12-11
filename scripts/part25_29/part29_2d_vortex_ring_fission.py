#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXIX: (2+1)D Closed Monostring Loop Collapse vs Topological Fission (Derrick's Theorem Test)
=================================================================================================
Moves beyond (1+1)D point-kinks (Parts XXIII-XXIV) to test "ONE -> MANY" fragmentation
in 2D space (140x140 grid) across three models:
  1) Scalar_SG_Loop_2D:              Pure Sine-Gordon closed loop (Derrick collapse test)
  2) Scalar_DSG_Wobble_Loop_2D:      Double Sine-Gordon loop with m=6 azimuthal wobble modulation
  3) Topological_Complex_Vortex_W4:  2D complex scalar field with winding number W = 4
                                     (testing topological fission ONE (W=4) -> FOUR (W=1) vortices)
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
def simulate_2d_scalar_loop(is_dsg, eta, N_grid, L_box, dt, n_steps, m_azim):
    dx = L_box / N_grid
    inv_dx2 = 1.0 / (dx * dx)
    phi = np.zeros((N_grid, N_grid), dtype=np.float64)
    pi_f = np.zeros((N_grid, N_grid), dtype=np.float64)
    
    c0 = 0.5 * L_box
    R0 = 0.24 * L_box
    m_eff = np.sqrt(1.0 + (4.0 * eta if is_dsg else 0.0))
    
    for i in range(N_grid):
        x = i * dx - c0
        for j in range(N_grid):
            y = j * dx - c0
            r = np.sqrt(x * x + y * y) + 1e-12
            theta = np.arctan2(y, x)
            r_mod = R0 * (1.0 + 0.12 * np.cos(m_azim * theta))
            xi = m_eff * (r_mod - r)
            phi[i, j] = 4.0 * np.arctan(np.exp(xi))
            if is_dsg:
                phi[i, j] += 0.35 * np.cos(m_azim * theta) * (np.tanh(xi) / np.cosh(xi))
                
    e_init = 0.0
    for i in range(1, N_grid - 1):
        for j in range(1, N_grid - 1):
            gx = (phi[i + 1, j] - phi[i - 1, j]) / (2.0 * dx)
            gy = (phi[i, j + 1] - phi[i, j - 1]) / (2.0 * dx)
            v_pot = (1.0 - np.cos(phi[i, j])) + (eta * (1.0 - np.cos(2.0 * phi[i, j])) if is_dsg else 0.0)
            e_init += (0.5 * (gx * gx + gy * gy) + v_pot) * dx * dx
            
    gamma_sponge = np.zeros((N_grid, N_grid), dtype=np.float64)
    for i in range(N_grid):
        x = i * dx - c0
        for j in range(N_grid):
            y = j * dx - c0
            r = np.sqrt(x * x + y * y)
            if r > 0.40 * L_box:
                gamma_sponge[i, j] = 1.5 * ((r - 0.40 * L_box) / (0.10 * L_box)) ** 2
                
    for step in range(n_steps):
        for i in range(1, N_grid - 1):
            for j in range(1, N_grid - 1):
                lap = (phi[i + 1, j] + phi[i - 1, j] + phi[i, j + 1] + phi[i, j - 1] - 4.0 * phi[i, j]) * inv_dx2
                dv = np.sin(phi[i, j]) + (2.0 * eta * np.sin(2.0 * phi[i, j]) if is_dsg else 0.0)
                acc = lap - dv - gamma_sponge[i, j] * pi_f[i, j]
                pi_f[i, j] += dt * acc
        for i in range(1, N_grid - 1):
            for j in range(1, N_grid - 1):
                phi[i, j] += dt * pi_f[i, j]
                
    e_final = 0.0
    edens = np.zeros((N_grid, N_grid), dtype=np.float64)
    for i in range(2, N_grid - 2):
        for j in range(2, N_grid - 2):
            gx = (phi[i + 1, j] - phi[i - 1, j]) / (2.0 * dx)
            gy = (phi[i, j + 1] - phi[i, j - 1]) / (2.0 * dx)
            v_pot = (1.0 - np.cos(phi[i, j])) + (eta * (1.0 - np.cos(2.0 * phi[i, j])) if is_dsg else 0.0)
            rho = 0.5 * (pi_f[i, j] ** 2 + gx * gx + gy * gy) + v_pot
            edens[i, j] = rho
            if gamma_sponge[i, j] == 0.0:
                e_final += rho * dx * dx
                
    n_peaks = 0
    for i in range(4, N_grid - 4):
        for j in range(4, N_grid - 4):
            val = edens[i, j]
            if val > 1.5 and gamma_sponge[i, j] == 0.0:
                is_max = True
                for di in range(-3, 4):
                    for dj in range(-3, 4):
                        if (di != 0 or dj != 0) and edens[i + di, j + dj] >= val:
                            is_max = False
                            break
                    if not is_max:
                        break
                if is_max:
                    n_peaks += 1
                    
    retention = e_final / (e_init + 1e-12)
    return float(e_init), float(e_final), float(retention), int(n_peaks)


@njit
def simulate_2d_topological_vortex_fission(W_charge, N_grid, L_box, dt, n_steps):
    """
    Эволюция комплексного скалярного поля psi = u + i*v с потенциалом
    V(|psi|) = 0.5 * (|psi|^2 - 1)^2 из одного многозарядного состояния W = 4
    с малым возмущением симметрии.
    """
    dx = L_box / N_grid
    inv_dx2 = 1.0 / (dx * dx)
    u = np.zeros((N_grid, N_grid), dtype=np.float64)
    v = np.zeros((N_grid, N_grid), dtype=np.float64)
    
    c0 = 0.5 * L_box
    for i in range(N_grid):
        x = i * dx - c0
        for j in range(N_grid):
            y = j * dx - c0
            r = np.sqrt(x * x + y * y) + 1e-12
            theta = np.arctan2(y, x)
            # Единое широкое ядро с топологическим зарядом W_charge = 4 + малое возмущение симметрии m=4
            amp = np.tanh((r / 2.2) ** W_charge)
            u[i, j] = amp * np.cos(W_charge * theta) + 0.08 * np.exp(-r * r / 6.0)
            v[i, j] = amp * np.sin(W_charge * theta)
            
    u_new = u.copy()
    v_new = v.copy()
    
    for step in range(n_steps):
        for i in range(1, N_grid - 1):
            for j in range(1, N_grid - 1):
                lap_u = (u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]) * inv_dx2
                lap_v = (v[i + 1, j] + v[i - 1, j] + v[i, j + 1] + v[i, j - 1] - 4.0 * v[i, j]) * inv_dx2
                norm_sq = u[i, j] * u[i, j] + v[i, j] * v[i, j]
                u_new[i, j] = u[i, j] + dt * (lap_u - (norm_sq - 1.0) * u[i, j])
                v_new[i, j] = v[i, j] + dt * (lap_v - (norm_sq - 1.0) * v[i, j])
        for i in range(1, N_grid - 1):
            for j in range(1, N_grid - 1):
                u[i, j] = u_new[i, j]
                v[i, j] = v_new[i, j]
                
    # Детектируем ядра отдельных топологических вихрей (локальные минимумы |psi|^2 < 0.20)
    amp_sq = u * u + v * v
    n_vortex_cores = 0
    dist_sum = 0.0
    for i in range(4, N_grid - 4):
        for j in range(4, N_grid - 4):
            val = amp_sq[i, j]
            if val < 0.20:
                is_min = True
                for di in range(-3, 4):
                    for dj in range(-3, 4):
                        if (di != 0 or dj != 0) and amp_sq[i + di, j + dj] <= val:
                            is_min = False
                            break
                    if not is_min:
                        break
                if is_min:
                    n_vortex_cores += 1
                    rx = i * dx - c0
                    ry = j * dx - c0
                    dist_sum += np.sqrt(rx * rx + ry * ry)
                    
    mean_sep = float(dist_sum / n_vortex_cores) if n_vortex_cores > 0 else 0.0
    return int(n_vortex_cores), mean_sep


def run_part29_experiment():
    print("=" * 78)
    print("PART XXIX: (2+1)D CLOSED MONOSTRING LOOP COLLAPSE VS TOPOLOGICAL FISSION")
    print(f"Numba JIT enabled: {HAS_NUMBA} | Testing Derrick's theorem & ONE -> MANY in 2D")
    print("=" * 78)
    
    N_grid = 140
    L_box = 42.0
    dt_scalar = 0.035
    
    t0_all = time.time()
    
    # 1. Чистый 2D Sine-Gordon (t = 56.0)
    t0 = time.time()
    e0_sg, ef_sg, ret_sg, peaks_sg = simulate_2d_scalar_loop(
        is_dsg=False, eta=0.0, N_grid=N_grid, L_box=L_box,
        dt=dt_scalar, n_steps=1600, m_azim=6
    )
    print(f"[1. Scalar_SG_Loop_2D (t=56)        ] ({time.time()-t0:4.1f}s) | "
          f"Energy retained: {100*ret_sg:5.1f}% | Surviving 2D peaks: {peaks_sg}")
          
    # 2A. Неинтегрируемый 2D Double Sine-Gordon (t = 56.0 — фаза транзиентного осциллона)
    t0 = time.time()
    e0_dsg, ef_dsg, ret_dsg, peaks_dsg = simulate_2d_scalar_loop(
        is_dsg=True, eta=0.35, N_grid=N_grid, L_box=L_box,
        dt=dt_scalar, n_steps=1600, m_azim=6
    )
    print(f"[2A. Scalar_DSG_Wobble_Loop (t=56)  ] ({time.time()-t0:4.1f}s) | "
          f"Energy retained: {100*ret_dsg:5.1f}% | Surviving 2D peaks: {peaks_dsg}")

    # 2B. Неинтегрируемый 2D Double Sine-Gordon на позднем времени (t = 98.0 — проверка распада осциллона)
    t0 = time.time()
    _, ef_dsg_late, ret_dsg_late, peaks_dsg_late = simulate_2d_scalar_loop(
        is_dsg=True, eta=0.35, N_grid=N_grid, L_box=L_box,
        dt=dt_scalar, n_steps=2800, m_azim=6
    )
    print(f"[2B. Scalar_DSG_Wobble_Loop (t=98)  ] ({time.time()-t0:4.1f}s) | "
          f"Energy retained: {100*ret_dsg_late:5.1f}% | Surviving 2D peaks: {peaks_dsg_late}")
          
    # 3. Топологический комплексный вихрь W = 4 -> 4 x (W = 1)
    t0 = time.time()
    n_cores, mean_r = simulate_2d_topological_vortex_fission(
        W_charge=4, N_grid=120, L_box=24.0, dt=0.02, n_steps=1800
    )
    print(f"[3. Topological_Vortex_W4_2D        ] ({time.time()-t0:4.1f}s) | "
          f"Initial 1 core (W=4) -> Fissioned into: {n_cores} stable cores (mean R = {mean_r:.2f})")

    out = {
        "experiment": "Part XXIX: (2+1)D Closed Loop Derrick Collapse vs Topological Fission",
        "grid_size": N_grid,
        "total_time_sec": time.time() - t0_all,
        "results": {
            "Scalar_SG_Loop_2D_t56": {
                "initial_energy": e0_sg,
                "final_energy": ef_sg,
                "energy_retention_ratio": ret_sg,
                "surviving_2d_soliton_peaks": peaks_sg,
                "derrick_collapse_occurred": bool(peaks_sg <= 1 and ret_sg < 0.25)
            },
            "Scalar_DSG_Wobble_Loop_2D_t56": {
                "initial_energy": e0_dsg,
                "final_energy": ef_dsg,
                "energy_retention_ratio": ret_dsg,
                "surviving_2d_soliton_peaks": peaks_dsg
            },
            "Scalar_DSG_Wobble_Loop_2D_t98_late": {
                "initial_energy": e0_dsg,
                "final_energy": ef_dsg_late,
                "energy_retention_ratio": ret_dsg_late,
                "surviving_2d_soliton_peaks": peaks_dsg_late,
                "derrick_collapse_occurred": bool(peaks_dsg_late == 0 and ret_dsg_late < 0.10)
            },
            "Topological_Complex_Vortex_W4_2D": {
                "initial_topological_charge_W": 4,
                "initial_cores": 1,
                "final_elementary_vortex_cores": n_cores,
                "mean_equilibrium_radius": mean_r,
                "clean_topological_fission_ONE_to_MANY": bool(n_cores == 4)
            }
        }
    }
    with open("part29_2d_vortex_fission_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved detailed JSON report to: part29_2d_vortex_fission_results.json")

if __name__ == "__main__":
    run_part29_experiment()