#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXV: Weyl-Paired & Diophantine Null Model Test for E6 Anomalies
====================================================================
Tests whether the surviving E6 signals from Part VI (Memory Time tau ~ 237)
and Part VIII (Monotonic IPR gradient rho = 1.0, diffusive alpha ~ 0.30)
are genuine E6 algebraic/number-theoretic effects or consequences of
the 3-fold Weyl frequency pairing (m_i + m_{r+1-i} = h => T^3 subset T^6).
"""

import time
import json
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, mannwhitneyu
from scipy.linalg import eigh

# Попытка подключить Numba для ускорения на всех ядрах Core i5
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
# 1. ГЕНЕРАЦИЯ ЧАСТОТНЫХ АНСАМБЛЕЙ
# =====================================================================

def get_e6_frequencies():
    """Частоты Коксетера для E6 (r=6, h=12, m=[1, 4, 5, 7, 8, 11])."""
    m = np.array([1, 4, 5, 7, 8, 11], dtype=np.float64)
    h = 12.0
    # Инволюция Вейля: sin(pi * m_i / h) даёт ровно 3 уникальные частоты
    return np.sin(np.pi * m / h)

def get_null_6d_random(rng):
    """Старая нулевая модель: 6 независимых случайных частот (dim = 6)."""
    return rng.uniform(0.15, 0.98, size=6)

def get_null_3d_weyl_paired(rng):
    """Новая нулевая модель №1: 3 случайные частоты со спариванием Вейля (dim = 3)."""
    w3 = rng.uniform(0.15, 0.98, size=3)
    return np.array([w3[0], w3[1], w3[2], w3[2], w3[1], w3[0]], dtype=np.float64)

def get_null_3d_golden_kam(rng):
    """Новая нулевая модель №2: 3 максимально иррациональные (КАМ) частоты + спаривание Вейля."""
    phi = (np.sqrt(5.0) - 1.0) / 2.0  # Золотое сечение ~ 0.6180339887
    base = rng.uniform(0.2, 0.4)
    w3 = np.mod(np.array([base, base * phi, base * (phi ** 2)]) * 1.73205, 0.85) + 0.12
    return np.array([w3[0], w3[1], w3[2], w3[2], w3[1], w3[0]], dtype=np.float64)


# =====================================================================
# 2. ДИНАМИКА НА ТОРЕ T^6 И КОРРЕЛЯЦИОННАЯ РАЗМЕРНОСТЬ D_corr
# =====================================================================

@njit
def evolve_torus_orbit(omegas, kappa, n_steps, warmup, seed_init):
    """Эволюция связанного отображения на T^6 в строгом float64."""
    np.random.seed(seed_init)
    theta = np.random.uniform(0.0, 2.0 * np.pi, 6)
    
    # Прогрев для выхода на аттрактор
    for _ in range(warmup):
        sin_sum = np.zeros(6, dtype=np.float64)
        for i in range(6):
            s = 0.0
            for j in range(6):
                if i != j:
                    s += np.sin(theta[j] - theta[i])
            sin_sum[i] = s / 6.0
        theta = (theta + omegas + kappa * sin_sum) % (2.0 * np.pi)
        
    traj = np.empty((n_steps, 6), dtype=np.float64)
    for t in range(n_steps):
        sin_sum = np.zeros(6, dtype=np.float64)
        for i in range(6):
            s = 0.0
            for j in range(6):
                if i != j:
                    s += np.sin(theta[j] - theta[i])
            sin_sum[i] = s / 6.0
        theta = (theta + omegas + kappa * sin_sum) % (2.0 * np.pi)
        traj[t] = theta
    return traj

def torus_distance_matrix(X):
    """Евклидова метрика на плоском торе T^6 с учётом периодичности 2*pi."""
    n = X.shape[0]
    dist_sq = np.zeros((n, n), dtype=np.float64)
    for d in range(X.shape[1]):
        diff = np.abs(X[:, d:d+1] - X[:, d:d+1].T)
        diff = np.minimum(diff, 2.0 * np.pi - diff)
        dist_sq += diff ** 2
    return np.sqrt(dist_sq)

def compute_d_corr(traj, n_sample=1200):
    """Оценка корреляционной размерности Грассбергера-Прокаччиа D_corr."""
    if len(traj) > n_sample:
        idx = np.linspace(0, len(traj) - 1, n_sample, dtype=int)
        sub = traj[idx]
    else:
        sub = traj
    D = torus_distance_matrix(sub)
    dists = D[np.triu_indices(len(sub), k=1)]
    dists = dists[dists > 1e-9]
    
    r_min, r_max = np.percentile(dists, 5), np.percentile(dists, 45)
    r_vals = np.logspace(np.log10(r_min), np.log10(r_max), 20)
    c_vals = np.array([np.mean(dists < r) for r in r_vals])
    
    valid = c_vals > 0
    slope, _ = np.polyfit(np.log(r_vals[valid]), np.log(c_vals[valid]), 1)
    return float(slope)


# =====================================================================
# 3. ТЕСТ ФРАГМЕНТАЦИИ И ВРЕМЕНИ ПАМЯТИ (Part VI: tau_mem)
# =====================================================================

@njit
def simulate_fragmentation_cloud(theta_break, omegas, kappa_daughter, n_daughters, t_max, sigma_init, noise_amp):
    """
    В момент распада рождается облако из n_daughters дочерних струн
    вблизи точки аттрактора theta_break (или вдоль родительского подтора)
    и эволюционирует с малым шумом/связью.
    """
    clouds = np.empty((t_max, n_daughters, 6), dtype=np.float64)
    
    # Инициализация дочерних струн со случайной перестановкой/возмущением частот вокруг родительских
    curr = np.empty((n_daughters, 6), dtype=np.float64)
    daughter_omegas = np.empty((n_daughters, 6), dtype=np.float64)
    
    for k in range(n_daughters):
        for d in range(6):
            curr[k, d] = (theta_break[d] + np.random.normal(0.0, sigma_init)) % (2.0 * np.pi)
            # Дочерние струны наследуют частоты с малым расщеплением (дефазировка)
            daughter_omegas[k, d] = omegas[d] + np.random.normal(0.0, noise_amp)
            
    for t in range(t_max):
        clouds[t] = curr
        for k in range(n_daughters):
            sin_sum = np.zeros(6, dtype=np.float64)
            for i in range(6):
                s = 0.0
                for j in range(6):
                    if i != j:
                        s += np.sin(curr[k, j] - curr[k, i])
                sin_sum[i] = s / 6.0
            for d in range(6):
                curr[k, d] = (curr[k, d] + daughter_omegas[k, d] + kappa_daughter * sin_sum[d]) % (2.0 * np.pi)
                
    return clouds

def compute_cloud_entropy_curve(clouds, n_bins=8):
    """
    Вычисляет кривую энтропии Шеннона H(t) облака дочерних струн на T^6
    (через сумму маргинальных и парных энтропий разбиений).
    """
    t_max, n_daughters, dim = clouds.shape
    h_curve = np.zeros(t_max, dtype=np.float64)
    edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    
    # Считаем 2D-энтропию по кросс-парам (i, 5-i), чувствительным к спариванию Вейля!
    pairs = [(0, 5), (1, 4), (2, 3)]
    for t in range(t_max):
        h_t = 0.0
        for (i, j) in pairs:
            H2d, _, _ = np.histogram2d(clouds[t, :, i], clouds[t, :, j], bins=[edges, edges])
            p = H2d.ravel() / float(n_daughters)
            p = p[p > 0]
            h_t -= np.sum(p * np.log(p))
        h_curve[t] = h_t / len(pairs)
    return h_curve

def measure_memory_time(traj, omegas, t_max=500, n_daughters=300, sigma_init=0.05, noise_amp=0.008):
    """
    Измеряет характерное время памяти tau (число шагов до достижения 90%
    от асимптотической энтропии равномерного 6D-облака).
    """
    theta_break = traj[-1]
    clouds = simulate_fragmentation_cloud(
        theta_break, omegas, kappa_daughter=0.02,
        n_daughters=n_daughters, t_max=t_max,
        sigma_init=sigma_init, noise_amp=noise_amp
    )
    h_curve = compute_cloud_entropy_curve(clouds, n_bins=8)
    
    # Теоретический потолок для 8x8 бинов с N=300 точками (~3.78 нат)
    h_sat = 3.55
    below = np.where(h_curve < 0.90 * h_sat)[0]
    if len(below) == len(h_curve):
        tau = float(t_max)
    elif len(below) == 0:
        tau = 0.0
    else:
        # Первое время выхода за порог 90% насыщения
        above = np.where(h_curve >= 0.90 * h_sat)[0]
        tau = float(above[0]) if len(above) > 0 else float(t_max)
    return tau, h_curve


# =====================================================================
# 4. ГРАФ ОРБИТЫ, ГРАДИЕНТ IPR И ДИФФУЗИЯ ПАКЕТА (Part VIII)
# =====================================================================

def analyze_orbit_graph_laplacian(traj, n_nodes=600, k_nn=10):
    """
    Строит граф k-ближайших соседей орбиты на T^6, диагонализует
    нормализованный Лапласиан и считает:
      1) Спирменовский градиент IPR по спектральным бинам (rho_IPR)
      2) Показатель расплывания волнового пакета в high-lambda секторе (alpha_diff)
    """
    idx = np.linspace(0, len(traj) - 1, n_nodes, dtype=int)
    pts = traj[idx]
    dist_mat = torus_distance_matrix(pts)
    
    # Матрица смежности k-NN графа (симметризованная)
    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_nodes):
        row = dist_mat[i].copy()
        row[i] = np.inf
        nbrs = np.argpartition(row, k_nn)[:k_nn]
        A[i, nbrs] = 1.0
        A[nbrs, i] = 1.0
        
    deg = np.sum(A, axis=1)
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L_norm = np.eye(n_nodes) - (deg_inv_sqrt[:, None] * A * deg_inv_sqrt[None, :])
    
    evals, evecs = eigh(L_norm)
    
    # 1. IPR = sum_i |psi_k(i)|^4
    ipr = np.sum(evecs ** 4, axis=0)
    
    # Разбиваем спектр (кроме нулевой моды) на 10 спектральных бинов
    n_bins = 10
    valid_evals = evals[1:]
    valid_ipr = ipr[1:]
    bins = np.array_split(np.arange(len(valid_evals)), n_bins)
    
    bin_lam = np.array([np.mean(valid_evals[b]) for b in bins])
    bin_ipr = np.array([np.mean(valid_ipr[b]) for b in bins])
    rho_ipr, _ = spearmanr(bin_lam, bin_ipr)
    
    # 2. Диффузионное расплывание пакета в high-lambda секторе (верхние 20% мод)
    high_cut = int(0.80 * n_nodes)
    V_high = evecs[:, high_cut:]
    E_high = evals[high_cut:]
    
    # Стартовый узел с максимальным весом в high-lambda секторе
    weights = np.sum(V_high ** 2, axis=1)
    start_node = int(np.argmax(weights))
    
    # Проекция начального состояния |start_node> на high-lambda подпространство
    c0 = V_high[start_node, :].copy()
    c0 /= np.linalg.norm(c0)
    
    # Кратчайшие расстояния на графе от start_node (BFS через степени смежности)
    graph_dist = np.full(n_nodes, np.inf)
    graph_dist[start_node] = 0.0
    frontier = [start_node]
    d_step = 0
    while frontier:
        next_f = []
        d_step += 1
        for u in frontier:
            nbrs = np.where(A[u] > 0)[0]
            for v in nbrs:
                if graph_dist[v] == np.inf:
                    graph_dist[v] = float(d_step)
                    next_f.append(v)
        frontier = next_f
    graph_dist = np.where(np.isinf(graph_dist), np.nanmax(graph_dist[np.isfinite(graph_dist)]), graph_dist)
    
    t_grid = np.logspace(0.0, 1.8, 18)
    r_msd = np.zeros(len(t_grid), dtype=np.float64)
    for idx_t, t_val in enumerate(t_grid):
        phase = np.exp(-1j * E_high * t_val)
        psi_t = V_high @ (c0 * phase)
        prob = np.abs(psi_t) ** 2
        prob /= np.sum(prob)
        r_msd[idx_t] = np.sqrt(np.sum(prob * (graph_dist ** 2)))
        
    # Фит показателя alpha: R(t) ~ t^alpha на переходном участке
    fit_mask = (t_grid >= 1.5) & (t_grid <= 25.0) & (r_msd > 1e-6)
    alpha_diff, _ = np.polyfit(np.log(t_grid[fit_mask]), np.log(r_msd[fit_mask]), 1)
    
    return float(rho_ipr), float(alpha_diff)


# =====================================================================
# 5. ГЛАВНЫЙ ЦИКЛ ЭКСПЕРИМЕНТА PART XXV
# =====================================================================

def run_experiment(n_trials=24, kappa=0.015):
    print("=" * 74)
    print("PART XXV: WEYL-PAIRED & DIOPHANTINE NULL MODEL TEST FOR E6 ANOMALIES")
    print(f"Numba JIT acceleration enabled: {HAS_NUMBA}")
    print(f"Trials per ensemble: {n_trials} | Coupling kappa = {kappa}")
    print("=" * 74)
    
    rng = np.random.default_rng(20261210)
    ensembles = {
        "E6_Coxeter":           lambda r: get_e6_frequencies(),
        "Null_6D_Random":       lambda r: get_null_6d_random(r),
        "Null_3D_Weyl_Paired":  lambda r: get_null_3d_weyl_paired(r),
        "Null_3D_Golden_KAM":   lambda r: get_null_3d_golden_kam(r),
    }
    
    results = {}
    t0_all = time.time()
    
    for name, freq_fn in ensembles.items():
        t0 = time.time()
        d_corr_list = []
        tau_list = []
        rho_ipr_list = []
        alpha_list = []
        
        for trial in range(n_trials):
            omegas = freq_fn(rng)
            seed_init = int(rng.integers(1, 10_000_000))
            
            traj = evolve_torus_orbit(omegas, kappa=kappa, n_steps=2500, warmup=500, seed_init=seed_init)
            
            d_c = compute_d_corr(traj, n_sample=800)
            tau, _ = measure_memory_time(traj, omegas, t_max=500, n_daughters=300)
            rho_ipr, alpha_d = analyze_orbit_graph_laplacian(traj, n_nodes=500, k_nn=10)
            
            d_corr_list.append(d_c)
            tau_list.append(tau)
            rho_ipr_list.append(rho_ipr)
            alpha_list.append(alpha_d)
            
        elapsed = time.time() - t0
        results[name] = {
            "D_corr": d_corr_list,
            "tau_mem": tau_list,
            "rho_IPR": rho_ipr_list,
            "alpha_diff": alpha_list,
        }
        print(f"[{name:20s}] done in {elapsed:5.1f}s | "
              f"D_corr = {np.mean(d_corr_list):.2f}±{np.std(d_corr_list):.2f} | "
              f"tau = {np.mean(tau_list):5.1f}±{np.std(tau_list):4.1f} | "
              f"rho_IPR = {np.mean(rho_ipr_list):+.2f}±{np.std(rho_ipr_list):.2f} | "
              f"alpha = {np.mean(alpha_list):.2f}±{np.std(alpha_list):.2f}")

    print("\n" + "=" * 74)
    print("STATISTICAL HYPOTHESIS TESTS (Mann-Whitney U two-sided p-values vs E6)")
    print("=" * 74)
    e6_res = results["E6_Coxeter"]
    
    summary_stats = {}
    for control_name in ["Null_6D_Random", "Null_3D_Weyl_Paired", "Null_3D_Golden_KAM"]:
        ctrl_res = results[control_name]
        summary_stats[control_name] = {}
        print(f"\n--- E6_Coxeter vs {control_name} ---")
        for metric in ["D_corr", "tau_mem", "rho_IPR", "alpha_diff"]:
            u_stat, p_val = mannwhitneyu(e6_res[metric], ctrl_res[metric], alternative='two-sided')
            e6_m, e6_s = np.mean(e6_res[metric]), np.std(e6_res[metric])
            ct_m, ct_s = np.mean(ctrl_res[metric]), np.std(ctrl_res[metric])
            verdict = "SIGNIFICANT (p < 0.01)" if p_val < 0.01 else "NO DIFFERENCE (H0 holds)"
            summary_stats[control_name][metric] = {"p_value": float(p_val), "verdict": verdict}
            print(f"  {metric:10s}: E6={e6_m:6.2f}±{e6_s:4.2f} vs Ctrl={ct_m:6.2f}±{ct_s:4.2f} "
                  f"| p = {p_val:.4e} -> {verdict}")

    out_data = {
        "experiment": "Part XXV: Weyl-Paired & Diophantine Null Model Test",
        "kappa": kappa,
        "n_trials": n_trials,
        "total_time_sec": time.time() - t0_all,
        "raw_means": {
            k: {m: {"mean": float(np.mean(v[m])), "std": float(np.std(v[m]))} for m in v}
            for k, v in results.items()
        },
        "hypothesis_tests_vs_E6": summary_stats
    }
    
    with open("part25_weyl_null_results.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    print("\nSaved detailed JSON report to: part25_weyl_null_results.json")

if __name__ == "__main__":
    run_experiment(n_trials=24, kappa=0.015)