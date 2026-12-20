#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
25-Second Causal Ablation on Core i5 (Numba parallel FP64):
Isolates the exact source of the sqrt(2) broadening factor R_true = sigma_eff / sqrt(T/(2M)):
  Ensemble A: Pure CM translational velocity jitter (v1, v2 ~ N(+-v_in, T/M) -> sigma_imp = sqrt(T/2M))
  Ensemble B: Ensemble A + Thermal Poschl-Teller Shape Mode (E_shape = T per kink), ZERO continuum phonons!
  Compared directly against Ensemble C (Full GPU Gibbs Bath from kaggle_t4x2_phi4_dsg_clean_v3.json).
"""
import math
import time
import numpy as np
from numba import njit, prange

M_PHI4 = 2.0 * math.sqrt(2.0) / 3.0
W_SHAPE = math.sqrt(1.5)
NORM_CHI = math.sqrt(1.5 / math.sqrt(2.0))


@njit(inline="always")
def xorshift64(state):
    state ^= (state << np.uint64(13))
    state ^= (state >> np.uint64(7))
    state ^= (state << np.uint64(17))
    return state


@njit(inline="always")
def rand_normal(state):
    state = xorshift64(state)
    u1 = (float(state & np.uint64(0xFFFFFFFFFFFFF)) + 1.0) / float(1 << 52)
    state = xorshift64(state)
    u2 = (float(state & np.uint64(0xFFFFFFFFFFFFF)) + 1.0) / float(1 << 52)
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return z, state


@njit(parallel=True)
def run_ablation_ensemble(v_in, T_eff, include_shape, n_mc, seed_base):
    L = 260.0
    dx = 0.10
    dt = 0.025
    N = 2600
    n_steps = 8800  # t_max = 220.0
    inv_dx2 = 1.0 / (dx * dx)
    inv_rt2 = 1.0 / math.sqrt(2.0)
    x0 = 8.0

    sig_v = math.sqrt(T_eff / M_PHI4) if T_eff > 0.0 else 0.0
    sig_A = math.sqrt(T_eff) / W_SHAPE if (T_eff > 0.0 and include_shape) else 0.0
    sig_dA = math.sqrt(T_eff) if (T_eff > 0.0 and include_shape) else 0.0

    escaped_flags = np.zeros(n_mc, dtype=np.int32)

    for b in prange(n_mc):
        st = np.uint64(seed_base + b * 1000003 + 17)
        for _ in range(5):
            st = xorshift64(st)

        z1, st = rand_normal(st)
        z2, st = rand_normal(st)
        v1 = v_in + sig_v * z1
        v2 = v_in + sig_v * z2  # v2 moves left at -v2 -> CM impact vel = 0.5*(v1 + v2) has var T/(2M)!
        if v1 < 0.01: v1 = 0.01
        if v1 > 0.90: v1 = 0.90
        if v2 < 0.01: v2 = 0.01
        if v2 > 0.90: v2 = 0.90

        A1, dA1, A2, dA2 = 0.0, 0.0, 0.0, 0.0
        if include_shape:
            z, st = rand_normal(st); A1 = sig_A * z
            z, st = rand_normal(st); dA1 = sig_dA * z
            z, st = rand_normal(st); A2 = sig_A * z
            z, st = rand_normal(st); dA2 = sig_dA * z

        gam1 = 1.0 / math.sqrt(1.0 - v1 * v1)
        gam2 = 1.0 / math.sqrt(1.0 - v2 * v2)

        phi = np.empty(N, dtype=np.float64)
        pi = np.empty(N, dtype=np.float64)
        acc = np.empty(N, dtype=np.float64)

        for i in range(N):
            x = -0.5 * L + i * dx
            u1 = gam1 * (x + x0) * inv_rt2
            u2 = gam2 * (x - x0) * inv_rt2
            if u1 > 30.0: u1 = 30.0
            elif u1 < -30.0: u1 = -30.0
            if u2 > 30.0: u2 = 30.0
            elif u2 < -30.0: u2 = -30.0

            th1 = math.tanh(u1); ch1 = math.cosh(u1); s1 = 1.0 / ch1
            th2 = math.tanh(u2); ch2 = math.cosh(u2); s2 = 1.0 / ch2

            p_val = th1 - th2 - 1.0
            q_val = -v1 * gam1 * inv_rt2 * (s1 * s1) - v2 * gam2 * inv_rt2 * (s2 * s2)

            if include_shape:
                chi1 = NORM_CHI * th1 * s1
                dchi1_du = NORM_CHI * s1 * (1.0 - 2.0 * th1 * th1)
                chi2 = NORM_CHI * th2 * s2
                dchi2_du = NORM_CHI * s2 * (1.0 - 2.0 * th2 * th2)
                # Lorentz-boosted shape mode at t=0:
                # phi += A * chi(gam*(x-x_c)), pi += gam*dA*chi - v*gam*A*dchi/dx_r
                p_val += A1 * chi1 + A2 * chi2
                q_val += (gam1 * dA1 * chi1 - v1 * gam1 * inv_rt2 * A1 * dchi1_du)
                q_val += (gam2 * dA2 * chi2 + v2 * gam2 * inv_rt2 * A2 * dchi2_du)

            phi[i] = p_val
            pi[i] = q_val

        # Initial acceleration
        for i in range(N):
            im = i - 1 if i > 0 else N - 1
            ip = i + 1 if i < N - 1 else 0
            p = phi[i]
            acc[i] = (phi[ip] - 2.0 * p + phi[im]) * inv_dx2 - p * (p * p - 1.0)

        half_dt = 0.5 * dt
        for _ in range(n_steps):
            for i in range(N):
                pi[i] += half_dt * acc[i]
                phi[i] += dt * pi[i]
            for i in range(N):
                im = i - 1 if i > 0 else N - 1
                ip = i + 1 if i < N - 1 else 0
                p = phi[i]
                acc[i] = (phi[ip] - 2.0 * p + phi[im]) * inv_dx2 - p * (p * p - 1.0)
            for i in range(N):
                pi[i] += half_dt * acc[i]

        # Exact same phase-immune phi^4 escape classifier as Kaggle v3!
        e_out = 0.0
        mid_sum = 0.0; mid_cnt = 0
        far_sum = 0.0; far_cnt = 0
        for i in range(N):
            x = -0.5 * L + i * dx
            ax = abs(x)
            if ax > 8.0:
                im = i - 1 if i > 0 else N - 1
                ip = i + 1 if i < N - 1 else 0
                dpx = (phi[ip] - phi[im]) / (2.0 * dx)
                vpot = 0.25 * (phi[i] * phi[i] - 1.0) ** 2
                e_out += (0.5 * pi[i] * pi[i] + 0.5 * dpx * dpx + vpot) * dx
            if ax < 5.0:
                mid_sum += phi[i]; mid_cnt += 1
            if ax > 100.0:
                far_sum += phi[i]; far_cnt += 1

        if (e_out > 1.25 * M_PHI4) and (mid_sum / mid_cnt > 0.65) and (far_sum / far_cnt < -0.65):
            escaped_flags[b] = 1

    return escaped_flags


def main():
    t0 = time.time()
    print("=" * 78)
    print("CAUSAL ABLATION: Translational Jitter (T/2M) vs +Shape Mode vs Full Gibbs Bath")
    print("=" * 78)
    # Warm-up JIT
    _ = run_ablation_ensemble(0.1969, 0.0, False, 2, 1)

    # Full GPU Gibbs Bath reference values from kaggle_t4x2_phi4_dsg_clean_v3.json:
    gpu_ref = {
        (0.1969, 1e-5): 0.844, (0.1969, 5e-5): 0.617,
        (0.22545, 1e-5): 0.594, (0.22545, 5e-5): 0.352,
        (0.2040, 1e-5): 0.352, (0.2040, 5e-5): 0.398,
        (0.2100, 1e-5): 0.031, (0.2100, 5e-5): 0.211,
    }
    n_mc = 192
    for Tv in (1e-5, 5e-5):
        print(f"\n--- T_eff = {Tv:.1e} (N_MC = {n_mc}) ---")
        for lbl, vv in [("Win1   (0.1969)", 0.1969), ("Win2  (0.22545)", 0.22545),
                        ("Bion1R (0.2040)", 0.2040), ("Deep   (0.2100)", 0.2100)]:
            fA = run_ablation_ensemble(vv, Tv, False, n_mc, 1000 + int(vv * 1e5) + int(Tv * 1e7))
            fB = run_ablation_ensemble(vv, Tv, True,  n_mc, 5000 + int(vv * 1e5) + int(Tv * 1e7))
            pA = float(np.sum(fA)) / n_mc
            pB = float(np.sum(fB)) / n_mc
            pC = gpu_ref[(vv, Tv)]
            print(f"  {lbl} | A (Trans-only T/2M)={100*pA:5.1f}% | B (+Shape Mode)={100*pB:5.1f}% | C (Full Gibbs GPU)={100*pC:5.1f}%")

    print(f"\nDone in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()