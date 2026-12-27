#!/usr/bin/env python3
"""
Part XLI-B: Dissecting the Super-2DOF (R = 2.1-2.5) phi^6 Cavity Effect
=======================================================================
Tests three sharp Popperian hypotheses for WHY the 11 trapped cavity modes (1 < omega < 2)
in phi^6 produce R_eff = 2.13-2.52 (far above phi^4's sqrt(2) = 1.414!):

  [Test 1] Mode-by-Mode Cavity Surgery (Win #2, v=0.03295, T=4.7e-7, N_MC=256):
           Compares A (0 modes) vs B1 (only lowest mode omega_1) vs B2 (lowest 2)
           vs B_low5 (lowest 5) vs B_hi6 (upper 6 modes omega_6..11) vs B_all (all 11)!
           -> Separates single-mode resonance from collective trapped-gas pressure!
  [Test 2] Full Cross-Window Velocity Scan across Win #1 (v in [0.0204, 0.0268], 17 pts,
           T=7.9e-7, N_MC=128) for A (1-DOF) vs B (+11 Cavity Modes):
           -> Tests whether cavity radiation pressure SHIFTS the window peak rightward
              (systematic deceleration Delta_v > 0!) vs symmetric multi-mode broadening!
  [Test 3] Initial Cavity-Width Scaling x_0 in {6.0, 9.0, 14.0, 20.0} (N_cav ~ 7 -> 24!)
           at FIXED temperature T=4.7e-7 on Win #2 (with T=0 verification at every x_0!):
           -> In phi^4 broadening is x_0-independent; in phi^6, trapped-gas piston theory
              predicts monotonically stronger window suppression as x_0 grows!

Strict float64 + Numba @njit(parallel=True). Outputs JSON + 3-panel PNG/PDF.
"""

import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy.stats import fisher_exact


# =============================================================================
# 1. Exact phi^6 Stormer-Verlet Core (identical to Part XLI-A)
# =============================================================================

@njit
def xorshift64(st):
    x = st[0]
    x ^= (x << np.uint64(13))
    x ^= (x >> np.uint64(7))
    x ^= (x << np.uint64(17))
    st[0] = x
    return x


@njit
def rand_u01(st):
    return float(np.int64(xorshift64(st) >> np.uint64(11))) * (1.0 / 9007199254740992.0)


@njit
def rand_normal(st):
    u1 = rand_u01(st)
    if u1 < 1e-15:
        u1 = 1e-15
    u2 = rand_u01(st)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@njit
def phi6_force_periodic(phi, dx2_inv, acc):
    nx = phi.shape[0]
    for j in range(nx):
        jm = j - 1 if j > 0 else nx - 1
        jp = j + 1 if j < nx - 1 else 0
        p = phi[j]
        p2 = p * p
        acc[j] = (phi[jp] - 2.0 * p + phi[jm]) * dx2_inv - p * (1.0 - p2) * (1.0 - 3.0 * p2)


@njit
def phi6_observables(phi, pi, x, dx, r_core):
    nx = phi.shape[0]
    e_out = 0.0
    pmid_s = 0.0
    pmid_c = 0
    for j in range(nx):
        jp = j + 1 if j < nx - 1 else 0
        p = phi[j]
        p2 = p * p
        grad = (phi[jp] - p) / dx
        v_pot = 0.5 * p2 * (1.0 - p2) * (1.0 - p2)
        if abs(x[j]) > r_core:
            e_out += (0.5 * pi[j] * pi[j] + 0.5 * grad * grad + v_pot) * dx
        if abs(x[j]) < 4.0:
            pmid_s += abs(p)
            pmid_c += 1
    return e_out, pmid_s / max(1, pmid_c)


@njit
def evolve_verlet(phi, pi, dx, dt, n_steps):
    nx = phi.shape[0]
    dx2_inv = 1.0 / (dx * dx)
    acc = np.empty(nx, dtype=np.float64)
    phi6_force_periodic(phi, dx2_inv, acc)
    hdt = 0.5 * dt
    for _ in range(n_steps):
        for j in range(nx):
            pi[j] += hdt * acc[j]
            phi[j] += dt * pi[j]
        phi6_force_periodic(phi, dx2_inv, acc)
        for j in range(nx):
            pi[j] += hdt * acc[j]


@njit
def init_ak_k(x, x0, v1, v2, phi, pi):
    nx = x.shape[0]
    g1 = 1.0 / math.sqrt(1.0 - v1 * v1)
    g2 = 1.0 / math.sqrt(1.0 - v2 * v2)
    for j in range(nx):
        z1 = g1 * (x[j] + x0)
        z2 = g2 * (x[j] - x0)
        if z1 > 35.0:
            f1 = 0.0; df1 = 0.0
        elif z1 < -35.0:
            f1 = 1.0; df1 = 0.0
        else:
            e1 = math.exp(2.0 * z1); s1 = math.sqrt(1.0 + e1)
            f1 = 1.0 / s1; df1 = -e1 / ((1.0 + e1) * s1)
        if z2 < -35.0:
            f2 = 0.0; df2 = 0.0
        elif z2 > 35.0:
            f2 = 1.0; df2 = 0.0
        else:
            e2 = math.exp(-2.0 * z2); s2 = math.sqrt(1.0 + e2)
            f2 = 1.0 / s2; df2 = e2 / ((1.0 + e2) * s2)
        phi[j] = f1 + f2
        pi[j] = -g1 * v1 * df1 + g2 * v2 * df2


@njit(parallel=True)
def run_ensemble(use_modes, v_in, T_eff, M_kink, x, x0, dx, dt, t_max, r_core, U_sub, om_sub, n_mc, seed):
    nx = x.shape[0]
    nm = om_sub.shape[0]
    n_steps = int(round(t_max / dt))
    inv_sdx = 1.0 / math.sqrt(dx)
    sig_v1 = math.sqrt(T_eff / M_kink) if T_eff > 0.0 else 0.0
    sqrt_T = math.sqrt(T_eff) if T_eff > 0.0 else 0.0

    esc = np.empty(n_mc, dtype=np.int32)
    for tr in prange(n_mc):
        st = np.empty(1, dtype=np.uint64)
        st[0] = np.uint64(seed) + np.uint64(10000019) * np.uint64(tr + 1)
        v1 = max(0.002, v_in + rand_normal(st) * sig_v1)
        v2 = max(0.002, v_in + rand_normal(st) * sig_v1)
        phi = np.empty(nx, dtype=np.float64)
        pi = np.empty(nx, dtype=np.float64)
        init_ak_k(x, x0, v1, v2, phi, pi)

        if use_modes == 1 and nm > 0 and T_eff > 0.0:
            qa = np.empty(nm, dtype=np.float64)
            pa = np.empty(nm, dtype=np.float64)
            for m in range(nm):
                qa[m] = rand_normal(st) * (sqrt_T / om_sub[m]) * inv_sdx
                pa[m] = rand_normal(st) * sqrt_T * inv_sdx
            for j in range(nx):
                dp = 0.0; dv = 0.0
                for m in range(nm):
                    u_jm = U_sub[j, m]
                    dp += qa[m] * u_jm
                    dv += pa[m] * u_jm
                phi[j] += dp
                pi[j] += dv

        evolve_verlet(phi, pi, dx, dt, n_steps)
        eout, pmid = phi6_observables(phi, pi, x, dx, r_core)
        # Note: cavity modes carry total energy ~ nm*T ~ 5e-6 << 0.34, negligible on outer energy
        esc[tr] = 1 if (eout > 0.34 and pmid < 0.28) else 0
    return esc


def get_cavity_modes(x: np.ndarray, x0: float, dx: float):
    nx = x.shape[0]
    phi0 = np.empty(nx, dtype=np.float64)
    pi0 = np.empty(nx, dtype=np.float64)
    init_ak_k(x, x0, 0.0, 0.0, phi0, pi0)
    dx2_inv = 1.0 / (dx * dx)
    p2 = phi0 * phi0
    vpp = 1.0 - 12.0 * p2 + 15.0 * p2 * p2
    M = np.zeros((nx, nx), dtype=np.float64)
    idx = np.arange(nx)
    M[idx, idx] = 2.0 * dx2_inv + vpp
    M[idx, (idx + 1) % nx] = -dx2_inv
    M[idx, (idx - 1) % nx] = -dx2_inv
    ev, U = np.linalg.eigh(M)
    mask = (ev > 0.02) & (ev < 3.98)
    return np.sqrt(ev[mask]), np.ascontiguousarray(U[:, mask])


def main():
    t0 = time.perf_counter()
    os.makedirs("results/part41", exist_ok=True)
    os.makedirs("figures/part41", exist_ok=True)

    M_kink = 0.25
    L = 320.0
    dx = 0.125
    dt = 0.05
    nx = int(round(L / dx))
    x = (np.arange(nx, dtype=np.float64) - 0.5 * nx) * dx
    r_core = 12.0
    dummy_U = np.zeros((nx, 1), dtype=np.float64)
    dummy_om = np.ones(1, dtype=np.float64)

    print("=" * 96)
    print("PART XLI-B: DISSECTING THE phi^6 SUPER-2DOF CAVITY EFFECT (MODE SURGERY, SHIFT & x_0 PISTON)")
    print("=" * 96)

    om9, U9 = get_cavity_modes(x, 9.0, dx)
    print(f"[INIT] x0=9.0 cavity tower: {len(om9)} modes | omega = {[round(float(w), 3) for w in om9]}")

    # -------------------------------------------------------------------------
    # [TEST 1] Mode-by-Mode Cavity Surgery on Win #2 (v=0.03295, T=4.7e-7, N_MC=256)
    # -------------------------------------------------------------------------
    v_w2 = 0.03295
    T_w2 = 4.70e-7
    n_mc1 = 256
    t_max_9 = 1100.0
    print(f"\n[TEST 1] MODE-BY-MODE CAVITY SURGERY (Win #2 v={v_w2}, T={T_w2:.2e}, x0=9.0, N_MC={n_mc1})")
    groups = [
        ("A: 1-DOF (0 modes)", 0, dummy_U, dummy_om),
        ("B1: Only mode 1 (w1=1.04)", 1, np.ascontiguousarray(U9[:, :1]), om9[:1]),
        ("B2: Lowest 2 modes (w1-2)", 1, np.ascontiguousarray(U9[:, :2]), om9[:2]),
        ("B_low5: Lowest 5 (w1-5)", 1, np.ascontiguousarray(U9[:, :5]), om9[:5]),
        ("B_hi6: Upper 6 (w6-11)", 1, np.ascontiguousarray(U9[:, 5:]), om9[5:]),
        ("B_all: All 11 cavity modes", 1, U9, om9),
    ]
    t1_rows = []
    cA_ref = None
    for gi, (lbl, um, Us, os_) in enumerate(groups):
        esc = run_ensemble(um, v_w2, T_w2, M_kink, x, 9.0, dx, dt, t_max_9, r_core, Us, os_, n_mc1, 420000 + gi * 1000)
        c = int(np.sum(esc))
        p = c / n_mc1
        if cA_ref is None:
            cA_ref = c
            p_vs_A = 1.0
        else:
            _, p_vs_A = fisher_exact([[cA_ref, n_mc1 - cA_ref], [c, n_mc1 - c]])
        print(f"  {lbl:<28} | P_esc = {p*100:5.1f}% ({c:3d}/{n_mc1}) | Fisher p vs A = {p_vs_A:.3e}")
        t1_rows.append({"label": lbl, "n_modes": 0 if um == 0 else int(len(os_)), "p_esc": p, "count": c, "p_vs_A": float(p_vs_A)})

    # -------------------------------------------------------------------------
    # [TEST 2] Cross-Window Velocity Scan across Win #1 (Peak Shift vs Broadening!)
    # -------------------------------------------------------------------------
    T_w1 = 7.90e-7
    n_mc2 = 128
    v_scan = np.linspace(0.0204, 0.0268, 17)
    print(f"\n[TEST 2] CROSS-WINDOW VELOCITY SCAN ON WIN #1 (T={T_w1:.2e}, x0=9.0, N_MC={n_mc2}/pt)")
    print(f"  {'v_in':>8} | {'P_A (1-DOF)':>11} | {'P_B (+11 Cav)':>13} | {'Diff B - A':>10}")
    print("  " + "-" * 50)
    pA_scan, pB_scan = [], []
    for vi, vv in enumerate(v_scan):
        eA = run_ensemble(0, float(vv), T_w1, M_kink, x, 9.0, dx, dt, 1200.0, r_core, dummy_U, dummy_om, n_mc2, 430000 + vi * 100)
        eB = run_ensemble(1, float(vv), T_w1, M_kink, x, 9.0, dx, dt, 1200.0, r_core, U9, om9, n_mc2, 440000 + vi * 100)
        pa, pb = float(np.mean(eA)), float(np.mean(eB))
        pA_scan.append(pa); pB_scan.append(pb)
        print(f"  {vv:8.4f} | {pa*100:10.1f}% | {pb*100:12.1f}% | {(pb-pa)*100:+9.1f}%")

    pA_arr = np.array(pA_scan); pB_arr = np.array(pB_scan)
    # Compute centroid (mean velocity of escape profile) & std width of each profile!
    v_mean_A = float(np.sum(v_scan * pA_arr) / max(np.sum(pA_arr), 1e-12))
    v_mean_B = float(np.sum(v_scan * pB_arr) / max(np.sum(pB_arr), 1e-12))
    v_std_A = float(math.sqrt(np.sum(((v_scan - v_mean_A) ** 2) * pA_arr) / max(np.sum(pA_arr), 1e-12)))
    v_std_B = float(math.sqrt(np.sum(((v_scan - v_mean_B) ** 2) * pB_arr) / max(np.sum(pB_arr), 1e-12)))
    dv_shift = v_mean_B - v_mean_A
    area_A = float(np.trapezoid(pA_arr, v_scan))
    area_B = float(np.trapezoid(pB_arr, v_scan))
    print(
        f"  >>> Profile Centroid: A(1-DOF) = {v_mean_A:.5f} (std={v_std_A:.5f}, area={area_A:.5f}) | "
        f"B(+Cavity) = {v_mean_B:.5f} (std={v_std_B:.5f}, area={area_B:.5f})\n"
        f"  >>> NET PEAK SHIFT (B - A): Delta v = {dv_shift:+.5f} ({dv_shift/0.0022*100:+.1f}% of window width!)"
    )

    # -------------------------------------------------------------------------
    # [TEST 3] Initial Cavity-Width Scaling x_0 in {6, 9, 14, 20} (Win #2, T=4.7e-7)!
    # -------------------------------------------------------------------------
    print(f"\n[TEST 3] CAVITY-WIDTH PISTON SCALING x_0 = 6, 9, 14, 20 (Win #2 v={v_w2}, FIXED T={T_w2:.2e}, N_MC=128)")
    x0_list = [6.0, 9.0, 14.0, 20.0]
    t3_rows = []
    for xi, x0_val in enumerate(x0_list):
        om_x, U_x = get_cavity_modes(x, x0_val, dx)
        # Adjust t_max strictly so post-collision evolution time is identical across all x_0!
        t_hit_est = x0_val / v_w2
        t_max_x = float(round(t_hit_est + 830.0))
        # T=0 verification check (must be 100% escape at every x_0!)
        e0_chk = run_ensemble(0, v_w2, 0.0, M_kink, x, x0_val, dx, dt, t_max_x, r_core, dummy_U, dummy_om, 1, 999)
        eA_x = run_ensemble(0, v_w2, T_w2, M_kink, x, x0_val, dx, dt, t_max_x, r_core, dummy_U, dummy_om, 128, 450000 + xi * 1000)
        eB_x = run_ensemble(1, v_w2, T_w2, M_kink, x, x0_val, dx, dt, t_max_x, r_core, U_x, om_x, 128, 460000 + xi * 1000)
        pA_x, pB_x = float(np.mean(eA_x)), float(np.mean(eB_x))
        print(
            f"  x0 = {x0_val:4.1f} (N_cav = {len(om_x):2d} modes, T=0 ok={int(e0_chk[0])}, t_max={t_max_x:6.0f}) | "
            f"A(1-DOF) = {pA_x*100:5.1f}% | B(+Cavity) = {pB_x*100:5.1f}% | Drop = {(pB_x-pA_x)*100:+5.1f}%"
        )
        t3_rows.append({
            "x0": x0_val, "n_cav_modes": int(len(om_x)), "t0_escape": int(e0_chk[0]),
            "t_max": t_max_x, "p_A_1dof": pA_x, "p_B_cavity": pB_x,
        })

    out_json = {
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "test1_mode_surgery": t1_rows,
        "test2_win1_profile": {
            "v_scan": [float(v) for v in v_scan], "pA_1dof": pA_scan, "pB_cavity": pB_scan,
            "v_mean_A": v_mean_A, "v_mean_B": v_mean_B, "dv_shift": dv_shift,
            "v_std_A": v_std_A, "v_std_B": v_std_B, "area_A": area_A, "area_B": area_B,
        },
        "test3_x0_scaling": t3_rows,
    }
    json_path = "results/part41/part41b_cavity_piston_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # -------------------------------------------------------------------------
    # Publication 3-Panel Diagnostic Figure -> figures/part41/
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    fig.suptitle(
        r"Part XLI-B: Mechanism of the $\phi^6$ Cavity Effect — Mode Surgery, Velocity Shift & $x_0$-Piston Scaling",
        fontsize=12.4, fontweight="bold", y=0.98,
    )

    # (a) Test 1: Mode-by-Mode Surgery
    ax = axes[0]
    short_lbls = ["1-DOF\n(0)", "Mode 1\n(1)", "Low 2\n(2)", "Low 5\n(5)", "Up 6\n(6)", "All Cav\n(11)"]
    vals = [r["p_esc"] * 100 for r in t1_rows]
    errs = [100 * math.sqrt(r["p_esc"] * (1 - r["p_esc"]) / n_mc1) for r in t1_rows]
    cols = ["#d62728", "#6baed6", "#4292c6", "#2171b5", "#8856a7", "#084594"]
    ax.bar(np.arange(len(vals)), vals, yerr=errs, capsize=3.5, color=cols, edgecolor="k", width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + errs[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(short_lbls, fontsize=8.5)
    ax.set_ylabel(r"Win #2 Escape Probability (%)")
    ax.set_title(r"(a) Mode-by-Mode Cavity Surgery ($N_{\mathrm{MC}}=256$)")
    ax.set_ylim(0, 72)
    ax.grid(alpha=0.25, axis="y")

    # (b) Test 2: Cross-Window Velocity Profile (Shift vs Broadening!)
    ax = axes[1]
    ax.axvspan(0.0217, 0.0239, color="#2ca02c", alpha=0.14, label=r"$T=0$ Win #1 $[0.0217, 0.0239]$")
    ax.plot(v_scan, pA_arr * 100, "o-", color="#d62728", lw=2.2, ms=5.5, label=rf"A: 1-DOF ($\bar{{v}}={v_mean_A:.4f}$)")
    ax.plot(v_scan, pB_arr * 100, "s-", color="#0055cc", lw=2.4, ms=5.5, label=rf"B: +11 Cavity ($\bar{{v}}={v_mean_B:.4f}$)")
    ax.axvline(v_mean_A, color="#d62728", ls=":", lw=1.4)
    ax.axvline(v_mean_B, color="#0055cc", ls=":", lw=1.4)
    ax.set_xlabel(r"Impact Velocity $v_{\mathrm{in}}$")
    ax.set_ylabel(r"Escape Probability (%)")
    ax.set_title(rf"(b) Win #1 Profile: Shift $\Delta v = {dv_shift:+.5f}$")
    ax.set_ylim(-3, 100)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # (c) Test 3: Initial Cavity-Width x_0 Scaling!
    ax = axes[2]
    xs_p = [r["x0"] for r in t3_rows]
    nc_p = [r["n_cav_modes"] for r in t3_rows]
    pAx = [r["p_A_1dof"] * 100 for r in t3_rows]
    pBx = [r["p_B_cavity"] * 100 for r in t3_rows]
    ax.plot(xs_p, pAx, "o--", color="#d62728", lw=2.1, ms=6.5, label="A: 1-DOF (x0-independent!)")
    ax.plot(xs_p, pBx, "s-", color="#0055cc", lw=2.5, ms=7.0, label="B: +N_cav(x0) Cavity Modes")
    for xv, ncv, pbv in zip(xs_p, nc_p, pBx):
        ax.annotate(f"{ncv} modes", xy=(xv, pbv), xytext=(xv, pbv - 9.0), ha="center", fontsize=8.0, color="#003388", fontweight="bold")
    ax.set_xlabel(r"Initial Half-Separation $x_0$ (Cavity Width $2 x_0$)")
    ax.set_ylabel(r"Win #2 Escape Probability (%) at Fixed $T$")
    ax.set_title(r"(c) Cavity-Gas Piston Scaling vs $x_0$")
    ax.set_ylim(-2, 75)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    png_path = "figures/part41/part41b_phi6_cavity_piston.png"
    pdf_path = "figures/part41/part41b_phi6_cavity_piston.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0:.1f}s | Saved JSON & FIG to results/part41 & figures/part41")


if __name__ == "__main__":
    main()
