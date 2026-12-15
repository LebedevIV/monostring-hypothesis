#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gold-Standard Publication Figures for Physica D (Paper #1)
==========================================================
Reads the 55,000-trajectory Kaggle Dual-T4 float64 JSON datasets:
  - stageA_exact_eta075_map.json
  - kaggle_zero_drag_wigner_results.json
  - kaggle_zero_drag_2d_and_grid.json
  - kaggle_t4x2_paper1_gold_standard.json
and generates two zero-overlap, journal-grade figures (PNG + vector PDF):
  1) fig1_physica_d_gold_phase_map.png (.pdf)
  2) fig2_physica_d_gold_stochastic_resonance.png (.pdf)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt


def load_j(name):
    with open(name, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_gold_figures():
    d_stageA = load_j("stageA_exact_eta075_map.json")
    d_zd     = load_j("kaggle_zero_drag_wigner_results.json")
    d_2d     = load_j("kaggle_zero_drag_2d_and_grid.json")
    d_damp   = load_j("kaggle_t4x2_paper1_gold_standard.json")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 7.8,
        "figure.titlesize": 13.0,
        "figure.titleweight": "bold"
    })

    os.makedirs("figures/part30", exist_ok=True)

    # =========================================================================
    # FIGURE 1: T=0 FRACTAL WINDOWS, ZERO-DRAG 2D PHASE MAP & WINDOW DECOHERENCE
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.4), dpi=240)
    fig.suptitle(
        "Exact Bogomolny Double Sine-Gordon Scattering (η = 0.75, L = 240, γ = 0 Hamiltonian Phonon Bath)\n"
        "High-Resolution T = 0 Fractal Map, Zero-Drag 2D Phase Diagram & Unconfounded Window Decoherence",
        y=0.98
    )

    # Panel (a): High-Res T=0 Fractal Map (161 velocities, dv = 0.001)
    ax = axes[0, 0]
    scan_a = d_stageA["full_T0_scan"]
    v_a = np.array([r["v"] for r in scan_a])
    e_a = np.array([r["esc"] for r in scan_a])
    b_a = np.array([r["bounces"] for r in scan_a])

    ax.fill_between(v_a, 0, 100.0 * e_a, step="mid", color="#2e7d32", alpha=0.28, label="Deterministic Escape Windows ($P_{\\mathrm{esc}} = 100\\%$)")
    ax.plot(v_a, 100.0 * e_a, drawstyle="steps-mid", color="#1b5e20", lw=1.3)
    ax.axvline(0.217, color="#c62828", linestyle="--", lw=1.6, label="Exact Critical Velocity $v_{\\mathrm{cr}} = 0.217$")

    ax.annotate("2-Bounce\n[0.112, 0.115]", xy=(0.1135, 100), xytext=(0.082, 72),
                arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2), fontsize=7.6, fontweight="bold",
                color="#1b5e20", bbox=dict(boxstyle="round,pad=0.2", fc="#e8f5e9", ec="#2e7d32"))
    ax.annotate("3-Bounce\n[0.136, 0.138]", xy=(0.137, 100), xytext=(0.122, 50),
                arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2), fontsize=7.6, fontweight="bold",
                color="#1b5e20", bbox=dict(boxstyle="round,pad=0.2", fc="#e8f5e9", ec="#2e7d32"))
    ax.annotate("Subkink Band\n[0.168, 0.172]", xy=(0.170, 100), xytext=(0.145, 76),
                arrowprops=dict(arrowstyle="->", color="#0d47a1", lw=1.2), fontsize=7.6, fontweight="bold",
                color="#0d47a1", bbox=dict(boxstyle="round,pad=0.2", fc="#e3f2fd", ec="#1565c0"))

    ax.set_xlabel("Incoming Velocity $v_{\\mathrm{in}}/c$ ($\\Delta v = 0.001$, Reflection-Free $L=240$)", fontweight="bold")
    ax.set_ylabel("Deterministic $T=0$ Escape (%)", fontweight="bold")
    ax.set_xlim(0.080, 0.238)
    ax.set_ylim(-5, 118)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", framealpha=0.94)
    ax.set_title("(a) Exact Bogomolny DSG ($\\eta=0.75$): 22 Fractal Windows at $T=0$")

    # Panel (b): Zero-Drag Dense 2D Phase Diagram Heatmap
    ax = axes[0, 1]
    v_2d = np.array(d_2d["phase_2d"]["v_grid"])
    t_2d = d_2d["phase_2d"]["T_grid"]
    p_mat = np.array([d_2d["phase_2d"]["P_matrix"][str(t)] for t in t_2d])

    im = ax.imshow(100.0 * p_mat, aspect="auto", origin="lower", cmap="inferno", vmin=0, vmax=100,
                   extent=[v_2d[0], v_2d[-1], -0.5, len(t_2d) - 0.5])
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Escape / Fission Probability (%)", fontweight="bold")

    ax.axvline(0.217, color="#00e5ff", linestyle="--", lw=1.5)
    ax.set_yticks(np.arange(len(t_2d)))
    ax.set_yticklabels([f"{t:.0e}" if (0 < t < 0.01) else f"{t}" for t in t_2d])
    ax.set_xlabel("Incoming Velocity $v_{\\mathrm{in}}/c$ (49 velocities, $N_{\\mathrm{MC}}=64$)", fontweight="bold")
    ax.set_ylabel("Phonon Bath Temp. $T_{\\mathrm{eff}}$ ($\\gamma = 0$)", fontweight="bold")
    ax.set_title("(b) Zero-Drag 2D Phase Map $P_{\\mathrm{escape}}(v_{\\mathrm{in}}, T_{\\mathrm{eff}})$: Stochastic Resonance Plumes")

    # Panel (c): Pure Unconfounded Window Decoherence vs. Above-v_cr Control (N_MC = 128)
    ax = axes[1, 0]
    res_zd = d_zd["results"]
    t_zd = res_zd["above_vcr_control_0225"]["T_eff"]
    x_zd = np.arange(len(t_zd))
    t_lbl = ["0.0", "1e-6", "1e-5", "5e-5", "2e-4", "1e-3", "5e-3", "0.02", "0.06"]

    c_curves = [
        ("above_vcr_control_0225", "Above-$v_{\\mathrm{cr}}$ Control ($v=0.225 > 0.217$)", "#212121", "s", "-"),
        ("win_3bounce_01370",      "3-Bounce Window ($v=0.1370$)",                       "#d32f2f", "o", "-"),
        ("win_subkink_01700",      "Subkink Window ($v=0.1700$)",                        "#1565c0", "^", "--"),
    ]
    for k, lbl, col, mk, ls in c_curves:
        pm = 100.0 * np.array(res_zd[k]["P_mean"])
        pe = 100.0 * np.array(res_zd[k]["P_stderr"])
        ax.errorbar(x_zd, pm, yerr=pe, marker=mk, linestyle=ls, lw=2.3, capsize=3.5, color=col, label=lbl)

    ax.annotate("Zero Viscous Drag Proof ($\\gamma \\equiv 0$):\n$v=0.225 > v_{\\mathrm{cr}}$ stays $99.2\\text{--}100\\%$ through $T=2\\times 10^{-4}$,\nwhile 3-bounce & subkink windows drop to $50\\%$ at\n$T_{1/2}/M_{\\mathrm{kink}} \\approx 3\\times 10^{-7}$ ($T_{1/2} \\approx 3\\times 10^{-6}$)!",
                xy=(2, 39.1), xytext=(2.4, 54),
                arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=1.3),
                fontsize=7.6, fontweight="bold", color="#b71c1c", bbox=dict(boxstyle="round,pad=0.25", fc="#ffebee", ec="#d32f2f"))

    ax.set_xticks(x_zd)
    ax.set_xticklabels(t_lbl)
    ax.set_xlabel("Canonical Gibbs Phonon Bath Temperature $T_{\\mathrm{eff}}$ ($M_{\\mathrm{kink}} = 11.04$)", fontweight="bold")
    ax.set_ylabel("Escape Probability (%) $\\pm 1\\sigma$ ($N_{\\mathrm{MC}}=128$)", fontweight="bold")
    ax.set_ylim(-5, 112)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", framealpha=0.94)
    ax.set_title("(c) Pure Hamiltonian Phonon Decoherence ($\\gamma = 0$) vs. $v > v_{\\mathrm{cr}}$ Control")

    # Panel (d): Velocity Slices Across Regimes (T = 0, 5e-5, 5e-3, 0.06)
    ax = axes[1, 1]
    ax.plot(v_2d, 100.0 * p_mat[0], lw=1.3, color="#9e9e9e", linestyle=":", label="$T = 0.0$ (Deterministic Spikes)")
    ax.plot(v_2d, 100.0 * p_mat[2], marker="o", markersize=4, lw=2.1, color="#e65100", label="$T = 5\\times 10^{-5}$ (Stochastic Resonance Plumes!)")
    ax.plot(v_2d, 100.0 * p_mat[5], marker="^", markersize=4, lw=2.0, color="#1565c0", label="$T = 5\\times 10^{-3}$ (Decoherence Dip at low $v$)")
    ax.plot(v_2d, 100.0 * p_mat[6], marker="s", markersize=4, lw=1.9, color="#2e7d32", linestyle="--", label="$T = 0.060$ (Generic Kramers Sea)")
    ax.axvline(0.217, color="#c62828", linestyle="--", lw=1.3)

    ax.set_xlabel("Incoming Velocity $v_{\\mathrm{in}}/c$", fontweight="bold")
    ax.set_ylabel("Escape / Fission Probability (%)", fontweight="bold")
    ax.set_ylim(-5, 110)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", framealpha=0.94)
    ax.set_title("(d) Velocity Profiles: Broadening at $T=5\\times 10^{-5}$, Dip at $5\\times 10^{-3}$, Kramers at $0.06$")

    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    plt.savefig("fig1_physica_d_gold_phase_map.png", dpi=220, pil_kwargs={"optimize": True})
    plt.savefig("figures/part30/fig1_physica_d_gold_phase_map.png", dpi=220, pil_kwargs={"optimize": True})
    plt.savefig("figures/part30/fig1_physica_d_gold_phase_map.pdf")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: HERO STOCHASTIC RESONANCE PEAK VS INTEGRABLE SG, GRID CONVERGENCE & ARTIFACT #29
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.4), dpi=240)
    fig.suptitle(
        "Non-Monotonic Resonance-Window Stochastic Resonance in Exact Double Sine-Gordon (η = 0.75, γ = 0)\n"
        "Four-Decade Separation from Integrable Sine-Gordon, Continuum Grid Convergence & Viscous-Drag Confounder",
        y=0.98
    )

    # Panel (a): HERO DISCOVERY — Non-Monotonic Stochastic Resonance Bells vs. Integrable SG = 0.0%
    ax = axes[0, 0]
    ax.axvspan(0.6, 6.4, color="#e8f5e9", alpha=0.65, label="4-Decade Wobble-Exclusive Band (SG $\\equiv 0.0\\%, 0/768$)")

    sr_curves = [
        ("sg_integrable_breather", "Integrable SG Control ($\\eta=0$, No Wobble!)", "#212121", "s", ":"),
        ("win_2bounce_01135",      "DSG $v=0.1135$ (Bell Peak $67.2\\%$ at $10^{-5}$)", "#d32f2f", "o", "-"),
        ("bion_edge_01160",        "DSG Edge Bion $v=0.1160$ (Peak $32.0\\%$ at $5\\times 10^{-5}$)", "#e65100", "^", "-"),
        ("bion_edge_01390",        "DSG Edge Bion $v=0.1390$ (Peak $10.9\\%$ at $2\\times 10^{-4}$)", "#6a1b9a", "v", "--"),
        ("bion_deep_01930",        "DSG Deep Bion $v=0.1930$ ($26.6\\%$ at $5\\times 10^{-3}$)", "#1565c0", "D", "-."),
    ]
    for k, lbl, col, mk, ls in sr_curves:
        pm = 100.0 * np.array(res_zd[k]["P_mean"])
        pe = 100.0 * np.array(res_zd[k]["P_stderr"])
        ax.errorbar(x_zd, pm, yerr=pe, marker=mk, linestyle=ls, lw=2.3, markersize=6.2, capsize=3, color=col, label=lbl)

    ax.annotate("Stochastic Resonance Bell Peak!\nNoise $T_{\\mathrm{opt}} \\sim 10^{-5}\\text{--}2\\times 10^{-4}$ kicks\nbions into CPS escape windows,\nthen over-scrambles at $T \\sim 10^{-3}$!",
                xy=(2, 67.2), xytext=(0.05, 58),
                arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=1.3),
                fontsize=7.6, fontweight="bold", color="#b71c1c", bbox=dict(boxstyle="round,pad=0.25", fc="#ffebee", ec="#d32f2f"))

    ax.set_xticks(x_zd)
    ax.set_xticklabels(t_lbl)
    ax.set_xlabel("Canonical Gibbs Phonon Bath Temperature $T_{\\mathrm{eff}}$ ($\\gamma = 0$)", fontweight="bold")
    ax.set_ylabel("Bion Fission Probability (%) $\\pm 1\\sigma$ ($N_{\\mathrm{MC}}=128$)", fontweight="bold")
    ax.set_ylim(-4, 82)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.2)
    ax.set_title("(a) Non-Monotonic Stochastic Resonance vs. Integrable SG ($0/768$ for $T \\leq 5\\times 10^{-3}$)")

    # Panel (b): Zero-Drag Continuum Grid Convergence (dx = 0.10 vs dx = 0.05, N_MC = 128)
    ax = axes[0, 1]
    gc = d_2d["grid_convergence"]
    xg = np.arange(len(gc))
    wg = 0.32
    pc = [100.0 * r["P_dx010"] for r in gc]
    ec = [100.0 * r["SE_dx010"] for r in gc]
    pf = [100.0 * r["P_dx005"] for r in gc]
    ef = [100.0 * r["SE_dx005"] for r in gc]
    fp = [r["fisher_p"] for r in gc]

    ax.bar(xg - wg/2, pc, wg, yerr=ec, capsize=4, color="#42a5f5", edgecolor="#0d47a1", label="Standard Grid ($\\Delta x=0.10, N=2400$)")
    ax.bar(xg + wg/2, pf, wg, yerr=ef, capsize=4, color="#66bb6a", edgecolor="#1b5e20", label="Fine Grid ($\\Delta x=0.05, N=4800$, matched $k_{\\mathrm{cut}}$)")

    for i in range(len(gc)):
        ty = max(pc[i] + ec[i], pf[i] + ef[i]) + 3.0
        txt = f"Fisher $p = {fp[i]:.2f}$\n(Converged!)" if fp[i] > 0.1 else f"Fisher $p = {fp[i]:.3f}$\n(Stronger decoh.)"
        fc_box = "#e8f5e9" if fp[i] > 0.1 else "#fff3e0"
        ec_box = "#2e7d32" if fp[i] > 0.1 else "#e65100"
        ax.text(i, ty, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#212121",
                bbox=dict(boxstyle="round,pad=0.18", fc=fc_box, ec=ec_box))

    ax.set_xticks(xg)
    ax.set_xticklabels([
        "Stoch. Res. Peak\n($v=0.116, T=5\\times 10^{-5}$)",
        "3-Bounce Decoh.\n($v=0.137, T=5\\times 10^{-5}$)",
        "Deep Bion Fission\n($v=0.193, T=10^{-3}$)"
    ])
    ax.set_ylabel("Escape / Fission Probability (%) $\\pm 1\\sigma$", fontweight="bold")
    ax.set_ylim(0, 62)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.94)
    ax.set_title("(b) Zero-Drag Continuum Grid Convergence ($\\Delta x = 0.10$ vs $0.05, N_{\\mathrm{MC}}=128$)")

    # Panel (c): Methodological Warning — Artifact #29 (Why gamma = 0.002 Wipes Out Stochastic Resonance!)
    ax = axes[1, 0]
    t_cmp_lbl = ["0.0", "5e-5", "2e-4", "5e-4", "1.5e-3", "5e-3", "0.015", "0.060"]
    # Совпадающие точки из zero-drag (gamma=0) и damped BAOAB (gamma=0.002) для v=0.1160 и v=0.1930
    x_d = np.arange(5)
    d_lbl = ["0.0", "5e-5", "2e-4", "5e-3", "0.060"]
    # v=0.1160: zero-drag [0, 32.0, 10.9, 7.0, 10.9] vs damped [0, 0.0, 0.0, 0.0, 1.56]
    zd_116 = [0.0, 32.03, 10.94, 7.03, 10.94]
    dm_116 = [0.0, 0.0,   0.0,   0.0,  1.56]
    # v=0.1930: zero-drag [0, 3.12, 18.75, 26.56, 39.06] vs damped [0, 0.0, 0.0, 2.34, 13.67]
    zd_193 = [0.0, 3.12, 18.75, 26.56, 39.06]
    dm_193 = [0.0, 0.0,  0.0,   2.34,  13.67]

    ax.plot(x_d, zd_116, marker="o", lw=2.4, color="#e65100", label="Zero-Drag ($\\gamma=0$): Bion $v=0.116$ (Bell Peak $32\\%$!)")
    ax.plot(x_d, dm_116, marker="o", lw=2.0, color="#e65100", linestyle=":", alpha=0.75, label="Damped BAOAB ($\\gamma=0.002$): Bion $v=0.116$ (Wiped Out!)")
    ax.plot(x_d, zd_193, marker="D", lw=2.4, color="#1565c0", label="Zero-Drag ($\\gamma=0$): Deep Bion $v=0.193$ ($26.6\\%\\to 39.1\\%$)")
    ax.plot(x_d, dm_193, marker="D", lw=2.0, color="#1565c0", linestyle=":", alpha=0.75, label="Damped BAOAB ($\\gamma=0.002$): Deep Bion $v=0.193$ (Suppressed)")

    ax.annotate("Artifact #29 (Viscous Drag Confounder):\nTurning on $\\gamma=0.002$ slows kinks by $\\Delta v \\approx -0.010$\nbefore impact, completely erasing the $T \\sim 10^{-5}$ peak!",
                xy=(1, 32.0), xytext=(0.15, 22.0),
                arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.3),
                fontsize=7.6, fontweight="bold", color="#b71c1c", bbox=dict(boxstyle="round,pad=0.25", fc="#ffebee", ec="#c62828"))

    ax.set_xticks(x_d)
    ax.set_xticklabels(d_lbl)
    ax.set_xlabel("Bath Temperature $T_{\\mathrm{eff}}$", fontweight="bold")
    ax.set_ylabel("Bion Fission Probability (%)", fontweight="bold")
    ax.set_ylim(-3, 56)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.2)
    ax.set_title("(c) Artifact #29: Hamiltonian ($\\gamma=0$) vs. Damped Langevin ($\\gamma=0.002$)")

    # Panel (d): Exact Bogomolny Kink Spectral Properties across eta in [0, 1.5]
    ax = axes[1, 1]
    eta_arr = np.array([0.0, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5])
    m_eff_a = np.array([1.0, 1.3416, 1.5492, 1.7321, 2.0, 2.2361, 2.6458])
    w_sh_a  = np.array([1.0, 1.1694, 1.2148, 1.2427, 1.2723, 1.2912, 1.3146])
    M_k_a   = np.array([8.0, 8.965,  9.595,  10.170, 11.041, 11.832, 13.242])

    ax_r = ax.twinx()
    ax.plot(eta_arr, m_eff_a, marker="s", lw=2.2, color="#c62828", linestyle="--", label="Continuum Mass Threshold $m_{\\mathrm{eff}} = \\sqrt{1+4\\eta}$")
    ax.plot(eta_arr, w_sh_a,  marker="o", lw=2.4, color="#1565c0", label="Exact Wobble Mode $\\omega_{\\mathrm{shape}}(\\eta)$ (via `eigh`)")
    ax.fill_between(eta_arr, w_sh_a, m_eff_a, color="#e3f2fd", alpha=0.55, label="Discrete Wobble Binding Gap")
    ax_r.plot(eta_arr, M_k_a, marker="^", lw=2.0, color="#2e7d32", linestyle=":", label="Exact Bogomolny Kink Mass $M_{\\mathrm{kink}}(\\eta)$")
    ax.axvline(0.75, color="#37474f", linestyle="-.", lw=1.3)

    ax.annotate("Operating Point $\\eta = 0.75$:\n$m_{\\mathrm{eff}} = 2.000, \\omega_{\\mathrm{shape}} = 1.272$\n$M_{\\mathrm{kink}} = 11.041$ ($\\omega/m = 0.636$)",
                xy=(0.75, 1.272), xytext=(0.82, 0.72),
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.3),
                fontsize=7.6, fontweight="bold", color="#0d47a1", bbox=dict(boxstyle="round,pad=0.22", fc="#e3f2fd", ec="#1565c0"))

    ax.set_xlabel("Non-Integrability Parameter $\\eta$", fontweight="bold")
    ax.set_ylabel("Frequency $\\omega$ / Continuum Mass $m_{\\mathrm{eff}}$", color="#0d47a1", fontweight="bold")
    ax_r.set_ylabel("Bogomolny Kink Rest Mass $M_{\\mathrm{kink}}$", color="#1b5e20", fontweight="bold")
    ax.set_ylim(0.5, 2.9)
    ax_r.set_ylim(7.2, 14.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", framealpha=0.94, fontsize=7.4)
    ax_r.legend(loc="lower right", framealpha=0.94, fontsize=7.4)
    ax.set_title("(d) Exact Linearized Stability Spectrum of Bogomolny DSG Kinks")

    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    plt.savefig("fig2_physica_d_gold_stochastic_resonance.png", dpi=220, pil_kwargs={"optimize": True})
    plt.savefig("figures/part30/fig2_physica_d_gold_stochastic_resonance.png", dpi=220, pil_kwargs={"optimize": True})
    plt.savefig("figures/part30/fig2_physica_d_gold_stochastic_resonance.pdf")
    plt.close(fig)

    print("Successfully generated BOTH Gold-Standard Physica D figures:")
    print("  1) figures/part30/fig1_physica_d_gold_phase_map.png (.pdf)")
    print("  2) figures/part30/fig2_physica_d_gold_stochastic_resonance.png (.pdf)")


if __name__ == "__main__":
    generate_gold_figures()