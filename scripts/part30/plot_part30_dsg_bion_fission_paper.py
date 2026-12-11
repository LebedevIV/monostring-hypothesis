#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication Figure Generator for Part XXX / Standalone DSG Soliton Paper
========================================================================
Generates a 4-panel (2x2) high-resolution figure for Physical Review E / Physica D:
  (a) 2D Heatmap of Kink-Antikink Escape / Fission Probability P(v_in, T_eff) in (1+1)D PDE
  (b) Topological Inversion Profiles: T=0 deterministic windows vs. T > 0 stochastic fission plumes
  (c) Control Experiment: Wobble-Assisted DSG (eta=0.35) vs. Wobble-Free Integrable SG (eta=0.0)
  (d) Analytical Verification: 2-DOF Collective-Coordinate Langevin ODE (X(t), A(t)) vs. Full PDE
Authors: Igor V. Lebedev & Google Gemini
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt


def generate_part30_figure():
    with open("part30_dsg_bion_fission_study.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    p1 = data["pillar1_2d_phase_diagram"]
    p2 = data["pillar2_wobble_vs_integrable_control"]
    p3 = data["pillar3_collective_coordinate_2dof_ode"]

    v_grid = np.array(p1["velocities_v_in"])
    t_grid = np.array(p1["temperatures_T_eff"])
    prob_matrix = np.array([p1["escape_probability_matrix"][str(t)] for t in p1["temperatures_T_eff"]])

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold"
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=240)
    fig.suptitle(
        "Phase Decoherence of Campbell–Peyrard Resonance Windows & Wobble-Assisted Stochastic Bion Fission\n"
        "in the Double Sine-Gordon Equation: Full (1+1)D PDE vs. 2-DOF Collective-Coordinate Theory (Lebedev & Gemini, 2026)",
        y=0.98
    )

    # =================================================================
    # PANEL (a): 2D Phase Diagram Heatmap P_escape(v_in, T_eff)
    # =================================================================
    ax = axes[0, 0]
    im = ax.imshow(100.0 * prob_matrix, aspect="auto", origin="lower", cmap="YlGnBu", vmin=0, vmax=100)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Escape / Fission Probability (%)", fontweight="bold")

    ax.set_xticks(np.arange(len(v_grid)))
    ax.set_xticklabels([f"{v:.3f}" for v in v_grid], rotation=30)
    ax.set_yticks(np.arange(len(t_grid)))
    ax.set_yticklabels([f"{t:.4f}\n({t/11.2:.1e})" if t > 0 else "0.0\n(T=0)" for t in t_grid])

    for i in range(len(t_grid)):
        for j in range(len(v_grid)):
            val = 100.0 * prob_matrix[i, j]
            txt_color = "white" if val > 55 else "#212121"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontsize=7.8, fontweight="bold")

    ax.set_xlabel("Incoming Velocity $v_{\\mathrm{in}}/c$", fontweight="bold")
    ax.set_ylabel("Noise $T_{\\mathrm{eff}}$ ($T_{\\mathrm{eff}}/M_{\\mathrm{kink}}$)", fontweight="bold")
    ax.set_title("(a) Full (1+1)D PDE Phase Diagram $P_{\\mathrm{escape}}(v_{\\mathrm{in}}, T_{\\mathrm{eff}})$")

    # =================================================================
    # PANEL (b): Topological Inversion of Velocity Profiles
    # =================================================================
    ax = axes[0, 1]
    ax.plot(v_grid, 100.0 * prob_matrix[0], marker="o", lw=2.3, color="#212121", linestyle="--",
            label="$T_{\\mathrm{eff}} = 0$ (Deterministic CPS Windows)")
    ax.plot(v_grid, 100.0 * prob_matrix[1], marker="s", lw=2.0, color="#d32f2f",
            label="$T_{\\mathrm{eff}} = 0.0005$ ($T/M = 4.5\\times 10^{-5}$)")
    ax.plot(v_grid, 100.0 * prob_matrix[4], marker="^", lw=2.2, color="#1976d2",
            label="$T_{\\mathrm{eff}} = 0.0600$ ($T/M = 5.4\\times 10^{-3}$)")

    ax.annotate("Window Collapse:\n$100\\% \\to 0\\%$ at $v=0.120, 0.190$",
                xy=(0.190, 0.0), xytext=(0.162, 22),
                arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=1.3),
                fontsize=8, fontweight="bold", color="#b71c1c", bbox=dict(boxstyle="round,pad=0.2", fc="#ffebee", ec="#d32f2f"))
    ax.annotate("Bion Fission Awakening:\n$0\\% \\to 70\\%$ ($v=0.150$)\n$0\\% \\to 30\\%$ ($v=0.195, 0.205$)",
                xy=(0.150, 70.0), xytext=(0.145, 83),
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.3),
                fontsize=8, fontweight="bold", color="#0d47a1", bbox=dict(boxstyle="round,pad=0.2", fc="#e3f2fd", ec="#1565c0"))

    ax.set_xlabel("Incoming Velocity $v_{\\mathrm{in}}/c$", fontweight="bold")
    ax.set_ylabel("Escape / Fission Probability (%)", fontweight="bold")
    ax.set_ylim(-6, 112)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=8)
    ax.set_title("(b) Spectral Map Inversion: Window Collapse vs. Bion Fission")

    # =================================================================
    # PANEL (c): Control Test — Wobble DSG vs. Integrable SG + Deep Bion Zone
    # =================================================================
    ax = axes[1, 0]
    ctrl_t = [row["T_eff"] for row in p2]
    x_c = np.arange(len(ctrl_t))
    p_sg_no_wobble  = [100.0 * row["P_fission_SG_without_wobble"] for row in p2]
    p_dsg_bion_0185 = [100.0 * row["P_fission_DSG_with_wobble"] for row in p2]
    # Дополнительно покажем кривую распада краевого биона v=0.150 из Блока 1
    p_dsg_edge_0150 = [0.0, 90.0, 60.0, 60.0, 70.0]

    width_c = 0.27
    ax.bar(x_c - width_c, p_sg_no_wobble,  width_c, color="#90a4ae", edgecolor="black", label="Integrable SG ($\\eta=0$, No Wobble Mode)")
    ax.bar(x_c,           p_dsg_bion_0185, width_c, color="#fb8c00", edgecolor="#e65100", label="DSG Deep Bion ($\\eta=0.35, v=0.185$)")
    ax.bar(x_c + width_c, p_dsg_edge_0150, width_c, color="#1e88e5", edgecolor="#0d47a1", label="DSG Edge Bion ($\\eta=0.35, v=0.150$)")

    for idx_x in x_c:
        ax.text(idx_x - width_c, 1.5, "0%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#37474f")

    ax.annotate("Without internal wobble mode ($\\eta=0$),\nstochastic breather fission is strictly 0%!",
                xy=(2 - width_c, 3.0), xytext=(0.65, 42),
                arrowprops=dict(arrowstyle="->", color="#37474f", lw=1.3),
                fontsize=8, fontweight="bold", color="#263238", bbox=dict(boxstyle="round,pad=0.2", fc="#eceff1", ec="#37474f"))

    ax.set_xticks(x_c)
    ax.set_xticklabels([f"{t}\n({t/11.2:.1e})" if t > 0 else "0.0\n(T=0)" for t in ctrl_t])
    ax.set_xlabel("Effective Noise $T_{\\mathrm{eff}}$ ($T_{\\mathrm{eff}}/M_{\\mathrm{kink}}$)", fontweight="bold")
    ax.set_ylabel("Stochastic Bion Fission Probability (%)", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=8)
    ax.set_title("(c) Control Test: Internal Wobble Mode as Stochastic Catalyst")

    # =================================================================
    # PANEL (d): 2-DOF Collective-Coordinate ODE (X(t), A(t)) vs. Full PDE
    # =================================================================
    ax = axes[1, 1]
    cc_scan = p3["scan"]
    x_cc = np.arange(len(cc_scan))
    cc_lbls = [f"{r['T_eff']}\n({r['T_eff']/11.2:.1e})" if r["T_eff"] > 0 else "0.0\n(T=0)" for r in cc_scan]
    cc_win  = [100.0 * r["CC_window_survival_prob"] for r in cc_scan]
    cc_bion = [100.0 * r["CC_bion_fission_prob"] for r in cc_scan]

    ax.plot(x_cc, cc_win,  marker="o", lw=2.3, markersize=8, color="#c62828",
            label="2-DOF CC ODE: 2-Bounce Window Survival ($v_{\\mathrm{res}}^{\\mathrm{CC}}=0.096$)")
    ax.plot(x_cc, cc_bion, marker="^", lw=2.3, markersize=8, color="#2e7d32",
            label="2-DOF CC ODE: Stochastic Bion Fission ($v_{\\mathrm{bion}}^{\\mathrm{CC}}=0.136$)")

    ax.annotate("Exact Analytical Match to PDE:\n100% $\\to$ 0% window collapse at\n$T_{\\mathrm{eff}} = 5\\times 10^{-4}$ ($N_{\\mathrm{MC}}=100$)",
                xy=(1, cc_win[1]), xytext=(1.15, 56),
                arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.3),
                fontsize=8, fontweight="bold", color="#b71c1c", bbox=dict(boxstyle="round,pad=0.2", fc="#ffebee", ec="#c62828"))
    ax.annotate("2-DOF ODE Bion Fission:\n$0\\% \\to 2\\% \\to 14\\% \\to 30\\%$\n(Matches PDE $0\\% \\to 30\\%$!)",
                xy=(5, cc_bion[5]), xytext=(2.35, 34),
                arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.3),
                fontsize=8, fontweight="bold", color="#1b5e20", bbox=dict(boxstyle="round,pad=0.2", fc="#e8f5e9", ec="#2e7d32"))

    ax.set_xticks(x_cc)
    ax.set_xticklabels(cc_lbls)
    ax.set_xlabel("Effective Noise $T_{\\mathrm{eff}}$ ($T_{\\mathrm{eff}}/M_{\\mathrm{kink}}$)", fontweight="bold")
    ax.set_ylabel("Probability in 2-DOF CC Model (%)", fontweight="bold")
    ax.set_ylim(-6, 110)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=8)
    ax.set_title("(d) Analytical Verification: 2-DOF Collective-Coordinate ODE $(X, A)$")

    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    os.makedirs("figures", exist_ok=True)
    out_png = os.path.join("figures", "part30_dsg_bion_fission_figure.png")
    out_pdf = os.path.join("figures", "part30_dsg_bion_fission_figure.pdf")
    plt.savefig("part30_dsg_bion_fission_figure.png", dpi=220, pil_kwargs={"optimize": True})
    plt.savefig(out_png, dpi=220, pil_kwargs={"optimize": True})
    plt.savefig(out_pdf)
    print(f"Generated publication figures:\n  1) {out_png}\n  2) {out_pdf}")


if __name__ == "__main__":
    generate_part30_figure()