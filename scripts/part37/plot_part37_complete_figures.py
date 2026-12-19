#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Complete Publication Figure Generator for Part XXXVII (Stage 1 + Stage 2 1.95M-D GPU)
===================================================================================
Generates both zero-overlap 4-panel figures cleanly (no \square/\Box/\implies in mathtext):
  1. part37_qed3_2d_photons_figure.png / .pdf (Stage 1 summary)
  2. part37_stage2_qed3_2M_gpu_figure.png / .pdf (1,953,125-D 3x3 QED_3 & 390,625-D Photons)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw_2d_dipole_panel(ax, rec, title_str):
    B_grid = np.array(rec["B_plaq_3x3"])
    ax.imshow(B_grid, origin="lower", extent=[0, 3, 0, 3], cmap="YlGnBu", alpha=0.45, vmin=0.0, vmax=0.90)
    Eh = np.array(rec["Eh_mean_4x3"])
    Ev = np.array(rec["Ev_mean_3x4"])

    for r in range(4):
        for c in range(4):
            ax.plot(c, r, "ko", ms=4.5, zorder=5)
    ax.plot(0, 1, "ro", ms=12, zorder=7)
    ax.text(-0.24, 1.15, r"$+Q$", color="#c62828", fontweight="bold", fontsize=10)
    ax.plot(3, 1, "bo", ms=12, zorder=7)
    ax.text(3.06, 1.13, r"$-Q$", color="#0d47a1", fontweight="bold", fontsize=10)

    for r in range(4):
        for c in range(3):
            ex = Eh[r, c]
            if abs(ex) > 0.01:
                col = "#d32f2f" if r == 1 else "#1565c0"
                ax.annotate("", xy=(c + 0.5 + 0.37 * np.sign(ex), r), xytext=(c + 0.5 - 0.37 * np.sign(ex), r),
                            arrowprops=dict(arrowstyle="->", color=col, lw=0.8 + 5.0 * abs(ex)))
                ax.text(c + 0.5, r + 0.10, f"{ex:.2f}", ha="center", fontsize=7.0,
                        color="#b71c1c" if r == 1 else "#0d47a1", fontweight="bold")
    for r in range(3):
        for c in range(4):
            ey = Ev[r, c]
            if abs(ey) > 0.01:
                ax.annotate("", xy=(c, r + 0.5 + 0.35 * np.sign(ey)), xytext=(c, r + 0.5 - 0.35 * np.sign(ey)),
                            arrowprops=dict(arrowstyle="->", color="#1565c0", lw=0.8 + 5.0 * abs(ey)))
                ax.text(c + 0.14, r + 0.5, f"{ey:.2f}", va="center", fontsize=6.5, color="#0d47a1")

    ax.set_xlim(-0.35, 3.45)
    ax.set_ylim(-0.35, 3.35)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel(r"2D Spatial Coordinate $x$")
    ax.set_ylabel(r"2D Spatial Coordinate $y$")
    ax.set_title(title_str, fontweight="bold", fontsize=8.8)


def plot_stage1(s1):
    conv = s1["benchmark1_cutoff_audit_Lp6"]
    b2 = s1["benchmark2_realtime_photons_Lp10"]
    ph_m, ph_c, ph_0 = b2["maxwell_g085"], b2["confined_g200"], b2["no_magnetic_null_B0"]
    mi_b = b2["quantum_monism_plaquette_MI_Lp8"]
    dip = s1["benchmark3_2d_3x3_dipole_spreading"]

    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.3, "axes.labelsize": 8.6, "legend.fontsize": 6.8})
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2))
    fig.suptitle(
        r"Part XXXVII (Stage 1): Real (2+1)D Lattice $\mathrm{QED}_3$ — Cutoff Audit, Transverse Photons & 2D Dipole Spreading",
        fontsize=11.3, fontweight="bold", y=0.985,
    )

    # Panel (a)
    ax = axes[0, 0]
    gs = [r["g"] for r in conv]
    l1 = ax.plot(gs, [r["Lam2"]["photon_mass_gap"] for r in conv], "ko-", lw=2.2, ms=5.5,
                 label=r"Full $\Lambda=2$ ($\dim=15,625$): Photon Gap $\Delta E_\gamma$")
    l2 = ax.plot(gs, [r["Lam1"]["photon_mass_gap"] for r in conv], "r--s", lw=1.9, ms=5.0,
                 label=r"Spin-1 $\Lambda=1$ ($\dim=729$): Artifact #31 (+57% at $g=0.55$!)")
    ax.axhline(np.sqrt(2.0), color="#1565c0", ls=":", lw=1.3, label=r"Continuum Waveguide Limit $\omega(0)=\sqrt{2}\approx 1.414$")
    ax.set_xlabel(r"Gauge Coupling $g$")
    ax.set_ylabel(r"Photon Excitation Gap $\Delta E_\gamma$")
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    l3 = ax2.plot(gs, [100 * r["Lam1"]["max_boundary_P"] for r in conv], color="#f57c00", ls="-.", marker="^", lw=1.7, ms=4.5,
                  label=r"$\Lambda=1$ Boundary Sat. $P(|m|=1)$ (%)")
    l4 = ax2.plot(gs, [100 * r["Lam2"]["max_boundary_P"] for r in conv], color="#2e7d32", ls=":", marker="v", lw=1.7, ms=4.5,
                  label=r"$\Lambda=2$ Boundary Sat. $P(|m|=2)$ (%)")
    ax2.set_ylabel(r"Boundary Occupation $P(|m|=\Lambda)$ (%)", color="#e65100")
    ax2.tick_params(axis="y", labelcolor="#e65100")
    ax2.set_ylim(-2, 72)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper center", framealpha=0.92, fontsize=6.5)
    ax.set_title(r"(a) Cutoff Convergence Audit ($L_p=6$): Exposing Artifact #31", fontweight="bold")

    # Panel (b)
    ax = axes[0, 1]
    t_m = np.array(ph_m["t"])
    im = ax.imshow(np.array(ph_m["delta_E_map"]).T, origin="lower", aspect="auto",
                   extent=[t_m[0], t_m[-1], -0.5, 9.5], cmap="inferno")
    ax.plot(t_m, ph_m["wavefront_com_x"], color="#00e5ff", lw=2.3,
            label=r"Maxwell Photon COM ($g=0.85$: $\Delta x=0.83$)")
    ax.plot(t_m, ph_c["wavefront_com_x"], color="#ffab40", ls="--", lw=1.8,
            label=r"Confined Heavy Control ($g=2.00$: $\Delta x=0.0008$)")
    ax.plot(t_m, ph_0["wavefront_com_x"], color="#ffffff", ls=":", lw=2.0,
            label=r"No-Magnetic Null ($\hat{B}\equiv 0 \Rightarrow \Delta x=10^{-13}$)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"Excess Electric Energy $\Delta\langle E_p^2 \rangle$", fontsize=7.8)
    ax.set_xlabel(r"Real Quantum Time $t$")
    ax.set_ylabel(r"2D Plaquette Index $p = 0 \dots 9$")
    ax.legend(loc="upper right", framealpha=0.88, fontsize=6.7)
    ax.set_title(r"(b) Real-Time Photon Wave ($L_p=10, \Lambda=1, \dim=59,049$)", fontweight="bold")

    # Panel (c)
    draw_2d_dipole_panel(
        axes[1, 0], dip[-1],
        rf"(c) $3\times 3$ Grid ($\Lambda=1, g=0.75$): {100*dip[-1]['transverse_2D_spreading_fraction']:.1f}% Side Flux vs {100*dip[0]['transverse_2D_spreading_fraction']:.2f}% at $g=2.4$"
    )

    # Panel (d)
    ax = axes[1, 1]
    rs = np.arange(1, 8)
    ax.semilogy(rs, mi_b["maxwell_g080"]["I_0_r"], "g-o", lw=2.3, ms=5.5,
                label=r"Maxwell Photon Phase ($g=0.80$): $38,000\times$ higher $I(p_0:p_1)$")
    ax.semilogy(rs, mi_b["crossover_g120"]["I_0_r"], "b--s", lw=1.9, ms=5.0, label=r"Crossover ($g=1.20$)")
    ax.semilogy(rs, mi_b["confined_g200"]["I_0_r"], "r:^", lw=1.9, ms=5.0, label=r"Confined Strong Coupling ($g=2.00$)")
    ax.set_xlabel(r"Plaquette Separation $r$")
    ax.set_ylabel(r"Plaquette Mutual Information $I(p_0 : p_r)$ (log)")
    ax.set_ylim(1e-12, 0.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.92, fontsize=6.8)
    ins = ax.inset_axes([0.52, 0.54, 0.44, 0.39])
    ins.plot([d["g"] for d in dip], [100 * d["transverse_2D_spreading_fraction"] for d in dip], "bo-", lw=1.8, ms=4.8)
    ins.invert_xaxis()
    ins.set_title(r"$3\times 3$ Side Flux % ($\Lambda=1$)", fontsize=7.2, fontweight="bold")
    ins.set_xlabel(r"$g$ (Strong $\to$ Weak)", fontsize=6.5, labelpad=1.0)
    ins.set_ylabel(r"Side %", fontsize=6.5)
    ins.tick_params(labelsize=6.3)
    ins.grid(True, alpha=0.3)
    ax.set_title(r"(d) Quantum Monism Bridge ($L_p=8$): Plaquette MI & 2D Roughening", fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig("part37_qed3_2d_photons_figure.png", dpi=220, pil_kwargs={"optimize": True})
    fig.savefig("part37_qed3_2d_photons_figure.pdf")
    plt.close(fig)
    print("Saved part37_qed3_2d_photons_figure.png and .pdf!")


def plot_stage2(s1, s2):
    dip2 = s2["benchmarkA_2d_3x3_1953125D_Lam2"]
    # Combine Stage 1 Lambda=1 (2.4, 1.5, 1.05, 0.75) + Stage 2 Lambda=1 (0.60, 0.50)
    dip1_all = s1["benchmark3_2d_3x3_dipole_spreading"] + s2["benchmarkA_artifact31_Lam1_weak"]
    vr = s2["benchmarkA_VR_potential_Lam2"]
    bB = s2["benchmarkB_realtime_photons_390625D_Lam2"]
    ph060, ph085, ph200, phB0 = bB["maxwell_g060"], bB["maxwell_g085"], bB["confined_g200"], bB["no_magnetic_null_B0"]

    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.3, "axes.labelsize": 8.6, "legend.fontsize": 6.8})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.3))
    fig.suptitle(
        r"Part XXXVII (Stage 2, Kaggle GPU T4$\times$2): 1,953,125-D 2D $\mathrm{QED}_3$ Dipole, Artifact #31 & 390,625-D Maxwell Photons",
        fontsize=11.2, fontweight="bold", y=0.985,
    )

    # Panel (a): True 2D Faraday Dipole at g = 0.75 in 1,953,125-D (61.9% side flux!)
    rec075 = dip2[3]
    draw_2d_dipole_panel(
        axes[0, 0], rec075,
        rf"(a) 1,953,125-D $3\times 3$ Dipole ($\Lambda=2, g=0.75$): 61.9% 2D Side Flux ($P_{{\mathrm{{bound}}}}=2.8\%$)"
    )

    # Panel (b): Artifact #31 Re-Confinement Exposed (Lambda=2 vs Lambda=1) + V(R) inset
    ax = axes[0, 1]
    gs2 = [d["g"] for d in dip2]
    sp2 = [100.0 * d["transverse_2D_spreading_fraction"] for d in dip2]
    gs1 = [d["g"] for d in dip1_all]
    sp1 = [100.0 * d["transverse_2D_spreading_fraction"] for d in dip1_all]

    ax.plot(gs2, sp2, "g-o", lw=2.4, ms=5.8,
            label=r"Full $\Lambda=2$ (1,953,125-D): peaks at 61.9% ($g=0.75$)")
    ax.plot(gs1, sp1, "r--s", lw=2.0, ms=5.2,
            label=r"Spin-1 $\Lambda=1$ (19,683-D): Artifact #31 fake re-confinement (15.7%!)")
    ax.invert_xaxis()
    ax.set_xlabel(r"Gauge Coupling $g$ (Strong Confinement $\to$ Weak Maxwell Regime)")
    ax.set_ylabel(r"Transverse 2D Dipole Flux Spreading (%)")
    ax.set_ylim(-3, 78)
    ax.grid(True, alpha=0.25)

    ax.annotate(
        r"Artifact #31 (Flux Truncation):" + "\n" + r"$\Lambda=1$ saturates ($P=46\%$) $\Rightarrow$" + "\n" + r"spurious drop back to 15.7%!",
        xy=(0.50, 15.72), xytext=(1.38, 12.0),
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.3),
        fontsize=6.9, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ffebee", ec="#c62828"),
    )

    # Inset: Exact 1.95M-D Static Potential V(R)/V_bare softening!
    ins = ax.inset_axes([0.07, 0.42, 0.41, 0.33])
    rs_vr = [d["R"] for d in vr["weak_g060"]]
    ins.plot(rs_vr, [d["ratio"] for d in vr["strong_g200"]], "r--^", lw=1.6, ms=4.5, label=r"$g=2.0$ (linear)")
    ins.plot(rs_vr, [d["ratio"] for d in vr["weak_g060"]], "b-o", lw=1.8, ms=4.8, label=r"$g=0.6$ (2D soft)")
    ins.set_title(r"1.95M-D $V(R)/V_{\mathrm{rigid}}$", fontsize=7.1, fontweight="bold")
    ins.set_xticks([1, 2, 3])
    ins.set_ylim(0.40, 1.08)
    ins.tick_params(labelsize=6.3)
    ins.grid(True, alpha=0.3)
    ins.legend(loc="center right", fontsize=5.9, framealpha=0.9)

    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.6)
    ax.set_title(r"(b) 2D Flux-Tube Melting vs. Artifact #31 Truncation Re-Confinement", fontweight="bold")

    # Panel (c): 390,625-D Real-Time Transverse Maxwell Photon Light Cone (g=0.60, Lambda=2)
    ax = axes[1, 0]
    t_arr = np.array(ph060["t"])
    dE_mat = np.array(ph060["delta_E_map"])
    im = ax.imshow(dE_mat.T, origin="lower", aspect="auto", extent=[t_arr[0], t_arr[-1], -0.5, 7.5], cmap="inferno")
    ax.plot(t_arr, ph060["wavefront_com_x"], color="#00e5ff", lw=2.5,
            label=r"Maxwell Photon $g=0.60$ ($\Lambda=2$: $\Delta x = 2.75$ plaq!)")
    ax.plot(t_arr, ph085["wavefront_com_x"], color="#69f0ae", ls="-.", lw=1.9,
            label=r"Intermediate $g=0.85$ ($\Lambda=2$: $\Delta x = 0.97$)")
    ax.plot(t_arr, ph200["wavefront_com_x"], color="#ffab40", ls="--", lw=1.7,
            label=r"Confined $g=2.00$ ($\Delta x = 0.001$)")
    ax.plot(t_arr, phB0["wavefront_com_x"], color="#ffffff", ls=":", lw=1.9,
            label=r"No-Magnetic Null $\hat{B}\equiv 0$ ($\Delta x = 1.4\times 10^{-17}$)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"Excess Electric Energy $\Delta\langle E_p^2 \rangle$", fontsize=7.8)
    ax.set_xlabel(r"Real Quantum Time $t$")
    ax.set_ylabel(r"2D Plaquette Index $p = 0 \dots 7$")
    ax.legend(loc="upper left", framealpha=0.88, fontsize=6.6)
    ax.set_title(r"(c) 390,625-D Real-Time Transverse Photon Light Cone ($g=0.60, \Delta E=3.7\times 10^{-14}$)", fontweight="bold")

    # Panel (d): Quantum Monism Plaquette MI (Lambda=2, 390,625-D) + E <-> B Maxwell Oscillation Inset
    ax = axes[1, 1]
    rs = np.arange(1, 8)
    ax.semilogy(rs, ph060["plaquette_MI_0_r"], "g-o", lw=2.4, ms=5.6,
                label=r"Weak Maxwell $g=0.60$ ($\Lambda=2$): $64,000\times$ higher $I(p_0:p_1)$")
    ax.semilogy(rs, ph085["plaquette_MI_0_r"], "b--s", lw=2.0, ms=5.0,
                label=r"Intermediate $g=0.85$ ($\Lambda=2$)")
    ax.semilogy(rs, ph200["plaquette_MI_0_r"], "r:^", lw=1.9, ms=5.0,
                label=r"Confined $g=2.00$ ($\Lambda=2$)")
    ax.semilogy(rs, phB0["plaquette_MI_0_r"], "k:", lw=1.4,
                label=r"No-Magnetic Null $\hat{B}\equiv 0$ ($I \equiv 0$)")
    ax.set_xlabel(r"Plaquette Separation $r$")
    ax.set_ylabel(r"Plaquette Mutual Information $I(p_0 : p_r)$ (log)")
    ax.set_ylim(2e-16, 0.45)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.92, fontsize=6.6)

    # Inset: Out-of-phase Maxwell E <-> B oscillation at plaquette p = 0 (g = 0.60)
    ins2 = ax.inset_axes([0.52, 0.57, 0.45, 0.38])
    e0_t = np.array(ph060["delta_E_map"])[:, 0]
    b0_t = -np.array(ph060["delta_B_map"])[:, 0] / (0.60 ** 2) * 0.45
    ins2.plot(t_arr[:33], e0_t[:33], "r-", lw=1.5, label=r"$\Delta E_0^2$")
    ins2.plot(t_arr[:33], b0_t[:33], "b--", lw=1.5, label=r"$-\Delta B_0$ (scaled)")
    ins2.set_title(r"Maxwell $\hat{E} \leftrightarrow \hat{B}$ Exchange ($p=0$)", fontsize=7.0, fontweight="bold")
    ins2.set_xlabel(r"Time $t$", fontsize=6.4, labelpad=1.0)
    ins2.tick_params(labelsize=6.2)
    ins2.grid(True, alpha=0.3)
    ins2.legend(loc="upper right", fontsize=5.8, framealpha=0.9)

    ax.set_title(r"(d) 390,625-D Plaquette Entanglement Bridge & $\hat{E} \leftrightarrow \hat{B}$ Oscillation", fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig("part37_stage2_qed3_2M_gpu_figure.png", dpi=220, pil_kwargs={"optimize": True})
    fig.savefig("part37_stage2_qed3_2M_gpu_figure.pdf")
    plt.close(fig)
    print("Saved part37_stage2_qed3_2M_gpu_figure.png and .pdf!")


def main():
    with open("part37_qed3_2d_photons_results.json", "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open("kaggle_t4x2_part37_stage2_qed3_2M_gpu.json", "r", encoding="utf-8") as f:
        s2 = json.load(f)
    plot_stage1(s1)
    plot_stage2(s2 if False else s1, s2)


if __name__ == "__main__":
    main()