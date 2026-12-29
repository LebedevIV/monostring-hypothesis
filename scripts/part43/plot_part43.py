import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1(d43a, d43b, d43c, d43d, out_dir):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=220)

    # --- Panel (a): U(1) vs Z2 Gain & Spontaneous T-Breaking ---
    ax = axes[0, 0]
    names = [
        ("T2_10x10_flat", "2D Flat\n10x10"),
        ("T3_6x6x6_flat", "3D Flat\n6x6x6"),
        ("Cryst_2D_N36_E0", "Emerg. 2D\nN36 (E=0)"),
        ("Cryst_2D_N64_err10", "Emerg. 2D\nN64 err10"),
        ("Cryst_2D_N64_best", "Emerg. 2D\nN64 best"),
        ("Cryst_2D_N100_best", "Emerg. 2D\nN100 best"),
        ("Cryst_3D_N216_best", "Emerg. 3D\nN216 KZ"),
        ("K23_frustrated", r"$K_{2,3}$" + "\n(3 sq.)"),
    ]
    labels = [lbl for _, lbl in names]
    mean_sin = [d43a["graphs"][k]["u1_flux"]["mean_abs_sin"] for k, _ in names]
    max_sin = [d43a["graphs"][k]["u1_flux"]["max_abs_sin"] for k, _ in names]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, mean_sin, width=w, color="#1f6feb", label=r"Mean $|\sin\Phi_p|$")
    ax.bar(x + w / 2, max_sin, width=w, color="#d9534f", alpha=0.85, label=r"Max $|\sin\Phi_p|$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(r"$\mathcal{T}$-breaking order parameter $|\sin\Phi_p|$")
    ax.set_title(r"(a) Spontaneous $U(1)\to\mathbb{Z}_2$ Quantization vs. KZ $\mathcal{T}$-Breaking")
    ax.legend(loc="upper left", frameon=True)
    ann_map = {
        "Cryst_2D_N64_err10": f"dE={d43b['xray_z2_f2_audit']['Cryst_2D_N64_err10']['true_delta_E_u1_minus_z2_sa']:.2f}",
        "Cryst_2D_N64_best": f"dE={d43b['xray_z2_f2_audit']['Cryst_2D_N64_best']['true_delta_E_u1_minus_z2_sa']:.2f}",
        "Cryst_2D_N100_best": f"dE={d43b['xray_z2_f2_audit']['Cryst_2D_N100_best']['true_delta_E_u1_minus_z2_sa']:.2f}",
        "Cryst_3D_N216_best": "GF(2) unsolv.\ncoker=199, dE=-3.96",
        "K23_frustrated": r"$\Phi=\pm 2\pi/3$",
    }
    for idx, (k, _) in enumerate(names):
        if k in ann_map:
            y_pos = max(max_sin[idx], mean_sin[idx]) + 0.03
            ax.text(idx, min(y_pos, 1.04), ann_map[k], ha="center", va="bottom",
                    fontsize=7.2, fontweight="bold", color="#222222")

    # --- Panel (b): Artifact #37 X-Ray (T2_10x10) ---
    ax = axes[0, 1]
    t10 = d43b["xray_holonomy_qed3"]["T2_10x10"]["by_mass"]
    for mass_s, col, mk in (("0.00", "#1f6feb", "o"), ("0.30", "#2ea043", "s"), ("1.00", "#d9534f", "^")):
        dips = t10[mass_s]["dipoles"]
        pts = sorted(dips.values(), key=lambda v: v["r_eucl"])
        re = np.array([p["r_eucl"] for p in pts])
        vr = np.array([p["V_raw"] for p in pts])
        vp = np.array([p["V_pure_no_hol"] for p in pts])
        ax.plot(re, vr, linestyle="--", color=col, alpha=0.45, linewidth=1.2,
                label=f"m={mass_s} raw (w/ hol.)")
        ax.plot(re, vp, linestyle="-", marker=mk, markersize=4.0, color=col, linewidth=1.8,
                label=f"m={mass_s} pure (no hol.)")
    ax.set_ylim(0.055, 0.255)
    ax.set_xlabel(r"Euclidean flux-antiflux separation $r_{\mathrm{eucl}}$")
    ax.set_ylabel(r"Dipole stiffness $V_{\mathrm{dip}}(r)$")
    ax.set_title(r"(b) Artifact #37 Audit: Holonomy Drift vs. Pure Local Maxwell ($T^2_{10\times 10}$)")
    ax.legend(ncol=2, loc="lower right", frameon=True, fontsize=7.3)

    # --- Panel (c): Coordinate-Free Hodge-Projected Emergent N100 vs Flat T2_10x10 ---
    ax = axes[1, 0]
    hp = d43d["hodge_projection"]
    for mass_s, col in (("0.00", "#1f6feb"), ("0.30", "#2ea043"), ("1.00", "#d9534f")):
        r_vals = np.arange(1, 9)
        yf = [hp["T2_10x10_flat"]["by_mass"][mass_s]["hodge_pure"]["by_r"][str(r)]["V_dip_mean"] for r in r_vals]
        ye = [hp["Cryst_2D_N100_best"]["by_mass"][mass_s]["hodge_pure"]["by_r"][str(r)]["V_dip_mean"] for r in r_vals]
        yerr = [hp["Cryst_2D_N100_best"]["by_mass"][mass_s]["hodge_pure"]["by_r"][str(r)]["V_dip_std"] for r in r_vals]
        ax.plot(r_vals, yf, "--", color=col, linewidth=1.6, label=f"Flat 10x10 Hodge (m={mass_s})")
        ax.errorbar(r_vals, ye, yerr=yerr, fmt="o-", color=col, markersize=4.2, capsize=2.5,
                    linewidth=1.5, alpha=0.9, label=f"Emerg. N100 Hodge (m={mass_s})")
    ax.set_ylim(0.052, 0.238)
    ax.set_xlabel(r"Dual-graph Dirac-string distance $r$")
    ax.set_ylabel(r"Hodge-projected $V_{\mathrm{dip}}^{\mathrm{pure}}(r)$")
    ax.set_title(r"(c) Coordinate-Free Hodge Dipoles: Emerg. N100 vs Flat Torus (95-98%)")
    ax.legend(ncol=2, loc="lower right", frameon=True, fontsize=7.0)

    # --- Panel (d): Continuum QED3 Vacuum Polarization Pi(q)/q on T2_16x16 ---
    ax = axes[1, 1]
    q16 = d43c["qed3_T2_16x16"]["by_mass"]
    for mass_s, col, mk, lbl in (
        ("0.00", "#1f6feb", "o", r"$m=0.00$ (conformal $\mathrm{QED}_3$)"),
        ("0.30", "#2ea043", "s", r"$m=0.30$ (crossover)"),
        ("1.00", "#d9534f", "^", r"$m=1.00$ (local Maxwell)"),
    ):
        ms = q16[mass_s]
        ns = sorted(ms.keys(), key=int)
        qs = [ms[n]["q"] for n in ns]
        poq = [ms[n]["Pi_over_q"] for n in ns]
        ax.plot(qs, poq, marker=mk, color=col, linewidth=1.8, markersize=5.0, label=lbl)
    ax.axhline(0.25, color="#111111", linestyle=":", linewidth=1.4,
               label=r"Exact continuum $\mathrm{QED}_3$: $N_f v_F / 16 = 0.25$")
    q24_m0 = d43d["qed3_L24_check"]["by_mass"]["0.00"]["1"]
    ax.plot([q24_m0["q"]], [q24_m0["Pi_over_q"]], marker="*", color="#0d47a1", markersize=9.5, linestyle="None",
            label=r"$T^2_{24\times 24}$ $q_1$: $\Pi/q=0.2525$ (101.0%)")
    ax.annotate(r"$L=16$: $\Pi/q_{\mathrm{lat}}=0.246$ (98.2%)" + "\n" + r"$L=24$: $\Pi/q_{\mathrm{lat}}=0.253$ (101.3%)",
                xy=(0.3927, 0.2440), xytext=(1.02, 0.200),
                arrowprops=dict(arrowstyle="->", color="#1f6feb", lw=1.1),
                fontsize=7.8, color="#1f6feb", fontweight="bold")
    ax.set_xlabel(r"Transverse gauge momentum $q$")
    ax.set_ylabel(r"Vacuum polarization ratio $\Pi(q)/q$")
    ax.set_ylim(0.0, 0.285)
    ax.set_title(r"(d) Induced $\mathrm{QED}_3$ Polarization Bubble ($T^2_{16\times 16}$, $N=256$)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    fig.suptitle(r"Part XLIII: Continuous $U(1)$ Gauge Phases, Curvature $\mathcal{T}$-Breaking & Induced $\mathrm{QED}_3$",
                 fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png_path = os.path.join(out_dir, "fig43_1_u1_flux_and_induced_qed3.png")
    pdf_path = os.path.join(out_dir, "fig43_1_u1_flux_and_induced_qed3.pdf")
    fig.savefig(png_path, dpi=220, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def make_fig2(d43b, d43c, out_dir):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=220)

    # --- Panel (a): Three-Phase Diagram vs J_B ---
    ax = axes[0, 0]
    sw_t8 = d43b["jb_phase_diagram"]["T2_8x8_flat"]["sweep"]
    sw_n100 = d43b["jb_phase_diagram"]["Cryst_2D_N100_best"]["sweep"]
    jbs = [r["J_B"] for r in sw_t8]
    ax.axvspan(0.0, 0.05, color="#e8f1ff", alpha=0.7, label=r"Phase I: $\pi$-flux (Lieb)")
    ax.axvspan(0.05, 0.29, color="#fff3cd", alpha=0.55, label="Phase II: Staggered Chiral")
    ax.axvspan(0.29, 0.82, color="#f0f0f0", alpha=0.7, label="Phase III: 0-flux (Van Hove)")
    ax.plot(jbs, [r["mean_cos_phi"] for r in sw_t8], "o-", color="#1f6feb", lw=1.9, ms=4.5,
            label=r"Flat 8x8 $\langle\cos\Phi_p\rangle$")
    ax.plot(jbs, [r["mean_abs_sin_phi"] for r in sw_t8], "s--", color="#d9534f", lw=1.8, ms=4.2,
            label=r"Flat 8x8 $\langle|\sin\Phi_p|\rangle$")
    ax.plot(jbs, [r["mean_abs_sin_phi"] for r in sw_n100], "^:", color="#8e44ad", lw=1.6, ms=4.0,
            label=r"Emerg. N100 $\langle|\sin\Phi_p|\rangle$")
    ax.set_xlim(-0.01, 0.82)
    ax.set_ylim(-1.1, 1.12)
    ax.set_xlabel(r"Bare Wilson magnetic coupling $J_B$")
    ax.set_ylabel(r"Plaquette flux order parameters")
    ax.set_title(r"(a) Unified Wilson-Dirac Phase Diagram ($F = E_{\mathrm{vac}} + J_B\sum(1-\cos\Phi_p)$)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2, ncol=2)

    # --- Panel (b): Live Persistent Vacuum Currents & Exact Affleck-Marston Formula ---
    ax = axes[0, 1]
    i_t8 = [r["mean_abs_I"] for r in sw_t8]
    i_analytic = [2.0 * r["J_B"] * r["mean_abs_sin_phi"] for r in sw_t8]
    sw_n64 = d43b["jb_phase_diagram"]["Cryst_2D_N64_err10"]["sweep"]
    ax.plot(jbs, i_t8, "o-", color="#1f6feb", lw=2.0, ms=5.0, label=r"Flat 8x8 measured $\langle|I_{uv}|\rangle$")
    ax.plot(jbs, i_analytic, "x", color="#111111", ms=6.5, mew=1.6,
            label=r"Exact staggered law $2 J_B |\sin\Phi_0|$")
    ax.plot(jbs, [r["max_abs_I"] for r in sw_n64], "s--", color="#d9534f", lw=1.6, ms=4.2,
            label=r"Emerg. N64 err10 $\max|I_{uv}|$")
    ax.plot(jbs, [r["max_abs_I"] for r in sw_n100], "^:", color="#2ea043", lw=1.6, ms=4.2,
            label=r"Emerg. N100 best $\max|I_{uv}|$")
    ax.annotate("Screening halo persists\naround KZ loops ($J_B=0.80$)",
                xy=(0.80, 0.107), xytext=(0.43, 0.142),
                arrowprops=dict(arrowstyle="->", color="#d9534f", lw=1.1),
                fontsize=7.8, color="#b02a2a", fontweight="bold")
    ax.set_xlim(-0.01, 0.83)
    ax.set_ylim(-0.005, 0.215)
    ax.set_xlabel(r"Bare Wilson magnetic coupling $J_B$")
    ax.set_ylabel(r"Persistent vacuum bond current $|I_{uv}|$")
    ax.set_title(r"(b) Staggered Affleck-Marston Currents ($|I|=p_e J_B |\sin\Phi_0|$, 8-digit match)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.4)

    # --- Panel (c): Universal Zero-Casimir Crossing & Fixed-Valence Dislocation Mass Flip ---
    ax = axes[1, 0]
    c64 = [r["casimir_pct"] for r in sw_n64]
    c100 = [r["casimir_pct"] for r in sw_n100]
    d10 = d43c["fixed_valence_2swap_mass"]["T2_10x10"]
    jb_d = [r["J_B"] for r in d10]
    c_2sw = [r["def_casimir_pct"] for r in d10]
    dE_2sw = [r["dE_vac_2swap"] for r in d10]

    l1 = ax.plot(jbs, c100, "o-", color="#1f6feb", lw=1.8, ms=4.2, label="Casimir % (Emerg. N100)")
    l2 = ax.plot(jbs, c64, "s--", color="#2ea043", lw=1.5, ms=3.8, label="Casimir % (Emerg. N64 err10)")
    l3 = ax.plot(jb_d, c_2sw, "^:", color="#8e44ad", lw=1.5, ms=4.0, label="Casimir % (T2 10x10 2-swap)")
    ax.axhline(0.0, color="#444444", lw=1.0, ls="-")
    ax.axvline(0.073, color="#e67e22", lw=1.3, ls="--")
    ax.set_xlabel(r"Bare Wilson magnetic coupling $J_B$")
    ax.set_ylabel("Casimir defect contrast (%)", color="#1f6feb")
    ax.set_xlim(-0.01, 0.82)
    ax.set_ylim(-13.0, 21.0)

    ax2 = ax.twinx()
    l4 = ax2.plot(jb_d, dE_2sw, "D-", color="#d9534f", lw=2.0, ms=4.5,
                  label=r"Dislocation mass $\Delta E_1$ ($k=4$ 2-swap)")
    ax2.set_ylabel(r"2-swap dislocation rest mass $\Delta E_1$", color="#d9534f")
    ax2.set_ylim(-0.14, 0.25)
    ax2.grid(False)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, fontsize=7.2)
    ax.set_title(r"(c) Zero-Casimir Point ($J_{B,\mathrm{Cas}}\approx 0.073$) & Dislocation Mass Flip")

    # --- Panel (d): Hadamard/Clifford Ceiling & Self-Assembly Scaling (N=64, 100) ---
    ax = axes[1, 1]
    asm = d43c["random_assembly_scaling"]
    ks_vals = [0.00, 0.10, 0.50]
    n64_pl = [r["n_plaq"] for r in asm if r["N"] == 64]
    n100_pl = [r["n_plaq"] for r in asm if r["N"] == 100]
    n64_pstd = [r["pe_std"] for r in asm if r["N"] == 64]
    n100_pstd = [r["pe_std"] for r in asm if r["N"] == 100]

    xpos = np.arange(len(ks_vals))
    w = 0.34
    ax.bar(xpos - w / 2, [100.0 * p / 64.0 for p in n64_pl], width=w, color="#1f6feb",
           label="N=64: plaquette fill (% of 64)")
    ax.bar(xpos + w / 2, [100.0 * p / 100.0 for p in n100_pl], width=w, color="#2ea043",
           label="N=100: plaquette fill (% of 100)")
    for i, (p64, p100, s64, s100) in enumerate(zip(n64_pl, n100_pl, n64_pstd, n100_pstd)):
        ax.text(i - w / 2, 100.0 * p64 / 64.0 + 1.8, f"{p64}/64\nstd={s64:.2f}",
                ha="center", va="bottom", fontsize=7.4, color="#144a9e", fontweight="bold")
        ax.text(i + w / 2, 100.0 * p100 / 100.0 + 1.8, f"{p100}/100\nstd={s100:.2f}",
                ha="center", va="bottom", fontsize=7.4, color="#1c6e2c", fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels([r"$\kappa_{\mathrm{surf}}=0.00$" + "\n(bare Lieb, p_max=4)",
                        r"$\kappa_{\mathrm{surf}}=0.10$" + "\n(>0.021, p_max=3)",
                        r"$\kappa_{\mathrm{surf}}=0.50$" + "\n(flat-monog., p_max=3)"], fontsize=8.0)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Assembled 2D plaquette fill (%)")
    ax.set_title(r"(d) Hadamard Bound ($\kappa_c=0.021$) & Random Assembly Scaling")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax.text(0.03, 0.96,
            r"Flat 2D $\pi$-torus metastable at $\kappa_{\mathrm{surf}}=0$ (0/64 melted, barrier $+0.160$)" + "\n"
            + r"True global ground state above $\kappa_c = 0.0210$ (beats $Q_4$ & $K_{4,4}$)",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff8e1", edgecolor="#d4a017", alpha=0.95))

    fig.suptitle(r"Part XLIII: Unified $(J_B)$ Phase Diagram, Affleck-Marston Currents, Zero-Casimir Point & Droplet Bound",
                 fontsize=11.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png_path = os.path.join(out_dir, "fig43_2_jb_phase_diagram_and_droplets.png")
    pdf_path = os.path.join(out_dir, "fig43_2_jb_phase_diagram_and_droplets.pdf")
    fig.savefig(png_path, dpi=220, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def main():
    out_dir = "figures/part43"
    os.makedirs(out_dir, exist_ok=True)
    d43a = load_json("results/part43/part43a_u1_maxwell_results.json")
    d43b = load_json("results/part43/part43b_jb_xray_results.json")
    d43c = load_json("results/part43/part43c_droplet_and_dislocation_results.json")
    d43d = load_json("results/part43/part43d_hodge_audit_results.json")

    p1 = make_fig1(d43a, d43b, d43c, d43d, out_dir)
    p2 = make_fig2(d43b, d43c, out_dir)
    print("Generated polished figures:")
    for p in p1 + p2:
        sz = os.path.getsize(p) / 1024.0
        print(f"  {p} ({sz:.1f} KB)")


if __name__ == "__main__":
    main()