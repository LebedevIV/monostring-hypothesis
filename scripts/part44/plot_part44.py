import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1(d44a, d44d, out_dir):
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), dpi=220)

    # --- Panel (a): N=144 Bare Energies (Nanotube vs 2D Torus vs Q4 & Graphene vs K33) ---
    ax = axes[0]
    bk = d44a["bare_and_heat_kernel"]
    items = [
        ("T2_12x12_pi (2D isotropic, err2=0)", "2D Torus\n12x12\n(err2=0)", "#1f6feb"),
        ("T2_18x8_pi  (2D rect, err2=0)", "2D Rect\n18x8\n(err2=0)", "#4c8bf5"),
        ("C24_x_C6_pi (1D nanotube, err2=0)", "1D Tube\nC24xC6\n(err2=0)", "#e67e22"),
        ("9xQ4_pi     (0D Clifford, p_e=3)", "0D Drop\n9xQ4\n(p_e=3)", "#d9534f"),
        ("Graphene_144 (k=3 flat, 0-flux)", "k=3 Flat\nGraphene\n(0-flux)", "#2ea043"),
        ("24xK33_U1   (k=3 DFT droplet)", "k=3 Drop\n24xK33\n(DFT)", "#8e44ad"),
    ]
    x = np.arange(len(items))
    vals = [abs(bk[k]["E_vac_per_N"]) for k, _, _ in items]
    cols = [c for _, _, c in items]
    ax.bar(x, vals, color=cols, width=0.62, alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in items], fontsize=7.3)
    ax.set_ylim(0.72, 1.055)
    ax.set_ylabel(r"Vacuum binding energy $|E_{\mathrm{vac}}|/N$")
    ax.set_title(r"(a) $N=144$ Nanotube Counterexample ($C_{24}\times C_6$)")
    ax.annotate(r"Nanotube beats 2D" + "\n" + r"by $-0.0054$/site!",
                xy=(2, 0.9645), xytext=(0.15, 1.015),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
                fontsize=7.6, color="#b02a2a", fontweight="bold")

    # --- Panel (b): Two-Sided Spectral No-Go Theorem (alpha > 0 vs alpha < 0) ---
    ax = axes[1]
    s_vals = [0.1, 0.2, 0.5, 1.0, 2.0]
    for key, lbl, col, mk in (
        ("T2_12x12_pi (2D isotropic, err2=0)", r"2D $\pi$-Torus $12\times 12$", "#1f6feb", "o"),
        ("C24_x_C6_pi (1D nanotube, err2=0)", r"1D Nanotube $C_{24}\times C_6$", "#e67e22", "s"),
        ("9xQ4_pi     (0D Clifford, p_e=3)", r"0D Droplet $9\times Q_4$ ($e^{-4s}$)", "#d9534f", "^"),
    ):
        ys = [bk[key]["heat_kernel_per_N"][str(s)] for s in s_vals]
        ax.plot(s_vals, ys, marker=mk, color=col, lw=1.8, ms=4.8, label=lbl)
    neg = d44d["part44a_negative_hk_closure"]
    ax.plot([1.0], [neg["Rand_k4_Exp_Z2"]["HK_s1"]], marker="*", color="#2ea043", ms=10.0, linestyle="None",
            label=r"Rand $k=4$ Exp. (beats $\pi$-2D at $\alpha<0$!)")
    ax.set_xlabel(r"Heat-kernel diffusion parameter $s$")
    ax.set_ylabel(r"Normalized heat kernel $\mathrm{Tr}(e^{-s H^2})/N$")
    ax.set_ylim(-0.02, 0.78)
    ax.set_title(r"(b) Two-Sided Spectral No-Go ($\alpha>0$ & $\alpha<0$)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.1)
    ax.text(0.32, 0.48,
            r"$\alpha>0$: Jensen $\Rightarrow Q_4 < \mathrm{Tube} < T^2$" + "\n"
            + r"$\alpha=-0.6$: Expander $(-1.019) < T^2 (-1.016)$",
            transform=ax.transAxes, fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff8e1", edgecolor="#d4a017", alpha=0.95))

    # --- Panel (c): Mean-Field Hubbard U_H Nanotube Gap Suppression ---
    ax = axes[2]
    hub = d44a["hubbard_decompactification"]
    us = [r["U_H"] for r in hub]
    red = [r["gap_reduction_pct"] for r in hub]
    dt12 = [r["Delta_T12"] for r in hub]
    l1 = ax.plot(us, red, "o-", color="#1f6feb", lw=2.0, ms=4.8, label="Nanotube gap reduction (%)")
    ax.set_xlabel(r"Hubbard chiral repulsion $U_H$")
    ax.set_ylabel("Nanotube Casimir gap reduction (%)", color="#1f6feb")
    ax.set_ylim(-5, 108)
    ax2 = ax.twinx()
    l2 = ax2.plot(us, dt12, "s--", color="#d9534f", lw=1.7, ms=4.2, label=r"Chiral mass gap $\Delta_{\mathrm{MF}}$ ($T^2_{12\times 12}$)")
    ax2.set_ylabel(r"Self-consistent chiral gap $\Delta_{\mathrm{MF}}$", color="#d9534f")
    ax2.set_ylim(-0.15, 3.85)
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center left", frameon=True, fontsize=7.3)
    ax.set_title("(c) Hubbard Gap Crushes Nanotube 87%–99% (No Flip)")

    fig.tight_layout()
    p_png = os.path.join(out_dir, "fig44_1_spectral_nogo_and_nanotube.png")
    p_pdf = os.path.join(out_dir, "fig44_1_spectral_nogo_and_nanotube.pdf")
    fig.savefig(p_png, dpi=220, pil_kwargs={"optimize": True})
    fig.savefig(p_pdf)
    plt.close(fig)
    return p_png, p_pdf


def make_fig2(d44b, d44c, d44d, d44e, d44f, out_dir):
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.4,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), dpi=220)

    # --- Panel (a): Dimensional Gauge Hierarchy (max c_NA & mean c_NA) ---
    ax = axes[0, 0]
    g44b = d44b["graphs"]
    glist = [
        ("T2_10x10_flat", "2D Flat\n10x10"),
        ("T3_6x6x6_flat", "3D Flat\n6x6x6"),
        ("Cryst_2D_N36_E0", "Emerg 2D\nN36 E=0"),
        ("K23_frustrated", r"$K_{2,3}$" + "\n(3 sq.)"),
        ("Cryst_2D_N64_best", "Emerg 2D\nN64 best"),
        ("Cryst_2D_N100_best", "Emerg 2D\nN100 best"),
        ("Cryst_3D_N216_best", "Emerg 3D\nN216 KZ"),
    ]
    x = np.arange(len(glist))
    w = 0.36
    mc = [g44b[k]["su2_diagnostics"]["mean_c_NA"] for k, _ in glist]
    xc = [g44b[k]["su2_diagnostics"]["max_c_NA"] for k, _ in glist]
    ax.bar(x - w / 2, mc, width=w, color="#1f6feb", label=r"Mean $c_{\mathrm{NA}}$")
    ax.bar(x + w / 2, xc, width=w, color="#d9534f", alpha=0.88, label=r"Max $c_{\mathrm{NA}}$ (ceiling $=2.0$)")
    ax.axhline(2.0, color="#333333", ls=":", lw=1.2)
    ax.annotate("91.6% non-Abelian\nmax=1.963 (98.2% ceil)\nd(SU2-U1)=-0.511",
                xy=(6.18, 1.963), xytext=(2.5, 1.48),
                arrowprops=dict(arrowstyle="->", color="#b02a2a", lw=1.2),
                fontsize=7.6, color="#b02a2a", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#d9534f", alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in glist], fontsize=7.6)
    ax.set_ylim(0, 2.22)
    ax.set_ylabel(r"Gauge-invariant commutator $c_{\mathrm{NA}}$")
    ax.set_title(r"(a) Emergent Gauge Hierarchy: Flat ($\mathbb{Z}_2$) $\to$ 2D ($U(1)$) $\to$ 3D ($SU(2)$)")
    ax.legend(loc="upper left", frameon=True)

    # --- Panel (b): 3D Yang-Mills Awakening Curve vs n_swaps on T3_6x6x6 ---
    ax = axes[0, 1]
    curve = d44d["curvature_3d_threshold_curve"]
    sw = np.array([r["n_swaps"] for r in curve])
    sinp = np.array([r["su2_diag"]["mean_sin_phi"] for r in curve])
    maxc = np.array([r["su2_diag"]["max_c_NA"] for r in curve])
    fna = np.array([100.0 * r["su2_diag"]["frac_nonabelian_gt005"] for r in curve])

    l1 = ax.plot(sw, maxc, "o-", color="#d9534f", lw=2.0, ms=5.0, label=r"Max commutator $c_{\mathrm{NA}}$")
    l2 = ax.plot(sw, sinp * 2.0, "s--", color="#1f6feb", lw=1.6, ms=4.2, label=r"$2\langle\sin\Phi_p\rangle$ ($U(1)$ chiral order)")
    ax.axvspan(0, 1.5, color="#e8f1ff", alpha=0.7)
    ax.axvspan(1.5, 10, color="#fff3cd", alpha=0.55)
    ax.axvspan(10, 68, color="#fdecea", alpha=0.55)
    ax.set_xlim(-1.5, 67)
    ax.set_ylim(-0.08, 2.18)
    ax.set_xlabel(r"Injected $k=6$ 2-swap dislocations $n_{\mathrm{swap}}$ on $T^3_{6\times 6\times 6}$")
    ax.set_ylabel(r"Non-Abelian $c_{\mathrm{NA}}$ & chiral order")
    ax2 = ax.twinx()
    l3 = ax2.plot(sw, fna, "^:", color="#2ea043", lw=1.7, ms=4.8, label=r"Non-Abelian pair fraction (%)")
    ax2.set_ylabel("Non-Abelian pairs $c_{\\mathrm{NA}}>0.05$ (%)", color="#2ea043")
    ax2.set_ylim(-4, 108)
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, fontsize=7.2)
    ax.text(2.2, 1.25, "GF(2) fails\n(U(1) only)", fontsize=7.1, color="#8a6d00", fontweight="bold")
    ax.text(22, 1.55, r"Yang-Mills $SU(2)$ ignition ($n_c \in (8,16)$)", fontsize=7.3, color="#b02a2a", fontweight="bold")
    ax.set_title(r"(b) 3-Stage 3D Gauge Awakening: $\mathbb{Z}_2 \to U(1) \to SU(2)$")

    # --- Panel (c): Full Gauge Group Tower on Curved Bulk 3D (N=216) ---
    ax = axes[1, 0]
    e_z2 = -240.98848
    e_su3 = d44c["su3_gauge_ladder"]["Cryst_3D_N216_best"]["E_su3"]
    e_u1 = d44f["E_u1"]
    e_u2_trap = d44e["Cryst_3D_N216_best"]["E_u2_polar"]
    e_u3 = d44f["u3_from_direct_sum"]["strong_5e-2"]["E_final"]
    e_su2 = d44f["E_su2"]
    e_u2_opt = d44f["u2_from_su2"]["E_final"]

    bars = [
        ("Z2-SA\n(75% pi)", abs(e_z2), "#7f8c8d"),
        ("Pure SU(3)\n(det=-1 trap)", abs(e_su3), "#c0392b"),
        ("Abelian\nU(1)", abs(e_u1), "#2980b9"),
        ("U(2) rand\n(det!=1 trap)", abs(e_u2_trap), "#95a5a6"),
        ("U(3)\nSU(2)+U(1)", abs(e_u3), "#8e44ad"),
        ("SU(2) &\nU(2)->SU(2)", abs(e_su2), "#27ae60"),
    ]
    xb = np.arange(len(bars))
    yb = [v for _, v, _ in bars]
    ax.bar(xb, yb, color=[c for _, _, c in bars], width=0.58, alpha=0.92)
    for i, v in enumerate(yb):
        ax.text(i, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for lbl, _, _ in bars], fontsize=7.6)
    ax.set_ylim(239.5, 246.5)
    ax.set_ylabel(r"Vacuum binding $|E_{\mathrm{vac}}|$ per color (3D $N=216$)")
    ax.set_title(r"(c) Gauge Group Tower: Pure $SU(3)$ Parity Penalty vs. Optimal $SU(2)$")
    ax.annotate(r"$\det(-I_3)=-1 \notin SU(3)$" + "\n" + r"$\Rightarrow \mathbb{Z}_3$ center ($-\frac{1}{2}$)",
                xy=(1, abs(e_su3) + 0.25), xytext=(0.08, 244.85),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
                fontsize=7.3, color="#a93226", fontweight="bold")

    # --- Panel (d): Direct Stability / Splitting Tests (part44c & part44f) ---
    ax = axes[1, 1]
    tests = [
        ("U(1) + 1e-3 kick\n-> SU(2) roll\n(Tachyonic!)", d44c["abelian_instability_test"]["Cryst_3D_N216_best"]["delta_roll_minus_u1"], "#d9534f"),
        ("U(2) from SU(2)\n+ 1e-3 kick\n(det -> +1!)", d44f["u2_from_su2"]["d_vs_su2"], "#27ae60"),
        ("U(3) from SU2+U1\n+ 1e-3 kick\n(Splits exact!)", d44f["u3_from_direct_sum"]["tiny_1e-3"]["d_vs_direct_sum"], "#8e44ad"),
        ("U(3) from SU2+U1\n+ 5e-2 kick\n(Snaps back!)", d44f["u3_from_direct_sum"]["strong_5e-2"]["d_vs_direct_sum"], "#6c3483"),
    ]
    xt = np.arange(len(tests))
    yt = [v for _, v, _ in tests]
    ax.bar(xt, yt, color=[c for _, _, c in tests], width=0.52, alpha=0.9)
    ax.axhline(0.0, color="#222222", lw=1.1)
    ax.text(0, yt[0] - 0.035, f"{yt[0]:+.4f}\n(UNSTABLE!)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#b02a2a")
    for i in (1, 2, 3):
        ax.text(i, 0.015, f"{yt[i]:+.1e}\n(STABLE, 12 digits)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1e6b34")
    ax.set_xticks(xt)
    ax.set_xticklabels([lbl for lbl, _, _ in tests], fontsize=7.5)
    ax.set_ylim(-0.62, 0.14)
    ax.set_ylabel(r"Energy change $\Delta E$ after non-Abelian kick")
    ax.set_title(r"(d) Tachyonic $U(1)\to SU(2)$ vs. Exact $U(3)\to SU(2)\oplus U(1)$ Splitting")
    ax.text(0.42, 0.14,
            r"On 3D $N=216$: $E_{U(3)} = \frac{2}{3}E_{SU(2)} + \frac{1}{3}E_{U(1)}$" + "\n"
            + r"exact to 12 digits ($\langle c_{\mathrm{NA}}\rangle_{U(3)} = \sqrt{2/3}\,\langle c_{\mathrm{NA}}\rangle_{SU(2)}$)",
            transform=ax.transAxes, fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5eef8", edgecolor="#8e44ad", alpha=0.95))

    fig.tight_layout()
    p_png = os.path.join(out_dir, "fig44_2_su2_yang_mills_and_u3_splitting.png")
    p_pdf = os.path.join(out_dir, "fig44_2_su2_yang_mills_and_u3_splitting.pdf")
    fig.savefig(p_png, dpi=220, pil_kwargs={"optimize": True})
    fig.savefig(p_pdf)
    plt.close(fig)
    return p_png, p_pdf


def main():
    out_dir = "figures/part44"
    os.makedirs(out_dir, exist_ok=True)
    d44a = load_json("results/part44/part44a_nanotube_nogo_results.json")
    d44b = load_json("results/part44/part44b_su2_results.json")
    d44c = load_json("results/part44/part44c_su2_su3_audit_results.json")
    d44d = load_json("results/part44/part44d_u3_and_threshold_results.json")
    d44e = load_json("results/part44/part44e_u3_polar_results.json")
    d44f = load_json("results/part44/part44f_u3_kramers_results.json")

    p1 = make_fig1(d44a, d44d, out_dir)
    p2 = make_fig2(d44b, d44c, d44d, d44e, d44f, out_dir)
    print("Generated Part XLIV figures:")
    for p in p1 + p2:
        print(f"  {p} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()