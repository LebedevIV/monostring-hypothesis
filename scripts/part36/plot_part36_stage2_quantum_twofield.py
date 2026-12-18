#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication Figure Generator for Part XXXVI Stage 2 (v2 Polished — Zero Overlaps)
(Kaggle Dual-T4 GPU: Autograd MERA Ceiling & 1,638,400-D Fully Quantized Two-Field QFT)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    with open("kaggle_t4x2_part36_stage2_quantum_twofield.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.size": 8.7,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.7,
        "legend.fontsize": 7.1,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2))
    fig.suptitle(
        r"Part XXXVI (Stage 2, Kaggle GPU T4$\times$2): $N=16$ MERA Autograd Ceiling & 1,638,400-D Fully Quantized Two-Field QFT",
        fontsize=11.4, fontweight="bold", y=0.985,
    )

    # --- Panel (a): GPU Autograd MERA Depth-1 vs Depth-2 ---
    ax = axes[0, 0]
    pA = data["partA_gpu_autograd_mera_N16"]
    ells = np.arange(1, 9)
    ax.plot(ells, pA["exact_m0"]["geometry"]["s_block_profile"],
            "ko-", lw=2.3, ms=5.5,
            label=rf"Exact Massless Dirac ($m_e=0$, $c={pA['exact_m0']['geometry']['c_eff']:.2f}$, $r_{{\mathrm{{RT}}}}=0.9998$)")
    ax.plot(ells, pA["u1_mera_m0_depth1"]["geometry"]["s_block_profile"],
            "r:^", lw=1.7, ms=4.5,
            label=rf"$U(1)$ MERA Depth-1 (32p: $E=96.6\%$, $F={pA['u1_mera_m0_depth1']['manybody_fidelity_12870D']:.3f}$)")
    ax.plot(ells, pA["u1_mera_m0_depth2"]["geometry"]["s_block_profile"],
            "g--s", lw=2.1, ms=5.0,
            label=rf"$U(1)$ MERA Depth-2 (56p: $E=98.0\%$, $F={pA['u1_mera_m0_depth2']['manybody_fidelity_12870D']:.3f}$, $r_{{\mathrm{{RT}}}}=0.9998$)")
    ax.plot(ells, pA["exact_m070"]["geometry"]["s_block_profile"],
            "b-o", lw=2.1, ms=5.0, label=r"Exact Massive Dirac ($m_e=0.70$, Compton saturation)")
    ax.plot(ells, pA["u1_mera_m070_depth2"]["geometry"]["s_block_profile"],
            "c--v", lw=2.0, ms=4.8,
            label=rf"$U(1)$ MERA Depth-2 ($m_e=0.70$: $E=99.996\%$, $F={pA['u1_mera_m070_depth2']['manybody_fidelity_12870D']:.5f}$)")
    ax.set_title(r"(a) GPU Autograd Ceiling: 1-Root $U(1)$ MERA vs. Real Dirac Sea ($N=16$)", fontweight="bold")
    ax.set_xlabel(r"Contiguous Block Length $\ell_A$")
    ax.set_ylabel(r"Entanglement Entropy $S(\rho_A)$")
    ax.set_ylim(0.25, 1.42)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", framealpha=0.93, bbox_to_anchor=(0.995, 0.56))

    # --- Panel (b): Virtual-Boson Binding Energy & Dressed Electron Mass (1.64M-D QFT) ---
    ax = axes[0, 1]
    pC = data["partC_fully_quantized_twofield_N6"]["m0_005_unique_branch_d4"]
    gs = [r["g"] for r in pC]
    ebinds = [r["virtual_boson_binding_energy_Ebind"] for r in pC]
    masses = [r["dressed_electron_mass_E1_minus_Evac"] for r in pC]

    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    l1 = ax.plot(gs, ebinds, "r-s", lw=2.3, ms=5.8,
                 label=r"Virtual-Boson Binding Energy $E_{\mathrm{bind}} = E_{2e} - 2E_{1e} + E_{\mathrm{vac}}$")
    ax.set_xlabel(r"Quantum Yukawa Coupling $g$ (ZERO direct $e$–$e$ force in $\hat{H}$)")
    ax.set_ylabel(r"Two-Electron Binding Energy $E_{\mathrm{bind}}$", color="#b71c1c")
    ax.tick_params(axis="y", labelcolor="#b71c1c")
    ax.set_ylim(-0.44, 0.06)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    l2 = ax2.plot(gs, masses, "b--o", lw=2.0, ms=5.2,
                  label=r"Dressed Electron Mass $m_e^* = E_{1e} - E_{\mathrm{vac}}$")
    ax2.set_ylabel(r"Dressed Electron Mass $m_e^*$", color="#1565c0")
    ax2.tick_params(axis="y", labelcolor="#1565c0")
    ax2.set_ylim(0.47, 0.96)

    # Inset raised clearly above the blue dashed curve
    conv = data["partB_fock_convergence_N4"]["cutoff_sweep_g090"]
    ins = ax.inset_axes([0.09, 0.28, 0.42, 0.30])
    ds = [c["d_bos"] for c in conv]
    ebs = [c["virtual_boson_binding_energy_Ebind"] for c in conv]
    ins.plot(ds, ebs, "ko-", lw=1.6, ms=4.5)
    ins.set_title(r"$N=4$ Fock Audit ($g=0.90$)", fontsize=7.3, fontweight="bold")
    ins.set_xlabel(r"Boson Cutoff $d_{\mathrm{bos}}$", fontsize=6.6, labelpad=1.5)
    ins.set_ylabel(r"$E_{\mathrm{bind}}$", fontsize=6.6)
    ins.set_xticks(ds)
    ins.set_ylim(-0.155, -0.132)
    ins.tick_params(labelsize=6.4)
    ins.grid(True, alpha=0.3)
    ins.text(4.5, -0.1365, r"$d=4$ vs $6$: $0.19\%$ diff", fontsize=6.4, color="#1b5e20", fontweight="bold", ha="center")

    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left",
              bbox_to_anchor=(0.01, 0.85), framealpha=0.93, fontsize=6.8)
    ax.set_title(r"(b) Exact 1.64M-D QFT: Virtual-Boson Binding & Mass Dressing ($N=6, d=4$)", fontweight="bold")

    # --- Panel (c): Inter-Field Quantum Entanglement S_ent(Electrons : Bosons) & Higgs Bag ---
    ax = axes[1, 0]
    s_vac = [r["vac"]["S_ent_electron_boson"] for r in pC]
    s_2e = [r["two_electron"]["S_ent_electron_boson"] for r in pC]
    phi_vac = [r["vac"]["boson_mean_Phi"] for r in pC]
    phi_2e = [r["two_electron"]["boson_mean_Phi"] for r in pC]

    l1 = ax.plot(gs, s_vac, "b-o", lw=2.2, ms=5.5,
                 label=r"Vacuum Inter-Field Entanglement $S_{\mathrm{ent}}(\hat{\psi}:\hat{\Phi})$")
    l2 = ax.plot(gs, s_2e, "g-s", lw=2.3, ms=5.5,
                 label=r"2-Electron Bag Entanglement $S_{\mathrm{ent}}^{(2e)}(\hat{\psi}:\hat{\Phi})$")
    ax.set_xlabel(r"Quantum Yukawa Coupling $g$")
    ax.set_ylabel(r"Inter-Field Entanglement Entropy $S_{\mathrm{ent}}$ (nats)", color="#1b5e20")
    ax.grid(True, alpha=0.25)
    ax.set_ylim(-0.05, 1.38)

    ax2 = ax.twinx()
    l3 = ax2.plot(gs, phi_vac, "m--^", lw=1.8, ms=4.8, label=r"Vacuum Condensate $\langle\hat{\Phi}\rangle_{\mathrm{vac}}$")
    l4 = ax2.plot(gs, phi_2e, color="#ff6f00", ls=":", marker="v", lw=1.9, ms=4.8,
                  label=r"2-Electron Bag $\langle\hat{\Phi}\rangle_{2e}$ ($-77\%$ melt!)")
    ax2.set_ylabel(r"Mean Boson Condensate $\langle\hat{\Phi}\rangle$", color="#8e24aa")
    ax2.tick_params(axis="y", labelcolor="#8e24aa")
    ax2.set_ylim(-0.05, 1.12)

    # Placed cleanly in the wide white zone below the legend (zero overlap!)
    ax.annotate(
        r"Critical Peak ($g\approx 0.90$):" + "\n" + r"Vacuum locks into $\langle\Phi\rangle=+0.93$" + "\n" + r"$\Rightarrow S_{\mathrm{ent}}(\mathrm{vac})$ drops!",
        xy=(0.90, 0.550), xytext=(0.03, 0.56),
        arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.3),
        fontsize=7.0, fontweight="bold", color="#0d47a1",
        bbox=dict(boxstyle="round,pad=0.24", fc="#e3f2fd", ec="#1565c0"),
    )
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", framealpha=0.93, fontsize=6.6)
    ax.set_title(r"(c) Direct Quantum Entanglement Between Electron & Boson Fields", fontweight="bold")

    # --- Panel (d): Local Short-Range Two-Electron Bunching vs Z_2 Cat Control ---
    ax = axes[1, 1]
    rs = np.array([0, 1, 2, 3])
    c_2e_110 = pC[-1]["two_electron"]["electron_pairing_C_r"]
    c_2e_090 = pC[-2]["two_electron"]["electron_pairing_C_r"]
    c_vac_110 = pC[-1]["vac"]["electron_pairing_C_r"]
    c_cat_m0 = data["partC_fully_quantized_twofield_N6"]["m0_000_chiral_symmetric_d4"][-1]["vac"]["electron_pairing_C_r"]

    w = 0.20
    ax.axhline(0.0, color="black", lw=0.9)
    ax.bar(rs - 1.5 * w, c_2e_110, width=w, color="#d32f2f", edgecolor="black", lw=0.5,
           label=r"2-Electron Pair ($g=1.10, m_0=0.05$): sharp peak")
    ax.bar(rs - 0.5 * w, c_2e_090, width=w, color="#fb8c00", edgecolor="black", lw=0.5,
           label=r"2-Electron Pair ($g=0.90, m_0=0.05$)")
    ax.bar(rs + 0.5 * w, c_vac_110, width=w, color="#1976d2", edgecolor="black", lw=0.5,
           label=r"Unique Vacuum ($g=1.10, m_0=0.05$): $14\times$ smaller")
    ax.bar(rs + 1.5 * w, c_cat_m0, width=w, color="#9e9e9e", edgecolor="black", lw=0.5, hatch="//",
           label=r"$\mathbb{Z}_2$ Cat Vacuum ($m_0=0$): flat $\pm 0.14$")

    ax.set_xticks(rs)
    ax.set_xticklabels([r"$r=0$ (Same Site)", r"$r=1$", r"$r=2$", r"$r=3$"])
    ax.set_xlabel(r"Spatial Separation $r$ Between $e_\uparrow$ and $e_\downarrow$")
    ax.set_ylabel(r"Connected Correlation $C_{\mathrm{pair}}(r)$")
    ax.set_ylim(-0.225, 0.172)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower center", ncol=2, framealpha=0.94, fontsize=6.4, columnspacing=0.9)
    ax.set_title(r"(d) Local Virtual-Boson Electron Bunching vs. Global $\mathbb{Z}_2$ Cat Control", fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig("part36_stage2_quantum_twofield_figure.png", dpi=220, pil_kwargs={"optimize": True})
    fig.savefig("part36_stage2_quantum_twofield_figure.pdf")
    plt.close(fig)
    print("Saved polished part36_stage2_quantum_twofield_figure.png and .pdf!")


if __name__ == "__main__":
    main()