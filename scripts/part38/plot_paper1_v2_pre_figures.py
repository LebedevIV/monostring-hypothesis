#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Final Neon-Edition Vector Figure Suite for Paper #1 (Physical Review E / Chaos)
===============================================================================
Clean APS/PRE typography (serif/STIX, zero colored callout boxes, exact +/- 1 SE).
Highlights the exact sqrt(2) 2-DOF (CM translation + Poschl-Teller shape mode)
broadening law and causal ablation proof (Ensemble A vs B vs Full GPU Gibbs Bath).
"""

import json
import os
import math
import numpy as np
from scipy.stats import fisher_exact
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def setup_pre_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.titlesize": 9.4,
        "axes.labelsize": 9.1,
        "legend.fontsize": 7.3,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "axes.linewidth": 0.85,
        "lines.linewidth": 1.55,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })


def gaussian_conv(v_fine, p0_fine, v_targets, sigma_v):
    if sigma_v < 1e-9:
        return np.array([float(np.interp(vt, v_fine, p0_fine)) for vt in v_targets])
    dv = np.diff(v_fine)
    w = np.zeros_like(v_fine)
    w[:-1] += 0.5 * dv
    w[1:] += 0.5 * dv
    out = np.empty(len(v_targets), dtype=np.float64)
    for i, vt in enumerate(v_targets):
        kern = np.exp(-0.5 * ((v_fine - vt) / sigma_v) ** 2)
        out[i] = float(np.sum(p0_fine * kern * w) / max(np.sum(kern * w), 1e-18))
    return out


def main():
    setup_pre_style()
    json_p = "results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json" if os.path.exists("results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json") else "kaggle_t4x2_phi4_dsg_clean_v3.json"
    with open(json_p, "r", encoding="utf-8") as f:
        D = json.load(f)

    M_phi4 = D["specs"]["phi4"]["M_kink"]
    t1 = D["test1_t0_maps"]
    t3 = D["test3_phi4_zero_drag_and_convolution"]
    t4 = D["test4_phi4_2d_phase_diagram"]
    t5 = D["test5_phi4_rigor"]
    t6 = D["test6_dsg_4channel_branching"]

    vc = np.concatenate([t1["phi4_global"]["v"], t1["phi4_fine1"]["v"], t1["phi4_fine2"]["v"]])
    ec = np.concatenate([t1["phi4_global"]["esc"], t1["phi4_fine1"]["esc"], t1["phi4_fine2"]["esc"]]).astype(np.float64)
    _, uidx = np.unique(vc, return_index=True)
    v_fine, p0_fine = vc[uidx], ec[uidx]

    # Print exact 1-DOF (T/2M) vs 2-DOF (T/M) RMSE table + causal ablation Fisher p-values
    print("=== Exact 1-DOF (sqrt(T/2M)) vs 2-DOF (sqrt(T/M)) RMSE Verification ===")
    for row in t3["convolution_fits"]:
        Tv = row["T_eff"]
        vs = row["v"]
        p_obs = np.array(row["p_obs"])
        sig_1d = math.sqrt(Tv / (2.0 * M_phi4))
        sig_2d = math.sqrt(Tv / M_phi4)
        p_1d = gaussian_conv(v_fine, p0_fine, vs, sig_1d)
        p_2d = gaussian_conv(v_fine, p0_fine, vs, sig_2d)
        rmse_1d = math.sqrt(float(np.mean((p_1d - p_obs) ** 2)))
        rmse_2d = math.sqrt(float(np.mean((p_2d - p_obs) ** 2)))
        r_true = row["sigma_eff"] / sig_1d
        print(f"  T={Tv:7.1e} | sig_imp(1D)={sig_1d:.2e} | sig_eff={row['sigma_eff']:.2e} | R_true={r_true:.2f}x "
              f"| RMSE(1D)={rmse_1d:.3f} -> RMSE(2D)={rmse_2d:.3f} (fit={row['rmse_fit']:.3f})")

    # Exact-Relativity Causal Ablation data (verify_sqrt2_ablation_exact_lorentz.json, N_MC=256 vs GPU 128)
    # Showing all 5 probes across T=1e-5 & 5e-5 where 1-DOF (A) fails significantly (p_AC < 0.04) while 2-DOF (B) passes!
    ablation_5bars = [
        ("Win 1\n" + r"($10^{-5}$)",          254, 256, 217, 256, 108, 128),
        ("Win 2\n" + r"($10^{-5}$)",          185, 256, 144, 256,  76, 128),
        ("Win 1\n" + r"($5\times 10^{-5}$)",  205, 256, 136, 256,  79, 128),
        ("Win 2\n" + r"($5\times 10^{-5}$)",  119, 256,  88, 256,  45, 128),
        ("Deep\n"  + r"($5\times 10^{-5}$)",   31, 256,  66, 256,  27, 128),
    ]
    print("\n=== Exact-Relativity Causal Ablation Fisher Tests (N_MC=256 vs GPU 128) ===")
    for lbl, nA, mA, nB, mB, nC, mC in ablation_5bars:
        _, pAC = fisher_exact([[nA, mA - nA], [nC, mC - nC]])
        _, pBC = fisher_exact([[nB, mB - nB], [nC, mC - nC]])
        print(f"  {lbl.replace(chr(10),' '):22s} | A={100*nA/mA:5.1f}% vs C={100*nC/mC:5.1f}% (p_AC={pAC:.2e}) "
              f"| B={100*nB/mB:5.1f}% vs C (p_BC={pBC:.3f})")

    # =========================================================================
    # FIG 1: T=0 Phase-Immune Benchmark Maps
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))

    ax = axes[0, 0]
    vg = np.array(t1["phi4_global"]["v"]); eg = np.array(t1["phi4_global"]["esc"])
    ax.fill_between(vg, 0, eg, step="mid", color="#1f4e79", alpha=0.72, lw=0)
    ax.axvline(0.2602, color="#b22222", ls="--", lw=1.0, label=r"$v_{\mathrm{cr}} \approx 0.260$")
    ax.set_xlim(0.180, 0.272); ax.set_ylim(-0.04, 1.12)
    ax.set_xlabel(r"Impact velocity $v_{\mathrm{in}}$"); ax.set_ylabel(r"$T=0$ escape indicator $P_0$")
    ax.set_title(r"(a) $\phi^4$ global $T=0$ map ($\Delta v = 2\times 10^{-4}$)")
    ax.legend(loc="upper left", frameon=False)

    ax = axes[0, 1]
    vf1 = np.array(t1["phi4_fine1"]["v"]); ef1 = np.array(t1["phi4_fine1"]["esc"])
    ax.fill_between(vf1, 0, ef1, step="mid", color="#2c7fb8", alpha=0.75, lw=0)
    ax.axvline(0.1969, color="#b22222", ls="-", lw=1.0, label=r"Win 1 ($0.1969$)")
    ax.axvline(0.2040, color="#d95f02", ls="--", lw=1.0, label=r"Bion 1R ($0.2040$)")
    ax.set_xlim(0.190, 0.205); ax.set_ylim(-0.04, 1.16)
    ax.set_xlabel(r"Impact velocity $v_{\mathrm{in}}$"); ax.set_ylabel(r"$P_0(v_{\mathrm{in}})$")
    ax.set_title(r"(b) $\phi^4$ first 2-bounce band ($\Delta v = 5\times 10^{-5}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#cccccc")

    ax = axes[1, 0]
    vf2 = np.array(t1["phi4_fine2"]["v"]); ef2 = np.array(t1["phi4_fine2"]["esc"])
    ax.fill_between(vf2, 0, ef2, step="mid", color="#2c7fb8", alpha=0.75, lw=0)
    ax.axvline(0.22545, color="#b22222", ls="-", lw=1.0, label=r"Win 2 ($0.22545$)")
    ax.axvline(0.22915, color="#d95f02", ls="--", lw=1.0, label=r"Bion 2R ($0.22915$)")
    ax.set_xlim(0.220, 0.260); ax.set_ylim(-0.04, 1.16)
    ax.set_xlabel(r"Impact velocity $v_{\mathrm{in}}$"); ax.set_ylabel(r"$P_0(v_{\mathrm{in}})$")
    ax.set_title(r"(c) $\phi^4$ higher-order fractal bands ($\Delta v = 5\times 10^{-5}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#cccccc")

    ax = axes[1, 1]
    vd = np.array(t1["dsg_eta075"]["v"]); cd = np.array(t1["dsg_eta075"]["code"])
    cmap_dsg = ListedColormap(["#444444", "#1b7837", "#2166ac", "#e66101"])
    ax.imshow(cd[None, :], aspect="auto", origin="lower", cmap=cmap_dsg, vmin=-0.5, vmax=3.5,
              extent=[vd[0], vd[-1], 0.0, 1.0])
    M_dsg = D["specs"]["dsg"]["M_kink"]
    ax.plot(vd, np.array(t1["dsg_eta075"]["E_out"]) / (2.0 * M_dsg), color="white", lw=1.25, alpha=0.96)
    handles = [
        Patch(fc="#444444", label="Bion (5)"),
        Patch(fc="#1b7837", label=r"True $K\bar{K}$ (63)"),
        Patch(fc="#2166ac", label="2-Oscillon (144)"),
        Patch(fc="#e66101", label="3-Oscillon (109)"),
        Line2D([0], [0], color="white", lw=1.5, label=r"$E_{\mathrm{out}}/2M$"),
    ]
    ax.legend(handles=handles, loc="lower left", ncol=2, fontsize=6.7, framealpha=0.88,
              facecolor="#222222", edgecolor="#666666", labelcolor="white")
    ax.set_xlim(0.080, 0.240); ax.set_ylim(0.0, 1.06)
    ax.set_xlabel(r"Impact velocity $v_{\mathrm{in}}$"); ax.set_ylabel(r"Channel / Energy fraction $E_{\mathrm{out}}/2M$")
    ax.set_title(r"(d) DSG ($\eta=0.75$) phase-immune 4-channel map")

    plt.tight_layout(pad=1.15)
    fig.savefig("fig1.pdf"); fig.savefig("fig1.png", dpi=200, pil_kwargs={"optimize": True})
    plt.close(fig)

    # =========================================================================
    # FIG 2: Dense 2D Phase Diagram (GPU PDE vs 2-DOF Theory)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True)
    v2d = np.array(t4["v"]); T2d = np.array(t4["T_eff"])
    mat_pde = np.array(t4["p_esc_matrix"])
    mat_th = np.vstack([gaussian_conv(v_fine, p0_fine, v2d, math.sqrt(Tv / M_phi4)) for Tv in T2d])
    y_idx = np.arange(len(T2d))
    y_labels = [r"$0$", r"$5\times 10^{-7}$", r"$2\times 10^{-6}$", r"$1\times 10^{-5}$", r"$5\times 10^{-5}$", r"$2\times 10^{-4}$"]

    axes[0].imshow(mat_pde, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
                   extent=[v2d[0] - 0.001, v2d[-1] + 0.001, -0.5, len(T2d) - 0.5])
    axes[0].set_title(r"(a) Zero-drag GPU PDE ($\gamma \equiv 0$, 17,280 runs)")
    axes[0].set_xlabel(r"Impact velocity $v_{\mathrm{in}}$"); axes[0].set_ylabel(r"Bath temperature $T_{\mathrm{eff}}$")
    axes[0].set_yticks(y_idx); axes[0].set_yticklabels(y_labels)

    im1 = axes[1].imshow(mat_th, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
                         extent=[v2d[0] - 0.001, v2d[-1] + 0.001, -0.5, len(T2d) - 0.5])
    axes[1].set_title(r"(b) 2-DOF theory $P_{\mathrm{conv}}(v, T)$ ($\sigma_{\mathrm{2DOF}}=\sqrt{T/M}$)")
    axes[1].set_xlabel(r"Impact velocity $v_{\mathrm{in}}$")

    fig.subplots_adjust(left=0.09, right=0.89, top=0.88, bottom=0.14, wspace=0.08)
    cax = fig.add_axes([0.905, 0.14, 0.018, 0.74])
    cb = fig.colorbar(im1, cax=cax); cb.set_label(r"Escape probability $P_{\mathrm{esc}}$")
    fig.savefig("fig2.pdf"); fig.savefig("fig2.png", dpi=200, pil_kwargs={"optimize": True})
    plt.close(fig)

    # =========================================================================
    # FIG 3: 1-DOF vs 2-DOF Convolution, R_true = sqrt(2), and Causal Ablation!
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.9))
    pdata = t3["probes_data"]
    T_vals = [0.0, 1e-7, 5e-7, 2e-6, 1e-5, 5e-5, 2e-4, 5e-4]
    T_plot = np.array([3e-8 if tv == 0.0 else tv for tv in T_vals])
    T_dense = np.geomspace(1e-7, 5e-4, 120)

    def get_curve(name):
        ys = [next(r["p_esc"] for r in pdata if r["name"] == name and r["T_eff"] == tv) for tv in T_vals]
        es = [next(r["se"] for r in pdata if r["name"] == name and r["T_eff"] == tv) for tv in T_vals]
        return np.array(ys), np.array(es)

    # (a) Window decoherence: 1-DOF (dashed) vs 2-DOF (solid) vs GPU data
    ax = axes[0, 0]
    for name, lbl, col, mk, vv in [
        ("above_vcr_control", r"$v=0.275 > v_{\mathrm{cr}}$ (control)", "#222222", "D", 0.275),
        ("win1_2b_center", r"Win 1 ($0.1969$, $\Delta v=0.0112$)", "#1f4e79", "o", 0.1969),
        ("win2_2b_center", r"Win 2 ($0.22545$, $\Delta v=0.0044$)", "#b22222", "s", 0.22545),
    ]:
        ys, es = get_curve(name)
        ax.errorbar(T_plot, ys, yerr=es, fmt=mk, color=col, ms=4.5, capsize=2.2, lw=1.1, label=lbl)
        if name != "above_vcr_control":
            p2d = [gaussian_conv(v_fine, p0_fine, [vv], math.sqrt(tv / M_phi4))[0] for tv in T_dense]
            p1d = [gaussian_conv(v_fine, p0_fine, [vv], math.sqrt(tv / (2.0 * M_phi4)))[0] for tv in T_dense]
            ax.plot(T_dense, p2d, color=col, ls="-", lw=1.45, alpha=0.90)
            ax.plot(T_dense, p1d, color=col, ls=":", lw=1.15, alpha=0.70)
    ax.plot([], [], "k-", lw=1.4, label=r"2-DOF theory ($\sqrt{T/M}$)")
    ax.plot([], [], "k:", lw=1.2, label=r"1-DOF trans. only ($\sqrt{T/2M}$)")
    ax.set_xscale("log"); ax.set_xlim(2e-8, 8e-4); ax.set_ylim(-0.04, 1.09)
    ax.set_xlabel(r"Bath temperature $T_{\mathrm{eff}}$ (leftmost: $T=0$)")
    ax.set_ylabel(r"True $K\bar{K}$ escape probability $P_{\mathrm{esc}}$")
    ax.set_title(r"(a) Window decay: 2-DOF (solid) vs. 1-DOF (dotted)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.6)

    # (b) Escape enhancement in capture zones
    ax = axes[0, 1]
    for name, lbl, col, mk, vv in [
        ("bion1_right_edge", r"Bion 1R ($0.2040$)", "#1b7837", "o", 0.2040),
        ("bion2_right_edge", r"Bion 2R ($0.22915$)", "#d95f02", "s", 0.22915),
        ("deep_bion_0210", r"Deep bion ($0.2100$)", "#7570b3", "^", 0.2100),
    ]:
        ys, es = get_curve(name)
        ax.errorbar(T_plot, ys, yerr=es, fmt=mk, color=col, ms=4.5, capsize=2.2, lw=1.1, label=lbl)
        p2d = [gaussian_conv(v_fine, p0_fine, [vv], math.sqrt(tv / M_phi4))[0] for tv in T_dense]
        ax.plot(T_dense, p2d, color=col, ls="-", lw=1.35, alpha=0.88)
    ax.set_xscale("log"); ax.set_xlim(2e-8, 8e-4); ax.set_ylim(-0.04, 0.60)
    ax.set_xlabel(r"Bath temperature $T_{\mathrm{eff}}$ (leftmost: $T=0$)")
    ax.set_ylabel(r"True $K\bar{K}$ escape probability $P_{\mathrm{esc}}$")
    ax.set_title(r"(b) Escape enhancement in capture zones vs. 2-DOF theory")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.9)

    # (c) Exact R_true(T) = sigma_eff / sqrt(T/(2M)) showing the sqrt(2) 2-DOF plateau!
    ax = axes[1, 0]
    cf = t3["convolution_fits"]
    tcf = np.array([d["T_eff"] for d in cf if d["T_eff"] >= 5e-7])
    rcf = np.array([d["sigma_eff"] / math.sqrt(d["T_eff"] / (2.0 * M_phi4)) for d in cf if d["T_eff"] >= 5e-7])
    ax.axhline(1.0, color="#555555", ls=":", lw=1.2, label=r"1-DOF CM translation only ($\mathcal{R}_{\mathrm{true}}=1$)")
    ax.axhline(math.sqrt(2.0), color="#1f4e79", ls="--", lw=1.3, label=r"2-DOF translation + shape mode ($\mathcal{R}_{\mathrm{true}}=\sqrt{2}$)")
    ax.plot(tcf, rcf, "s-", color="#b22222", ms=5.5, label=r"Fitted GPU $\sigma_{\mathrm{eff}}(T) / \sqrt{T/(2M_{\mathrm{kink}})}$")
    ax.set_xscale("log"); ax.set_xlim(3e-7, 8e-4); ax.set_ylim(0.75, 2.45)
    ax.set_xlabel(r"Bath temperature $T_{\mathrm{eff}}$")
    ax.set_ylabel(r"Broadening ratio $\mathcal{R}_{\mathrm{true}}(T)$")
    ax.set_title(r"(c) Exact $\sqrt{2}$ broadening plateau relative to CM jitter")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.8)

    # (d) EXACT-RELATIVITY CAUSAL ABLATION PROOF (N_MC = 256 vs Full GPU Bath 128)
    ax = axes[1, 1]
    xa = np.arange(len(ablation_5bars))
    bw = 0.26
    pA = [r[1] / r[2] for r in ablation_5bars]; seA = [math.sqrt(p * (1 - p) / r[2]) for p, r in zip(pA, ablation_5bars)]
    pB = [r[3] / r[4] for r in ablation_5bars]; seB = [math.sqrt(p * (1 - p) / r[4]) for p, r in zip(pB, ablation_5bars)]
    pC = [r[5] / r[6] for r in ablation_5bars]; seC = [math.sqrt(p * (1 - p) / r[6]) for p, r in zip(pC, ablation_5bars)]

    ax.bar(xa - bw, pA, width=bw, yerr=seA, capsize=1.8, color="#9ecae1", edgecolor="black", lw=0.6,
           label=r"A: CM velocity only ($T/2M$, 0 phonons)")
    ax.bar(xa,      pB, width=bw, yerr=seB, capsize=1.8, color="#d95f02", edgecolor="black", lw=0.6,
           label=r"B: A + exact Lorentz shape mode (0 phonons)")
    ax.bar(xa + bw, pC, width=bw, yerr=seC, capsize=1.8, color="#1f4e79", edgecolor="black", lw=0.6,
           label=r"C: Full 2,600-mode GPU Gibbs bath")
    ax.set_xticks(xa); ax.set_xticklabels([r[0] for r in ablation_5bars], fontsize=7.2)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel(r"Escape probability $P_{\mathrm{esc}}$")
    ax.set_title("(d) Exact-relativity causal ablation (all 5 failing 1-DOF probes)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc", fontsize=6.4)

    plt.tight_layout(pad=1.15)
    fig.savefig("fig3.pdf"); fig.savefig("fig3.png", dpi=200, pil_kwargs={"optimize": True})
    plt.close(fig)

    # =========================================================================
    # FIG 4: UV Cutoff, Spectroscopy, Grid & Horizon Checks
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6))
    w = 0.34

    # (a) UV-cutoff independence
    ax = axes[0, 0]
    uv = t5["uv_cutoff"]
    kcs = [d["k_cut"] for d in uv]
    ax.errorbar(kcs, [d["win1"]["p_esc"] for d in uv], yerr=[d["win1"]["se"] for d in uv],
                fmt="o-", color="#1f4e79", ms=5.0, capsize=2.5, label=r"Win 1 ($v=0.1969$)")
    ax.errorbar(kcs, [d["bion1_r"]["p_esc"] for d in uv], yerr=[d["bion1_r"]["se"] for d in uv],
                fmt="s--", color="#d95f02", ms=5.0, capsize=2.5, label=r"Bion 1R ($v=0.2040$)")
    ax.set_xscale("log")
    ax.set_xticks([1.5, 3.0, 6.0, 12.0, 31.4159])
    ax.set_xticklabels(["1.5", "3", "6", "12", "31.4"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(0.25, 0.96)
    ax.set_xlabel(r"Gibbs bath UV cutoff $k_{\mathrm{cut}}$ ($20.8\times$ energy span)")
    ax.set_ylabel(r"$P_{\mathrm{esc}}$ at $T_{\mathrm{eff}} = 2\times 10^{-5}$")
    ax.set_title("(a) UV-cutoff independence (no Rayleigh–Jeans blowup)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="center right", frameon=True, framealpha=0.9, edgecolor="#cccccc")

    # (b) Narrowband phonon spectroscopy
    ax = axes[0, 1]
    sp = t5["spectroscopy"]
    x_pos = np.arange(len(sp))
    blbls = [
        r"$[1.42,1.67]$" + "\n(IR edge)",
        r"$[2.32,2.57]$" + "\n" + r"($2\omega_s$)",
        r"$[3.10,3.35]$" + "\n(mid)",
        r"$[5.50,5.75]$" + "\n(UV)",
    ]
    ax.bar(x_pos - w / 2, [d["fixed_E0"]["bion1_r"]["p_esc"] for d in sp], width=w,
           yerr=[d["fixed_E0"]["bion1_r"]["se"] for d in sp], capsize=2.5,
           color="#2c7fb8", edgecolor="black", lw=0.6, label=r"Fixed $\mathcal{E}_0 = 2\times 10^{-5}$")
    ax.bar(x_pos + w / 2, [d["fixed_phi_var"]["bion1_r"]["p_esc"] for d in sp], width=w,
           yerr=[d["fixed_phi_var"]["bion1_r"]["se"] for d in sp], capsize=2.5,
           color="#d95f02", edgecolor="black", lw=0.6, label=r"Fixed $\langle\phi^2\rangle = 7.1\times 10^{-6}$")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(blbls, fontsize=7.6)
    ax.set_ylim(0.0, 0.56)
    ax.set_ylabel(r"Bion 1R escape probability $P_{\mathrm{esc}}$")
    ax.set_title(r"(b) Narrowband phonon spectroscopy (UV $\to 0\%$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#cccccc", fontsize=7.1)

    # (c) Spatial grid convergence
    ax = axes[1, 0]
    gc = t5["grid_conv"]
    xg = np.arange(len(gc))
    ax.bar(xg - w / 2, [d["coarse"]["p_esc"] for d in gc], width=w, yerr=[d["coarse"]["se"] for d in gc],
           capsize=2.5, color="#1f4e79", edgecolor="black", lw=0.6, label=r"$\Delta x = 0.10$ ($N=2600$)")
    ax.bar(xg + w / 2, [d["fine"]["p_esc"] for d in gc], width=w, yerr=[d["fine"]["se"] for d in gc],
           capsize=2.5, color="#74a9cf", edgecolor="black", lw=0.6, label=r"$\Delta x = 0.05$ ($N=5200$)")
    for i, d in enumerate(gc):
        top = max(d["coarse"]["p_esc"] + d["coarse"]["se"], d["fine"]["p_esc"] + d["fine"]["se"]) + 0.03
        ax.text(i, top, rf"$p={d['fisher_p']:.2f}$", ha="center", fontsize=7.8)
    ax.set_xticks(xg)
    ax.set_xticklabels([
        "Win 1\n" + r"($10^{-5}$)",
        "Bion 1R\n" + r"($10^{-5}$)",
        "Win 2\n" + r"($5\times 10^{-6}$)",
    ])
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel(r"$P_{\mathrm{esc}}$ ($N_{\mathrm{MC}} = 128$)")
    ax.set_title(r"(c) Spatial grid convergence (matched $k_{\mathrm{cut}}=31.4$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#cccccc", fontsize=7.1)

    # (d) Time-horizon invariance
    ax = axes[1, 1]
    hc = t5["horizon"]
    xh = np.arange(len(hc))
    ax.bar(xh - w / 2, [d["t220"]["p_esc"] for d in hc], width=w, yerr=[d["t220"]["se"] for d in hc],
           capsize=2.5, color="#1b7837", edgecolor="black", lw=0.6, label=r"$t_{\max} = 220$ ($L=260$)")
    ax.bar(xh + w / 2, [d["t340"]["p_esc"] for d in hc], width=w, yerr=[d["t340"]["se"] for d in hc],
           capsize=2.5, color="#a6dba0", edgecolor="black", lw=0.6, label=r"$t_{\max} = 340$ ($L=380$)")
    for i, d in enumerate(hc):
        top = max(d["t220"]["p_esc"] + d["t220"]["se"], d["t340"]["p_esc"] + d["t340"]["se"]) + 0.03
        ax.text(i, top, rf"$p={d['fisher_p']:.2f}$", ha="center", fontsize=7.8)
    ax.set_xticks(xh)
    ax.set_xticklabels([
        "Win 1\n" + r"($T=0$)",
        "Win 1\n" + r"($10^{-5}$)",
        "Bion 1R\n" + r"($10^{-5}$)",
    ])
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel(r"$P_{\mathrm{esc}}$ ($N_{\mathrm{MC}} = 64$)")
    ax.set_title("(d) Time-horizon invariance (reflection-free)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#cccccc", fontsize=7.1)

    plt.tight_layout(pad=1.15)
    fig.savefig("fig4.pdf")
    fig.savefig("fig4.png", dpi=200, pil_kwargs={"optimize": True})
    plt.close(fig)
    
    # =========================================================================
    # FIG 5: DSG (eta=0.75) True Phase-Immune 4-Channel Noise-Induced Branching
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), sharex=True, sharey=True)
    panels = [
        (0.150, r"(a) $v_{\mathrm{in}}=0.150$: 3-oscillon $\to$ 2-oscillon"),
        (0.185, r"(b) $v_{\mathrm{in}}=0.185$: True $K\bar{K}$ window decay"),
        (0.215, r"(c) $v_{\mathrm{in}}=0.215$: Bion $\to K\bar{K}$ / 3-oscillon"),
        (0.225, r"(d) $v_{\mathrm{in}}=0.225 > v_{\mathrm{cr}}$ (zero-drag control)"),
    ]
    t_labels = [r"$0$", r"$10^{-6}$", r"$10^{-5}$", r"$5\times 10^{-5}$", r"$2\times 10^{-4}$", r"$10^{-3}$"]
    xs = np.arange(len(t_labels))
    ch_keys = [("BION", "#444444", "Bion"),
               ("TRUE_K+AK", "#1b7837", r"True $K\bar{K}$"),
               ("2-OSC", "#2166ac", "2-Oscillon"),
               ("3-OSC", "#e66101", "3-Oscillon")]

    for ax, (vv, ttl) in zip(axes.ravel(), panels):
        rows = [r for r in t6 if abs(r["v"] - vv) < 1e-6]
        bottom = np.zeros(len(rows))
        for k, col, lbl in ch_keys:
            vals = np.array([r["fracs"][k] for r in rows])
            ax.bar(xs, vals, bottom=bottom, width=0.66, color=col, edgecolor="white", lw=0.4, label=lbl)
            bottom += vals
        ax.set_title(ttl); ax.set_ylim(0.0, 1.03)
        ax.set_xticks(xs); ax.set_xticklabels(t_labels)

    axes[1, 0].set_xlabel(r"Bath temperature $T_{\mathrm{eff}}$")
    axes[1, 1].set_xlabel(r"Bath temperature $T_{\mathrm{eff}}$")
    axes[0, 0].set_ylabel(r"Branching fraction ($N_{\mathrm{MC}} = 64$)")
    axes[1, 0].set_ylabel(r"Branching fraction ($N_{\mathrm{MC}} = 64$)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=8.4)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945], pad=1.1)
    fig.savefig("fig5.pdf"); fig.savefig("fig5.png", dpi=200, pil_kwargs={"optimize": True})
    plt.close(fig)
    print("\nSaved final Neon-edition fig1.pdf .. fig5.pdf!")


if __name__ == "__main__":
    main()