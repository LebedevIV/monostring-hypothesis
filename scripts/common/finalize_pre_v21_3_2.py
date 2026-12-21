#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Final Pre-Submission Hardening Script (Post-Carbon Red-Team Audit)
==================================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\finalize_pre_v21_3_2.py

Performs:
  1. Moves stray scripts/part38/results/part38/verify_sqrt2_ablation_exact_lorentz.json
     into root results/part38/ and removes scripts/part38/results/.
  2. Patches scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py so its code, docstring,
     gradient discretization, and Test 3 R_true/RMSE_1D match Table II 100%.
  3. Updates scripts/part38/plot_paper1_v2_pre_figures.py with the exact-relativity
     N_MC = 256 ablation results (5-bar Panel d across T=1e-5 & 5e-5) and regenerates
     figures/part38/fig3.pdf & fig3.png.
  4. Rewrites paper/preprints/paper1_phi4_dsg_thermal_pre.tex with ALL Carbon audit
     upgrades (exact CSW/Goodman-Haberman Eq. 8 derivation, exact parity A_sym,
     Z_0^perp lever-arm explanation, exact N_MC=256 Table III, Table I 0.83T note,
     d_m definition, |x|>L/2-30, and clean standalone Ref. [17] placeholder).
  5. Assembles a clean standalone 6-file Zenodo Dataset upload folder in
     publocations/zenodo_pre_dataset/ (ZERO mention of Monostring!) + updated
     publocations/pre_submission/cover_letter_pre.txt.
"""

import os
import shutil
import subprocess
import sys


def read_utf8(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1251")


def write_utf8(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


# ============================================================================
# 1. CLEAN UP STRAY JSON PATH FROM RUNNING INSIDE scripts/part38/
# ============================================================================

def fix_ablation_json_path():
    stray = os.path.join("scripts", "part38", "results", "part38", "verify_sqrt2_ablation_exact_lorentz.json")
    target = os.path.join("results", "part38", "verify_sqrt2_ablation_exact_lorentz.json")
    if os.path.exists(stray):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.move(stray, target)
        shutil.rmtree(os.path.join("scripts", "part38", "results"), ignore_errors=True)
        print(f"[OK]   Moved stray ablation JSON -> {target} and removed scripts/part38/results/")
    elif os.path.exists(target):
        print(f"[SKIP] {target} already in place.")
    else:
        print(f"[WARN] {target} not found!")


# ============================================================================
# 2. SYNC scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py WITH TABLE II
# ============================================================================

def patch_kaggle_v3_script():
    path = os.path.join("scripts", "part38", "kaggle_t4x2_phi4_dsg_clean_v3.py")
    if not os.path.exists(path):
        print(f"[WARN] {path} not found.")
        return
    s = read_utf8(path)

    # 2a. Fix stale docstring |x| > 60.0 -> |x| > L/2 - 30.0
    s = s.replace("(3) Clean outer -1 vacuum at |x| > 60.0 (mean < -0.65)",
                  "(3) Clean outer -1 vacuum at |x| > L/2 - 30.0 (|x| > 100 for L=260; mean < -0.65)")

    # 2b. Exact forward-difference gradient energy matching Stormer-Verlet Hamiltonian
    old_grad = "dpx = (torch.roll(phi, -1, dims=1) - torch.roll(phi, 1, dims=1)) / (2.0 * dx)"
    new_grad = "dpx = (torch.roll(phi, -1, dims=1) - phi) / dx"
    if old_grad in s:
        s = s.replace(old_grad, new_grad)
        print("[OK]   v3.py -> upgraded classifier gradient energy to exact lattice forward difference.")

    # 2c. Sync Test 3 sigma_cm_1dof = sqrt(T/(2*M)), sigma_2dof = sqrt(T/M), R_true, rmse_1d, rmse_2d
    old_t3 = """        sig_eq = math.sqrt(Tv / M_PHI4)
        def mse(sig):
            return float(np.mean((gaussian_conv(v_fine, p0_fine, sub_vs, sig) - p_obs) ** 2))
        opt = minimize_scalar(mse, bounds=(1e-5, 0.040), method="bounded")
        sig_eff = float(opt.x)
        p_eq = gaussian_conv(v_fine, p0_fine, sub_vs, sig_eq)
        p_fit = gaussian_conv(v_fine, p0_fine, sub_vs, sig_eff)
        rmse_eq = float(math.sqrt(np.mean((p_eq - p_obs) ** 2)))
        rmse_fit = float(math.sqrt(opt.fun))
        conv_fits.append({
            "T_eff": Tv, "sigma_eq": sig_eq, "sigma_eff": sig_eff,
            "amplification_R": sig_eff / sig_eq, "rmse_eq": rmse_eq, "rmse_fit": rmse_fit,
            "v": sub_vs, "p_obs": p_obs.tolist(), "p_eq": p_eq.tolist(), "p_fit": p_fit.tolist()
        })
        print(f"    T={Tv:7.1e} | sig_eq={sig_eq:.2e} | sig_eff={sig_eff:.2e} | R={sig_eff/sig_eq:.2f}x | RMSE(eq)={rmse_eq:.3f} -> RMSE(fit)={rmse_fit:.3f}")"""

    new_t3 = """        sig_1d = math.sqrt(Tv / (2.0 * M_PHI4))  # True CM impact velocity spread (1-DOF)
        sig_2d = math.sqrt(Tv / M_PHI4)          # Two-DOF (CM + shape mode) spread = sqrt(2)*sig_1d
        def mse(sig):
            return float(np.mean((gaussian_conv(v_fine, p0_fine, sub_vs, sig) - p_obs) ** 2))
        opt = minimize_scalar(mse, bounds=(1e-5, 0.040), method="bounded")
        sig_eff = float(opt.x)
        p_1d = gaussian_conv(v_fine, p0_fine, sub_vs, sig_1d)
        p_2d = gaussian_conv(v_fine, p0_fine, sub_vs, sig_2d)
        p_fit = gaussian_conv(v_fine, p0_fine, sub_vs, sig_eff)
        rmse_1d = float(math.sqrt(np.mean((p_1d - p_obs) ** 2)))
        rmse_2d = float(math.sqrt(np.mean((p_2d - p_obs) ** 2)))
        rmse_fit = float(math.sqrt(opt.fun))
        r_true = sig_eff / sig_1d
        conv_fits.append({
            "T_eff": Tv, "sigma_cm_1dof": sig_1d, "sigma_2dof": sig_2d, "sigma_eff": sig_eff,
            "R_true_over_cm": r_true, "rmse_1d": rmse_1d, "rmse_2d": rmse_2d, "rmse_fit": rmse_fit,
            "v": sub_vs, "p_obs": p_obs.tolist(), "p_1d": p_1d.tolist(), "p_2d": p_2d.tolist(), "p_fit": p_fit.tolist()
        })
        print(f"    T={Tv:7.1e} | sig_CM={sig_1d:.2e} | sig_eff={sig_eff:.2e} | R_true={r_true:.2f}x | RMSE(1D)={rmse_1d:.3f} -> RMSE(2D)={rmse_2d:.3f} (fit={rmse_fit:.3f})")"""

    if old_t3 in s:
        s = s.replace(old_t3, new_t3, 1)
        print("[OK]   v3.py -> synced Test 3 to exact sigma_cm_1dof = sqrt(T/2M) and R_true.")
    else:
        print("[SKIP] v3.py -> Test 3 block already synced (or modified).")

    write_utf8(path, s)


# ============================================================================
# 3. UPDATE plot_paper1_v2_pre_figures.py WITH EXACT-RELATIVITY N_MC=256 ABLATION
#    AND REGENERATE fig3.pdf / fig3.png (5-bar Panel d across T=1e-5 & 5e-5!)
# ============================================================================

def update_plot_script_and_fig3():
    path = os.path.join("scripts", "part38", "plot_paper1_v2_pre_figures.py")
    if not os.path.exists(path):
        print(f"[WARN] {path} not found.")
        return
    s = read_utf8(path)

    # Replace old N_MC=192 ablation array with exact-relativity N_MC=256 (5 significant 1-DOF failure probes across T=1e-5 & 5e-5!)
    old_abl_start = "    # Exact Causal Ablation data"
    old_abl_end = "    # =========================================================================\n    # FIG 1:"
    if old_abl_start in s and old_abl_end in s:
        i1 = s.index(old_abl_start)
        i2 = s.index(old_abl_end)
        new_abl = r"""    # Exact-Relativity Causal Ablation data (verify_sqrt2_ablation_exact_lorentz.json, N_MC=256 vs GPU 128)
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

"""
        s = s[:i1] + new_abl + s[i2:]

    # Replace Panel (d) in FIG 3 to plot the 5 exact-relativity bars cleanly
    old_d_start = "    # (d) CAUSAL ABLATION PROOF"
    old_d_end = "    plt.tight_layout(pad=1.15)\n    fig.savefig(\"fig3.pdf\")"
    if old_d_start in s and old_d_end in s:
        j1 = s.index(old_d_start)
        j2 = s.index(old_d_end)
        new_d = r"""    # (d) EXACT-RELATIVITY CAUSAL ABLATION PROOF (N_MC = 256 vs Full GPU Bath 128)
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

"""
        s = s[:j1] + new_d + s[j2:]

    # Fix path so script can find results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json from root OR scripts/part38
    s = s.replace(
        'with open("kaggle_t4x2_phi4_dsg_clean_v3.json", "r", encoding="utf-8") as f:',
        'json_p = "results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json" if os.path.exists("results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json") else "kaggle_t4x2_phi4_dsg_clean_v3.json"\n    with open(json_p, "r", encoding="utf-8") as f:'
    )
    if "import os\n" not in s:
        s = s.replace("import json\n", "import json\nimport os\n", 1)

    write_utf8(path, s)
    print(f"[OK]   Updated {path} with exact-relativity N_MC=256 ablation (5-bar Panel d).")

    # Run plotter into figures/part38/ directly!
    res = subprocess.run([sys.executable, path], capture_output=True, text=True)
    if res.returncode == 0:
        os.makedirs(os.path.join("figures", "part38"), exist_ok=True)
        for k in range(1, 6):
            for ext in ("pdf", "png"):
                fn = f"fig{k}.{ext}"
                if os.path.exists(fn):
                    shutil.move(fn, os.path.join("figures", "part38", fn))
        print("[OK]   Regenerated spotless fig1.pdf..fig5.pdf inside figures/part38/!")
        for line in res.stdout.splitlines():
            if line.strip():
                print("      ", line)
    else:
        print("[WARN] Plotter error:", res.stderr)


# ============================================================================
# 4. FINAL DOUBLE-AUDITED paper1_phi4_dsg_thermal_pre.tex (100% APS + CARBON!)
# ============================================================================

FINAL_PRE_TEX = r"""\documentclass[aps,pre,twocolumn,superscriptaddress,floatfix,nofootinbib]{revtex4-2}

\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{bm}
\usepackage{hyperref}

\hypersetup{
  colorlinks=true,
  linkcolor=blue,
  citecolor=blue,
  urlcolor=blue
}

\begin{document}

\title{Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink--Antikink Resonance Windows in the $\phi^4$ and Double Sine-Gordon Models}

\author{Igor V. Lebedev}
\email{lebedev.igor.viktorovich@gmail.com}
\thanks{ORCID: 0009-0007-8694-0771}
\affiliation{Independent Researcher}

\date{December 21, 2026}

\begin{abstract}
Resonant energy exchange between translational motion and localized internal shape modes produces fractal multi-bounce escape windows in non-integrable $(1+1)$-dimensional kink--antikink ($K\bar{K}$) scattering. Using reflection-free, zero-drag double-precision GPU simulations ($\sim 3.5\times 10^{4}$ trajectories) of the $\phi^4$ and Double Sine-Gordon (DSG, $\eta=0.75$) equations on a canonical pre-thermalized Gibbs phonon bath ($\gamma\equiv 0$, verified equipartition $0.994$--$1.002$), we establish three quantitative results. First, in $\phi^4$---using a phase-immune detector combining topological plateau verification with bath-subtracted asymptotic energy---thermal window erosion and non-monotonic escape enhancement in adjacent capture bands are systematically broader than pure center-of-mass translational velocity jitter $\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}=\sqrt{T/(2M_{\mathrm{kink}})}$ by a factor $\mathcal{R}_{\mathrm{true}}=\sigma_{\mathrm{eff}}/\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}\approx 1.26$--$1.57\approx\sqrt{2}$ across $T_{\mathrm{eff}}\in[5\times 10^{-7},5\times 10^{-5}]$. Direct causal ablation with zero continuum phonons ($N_{\mathrm{MC}}=256$) using an exact relativity-of-simultaneity Lorentz boost proves that pure translational jitter fails sharply on five of eight tested probes at $T_{\mathrm{eff}}=10^{-5}$ and $5\times 10^{-5}$ (up to $p=1.2\times 10^{-8}$), whereas thermalizing just the two localized P\"oschl--Teller internal shape modes ($\langle E_s\rangle=T_{\mathrm{eff}}$) brings all eight probes into statistical agreement with the full $2{,}600$-mode Gibbs bath ($p=0.13$--$1.00$), confirming the two-degree-of-freedom quadrature law $\sigma_{\mathrm{2DOF}}\approx\sqrt{T/M_{\mathrm{kink}}}$ and quadratic window half-life scaling $T_{1/2}\approx 0.550\,M_{\mathrm{kink}}(\Delta v_w)^2$. Second, thermal broadening is strictly UV-finite across a $20.8\times$ span in bath energy density ($k_{\mathrm{cut}}=1.5$--$31.4$); narrowband spectroscopy shows monotonic infrared-to-ultraviolet decay, with high-UV modes ($\omega\in[5.50,5.75]$) giving $0.0\%$ escape enhancement despite carrying $13.8\times$ more energy density than IR-edge modes. Third, in DSG ($\eta=0.75$), a four-channel energy classifier quantifies genuine thermal branching among $K\bar{K}$, bion, two-oscillon, and three-oscillon channels, and documents five subtle numerical pitfalls---most critically breathing-oscillon phase aliasing in single-time $\sin^4(\phi/2)$ detectors.
\end{abstract}

\maketitle

% ============================================================================
\section{Introduction}
\label{sec:intro}
% ============================================================================

Head-on collisions of topological kinks and antikinks ($K\bar{K}$) in non-integrable $(1+1)$-dimensional scalar field theories provide a canonical laboratory for resonant energy transfer between collective translational coordinates and localized internal excitations~\cite{Campbell1983,Peyrard1983,Campbell1986,Belova1997,Kevrekidis2019}. In the prototypical $\phi^4$ model, each kink carries a discrete internal shape mode with frequency $\omega_s=\sqrt{3/2}$ below the continuum mass threshold $m_{\mathrm{eff}}=\sqrt{2}$ (in contrast to $\phi^6$ kinks, which lack a single-kink internal mode yet exhibit resonance windows via an inter-kink potential well~\cite{Dorey2011}). Below the critical velocity $v_{\mathrm{cr}}\approx 0.260$, kinetic energy temporarily transferred into $\omega_s$ upon first impact traps the pair into a quasiperiodic bion; however, inside fractally arranged resonance windows, the internal oscillation returns energy to translation on the $n$th bounce, allowing $n$-bounce escape~\cite{Campbell1983,Goodman2005,Goodman2007,Manton2021}.

The Double Sine-Gordon (DSG) equation adds an additional structural layer~\cite{Campbell1986,Gani2018,Gani2019,Campos2021}. Beyond an internal wobble mode below threshold, for non-integrability $\eta>1/4$ a metastable local minimum forms at $\phi=\pi$, splitting each $2\pi$ kink into a pair of bound subkinks. Consequently, sub-critical DSG collisions yield not only $K\bar{K}$ bounce windows and trapped bions, but also widespread fission into two or three escaping non-topological oscillons~\cite{Gani2018,Gani2019}.

Previous studies have addressed deterministic $T=0$ scattering, ac-driven resonances of kinks with internal modes~\cite{Quintero2001}, window suppression by competing internal modes~\cite{Simas2016}, and dissipative energy loss into a secondary quantum scalar bath at $T=0$~\cite{Mukhopadhyay2023}. Coupling colliding solitons directly to a \emph{conservative} finite-temperature phonon bath raises three open quantitative questions:
\begin{enumerate}
  \item What exact statistical law governs both the thermal suppression of narrow $K\bar{K}$ resonance windows and the concomitant non-monotonic escape enhancement inside adjacent $T=0$ capture regions? Specifically, is broadening set purely by center-of-mass (CM) translational velocity equipartition $\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}=\sqrt{T/(2M_{\mathrm{kink}})}$, or does thermal excitation of the localized internal shape mode contribute measurably?
  \item In a classical $(1+1)$D field bath, equipartition assigns energy $T_{\mathrm{eff}}$ to every lattice mode, raising a potential Rayleigh--Jeans ultraviolet (UV) divergence as $\Delta x\to 0$. Are thermal window broadening and escape enhancement UV-finite, and which phonon frequencies actually drive them?
  \item How do thermal fluctuations redistribute outcomes in DSG where true $K\bar{K}$ windows compete with two- and three-oscillon emission, and what numerical pitfalls corrupt thermal scattering diagnostics?
\end{enumerate}

We resolve all three questions via a reflection-free, strictly Hamiltonian ($\gamma\equiv 0$) double-precision GPU study ($\sim 3.5\times 10^{4}$ trajectories) supplemented by exact-relativity causal ablation ensembles with zero continuum phonons. Eliminating viscous drag isolates conservative phonon-kink interactions from pre-collision deceleration, while bath-subtracted energy and topological-plateau classifiers eliminate breathing-phase aliasing.

% ============================================================================
\section{Models, Thermal Bath, and Numerical Protocol}
\label{sec:models}
% ============================================================================

\subsection{Field Equations and Exact Analytical Profiles}

We integrate the $(1+1)$D nonlinear Klein--Gordon equation
\begin{equation}
  \partial_t^2 \phi - \partial_x^2 \phi + V'(\phi) = 0,
  \label{eq:kg}
\end{equation}
with Hamiltonian $H = \int [\frac{1}{2}\pi^2 + \frac{1}{2}(\partial_x\phi)^2 + V(\phi)]\,dx$ and $\pi=\partial_t\phi$.

\emph{Model A ($\phi^4$).}---For $V_{\phi^4}(\phi)=\frac{1}{4}(\phi^2-1)^2$, the vacua $\phi=\pm 1$ have mass $m_{\mathrm{eff}}=\sqrt{2}\approx 1.41421$. The exact static kink $\phi_K(x)=\tanh(x/\sqrt{2})$ has Bogomolny mass $M_{\mathrm{kink}}=2\sqrt{2}/3\approx 0.94281$. Its linear stability operator is a reflectionless P\"oschl--Teller potential with a translational zero mode ($\omega_0=0$) and a single discrete shape mode at $\omega_s=\sqrt{3/2}\approx 1.22474$ (second harmonic $2\omega_s=\sqrt{6}\approx 2.44949>m_{\mathrm{eff}}$) with normalized odd eigenfunction
\begin{equation}
  \chi_s(x) = \sqrt{\frac{3}{2\sqrt{2}}}\,\tanh\!\left(\frac{x}{\sqrt{2}}\right)\operatorname{sech}\!\left(\frac{x}{\sqrt{2}}\right).
  \label{eq:chis}
\end{equation}
Lorentz-boosted $K\bar{K}$ pairs are initialized at $\mp x_0$ ($x_0=8.0$, overlap $\approx 1.2\times 10^{-5}$) as
\begin{align}
  \phi(x,0) &= \tanh\xi_+ - \tanh\xi_- - 1, \nonumber \\
  \pi(x,0) &= -\frac{v_{\mathrm{in}}\gamma}{\sqrt{2}}\bigl(\operatorname{sech}^2\xi_+ + \operatorname{sech}^2\xi_-\bigr),
  \label{eq:phi4ic}
\end{align}
with $\xi_\pm = \gamma(x\pm x_0)/\sqrt{2}$ and $\gamma=(1-v_{\mathrm{in}}^2)^{-1/2}$. Because outer vacua remain at $-1$ and the inter-kink plateau at $+1$, every $n$-bounce escape leaves $\phi(0,t)\to +1$.

\emph{Model B (Double Sine-Gordon).}---We use
\begin{equation}
  V_{\mathrm{DSG}}(\phi) = (1 - \cos\phi) + \eta(1 - \cos 2\phi)
  \label{eq:vdsg}
\end{equation}
at $\eta=0.75$, where true vacua lie at $2\pi n$ with $m_{\mathrm{eff}}=\sqrt{1+4\eta}=2.00000$ and a metastable local minimum exists at $\phi=\pi$ ($V''(\pi)=2.0$). Integrating $\phi_x=\sqrt{2V(\phi)}$ yields the exact static $0\to 2\pi$ Bogomolny kink
\begin{equation}
  \phi_K^{\mathrm{DSG}}(x) = \pi + 2\arctan\!\left(\frac{\sinh(m_{\mathrm{eff}} x)}{m_{\mathrm{eff}}}\right),
  \label{eq:dsgkink}
\end{equation}
with $\phi_K'(0)=2.000$, exact mass $M_{\mathrm{kink}}=11.04138$, and discrete wobble frequency $\omega_w=1.26989$ ($2\omega_w=2.53978$). Collisions are initialized at $x_0=6.0$ via exact boosted superposition $\phi_K^{\mathrm{DSG}}(\gamma(x+x_0))-\phi_K^{\mathrm{DSG}}(\gamma(x-x_0))$.

\subsection{Zero-Drag Canonical Periodic Gibbs Bath}

In contrast to damped stochastic splitting integrators such as BAOAB Langevin thermostats~\cite{Leimkuhler2013}, where even weak friction decelerates kinks before impact (Sec.~\ref{sec:pitfalls}), we evolve Eq.~\eqref{eq:kg} strictly conservatively ($\gamma\equiv 0$) using second-order symplectic St\"ormer--Verlet time stepping in IEEE \texttt{float64} precision on periodic reflection-free domains: $L=260.0$ ($N=2600$, $\Delta x=0.10$, $\Delta t=0.025$) for $t_{\max}=220.0$, complemented by $\Delta x=0.05$ ($N=5200$, $\Delta t=0.0125$) and $L=380.0$ ($t_{\max}=340.0$) convergence checks.

At $t=0$, canonical vacuum fluctuations $(\delta\phi_b,\delta\pi_b)$ are initialized via inverse real FFT (\texttt{irfft}) using the exact discrete lattice dispersion $\omega_m^2=m_{\mathrm{eff}}^2+(4/\Delta x^2)\sin^2(\pi m/N)$ ($m=0,\dots,N/2$). Independent zero-mean Gaussian Fourier amplitudes have standard deviations
\begin{equation}
  \sigma_{\mathrm{Re},\mathrm{Im}}(\tilde{\phi}_m) = \sqrt{\frac{c_m N T_m}{2\Delta x\,\omega_m^2}}, \qquad
  \sigma_{\mathrm{Re},\mathrm{Im}}(\tilde{\pi}_m) = \sqrt{\frac{c_m N T_m}{2\Delta x}},
\end{equation}
with $c_0=c_{N/2}=2$ (purely real modes, $\operatorname{Im}=0$) and $c_m=1$ for $1\le m<N/2$. Direct 64-realization audits verify exact equipartition: $\Delta x\langle\delta\pi_b^2\rangle/T_{\mathrm{eff}}=0.9935$ and $\Delta x\langle(\nabla\delta\phi_b)^2+m_{\mathrm{eff}}^2\delta\phi_b^2\rangle/T_{\mathrm{eff}}=1.0025$. Mode masks ($k_m\le k_{\mathrm{cut}}$ or $\omega_m\in[\omega_1,\omega_2]$) enable exact UV-cutoff and narrowband spectroscopy tests at fixed energy density $\mathcal{E}_{\mathrm{bath}}=(\sum_{m} d_m T_m)/L$ (where $d_m=1$ for $m\in\{0,N/2\}$ and $d_m=2$ for $1\le m<N/2$ counts real degrees of freedom per Fourier index) or fixed field variance $\langle\delta\phi_b^2\rangle$. Simulation, statistical analysis, and vector-plotting scripts in Python, Numba, and PyTorch were developed with AI-assisted coding and independently executed and verified by the author (see AI Use Disclosure).

\subsection{Phase-Immune Energy and Plateau Classifiers}

Let $E_{\mathrm{out}}^{\mathrm{net}} = \int_{|x|>r_c}\mathcal{H}\,dx - \mathcal{E}_{\mathrm{bath}}L_{\mathrm{out}}$ and $E_{\mathrm{core}}^{\mathrm{net}} = \int_{|x|\le r_c}\mathcal{H}\,dx - \mathcal{E}_{\mathrm{bath}}L_{\mathrm{core}}$ denote bath-subtracted conserved energies.

In $\phi^4$ ($r_c=8.0$), an event is classified as $K\bar{K}$ escape iff (i) $E_{\mathrm{out}}^{\mathrm{net}}>1.25\,M_{\mathrm{kink}}$, (ii) interior plateau $\overline{\phi}_{|x|<5}>+0.65$, and (iii) outer far-field $\overline{\phi}_{|x|>L/2-30}<-0.65$ (i.e., $|x|>100$ for $L=260$ and $|x|>160$ for $L=380$; plateau SNR $>120:1$ even at $T_{\mathrm{eff}}=2\times 10^{-4}$).

In DSG ($r_c=12.0$), using a boxcar-smoothed field $\phi_{\mathrm{sm}}$ (width $1.1$) solely to filter phonon spikes, outcomes are partitioned into four mutually exclusive channels:
\begin{itemize}
  \item \emph{True $K\bar{K}$:} $E_{\mathrm{out}}^{\mathrm{net}}>1.50\,M_{\mathrm{kink}}$, $E_{\mathrm{core}}^{\mathrm{net}}<0.45\,M_{\mathrm{kink}}$, and $\max|\phi_{\mathrm{sm}}|>4.5$.
  \item \emph{2-Oscillon:} $E_{\mathrm{out}}^{\mathrm{net}}>0.90\,M_{\mathrm{kink}}$, $E_{\mathrm{core}}^{\mathrm{net}}<0.45\,M_{\mathrm{kink}}$, and $\max|\phi_{\mathrm{sm}}|\le 4.5$.
  \item \emph{3-Oscillon:} $E_{\mathrm{out}}^{\mathrm{net}}>0.35\,M_{\mathrm{kink}}$ and $E_{\mathrm{core}}^{\mathrm{net}}>0.35\,M_{\mathrm{kink}}$.
  \item \emph{Trapped bion:} $E_{\mathrm{out}}^{\mathrm{net}}\le 0.35\,M_{\mathrm{kink}}$.
\end{itemize}
Because conserved energy does not oscillate during breather propagation, both classifiers are strictly immune to breathing-phase aliasing.

% ============================================================================
\section{Zero-Temperature Benchmark Maps}
\label{sec:t0}
% ============================================================================

Figure~\ref{fig:t0maps} displays the $T=0$ benchmark maps. In $\phi^4$, the global scan ($\Delta v=2\times 10^{-4}$) recovers $v_{\mathrm{cr}}\approx 0.260$ and the classic multi-bounce hierarchy [Fig.~\ref{fig:t0maps}(a)]. Ultra-fine scans ($\Delta v=5\times 10^{-5}$) determine exact widths $\Delta v_w$ [Figs.~\ref{fig:t0maps}(b)--\ref{fig:t0maps}(c)]: Band~1 ($n=2$) spans $[0.19130,0.20250]$ ($\Delta v_w=0.01120$, center $v=0.19690$), flanked by narrow $3$-bounce windows at $[0.19020,0.19025]$, $[0.19080,0.19085]$, $[0.20360,0.20375]$, and $[0.20420,0.20435]$; Band~2 ($n=2$) spans $[0.22325,0.22765]$ ($\Delta v_w=0.00440$, center $v=0.22545$), followed by a prominent $3$-bounce window $[0.23590,0.23850]$ ($\Delta v_w=0.00260$). Eight probe velocities were selected: $0.19690$ (Win~1), $0.18980$ (left edge, which landed on an isolated $3$-bounce spike at $T=0$), $0.20400$ (Bion~1R, $P_0=0$), $0.22545$ (Win~2), $0.22915$ (Bion~2R, $P_0=0$), $0.23412$ (narrow $5$-bounce cluster), $0.21000$ (deep bion, $P_0=0$), and $0.27500>v_{\mathrm{cr}}$ (control).

In DSG ($\eta=0.75$, 321 points in $[0.080,0.240]$), sub-critical dynamics is dominated by oscillon emission~\cite{Gani2018}: 144 two-oscillon states, 109 three-oscillon states, 63 true $K\bar{K}$ states (above $v_{\mathrm{cr}}\approx 0.220$ plus genuine bounce windows at $v\approx 0.185$ and $0.210$), and 5 trapped bions near $v\approx 0.215$ [Fig.~\ref{fig:t0maps}(d)].

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{fig1.pdf}
  \caption{Zero-temperature phase-immune maps ($L=260$, $\Delta x=0.10$, $t_{\max}=220$). (a) Global $\phi^4$ $K\bar{K}$ escape map ($\Delta v=2\times 10^{-4}$). (b)--(c) Ultra-fine $\phi^4$ zooms ($\Delta v=5\times 10^{-5}$). (d) Exact four-channel DSG ($\eta=0.75$) classification with overlaid normalized outer energy $E_{\mathrm{out}}/(2M_{\mathrm{kink}})$ (white curve).}
  \label{fig:t0maps}
\end{figure*}

% ============================================================================
\section{Two-DOF Thermal Broadening and Causal Ablation in $\phi^4$}
\label{sec:phi4_thermal}
% ============================================================================

\subsection{Single-Kink Equipartition and Separatrix-Map Derivation of the 2-DOF Law}

Tracking an isolated $\phi^4$ kink at $v=0.1969$ across the Gibbs bath ($N_{\mathrm{MC}}=128$, $t=40$) via the core weight $w(x)=\max(0,1-\phi^2)^2$ and projecting residuals onto Eq.~\eqref{eq:chis} verifies thermal equipartition of both translational and internal shape degrees of freedom (Table~\ref{tab:singlekink}): single-kink velocity jitter obeys $\sigma_v^{\mathrm{meas}}/\sqrt{T_{\mathrm{eff}}/M_{\mathrm{kink}}}=0.91$--$0.99$, while $\langle E_s\rangle/T_{\mathrm{eff}}=0.80$--$0.99$ for $T_{\mathrm{eff}}\ge 10^{-6}$. Projecting the $t=0$ plane-wave vacuum bath onto the localized mode $\chi_s$ already supplies $\approx 0.83\,T_{\mathrm{eff}}$ initially (since $\int|\tilde{\chi}_s(k)|^2\omega_s^2/(k^2+2)\,dk/2\pi\approx 0.65$), while minor absorption of the odd mode $\chi_s$ into the centroid $x_c$ accounts for the slight $0.80$--$0.82$ reduction at higher $T_{\mathrm{eff}}$.

\begin{table}[b]
  \caption{Single-kink thermal velocity jitter and P\"oschl--Teller shape-mode equipartition in $\phi^4$ ($v=0.1969$, $N_{\mathrm{MC}}=128$, $t=40$). At $T_{\mathrm{eff}}=10^{-7}$, the elevated $\langle E_s\rangle/T_{\mathrm{eff}}=3.36$ reflects a $\sim 2.4\times 10^{-7}$ discrete-$\Delta x$ baseline of the boosted $\tanh$ kink.}
  \label{tab:singlekink}
  \begin{ruledtabular}
  \begin{tabular}{ccccc}
    $T_{\mathrm{eff}}$ & $\sigma_v^{\mathrm{meas}}$ & $\sqrt{T_{\mathrm{eff}}/M_{\mathrm{kink}}}$ & Ratio & $\langle E_s\rangle/T_{\mathrm{eff}}$ \\
    \hline
    $1.0\times 10^{-7}$ & $2.96\times 10^{-4}$ & $3.26\times 10^{-4}$ & $0.91$ & $3.36$ \\
    $1.0\times 10^{-6}$ & $9.68\times 10^{-4}$ & $1.03\times 10^{-3}$ & $0.94$ & $0.99$ \\
    $1.0\times 10^{-5}$ & $2.95\times 10^{-3}$ & $3.26\times 10^{-3}$ & $0.91$ & $0.96$ \\
    $5.0\times 10^{-5}$ & $7.19\times 10^{-3}$ & $7.28\times 10^{-3}$ & $0.99$ & $0.80$ \\
    $2.0\times 10^{-4}$ & $1.34\times 10^{-2}$ & $1.46\times 10^{-2}$ & $0.92$ & $0.82$ \\
  \end{tabular}
  \end{ruledtabular}
\end{table}

Crucially, for two initially well-separated kinks ($2x_0=16\gg m_{\mathrm{eff}}^{-1}$) with independent thermal velocity fluctuations $\delta v_1,\delta v_2\sim\mathcal{N}(0,T_{\mathrm{eff}}/M_{\mathrm{kink}})$, the CM drift velocity $V_{\mathrm{CM}}=\frac{1}{2}(\delta v_1+\delta v_2)$ is Lorentz-irrelevant, whereas the CM-frame impact velocity $v_{\mathrm{imp}}=v_{\mathrm{in}}+\frac{1}{2}(\delta v_1-\delta v_2)$ has \emph{half} the single-kink variance:
\begin{equation}
  \operatorname{Var}(v_{\mathrm{imp}}) \equiv \bigl(\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}\bigr)^2 = \frac{1}{4}\left(\frac{T_{\mathrm{eff}}}{M_{\mathrm{kink}}}+\frac{T_{\mathrm{eff}}}{M_{\mathrm{kink}}}\right) = \frac{T_{\mathrm{eff}}}{2M_{\mathrm{kink}}}.
  \label{eq:cmvar}
\end{equation}

Each kink also enters the collision carrying a thermalized internal shape mode $A_i$ with $\langle \frac{1}{2}\dot{A}_i^2+\frac{1}{2}\omega_s^2 A_i^2\rangle=T_{\mathrm{eff}}$. Because $\phi_{K\bar{K}}(x)$ in Eq.~\eqref{eq:phi4ic} is even under $x\to -x$ while $\chi_s(u)$ is odd, symmetric head-on collisions couple to the spatially even combination $A_{\mathrm{sym}}=(A_1-A_2)/\sqrt{2}$ [entering as $\delta\phi_{\mathrm{even}}\propto\chi_s(x+x_0)-\chi_s(x-x_0)$], which inherits identical canonical statistics. Defining the complex normal-mode coordinate $Z=\dot{A}_{\mathrm{sym}}+i\omega_s A_{\mathrm{sym}}$ so that $E_s=\frac{1}{2}|Z|^2$, the pre-collision thermal state $Z_0$ has two independent Gaussian quadratures $(Z_0^\parallel,Z_0^\perp)$ relative to the deterministic first-bounce excitation $Z_b$ ($|Z_b|=\sqrt{2E_b}$), each with $\operatorname{Var}(Z_0^\parallel)=\operatorname{Var}(Z_0^\perp)=T_{\mathrm{eff}}$.

After first impact, $Z_{\mathrm{post}}=Z_b+Z_0$, so by energy conservation the net energy lost from translation into the shape mode is $\Delta E_{\mathrm{trans}\to s}=E_{s,\mathrm{post}}-E_{s,0}=E_b+|Z_b|\,Z_0^\parallel$ (the quadratic $\frac{1}{2}|Z_0|^2$ term cancels identically). In the Campbell--Schonfeld--Wingate and Goodman--Haberman separatrix map~\cite{Campbell1983,Goodman2005}, two-bounce resonance is governed by the inter-bounce orbital period $T_{\mathrm{orb}}(E_{\mathrm{rem}})\propto |E_{\mathrm{rem}}|^{-1/2}$, where $E_{\mathrm{rem}}=M_{\mathrm{kink}}v_{\mathrm{in}}^2-E_b<0$ is the post-bounce residual translational energy and $E_b\approx c_b M_{\mathrm{kink}}v_{\mathrm{cr}}^2$ varies weakly with $v_{\mathrm{in}}$, giving $dE_{\mathrm{rem}}/dv_{\mathrm{in}}\approx 2M_{\mathrm{kink}}v_{\mathrm{in}}$. Dividing $\operatorname{Var}(\delta E_{\mathrm{rem}}^{\mathrm{shape}})=|Z_b|^2\operatorname{Var}(Z_0^\parallel)=2E_b T_{\mathrm{eff}}$ by $(2M_{\mathrm{kink}}v_{\mathrm{in}})^2$ yields $\operatorname{Var}(\delta v_{\mathrm{shape}})=(E_b/M_{\mathrm{kink}}v_{\mathrm{in}}^2)\,T_{\mathrm{eff}}/(2M_{\mathrm{kink}})$. Meanwhile, the orthogonal phase quadrature $Z_0^\perp$ shifts the oscillation phase directly by $\delta\theta\approx Z_0^\perp/\sqrt{2E_b}$, lacking the large orbital-period lever arm $\propto \omega_s T_{\mathrm{orb}}/|E_{\mathrm{rem}}|$ that amplifies $Z_0^\parallel$, and is therefore subleading. Adding the independent CM translational and in-phase shape variances in quadrature gives the two-degree-of-freedom (2-DOF) broadening law:
\begin{equation}
  \sigma_{\mathrm{eff}}^{\mathrm{2DOF}}(T) = \sqrt{\frac{T_{\mathrm{eff}}}{2M_{\mathrm{kink}}}\left(1 + \frac{E_b}{M_{\mathrm{kink}}v_{\mathrm{in}}^2}\right)} \approx \sqrt{\frac{T_{\mathrm{eff}}}{M_{\mathrm{kink}}}} = \sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}(T),
  \label{eq:2dof}
\end{equation}
where for $E_b\approx (0.7\text{--}0.8)M_{\mathrm{kink}}v_{\mathrm{cr}}^2$ inside the principal two-bounce bands ($v_{\mathrm{in}}\approx 0.20\text{--}0.23$), the exact factor $\mathcal{R}_{\mathrm{true}}=\sqrt{1+E_b/(M_{\mathrm{kink}}v_{\mathrm{in}}^2)}\approx 1.44\text{--}1.55$ sits slightly above $\sqrt{2}=1.414$.

\subsection{2D Phase Diagram and Convolution Fit}

Figure~\ref{fig:2dmap}(a) shows the dense 2D $\phi^4$ phase diagram ($45\times 6\times 64=17{,}280$ runs), juxtaposed with the zero-parameter Gaussian convolution
\begin{equation}
  P_{\mathrm{conv}}(v,T) = \int P_0(v')\,\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left[-\frac{(v-v')^2}{2\sigma^2}\right]dv',
  \label{eq:conv}
\end{equation}
evaluated with the 2-DOF spread $\sigma=\sigma_{\mathrm{2DOF}}=\sqrt{T_{\mathrm{eff}}/M_{\mathrm{kink}}}$ [Fig.~\ref{fig:2dmap}(b)]. Table~\ref{tab:conv} and Figs.~\ref{fig:probes}(a)--\ref{fig:probes}(c) quantitatively compare Eq.~\eqref{eq:conv} against the $N_{\mathrm{MC}}=128$ probe data across $T_{\mathrm{eff}}\in[5\times 10^{-7},5\times 10^{-4}]$ (Table~\ref{tab:conv}; the lowest temperature $T_{\mathrm{eff}}=10^{-7}$ is also included in Figs.~\ref{fig:probes}(a)--\ref{fig:probes}(b)).

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{fig2.pdf}
  \caption{Dense 2D $\phi^4$ phase diagram $P_{\mathrm{esc}}(v_{\mathrm{in}},T_{\mathrm{eff}})$. (a) Direct zero-drag dual-GPU PDE runs ($17{,}280$ trajectories). (b) Zero-parameter 2-DOF convolution Eq.~\eqref{eq:conv} with $\sigma_{\mathrm{2DOF}}=\sqrt{T_{\mathrm{eff}}/M_{\mathrm{kink}}}$.}
  \label{fig:2dmap}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{fig3.pdf}
  \caption{Verification of the $\sqrt{2}$ two-DOF broadening law and exact-relativity causal ablation in $\phi^4$. (a) Window decay ($N_{\mathrm{MC}}=128$, $\pm 1\,\mathrm{SE}$) compared with 2-DOF theory $\sqrt{T/M}$ (solid) and 1-DOF CM translation only $\sqrt{T/2M}$ (dotted), plus zero-drag control $v=0.275$. (b) Escape enhancement in capture zones vs.\ 2-DOF theory. (c) Fitted broadening ratio $\mathcal{R}_{\mathrm{true}}(T)=\sigma_{\mathrm{eff}}/\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$ clustering on the $\sqrt{2}$--$1.55$ 2-DOF plateau across $T\in[5\times 10^{-7},5\times 10^{-5}]$. (d) Exact-relativity causal ablation ($N_{\mathrm{MC}}=256$ vs.\ full GPU bath $N_{\mathrm{MC}}=128$) across all five probes where 1-DOF CM jitter (A) fails significantly ($p<0.04$, down to $1.2\times 10^{-8}$), whereas adding solely the Lorentz-boosted P\"oschl--Teller shape modes with zero continuum phonons (B) agrees with C on every probe ($p=0.13$--$1.00$).}
  \label{fig:probes}
\end{figure*}

\begin{table*}[t]
  \caption{Gaussian-convolution fits on the seven sub-$v_{\mathrm{cr}}$ $\phi^4$ probes ($N_{\mathrm{MC}}=128$ each), showing exact CM spread $\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}=\sqrt{T/2M}$, fitted $\sigma_{\mathrm{eff}}$, true ratio $\mathcal{R}_{\mathrm{true}}=\sigma_{\mathrm{eff}}/\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$, and RMSE of 1-DOF ($\sqrt{T/2M}$) vs.\ 2-DOF ($\sqrt{T/M}$) predictions.}
  \label{tab:conv}
  \begin{ruledtabular}
  \begin{tabular}{ccccccc}
    $T_{\mathrm{eff}}$ & $\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$ & $\sigma_{\mathrm{eff}}$ & $\mathcal{R}_{\mathrm{true}}$ & RMSE$_{\mathrm{1D}}$ & RMSE$_{\mathrm{2D}}$ & RMSE$_{\mathrm{fit}}$ \\
    \hline
    $5.0\times 10^{-7}$ & $5.15\times 10^{-4}$ & $8.07\times 10^{-4}$ & $1.57$ & $0.071$ & $0.068$ & $0.067$ \\
    $2.0\times 10^{-6}$ & $1.03\times 10^{-3}$ & $1.30\times 10^{-3}$ & $1.26$ & $0.038$ & $0.030$ & $0.025$ \\
    $1.0\times 10^{-5}$ & $2.30\times 10^{-3}$ & $3.49\times 10^{-3}$ & $1.52$ & $0.094$ & $0.059$ & $0.058$ \\
    $5.0\times 10^{-5}$ & $5.15\times 10^{-3}$ & $7.54\times 10^{-3}$ & $1.46$ & $0.086$ & $0.032$ & $0.031$ \\
    $2.0\times 10^{-4}$ & $1.03\times 10^{-2}$ & $2.20\times 10^{-2}$ & $2.14$ & $0.103$ & $0.076$ & $0.064$ \\
    $5.0\times 10^{-4}$ & $1.63\times 10^{-2}$ & $2.42\times 10^{-2}$ & $1.49$ & $0.111$ & $0.100$ & $0.099$ \\
  \end{tabular}
  \end{ruledtabular}
\end{table*}

Across $T_{\mathrm{eff}}\in[5\times 10^{-7},5\times 10^{-5}]$, the fitted broadening sits squarely on the predicted 2-DOF plateau ($\mathcal{R}_{\mathrm{true}}=1.26$--$1.57$), and the 2-DOF prediction reduces the 1-DOF RMSE by $2.7\times$ at $T=5\times 10^{-5}$ ($0.086\to 0.032$). For an isolated top-hat window of width $\Delta v_w$, setting $\operatorname{erf}[\Delta v_w/(2\sqrt{2}\,\sigma_{\mathrm{2DOF}})]=1/2$ yields the exact analytical half-life baseline
\begin{equation}
  T_{1/2} = \frac{M_{\mathrm{kink}}\,(\Delta v_w)^2}{8\bigl[\operatorname{erf}^{-1}(1/2)\bigr]^2} \approx 0.550\,M_{\mathrm{kink}}\,(\Delta v_w)^2;
  \label{eq:thalf}
\end{equation}
probability diffusing in from flanking higher-order windows slightly raises the empirical $50\%$-crossing temperatures above this isolated baseline, while preserving the quadratic ratio: measured $T_{1/2}^{(1)}/T_{1/2}^{(2)}\approx 5.7$ matches $(\Delta v_1/\Delta v_2)^2=(0.0112/0.0044)^2=6.48$. Inside adjacent capture zones, Eq.~\eqref{eq:conv} quantitatively explains non-monotonic escape enhancement: Bion~1R ($0.2040$) rises from $0.0\%$ to $39.8\pm 4.3\%$ ($T=5\times 10^{-5}$) before falling to $28.1\pm 4.0\%$ ($T=5\times 10^{-4}$), while the deep bion ($0.2100$) stays at $0.0\%$ up to $2\times 10^{-6}$ before climbing to $39.1\pm 4.3\%$ at $2\times 10^{-4}$. At $T_{\mathrm{eff}}=2\times 10^{-4}$, $\mathcal{R}_{\mathrm{true}}$ increases further to $2.14$ while the control $v=0.275$ drops from $100.0\%$ to $88.3\%$ ($79.7\%$ at $5\times 10^{-4}$), signaling the onset of nonlinear continuum scattering and enhanced radiative loss.

\subsection{Exact-Relativity Causal Ablation: Isolating the Shape Mode}

To prove causally that the $\sqrt{2}$ enhancement over CM velocity jitter originates from the pre-collision thermal shape mode rather than inter-bounce continuum phonons, we ran two vacuum ($T_{\mathrm{bath}}=0$) ablation ensembles ($N_{\mathrm{MC}}=256$ each) at $T_{\mathrm{eff}}=10^{-5}$ and $5\times 10^{-5}$:
\begin{itemize}
  \item \emph{Ensemble A (CM translation only):} random initial velocities $v_1,v_2\sim\mathcal{N}(v_{\mathrm{in}},T/M_{\mathrm{kink}})$ ($\sigma_{v_{\mathrm{imp}}}=\sqrt{T/2M}$), zero shape mode, zero phonon bath.
  \item \emph{Ensemble B (CM translation $+$ exact Lorentz-boosted shape mode):} Ensemble~A plus thermal P\"oschl--Teller shape modes $(A_i,\dot{A}_i)$ ($\langle E_s\rangle=T_{\mathrm{eff}}$) evaluated at the exact relativity-of-simultaneity rest-frame slices $t_1'=-\gamma_1 v_1(x+x_0)$ and $t_2'=+\gamma_2 v_2(x-x_0)$ at lab time $t=0$ (eliminating spurious linear momentum kicks to $\mathrm{std}(\delta P)/\sqrt{M_{\mathrm{kink}}T}=0.0023$, $87\times$ cleaner than a naive $t'=0$ boost), still with \emph{zero} continuum phonons.
\end{itemize}

As summarized in Table~\ref{tab:ablation} and Fig.~\ref{fig:probes}(d), Ensemble~A fails with high statistical significance on five of eight tested probes across both temperatures---most dramatically at Win~1 ($10^{-5}$: $99.2\%$ vs.\ $84.4\%$, Fisher exact $p=1.2\times 10^{-8}$; $5\times 10^{-5}$: $80.1\%$ vs.\ $61.7\%$, $p=1.9\times 10^{-4}$), Win~2 ($10^{-5}$: $p=0.015$; $5\times 10^{-5}$: $p=0.038$), and even the deep bion capture band at $5\times 10^{-5}$ ($12.1\%$ vs.\ $21.1\%$, $p=0.024$). Adding solely the two localized shape modes in Ensemble~B brings \emph{all eight probes} into statistical agreement with the full $2{,}600$-mode GPU Gibbs bath ($p=0.13$--$1.00$), including exact matches at Win~1 ($10^{-5}$: $84.8\%$ vs.\ $84.4\%$, $p=1.000$), Bion~1R ($5\times 10^{-5}$: $39.5\%$ vs.\ $39.8\%$, $p=1.000$), and Win~2 ($5\times 10^{-5}$: $34.4\%$ vs.\ $35.2\%$, $p=0.910$). At Win~1 ($5\times 10^{-5}$), Ensemble~B ($53.1\%$) sits slightly lower than C ($61.7\%$, $p=0.127$), consistent with the full bath starting slightly cooler in the localized shape mode ($\approx 0.83\,T_{\mathrm{eff}}$) than Ensemble~B's exact equilibrium $\gamma T_{\mathrm{eff}}$.

\begin{table*}[t]
  \caption{Exact-relativity causal ablation in $\phi^4$ comparing Ensemble~A (pure CM velocity jitter, $N_{\mathrm{MC}}=256$), Ensemble~B (A $+$ exact Lorentz-boosted P\"oschl--Teller shape modes with $t'=\mp\gamma v(x\pm x_0)$, zero continuum phonons, $N_{\mathrm{MC}}=256$), and Ensemble~C (full 2,600-mode GPU Gibbs bath, $N_{\mathrm{MC}}=128$), with two-sided Fisher exact $p$-values.}
  \label{tab:ablation}
  \begin{ruledtabular}
  \begin{tabular}{ccccccc}
    $T_{\mathrm{eff}}$ & Probe ($v_{\mathrm{in}}$) & A (CM only) & B ($+$Shape, 0 ph.) & C (Full Bath) & $p$ (A vs.\ C) & $p$ (B vs.\ C) \\
    \hline
    $1.0\times 10^{-5}$ & Win~1 ($0.1969$)  & $99.2\%$ & $84.8\%$ & $84.4\%$ & $1.2\times 10^{-8}$ & $1.000$ \\
    $1.0\times 10^{-5}$ & Win~2 ($0.22545$) & $72.3\%$ & $56.2\%$ & $59.4\%$ & $0.015$             & $0.586$ \\
    $1.0\times 10^{-5}$ & Bion~1R ($0.2040$)& $37.5\%$ & $39.8\%$ & $35.2\%$ & $0.736$             & $0.436$ \\
    $1.0\times 10^{-5}$ & Deep ($0.2100$)   &  $2.7\%$ &  $6.6\%$ &  $3.1\%$ & $1.000$             & $0.233$ \\
    \hline
    $5.0\times 10^{-5}$ & Win~1 ($0.1969$)  & $80.1\%$ & $53.1\%$ & $61.7\%$ & $1.9\times 10^{-4}$ & $0.127$ \\
    $5.0\times 10^{-5}$ & Win~2 ($0.22545$) & $46.5\%$ & $34.4\%$ & $35.2\%$ & $0.038$             & $0.910$ \\
    $5.0\times 10^{-5}$ & Bion~1R ($0.2040$)& $40.2\%$ & $39.5\%$ & $39.8\%$ & $1.000$             & $1.000$ \\
    $5.0\times 10^{-5}$ & Deep ($0.2100$)   & $12.1\%$ & $25.8\%$ & $21.1\%$ & $0.024$             & $0.377$ \\
  \end{tabular}
  \end{ruledtabular}
\end{table*}

% ============================================================================
\section{UV-Cutoff Convergence, Spectroscopy, and Rigor Checks}
\label{sec:rigor}
% ============================================================================

Sweeping the Gibbs UV cutoff $k_{\mathrm{cut}}\in[1.50,31.42]$ at $T_{\mathrm{eff}}=2\times 10^{-5}$ ($125$ to $2599$ modes, $20.8\times$ increase in $\mathcal{E}_{\mathrm{bath}}$) leaves both Win~1 ($74.2\%$--$80.5\%$) and Bion~1R ($43.8\%$--$51.6\%$) statistically flat [Fig.~\ref{fig:rigor}(a)], confirming strict UV-finiteness consistent with the 2-DOF localized-mode picture.

Narrowband phonon spectroscopy across four $\Delta\omega=0.25$ bands [Fig.~\ref{fig:rigor}(b)] shows strictly monotonic IR-to-UV decay of Bion~1R escape under both fixed energy density $\mathcal{E}_0=2\times 10^{-5}$ and fixed variance $\langle\delta\phi_b^2\rangle=7.07\times 10^{-6}$: IR edge $[1.42,1.67]$ ($\mathcal{E}_{\mathrm{bath}}=1.61\times 10^{-5}$ at fixed variance) yields $36.7\% / 41.4\%$ (and drops Win~1 to $68.0\% / 71.1\%$); the exact $2\omega_s$ band $[2.32,2.57]$ yields $32.8\% / 28.9\%$; off-resonant mid-band $[3.10,3.35]$ yields $28.9\% / 22.7\%$; and high-UV $[5.50,5.75]$ ($\mathcal{E}_{\mathrm{bath}}=2.23\times 10^{-4}$ at fixed variance) yields $0.0\% / 0.0\%$ (Win~1 $100.0\%$) despite carrying $13.8\times$ more energy density than the IR-edge band (and $11.2\times$ more than $\mathcal{E}_0$). The absence of a narrow $2\omega_s$ spike confirms that broad IR coupling to the localized zero and shape modes dominates, while short-wavelength UV phonons pass through the reflectionless $\phi^4$ kink exponentially transparently.

Grid convergence ($\Delta x=0.10\to 0.05$, matched $k_{\mathrm{cut}}=31.42$, $N_{\mathrm{MC}}=128$) holds across all regimes [Fig.~\ref{fig:rigor}(c)]: Win~1 ($10^{-5}$): $85.2\%$ vs.\ $87.5\%$ ($p=0.716$); Bion~1R ($10^{-5}$): $53.9\%$ vs.\ $52.3\%$ ($p=0.900$); Win~2 ($5\times 10^{-6}$): $69.5\%$ vs.\ $70.3\%$ ($p=1.000$). Time-horizon invariance ($t_{\max}=220, L=260 \to t_{\max}=340, L=380$, $N_{\mathrm{MC}}=64$) gives Fisher $p=1.000$ in all three checks [Fig.~\ref{fig:rigor}(d)]: Win~1 ($T=0$): $100.0\%$ vs.\ $100.0\%$; Win~1 ($10^{-5}$): $87.5\%$ vs.\ $89.1\%$; Bion~1R ($10^{-5}$): $39.1\%$ vs.\ $40.6\%$.

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{fig4.pdf}
  \caption{Verification and phonon-selectivity checks in $\phi^4$. (a) UV-cutoff sweep ($20.8\times$ bath energy span, $N_{\mathrm{MC}}=128$). (b) Narrowband spectroscopy ($\Delta\omega=0.25$) for Bion~1R at fixed $\mathcal{E}_0$ and fixed $\langle\delta\phi_b^2\rangle$. (c) Spatial grid convergence ($\Delta x=0.10$ vs.\ $0.05$). (d) Time-horizon invariance ($t_{\max}=220$ vs.\ $340$, Fisher $p=1.000$).}
  \label{fig:rigor}
\end{figure*}

% ============================================================================
\section{Noise-Induced Four-Channel Branching in DSG}
\label{sec:dsg}
% ============================================================================

In DSG ($\eta=0.75$, $N_{\mathrm{MC}}=64$, $T_{\mathrm{eff}}\in[0,10^{-3}]$), the phase-immune four-channel classifier reveals clean thermal switching across topological and oscillonic final states (Fig.~\ref{fig:dsg}):
\begin{itemize}
  \item \emph{Two- and three-oscillon bands ($v=0.116, 0.150$):} Stay $100\%$ in their $T=0$ channels up to $T=10^{-5}$, then mix smoothly at $T=10^{-3}$ ($73\%$ 2-OSC $+$ $27\%$ 3-OSC at $0.116$; $52\%$ 2-OSC $+$ $48\%$ 3-OSC at $0.150$) with $0\%$ $K\bar{K}$ escape [Fig.~\ref{fig:dsg}(a)].
  \item \emph{Genuine $K\bar{K}$ window ($v=0.185$):} Decays from $100\%$ ($T\le 10^{-6}$) through $95\%$ ($10^{-5}$), $61\%$ ($5\times 10^{-5}$), $38\%$ ($2\times 10^{-4}$), to $16\%$ ($10^{-3}$), feeding $42\%$ two-oscillon and $39\%$ three-oscillon channels [Fig.~\ref{fig:dsg}(b)].
  \item \emph{Trapped bion ($v=0.215$):} Transitions from $100\%$ bion ($T=0$) into $50\%$ true $K\bar{K}$, $28\%$ three-oscillon, $11\%$ two-oscillon, and $11\%$ bion at $T=10^{-3}$ [Fig.~\ref{fig:dsg}(c)].
  \item \emph{Above-threshold control ($v=0.225$):} Stays at $100\%$ $K\bar{K}$ through $5\times 10^{-5}$ ($98\%$ at $2\times 10^{-4}$, $83\%$ at $10^{-3}$), confirming zero drag [Fig.~\ref{fig:dsg}(d)].
\end{itemize}
Consistent with $M_{\mathrm{kink}}^{\mathrm{DSG}}/M_{\mathrm{kink}}^{\phi^4}=11.7$, thermal branching activates on the same dimensionless scale $T_{\mathrm{eff}}/M_{\mathrm{kink}}\sim 10^{-6}$--$10^{-5}$.

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{fig5.pdf}
  \caption{Phase-immune four-channel thermal branching in DSG ($\eta=0.75$, $N_{\mathrm{MC}}=64$, $\gamma\equiv 0$). (a) $v=0.150$ (3-oscillon to 2-oscillon). (b) $v=0.185$ (genuine $K\bar{K}$ window decay). (c) $v=0.215$ (trapped bion dissociation into $K\bar{K}$ and oscillons). (d) $v=0.225>v_{\mathrm{cr}}$ control.}
  \label{fig:dsg}
\end{figure*}

% ============================================================================
\section{Methodological Pitfalls in Thermal Soliton Simulations}
\label{sec:pitfalls}
% ============================================================================

Five numerical confounders were systematically exposed and eliminated during this study; documenting them provides a practical safeguard for noisy soliton-scattering benchmarks:
\begin{enumerate}
  \item \emph{Pitfall 1 (Rescaled-SG kink ansatz):} Using a $m_{\mathrm{eff}}$-rescaled Sine-Gordon profile in DSG introduces a $+55\%$ core-slope error at $\eta=0.35$, exciting spurious pre-collision wobble ringing and artificial windows; exact Bogomolny profiles~\eqref{eq:dsgkink} are mandatory.
  \item \emph{Pitfall 2 (Cold-vacuum thermalization lag):} Weakly damped Langevin thermostats ($\gamma=0.002$) started from a cold vacuum reach only $\sim 18\%$ of $T_{\mathrm{eff}}$ during a collision, concealing control breakup; canonical $t=0$ Gibbs pre-thermalization is required.
  \item \emph{Pitfall 3 (Viscous drag velocity shift):} Even $\gamma=0.002$ slows kinks by $\Delta v\approx -0.010$ prior to impact, shifting collisions off narrow windows independently of temperature; strictly conservative ($\gamma\equiv 0$) propagation isolates thermal physics.
  \item \emph{Pitfall 4 (Unmatched control binding energy):} Comparing a fresh super-threshold colliding DSG pair ($E>2M_{\mathrm{kink}}$) against a deeply bound Sine-Gordon breather ($\omega_b=0.25$, $\Delta E_{\mathrm{bind}}=0.508$) yields misleading zero-breakup controls. Shallow SG breathers ($\omega_b=0.02$, $\Delta E_{\mathrm{bind}}=0.0032$) dissociate readily at $T=10^{-5}$--$5\times 10^{-5}$ ($14.1\%$--$32.8\%$), and aging a captured DSG bion past radiative decay ($E_{\mathrm{core}}-2M\to -4.01$) removes its low-$T$ escape peak.
  \item \emph{Pitfall 5 (Breathing-oscillon phase aliasing):} Single-time field-amplitude indicators such as $\int_{|x|>r_c}\sin^4(\phi/2)\,dx>1.20$ oscillate between $0.0006$ and $1.71$ along escaping DSG oscillons. Fixed-time sampling conflates breathing phase with escape, and minute noise shifts that phase to mimic both window collapse and spurious ``stochastic resonance'' peaks. Conserved bath-subtracted energy and plateau verification are strictly necessary.
\end{enumerate}

% ============================================================================
\section{Conclusions}
\label{sec:conclusions}
% ============================================================================

Using reflection-free, zero-drag double-precision GPU simulations and exact-relativity zero-phonon ablations, we have established the quantitative statistical mechanics of thermal phonon baths in non-integrable $K\bar{K}$ scattering:
\begin{enumerate}
  \item In $\phi^4$, thermal window erosion and escape enhancement in capture bands follow a two-degree-of-freedom Gaussian convolution of the $T=0$ fractal map with effective spread $\sigma_{\mathrm{eff}}^{\mathrm{2DOF}}=\sqrt{(T_{\mathrm{eff}}/2M_{\mathrm{kink}})(1+E_b/M_{\mathrm{kink}}v_{\mathrm{in}}^2)}\approx\sqrt{T_{\mathrm{eff}}/M_{\mathrm{kink}}}=\sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$ ($\mathcal{R}_{\mathrm{true}}=1.26$--$1.57$ across $T\in[5\times 10^{-7},5\times 10^{-5}]$) and quadratic lifetime scaling $T_{1/2}\approx 0.550\,M_{\mathrm{kink}}(\Delta v_w)^2$. Exact-relativity causal ablation ($N_{\mathrm{MC}}=256$) proves that thermalizing just the two localized P\"oschl--Teller shape modes alongside CM velocity reproduces the full $2{,}600$-mode Gibbs bath across all eight tested probes ($p=0.13$--$1.00$), whereas pure CM velocity jitter fails on five of eight probes (up to $p=1.2\times 10^{-8}$).
  \item Thermal broadening is UV-finite across a $20.8\times$ bath energy span ($k_{\mathrm{cut}}=1.5$--$31.4$) and decays monotonically with phonon frequency, with UV modes yielding $0.0\%$ enhancement despite carrying $13.8\times$ larger energy density than IR-edge modes.
  \item In DSG ($\eta=0.75$), phase-immune four-channel energy classification isolates genuine thermal switching among $K\bar{K}$, bion, two-oscillon, and three-oscillon outcomes on the same dimensionless scale $T_{\mathrm{eff}}/M_{\mathrm{kink}}\sim 10^{-6}$--$10^{-5}$.
\end{enumerate}

\begin{acknowledgments}
The author thanks the open-source Python, Numba, and PyTorch communities and public GPU compute providers. This research received no external grant funding.
\end{acknowledgments}

\section*{Data Availability}
The simulation scripts, raw JSON datasets ($\sim 3.5\times 10^{4}$ GPU trajectories plus exact-relativity causal ablation runs), and figure-generation code that support the findings of this article are openly available under the MIT License~\cite{LebedevData2026}.

\section*{Conflicts of Interest}
The author declares no conflict of interest.

\section*{AI Use Disclosure}
Google Gemini (Google DeepMind, December 2026 release) was used to assist with Python/Numba/PyTorch code implementation, analytical derivation checks, artifact diagnosis, Python/Matplotlib visualization code, and manuscript drafting and editing. No image-generative or image-manipulation AI was used; all numerical datasets and vector figures were produced deterministically from raw simulation outputs. The author directed all tool usage, independently executed and verified every simulation, statistical test, and derivation, and takes full responsibility for the content of the manuscript.

\begin{thebibliography}{99}

\bibitem{Campbell1983}
D. K. Campbell, J. F. Schonfeld, and C. A. Wingate,
``Resonance structure in kink--antikink interactions in $\phi^4$ theory,''
\emph{Physica D} \textbf{9}, 1 (1983).

\bibitem{Peyrard1983}
M. Peyrard and D. K. Campbell,
``Kink--antikink interactions in a modified sine-Gordon model,''
\emph{Physica D} \textbf{9}, 33 (1983).

\bibitem{Campbell1986}
D. K. Campbell, M. Peyrard, and P. Sodano,
``Kink--antikink interactions in the double sine-Gordon equation,''
\emph{Physica D} \textbf{19}, 165 (1986).

\bibitem{Belova1997}
T. I. Belova and A. E. Kudryavtsev,
``Solitons and their interactions in classical field theory,''
\emph{Phys. Usp.} \textbf{40}, 359 (1997).

\bibitem{Kevrekidis2019}
P. G. Kevrekidis and J. Cuevas-Maraver (eds.),
\emph{A Dynamical Perspective on the $\phi^4$ Model: Past, Present and Future}
(Springer, Cham, 2019).

\bibitem{Dorey2011}
P. Dorey, K. Mersh, T. Roma\'nczukiewicz, and Y. Shnir,
``Kink--antikink collisions in the $\phi^6$ model,''
\emph{Phys. Rev. Lett.} \textbf{107}, 091602 (2011).

\bibitem{Goodman2005}
R. H. Goodman and R. Haberman,
``Kink--antikink collisions in the $\phi^4$ equation: The $n$-bounce resonance and the separatrix map,''
\emph{SIAM J. Appl. Dyn. Syst.} \textbf{4}, 1195 (2005).

\bibitem{Goodman2007}
R. H. Goodman and R. Haberman,
``Chaotic scattering and the $n$-bounce resonance in solitary-wave interactions,''
\emph{Phys. Rev. Lett.} \textbf{98}, 104103 (2007).

\bibitem{Manton2021}
N. S. Manton, K. Ole\'s, T. Roma\'nczukiewicz, and A. Wereszczy\'nski,
``Collective coordinate model of kink--antikink collisions in $\phi^4$ theory,''
\emph{Phys. Rev. Lett.} \textbf{127}, 071601 (2021).

\bibitem{Gani2018}
V. A. Gani, A. Moradi Marjaneh, A. Askari, E. Belendryasova, and D. Saadatmand,
``Scattering of the double sine-Gordon kinks,''
\emph{Eur. Phys. J. C} \textbf{78}, 345 (2018).

\bibitem{Gani2019}
V. A. Gani, A. Moradi Marjaneh, and D. Saadatmand,
``Multi-kink scattering in the double sine-Gordon model,''
\emph{Eur. Phys. J. C} \textbf{79}, 620 (2019).

\bibitem{Campos2021}
J. G. F. Campos and A. Mohammadi,
``Wobbling double sine-Gordon kinks,''
\emph{J. High Energy Phys.} 09 (2021) 067.

\bibitem{Quintero2001}
N. R. Quintero, A. S\'anchez, and F. G. Mertens,
``Anomalies of ac driven solitary waves with internal modes: Nonparametric resonances induced by parametric forces,''
\emph{Phys. Rev. E} \textbf{64}, 046601 (2001).

\bibitem{Simas2016}
F. C. Simas, A. R. Gomes, K. Z. Nobrega, and J. C. R. E. Oliveira,
``Suppression of two-bounce windows in kink--antikink collisions,''
\emph{J. High Energy Phys.} 09 (2016) 104.

\bibitem{Mukhopadhyay2023}
M. Mukhopadhyay and T. Vachaspati,
``Resonance structures in kink--antikink scattering in a quantum vacuum,''
\emph{Phys. Rev. D} \textbf{107}, 116017 (2023).

\bibitem{Leimkuhler2013}
B. Leimkuhler and C. Matthews,
``Rational construction of stochastic numerical methods for molecular sampling,''
\emph{Appl. Math. Res. Express} \textbf{2013}, 34 (2013).

\bibitem{LebedevData2026}
I. V. Lebedev,
``Dataset and Simulation Code for Two-Degree-of-Freedom Thermal Broadening of Kink--Antikink Resonance Windows in the $\phi^4$ and Double Sine-Gordon Models (v1.0),''
Zenodo (2026), \url{https://doi.org/10.5281/zenodo.REPLACE_WITH_CLEAN_DOI}.

\end{thebibliography}

\end{document}
"""


DATASET_README = r"""# Dataset & Simulation Code: Two-Degree-of-Freedom Thermal Broadening in φ⁴ and Double Sine-Gordon Kink–Antikink Scattering (v1.0)

**Author:** Igor V. Lebedev (Independent Researcher, ORCID: `0009-0007-8694-0771`)
**License:** MIT License

## Contents
1. `kaggle_t4x2_phi4_dsg_clean_v3.py` — Dual-GPU (NVIDIA T4 x2, IEEE `float64`) zero-drag ($\gamma \equiv 0$) canonical Gibbs phonon-bath simulation suite (~35,000 trajectories): ultra-fine $T=0$ maps, single-kink equipartition checks, dense 2D $\phi^4$ phase diagram, UV-cutoff audit ($k_{\text{cut}} = 1.5\text{--}31.4$), narrowband phonon spectroscopy, grid convergence ($\Delta x = 0.10$ vs $0.05$), horizon invariance ($t_{\max} = 220$ vs $340$), and phase-immune 4-channel DSG ($\eta = 0.75$) branching.
2. `verify_sqrt2_shape_mode_phi4.py` — Multi-core CPU (`Numba @njit(parallel=True)`, IEEE `float64`) exact-relativity causal ablation suite ($N_{\text{MC}} = 256$ per probe, $t' = \mp\gamma v(x \pm x_0)$, zero continuum phonons) isolating CM translational velocity jitter vs. thermalized Pöschl–Teller internal shape modes.
3. `plot_paper1_v2_pre_figures.py` — Deterministic publication vector-figure generator producing `fig1.pdf`–`fig5.pdf` directly from the JSON outputs.
4. `kaggle_t4x2_phi4_dsg_clean_v3.json` — Complete raw simulation output dataset (~35,000 GPU trajectories).
5. `verify_sqrt2_ablation_exact_lorentz.json` — Complete raw exact-relativity causal ablation output dataset ($N_{\text{MC}} = 256$ per probe).

## Reproducibility
- GPU Suite: Python 3.10+, PyTorch (CUDA, `torch.float64`), NumPy, SciPy (~15–18 min on dual NVIDIA T4).
- Causal Ablation: Python 3.10+, NumPy, Numba, SciPy (~40 s on desktop multi-core CPU).
- Figures: Python 3.10+, NumPy, SciPy, Matplotlib (~4 s).
"""


COVER_LETTER_UPDATED = r"""Dear Editors of Physical Review E,

I am pleased to submit the original research manuscript entitled "Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink–Antikink Resonance Windows in the φ⁴ and Double Sine-Gordon Models" for consideration as a Regular Article in Physical Review E (Nonlinear Dynamics / Solitons).

While deterministic T = 0 multi-bounce resonance windows in non-integrable (1+1)-dimensional kink–antikink scattering and purely dissipative losses are well characterized, the quantitative statistical mechanics of conservative, zero-drag finite-temperature phonon baths (γ ≡ 0) has remained largely unexplored. Using ~35,000 reflection-free double-precision GPU trajectories verified against spatial grid refinement (Fisher p = 0.72–1.00) and time-horizon extension (p = 1.00), together with exact-relativity zero-phonon causal ablation ensembles (N_MC = 256), this manuscript establishes three main results:

1. Exact Two-DOF Broadening Law in φ⁴: Using a phase-immune energy-and-plateau classifier, we show that both window suppression and non-monotonic escape enhancement in adjacent capture bands are systematically broader than pure center-of-mass (CM) translational equipartition σ_imp = sqrt(T / 2M_kink) by a factor R_true ≈ 1.26–1.57 ≈ sqrt(2) across T_eff ∈ [5×10⁻⁷, 5×10⁻⁵], matching our separatrix-map derivation σ_2DOF = sqrt[(T/2M)(1 + E_b/(M v_in²))]. Direct causal ablation with zero continuum phonons (exact Lorentz simultaneity slices t' = ∓γv(x ± x₀), spurious momentum ratio 0.0023) proves that pure CM velocity jitter fails on five of eight tested probes at T_eff = 10⁻⁵ and 5×10⁻⁵ (up to p = 1.2×10⁻⁸), whereas thermalizing solely the two localized Pöschl–Teller shape modes brings all eight probes into statistical agreement with the full 2,600-mode Gibbs bath (p = 0.13–1.00).

2. UV-Finiteness and Monotonic IR-to-UV Phonon Selectivity: Sweeping the Gibbs UV cutoff from k_cut = 1.5 to 31.4 (a 20.8× increase in bath energy density) proves strict UV-finiteness. Narrowband spectroscopy across four frequency bands—including the exact second harmonic 2ω_s = sqrt(6)—shows strictly monotonic IR-to-UV falloff, with high-UV modes (ω ∈ [5.50, 5.75]) yielding 0.0% escape enhancement despite carrying 13.8× higher energy density than IR-edge modes.

3. Four-Channel Branching in Double Sine-Gordon (η = 0.75) and Diagnostic Safeguards: Using a phase-immune four-channel energy classifier, we quantify genuine thermal redistribution across true K–AK, bion, two-oscillon, and three-oscillon channels, and document five subtle numerical pitfalls (including breathing-oscillon phase aliasing in single-time sin⁴(φ/2) detectors) of direct utility to the computational soliton community.

This manuscript is original, has not been published previously, and is not under consideration elsewhere. In accordance with APS disclosure policies, all code and raw JSON datasets for this article are openly archived in a dedicated Zenodo dataset (https://doi.org/10.5281/zenodo.REPLACE_WITH_CLEAN_DOI). A separate, non-overlapping computational-methodology manuscript covering a broader numerical-artifact benchmark ("Adversarial AI Falsification and Negative Knowledge in Computational Physics...") is currently under consideration at Computer Physics Communications; it shares zero figures or physical claims with the present Physical Review E submission. Use of AI assistance during code development and manuscript preparation is transparently disclosed in the Methods and AI Use Disclosure sections in accordance with APS policy. I request publication under the traditional subscription model with color figures online only.

Suggested Referees:
- Prof. Roy H. Goodman, New Jersey Institute of Technology (expert in collective-coordinate theory of φ⁴/DSG resonance windows)
- Prof. Tomasz Romańczukiewicz, Jagiellonian University, Kraków (expert in kink–antikink scattering and shape-mode dynamics)
- Prof. Vakhid A. Gani, National Research Nuclear University MEPhI, Moscow (expert in DSG kink scattering and two-oscillon emission)
- Prof. Tanmay Vachaspati, Arizona State University (expert in kink–antikink scattering coupled to thermal/quantum baths)

Thank you for your time and consideration.

Sincerely,
Igor V. Lebedev
Independent Researcher
ORCID: 0009-0007-8694-0771
Email: lebedev.igor.viktorovich@gmail.com
"""


def build_clean_zenodo_dataset_folder():
    out_dir = os.path.join("publocations", "zenodo_pre_dataset")
    os.makedirs(out_dir, exist_ok=True)
    copies = [
        ("scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py", "kaggle_t4x2_phi4_dsg_clean_v3.py"),
        ("scripts/part38/verify_sqrt2_shape_mode_phi4.py", "verify_sqrt2_shape_mode_phi4.py"),
        ("scripts/part38/plot_paper1_v2_pre_figures.py", "plot_paper1_v2_pre_figures.py"),
        ("results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json", "kaggle_t4x2_phi4_dsg_clean_v3.json"),
        ("results/part38/verify_sqrt2_ablation_exact_lorentz.json", "verify_sqrt2_ablation_exact_lorentz.json"),
    ]
    for src, dst_name in copies:
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, dst_name))
        else:
            print(f"[WARN] Missing for Zenodo dataset bundle: {src}")
    write_utf8(os.path.join(out_dir, "README.md"), DATASET_README)
    print(f"[OK]   Assembled clean 6-file standalone Zenodo Dataset folder in {out_dir}/")


def main():
    if not os.path.exists("README.md") or not os.path.exists("paper"):
        print("ERROR: Run this script strictly from the REPOSITORY ROOT!")
        sys.exit(1)

    print("=" * 78)
    print("FINAL PRE-SUBMISSION HARDENING (POST-CARBON RED-TEAM AUDIT)")
    print("=" * 78)
    fix_ablation_json_path()
    patch_kaggle_v3_script()
    update_plot_script_and_fig3()
    write_utf8(os.path.join("paper", "preprints", "paper1_phi4_dsg_thermal_pre.tex"), FINAL_PRE_TEX)
    print("[OK]   Wrote final double-audited paper/preprints/paper1_phi4_dsg_thermal_pre.tex")
    write_utf8(os.path.join("publocations", "pre_submission", "cover_letter_pre.txt"), COVER_LETTER_UPDATED)
    print("[OK]   Updated publocations/pre_submission/cover_letter_pre.txt")
    build_clean_zenodo_dataset_folder()

    print("\n=== FINAL 4-MINUTE LAUNCH CHECKLIST ===")
    print("  1. Go to https://zenodo.org/uploads/new -> upload the 6 clean files from publocations/zenodo_pre_dataset/")
    print("     Title: Dataset and Simulation Code for Two-Degree-of-Freedom Thermal Broadening of Kink-Antikink Resonance Windows in the phi^4 and Double Sine-Gordon Models (v1.0)")
    print("     Type: Dataset (or Software) | License: MIT | Click Reserve/Publish -> copy the new clean DOI number!")
    print("  2. Replace `REPLACE_WITH_CLEAN_DOI` in paper/preprints/paper1_phi4_dsg_thermal_pre.tex and cover_letter_pre.txt.")
    print("  3. Upload updated paper1_phi4_dsg_thermal_pre.tex + new figures/part38/fig3.pdf into Overleaf -> Recompile -> save PDF!")
    print("  4. Submit that ONE spotless Overleaf PDF to Physical Review E (https://authors.aps.org/Submissions/) & verify ORCID email!")


if __name__ == "__main__":
    main()