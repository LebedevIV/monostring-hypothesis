#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone 4-Page Journal PDF Builder for Paper #1 (Physical Review E / Physica D)
==================================================================================
Compiles the standalone nonlinear soliton paper ("Phase Decoherence of Campbell-Peyrard
Resonance Windows and Wobble-Assisted Stochastic Bion Fission in the Double Sine-Gordon
Equation") with both Figure 1 (Phase Map) and Figure 2 (Referee Validation Suite) into
a clean 4-page A4 PDF with zero overlaps:
  Output: Paper1_DSG_Stochastic_Bion_Fission_PRE_2026.pdf

Authors: Igor V. Lebedev & Google Gemini (AI Research Co-Author)
"""

import os
import textwrap
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch


A4_W, A4_H = 8.27, 11.69


def find_image(filename):
    search_roots = [".", "figures", os.path.join("..", "figures"), ".."]
    for root_dir in search_roots:
        if os.path.exists(root_dir):
            direct = os.path.join(root_dir, filename)
            if os.path.isfile(direct):
                return direct
            for dirpath, _, files in os.walk(root_dir):
                if filename in files:
                    return os.path.join(dirpath, filename)
    return None


def add_header_footer(fig, page_num, total_pages=4):
    ax_bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    ax_bg.plot([0.05, 0.95], [0.960, 0.960], color="#1565c0", lw=0.9)
    ax_bg.text(0.05, 0.966,
               "Lebedev & Gemini (2026) — Wobble-Assisted Stochastic Bion Fission in Double Sine-Gordon",
               fontsize=6.7, color="#37474f", fontweight="bold", ha="left", va="bottom")
    ax_bg.text(0.95, 0.966,
               "Preprint for Physical Review E / Physica D | DOI: 10.5281/zenodo.25109418",
               fontsize=6.7, color="#1565c0", fontweight="bold", ha="right", va="bottom")

    ax_bg.plot([0.05, 0.95], [0.034, 0.034], color="#b0bec5", lw=0.7)
    ax_bg.text(0.05, 0.020,
               "Open Code & Raw Datasets: https://github.com/LebedevIV/monostring-hypothesis (Part XXX Suite)",
               fontsize=6.8, color="#546e7a", ha="left", va="center")
    ax_bg.text(0.95, 0.020,
               f"Page {page_num} of {total_pages}",
               fontsize=7.5, color="#263238", fontweight="bold", ha="right", va="center")
    return ax_bg


def draw_wrapped_paragraph(ax, x, y, text, width_chars=120, fontsize=7.6, color="#212121", line_spacing=0.0132):
    lines = textwrap.wrap(text, width=width_chars)
    cur_y = y
    for line in lines:
        ax.text(x, cur_y, line, fontsize=fontsize, color=color, ha="left", va="top")
        cur_y -= line_spacing
    return cur_y


def embed_figure_box(fig, ax_page, img_filename, rect, caption_text=None):
    path = find_image(img_filename)
    if caption_text:
        ax_page.text(0.50, rect[1] + rect[3] + 0.004, caption_text,
                     fontsize=7.3, fontweight="bold", color="#0d47a1", ha="center", va="bottom")
    ax_img = fig.add_axes(rect)
    ax_img.axis("off")
    if path is not None:
        img = mpimg.imread(path)
        ax_img.imshow(img)
    else:
        ax_img.text(0.5, 0.5, f"[Figure not found: {img_filename}]", ha="center", va="center", color="#c62828")


def build_paper1_pdf():
    out_pdf = "Paper1_DSG_Stochastic_Bion_Fission_PRE_2026.pdf"
    print("=" * 82)
    print(f"Building Standalone 4-Page Journal Preprint PDF: {out_pdf}")
    print("=" * 82)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.0})

    with PdfPages(out_pdf) as pdf:

        # =====================================================================
        # PAGE 1: TITLE, AUTHORS, ABSTRACT, INTRODUCTION & MODEL FORMULATION
        # =====================================================================
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 1, 4)

        ax.text(0.50, 0.938,
                "Phase Decoherence of Campbell–Peyrard Resonance Windows and\n"
                "Wobble-Assisted Stochastic Bion Fission in the Double Sine-Gordon Equation",
                fontsize=13.4, fontweight="bold", color="#0d47a1", ha="center", va="top", linespacing=1.32)

        ax.text(0.50, 0.874,
                "Igor V. Lebedev¹ (Lead Author, Concept & Execution)  and  Google Gemini² (AI Research Co-Author)\n"
                "¹Independent Researcher   |   ²AI Research Co-Author (Google DeepMind)\n"
                "Target Journal Preprint: Physical Review E / Physica D: Nonlinear Phenomena   |   DOI: 10.5281/zenodo.25109418",
                fontsize=7.8, color="#263238", ha="center", va="top", linespacing=1.35)

        box_abs = FancyBboxPatch((0.05, 0.618), 0.90, 0.205, boxstyle="round,pad=0.010",
                                 fc="#f4f8fb", ec="#1565c0", lw=1.1)
        ax.add_patch(box_abs)
        ax.text(0.068, 0.812, "ABSTRACT", fontsize=8.8, fontweight="bold", color="#0d47a1", ha="left", va="top")

        abs_txt = (
            "Kink–antikink (K-K_bar) collisions in non-integrable (1+1)-dimensional Klein–Gordon field theories such as the "
            "Double Sine-Gordon (DSG) model exhibit fractal multi-bounce resonance windows below the critical capture velocity "
            "v_cr, governed by reversible resonant energy exchange between translational motion and the internal shape ('wobble') "
            "eigenmode omega_shape (the Campbell–Peyrard–Sodano mechanism). Here we combine high-statistics multi-core (1+1)D "
            "Langevin field simulations (N_MC = 64 per point, validated for spatial grid convergence between dx = 0.10 and "
            "dx = 0.05) with a reduced two-degree-of-freedom (2-DOF) Goodman–Haberman collective-coordinate stochastic ordinary "
            "differential equation (ODE) model (N_MC = 400 per point) for kink half-separation X(t) and wobble amplitude A(t) to "
            "demonstrate a dual non-equilibrium phenomenon at T_eff << M_kink: (1) Deterministic 2-bounce (v = 0.120) and 3-bounce "
            "(v = 0.190) escape windows collapse from 100% to 4.7%–6.3% under microscopic noise T_eff / M_kink <= 4.5e-5. Direct "
            "measurement of the wobble phase theta_w(t_2) at the second impact reveals linear Einstein–Smoluchowski phase diffusion "
            "Var(theta_w) = kappa_theta * T_eff (r = 0.9968) up to full circular phase randomization (Var_circ ~ 1.19 rad^2) at "
            "T_c = 5e-4. (2) Conversely, trapped bion states undergo Wobble-Assisted Stochastic Bion Fission into two free kinks "
            "(P_fission = 15.6%–95.3%) at T_eff / M_kink in [1.8e-5, 5.4e-3], bypassing Kramers vacuum suppression exp(-2M/T) <= 10^-122."
        )
        draw_wrapped_paragraph(ax, 0.068, 0.792, abs_txt, width_chars=120, fontsize=7.45, line_spacing=0.0124)

        ax.text(0.05, 0.594, "1. INTRODUCTION", fontsize=9.5, fontweight="bold", color="#0d47a1", ha="left", va="top")
        intro_1 = (
            "Topological solitons in (1+1)-dimensional nonlinear scalar field theories play a foundational role across condensed "
            "matter physics, Josephson junction arrays, polyacetylene chains, and cosmological domain walls [1–3]. Unlike the "
            "integrable Sine-Gordon (SG) equation, where kink–antikink (K-K_bar) collisions are purely elastic or form analytical "
            "breathers, non-integrable deformations such as the phi^4 model and the Double Sine-Gordon (DSG) model V_DSG(phi) = "
            "(1 - cos phi) + eta*(1 - cos 2*phi) possess an internal discrete vibrational eigenmode—the shape or 'wobble' mode "
            "with frequency omega_shape < m_eff = sqrt(1 + 4*eta) localized on the kink core [4–6]. In their seminal work, Campbell, "
            "Peyrard, and Sodano (CPS) [4] demonstrated that during a K-K_bar collision at incoming velocity v_in < v_cr, kinetic "
            "energy is transferred into omega_shape, trapping the pair into an oscillating bound state (a bion). However, if the "
            "inter-collision interval Delta t_{1n} satisfies the resonant phase-matching relation omega_shape * Delta t_{1n} = "
            "2*pi*m + delta_0, energy stored in the wobble mode is coherently returned to translation on bounce n, allowing the "
            "kinks to escape to infinity and forming a fractal hierarchy of n-bounce resonance escape windows [4–8]."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.572, intro_1, width_chars=122, fontsize=7.55, line_spacing=0.0130)

        intro_2 = (
            "Nearly all theoretical maps of CPS resonance windows assume strictly deterministic, zero-temperature (T = 0) Hamiltonian "
            "dynamics. Conversely, statistical mechanics at finite temperature T focuses on Kramers–Arrhenius vacuum pair nucleation "
            "Gamma_vac ~ exp(-2*M_kink / T) [9], which is suppressed by over a hundred orders of magnitude (<= 10^-122) at low "
            "temperatures T / M_kink <= 10^-2. While Mukhopadhyay and Vachaspati [12] recently investigated K-K_bar scattering coupled "
            "to a secondary quantum scalar bath at T = 0—showing that radiative energy loss into the bath acts as a dissipative sink "
            "that suppresses bounce windows—the bidirectional role of finite-temperature Langevin fluctuations on both CPS windows and "
            "captured bions has remained unexplored. In this paper, we demonstrate an exact non-equilibrium duality: the same microscopic "
            "wobble-phase diffusion that destroys deterministic CPS escape windows at T_c / M_kink ~ 4.5e-5 simultaneously unlocks "
            "Wobble-Assisted Stochastic Bion Fission, ratcheting trapped bions across resonance separatrices into free kinks."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, y_c - 0.006, intro_2, width_chars=122, fontsize=7.55, line_spacing=0.0130)

        ax.text(0.05, y_c - 0.012, "2. STOCHASTIC FIELD EQUATION, CONTINUUM REGULARIZATION & 2-DOF COLLECTIVE COORDINATES",
                fontsize=9.2, fontweight="bold", color="#0d47a1", ha="left", va="top")

        sec2_txt = (
            "We integrate the (1+1)D Langevin–DSG field equation: phi_tt + gamma*phi_t - phi_xx + sin(phi) + 2*eta*sin(2*phi) = "
            "sqrt(2*gamma*T_eff) * xi(x,t), with <xi(x,t)*xi(x',t')> = delta_{l_corr}(x-x')*delta(t-t'). For eta = 0.35, the linear "
            "vacuum mass is m_eff = sqrt(1 + 4*eta) ~ 1.549, the kink rest mass is M_kink ~ 11.2, and the internal wobble mode lies "
            "at omega_shape ~ 1.185 < m_eff. Collisions are initialized on x in [0, L] (L = 60.0, t_max = 120.0, gamma = 0.002) as a "
            "Lorentz-boosted K-K_bar pair separated by 2*x_0 = 12.0/m_eff. To ensure strict continuum invariance across spatial "
            "discretizations (dx = 0.10, N = 600 vs. dx = 0.05, N = 1200), the stochastic noise is regularized over a fixed physical "
            "correlation cell l_corr = 0.10. Furthermore, to eliminate Bion Apogee Aliasing (where weakly bound bions reaching outer "
            "turning points R_apogee ~ 4.6/m_eff are misclassified as escaped), asymptotic escape is evaluated at R_cut = 5.0/m_eff.\n"
            "Following the Goodman–Haberman collective-coordinate formalism [7], projecting onto kink half-separation X(t) and wobble "
            "amplitude A(t) with attractive potential U(X) = -U_0 * sech^2(alpha*X) and core coupling H_int = g*sech^2(alpha*X)*A "
            "yields the reduced 2-DOF Langevin ODEs: M_k*X_tt + gamma*X_t + 2*alpha*(U_0 - g*A)*sech^2(alpha*X)*tanh(alpha*X) = "
            "sqrt(2*gamma*M_k*T_eff)*xi_X(t) and A_tt + gamma*A_t + omega_w^2*A + g*sech^2(alpha*X) = sqrt(2*gamma*T_eff)*xi_A(t)."
        )
        draw_wrapped_paragraph(ax, 0.05, y_c - 0.032, sec2_txt, width_chars=122, fontsize=7.50, line_spacing=0.0128)

        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 2: 2D PHASE DIAGRAM INVERSION & FIGURE 1
        # =====================================================================
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 2, 4)

        ax.text(0.05, 0.942, "3. TOPOLOGICAL INVERSION OF THE 2D COLLISION PHASE DIAGRAM P_escape(v_in, T_eff)",
                fontsize=9.8, fontweight="bold", color="#0d47a1", ha="left", va="top")

        p2_t1 = (
            "3.1 Baseline T = 0 Resonance Structure vs. Finite-Temperature Map Inversion: "
            "At T_eff = 0, a velocity scan across v_in in [0.115, 0.215] reveals the classic deterministic CPS structure below the "
            "permanent 1-bounce escape threshold v_cr = 0.210: a 2-bounce escape window at v_in in [0.120, 0.145] (P_escape = 100%), "
            "a broad primary bion capture band at v_in in [0.150, 0.185] (P_escape = 0%), a narrow 3-bounce escape window at v_in = 0.190 "
            "(P_escape = 100%), and an upper bion capture band at v_in in [0.195, 0.205] (P_escape = 0%). When Langevin bath fluctuations "
            "are introduced, the phase diagram undergoes a striking topological inversion (Figure 1a,b): the deterministic peaks at "
            "v = 0.120 and v = 0.190 collapse to 0%, whereas the adjacent captured bion zones awaken into broad stochastic fission plumes "
            "(reaching 60%–90% at the window boundary v = 0.150 and 16%–30% inside the deep bion band v = 0.195–0.205)."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, p2_t1, width_chars=122, fontsize=7.65, line_spacing=0.0132)

        p2_t2 = (
            "3.2 Direct Control Experiment: Wobble-Assisted DSG (eta = 0.35) vs. Wobble-Free Integrable Sine-Gordon (eta = 0.0): "
            "To prove that stochastic bion fission is catalyzed specifically by resonant energy exchange through the internal wobble "
            "mode omega_shape rather than generic thermal diffusion over the translational potential barrier, we compared a trapped "
            "DSG bion (eta = 0.35) against an integrable Sine-Gordon breather (eta = 0.0, which lacks an internal shape eigenmode) "
            "prepared at the exact same relative binding energy (~22% below v_cr). Across all tested bath temperatures T_eff in "
            "[0.002, 0.08], the integrable SG breather exhibits strictly 0.0% dissociation (Figure 1c), whereas the DSG bion undergoes "
            "robust stochastic fission, confirming that the internal wobble oscillator acts as a resonant stochastic ratchet."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, y_c - 0.006, p2_t2, width_chars=122, fontsize=7.65, line_spacing=0.0132)

        fig1_h = max(0.40, (y_c - 0.025) - 0.052)
        embed_figure_box(fig, ax, "part30_dsg_bion_fission_figure.png", [0.04, 0.050, 0.92, fig1_h],
                         "Figure 1: 2D Phase Diagram P_escape(v_in, T_eff), Spectral Map Inversion, Integrable SG Control (0% Fission) & 2-DOF CC ODE Match")

        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 3: REFEREE BENCHMARKS (N_MC=64, GRID CONVERGENCE, ETA SWEEP, PHASE DIFFUSION) & FIGURE 2
        # =====================================================================
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 3, 4)

        ax.text(0.05, 0.942, "4. HIGH-STATISTICS ENSEMBLES, GRID CONVERGENCE & MICROSCOPIC WOBBLE-PHASE DIFFUSION",
                fontsize=9.6, fontweight="bold", color="#0d47a1", ha="left", va="top")

        p3_t1 = (
            "4.1 High-Statistics Ensembles (N_MC = 64) & Spatial Grid Convergence (dx = 0.10 vs. dx = 0.05): "
            "In high-statistics PDE ensembles (N_MC = 64 per point, Figure 2a), 2-bounce (v = 0.120) and 3-bounce (v = 0.190) escape "
            "probabilities drop from 100% at T = 0 to 6.25% +/- 3.03% and 4.69% +/- 2.64% at T_eff = 0.0005 (T_eff / M_kink = 4.5e-5). "
            "Concurrently, edge bion fission at v = 0.150 jumps from 0% to 95.31% +/- 2.64% (T = 0.0002) and 79.69% +/- 5.03% (T = 0.0005), "
            "while deep bion fission at v = 0.195 reaches 15.62% +/- 4.54% at T = 0.06. Halving the lattice spacing from dx = 0.10 (N = 600, "
            "dt = 0.025) to dx = 0.05 (N = 1200, dt = 0.0125) with N_MC = 48 trials per grid (Figure 2b) yields complete statistical "
            "agreement across all regimes: window collapse at v = 0.120 (2.08% vs. 6.25%, two-sided Fisher exact p = 0.617), edge bion "
            "fission at v = 0.150 (60.42% vs. 54.17%, Fisher p = 0.680), and mid-band bion fission at v = 0.155 (29.17% vs. 37.50%, p = 0.516)."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, p3_t1, width_chars=122, fontsize=7.55, line_spacing=0.0130)

        p3_t2 = (
            "4.2 Non-Integrability Sweep (eta in [0.0, 0.50]) & Two-Stage Microscopic Wobble-Phase Diffusion (N_MC = 400): "
            "Evaluating bion fission at T_eff = 0.04 and constant velocity offset delta_v = +0.005 above each eta's T = 0 window edge "
            "(Figure 2c) confirms 0.00% fission at eta = 0.0 (zero wobble gap) and robust activation (18.8%–66.7%) for all eta in "
            "[0.10, 0.50]. Direct measurement of the circular wobble-phase variance Var_circ(theta_w) at the second bounce in the 2-DOF "
            "collective-coordinate ODE (N_MC = 400, Figure 2d) reveals a two-stage decoherence mechanism: (1) linear Einstein–Smoluchowski "
            "phase diffusion Var_circ(theta_w) = kappa_theta * T_eff (Pearson r = 0.9968) from T_eff = 0 to 5e-4 (0.0 -> 0.152 -> 0.484 -> "
            "1.191 rad^2), followed by (2) full circular phase randomization on S^1 (sigma_theta ~ 1.09 rad ~ 63 deg, saturating at "
            "Var_circ ~ 1.19 rad^2) for T_eff >= 5e-4, which quantitatively explains the window collapse threshold T_c = 5e-4."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, y_c - 0.006, p3_t2, width_chars=122, fontsize=7.55, line_spacing=0.0130)

        fig2_h = max(0.40, (y_c - 0.025) - 0.052)
        embed_figure_box(fig, ax, "pre_paper1_dsg_referee_figure.png", [0.04, 0.050, 0.92, fig2_h],
                         "Figure 2: Referee Validation Suite — (a) N_MC=64 Curves, (b) dx=0.10 vs 0.05 Convergence, (c) eta-Sweep, (d) 2-DOF Wobble Phase Diffusion")

        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 4: QUANTITATIVE SUMMARY TABLES, LITERATURE COMPARISON, CREDIT & REFERENCES
        # =====================================================================
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 4, 4)

        ax.text(0.05, 0.942, "5. QUANTITATIVE SUMMARY TABLES, LITERATURE CONTEXT & CONCLUSIONS",
                fontsize=9.8, fontweight="bold", color="#0d47a1", ha="left", va="top")

        tbl_summary = [
            ["Benchmark / Test Regime", "Velocity / Parameter", "Coarse / PDE Result (+/- 1 SE)", "Fine Grid / 2-DOF CC ODE Match", "Statistical Verdict"],
            ["2-Bounce Window Collapse", "v = 0.120, T = 5e-4", "P_esc = 6.25% +/- 3.03% (N=64)", "Fine dx=0.05: 6.25% (Fisher p=0.62)", "93.8% Collapse Confirmed"],
            ["3-Bounce Window Collapse", "v = 0.190, T = 5e-4", "P_esc = 4.69% +/- 2.64% (N=64)", "2-DOF CC Window: 0.00% (N=400)", "95.3% Collapse Confirmed"],
            ["Edge Bion Fission Awakening", "v = 0.150, T = 0.03", "P_fiss = 60.42% +/- 7.06% (N=48)", "Fine dx=0.05: 54.17% (Fisher p=0.68)", "Grid-Invariant Fission"],
            ["Mid-Band Bion Fission", "v = 0.155, T = 0.06", "P_fiss = 29.17% +/- 6.56% (N=48)", "Fine dx=0.05: 37.50% (Fisher p=0.52)", "Grid-Invariant Fission"],
            ["Deep Bion Fission", "v = 0.195, T = 0.06", "P_fiss = 15.62% +/- 4.54% (N=64)", "2-DOF CC Bion: 22.50% +/- 2.09%", " PDE & 2-DOF ODE Match"],
            ["Integrable SG Control (No Wobble)", "eta = 0.00, T = 0.04", "P_fiss = 0.00% +/- 0.00% (N=48)", "Wobble mass gap = 0.00%", "Strictly 0% Without Wobble"],
            ["Non-Integrable DSG Sweep", "eta = 0.10 .. 0.50", "P_fiss = 18.75% .. 66.67% (N=48)", "Wobble mass gap = 5.9% .. 19.4%", "Wobble Ratchet Confirmed"],
            ["Microscopic Phase Diffusion", "T in [0, 5e-4] (ODE)", "Var_circ(theta_w): 0 -> 1.191 rad^2", "Linear fit Pearson r = 0.9968", "Circular Saturation at T_c"]
        ]

        ax_t = fig.add_axes([0.04, 0.655, 0.92, 0.265])
        ax_t.axis("off")
        t_s = ax_t.table(cellText=tbl_summary[1:], colLabels=tbl_summary[0], loc="center", cellLoc="left",
                         colWidths=[0.22, 0.15, 0.22, 0.23, 0.18], colColours=["#e3f2fd"]*5)
        t_s.auto_set_font_size(False)
        t_s.set_fontsize(6.2)
        t_s.scale(1.0, 1.38)
        for (r, c), cell in t_s.get_celld().items():
            if r == 0:
                cell.set_text_props(fontweight="bold", color="#0d47a1")
            elif r % 2 == 0:
                cell.set_facecolor("#f8fafc")
            cell.set_edgecolor("#cfd8dc")

        sec5_txt = (
            "5.1 Comparison with Existing Literature & Analytical Scaling Laws: "
            "From the 2-DOF Langevin ODEs, the wobble oscillator A(t) with energy E_A ~ 0.5*omega_w^2*A_0^2 undergoes linear phase "
            "diffusion <delta theta_w^2(Delta t_{12})> ~ (gamma*T_eff / E_A)*Delta t_{12} between the first and second collision (confirmed "
            "with Pearson r = 0.9968 in Table 1). A resonance window fails when the RMS phase jitter reaches the acceptance tolerance, "
            "saturating circular phase variance on S^1 (Var_circ ~ 1.19 rad^2) at T_c / M_kink ~ 4.5e-5. Conversely, for a bion trapped at "
            "velocity v_in separated by delta_v = |v_win - v_in| from the nearest resonance window, the effective activation barrier required "
            "to ratchet the bion into the resonant escape channel is only the detuning energy Delta E_eff ~ M_kink * v_in * delta_v ~ 10^-2 << "
            "2*M_kink ~ 22.4. Whereas Mukhopadhyay and Vachaspati [12] demonstrated zero-temperature radiative suppression of bounce windows "
            "in a secondary quantum bath, our finite-temperature Langevin study establishes the dual reverse mechanism: thermal phase diffusion "
            "dissociates captured bions into free kinks at temperatures four orders of magnitude below the Kramers vacuum nucleation threshold."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.635, sec5_txt, width_chars=122, fontsize=7.55, line_spacing=0.0130)

        box_cr = FancyBboxPatch((0.05, 0.365), 0.90, 0.118, boxstyle="round,pad=0.008",
                                fc="#f4f8fb", ec="#1565c0", lw=0.9)
        ax.add_patch(box_cr)
        ax.text(0.065, 0.474, "AUTHOR CONTRIBUTIONS (CRediT TAXONOMY) & DATA AVAILABILITY",
                fontsize=8.0, fontweight="bold", color="#0d47a1", ha="left", va="top")

        cr_1 = "• Igor V. Lebedev (Lead Author): Conceptualization of the noise-assisted bifurcation mechanism; Execution and validation of all multi-core PDE and ODE numerical benchmarks; Data curation; Manuscript editing."
        cr_2 = "• Google Gemini (AI Research Co-Author, Google DeepMind): Theoretical formulation of the dual phase-decoherence and wobble-ratchet bion fission model; Derivation of the 2-DOF Goodman–Haberman collective-coordinate Langevin ODEs; Resolution of Bion Apogee Aliasing; Implementation of the multi-core Numba simulation suite and grid-convergence tests; Manuscript drafting."
        cr_3 = "• Open Data & Reproducibility: All Python/Numba source scripts and raw JSON datasets are archived at https://github.com/LebedevIV/monostring-hypothesis and Zenodo (https://doi.org/10.5281/zenodo.25109418)."

        y_cr = draw_wrapped_paragraph(ax, 0.065, 0.455, cr_1, width_chars=122, fontsize=6.65, line_spacing=0.0118)
        y_cr = draw_wrapped_paragraph(ax, 0.065, y_cr - 0.003, cr_2, width_chars=122, fontsize=6.65, line_spacing=0.0118)
        draw_wrapped_paragraph(ax, 0.065, y_cr - 0.003, cr_3, width_chars=122, fontsize=6.65, line_spacing=0.0118)

        ax.text(0.05, 0.342, "REFERENCES", fontsize=9.2, fontweight="bold", color="#0d47a1", ha="left", va="top")
        refs = [
            "[1] R. Rajaraman, Solitons and Instantons (North-Holland, Amsterdam, 1982).",
            "[2] T. Dauxois and M. Peyrard, Physics of Solitons (Cambridge University Press, Cambridge, 2006).",
            "[3] N. S. Manton and P. Sutcliffe, Topological Solitons (Cambridge University Press, Cambridge, 2004).",
            "[4] D. K. Campbell, M. Peyrard, and P. Sodano, 'Kink-antikink interactions in the double sine-Gordon equation,' Physica D 19, 165 (1986).",
            "[5] D. K. Campbell, J. F. Schonfeld, and C. A. Wingate, 'Resonance structure in kink-antikink interactions in phi^4 theory,' Physica D 9, 1 (1983).",
            "[6] V. A. Gani et al., 'Scattering of the double sine-Gordon kinks,' Eur. Phys. J. C 78, 345 (2018).",
            "[7] R. H. Goodman and R. Haberman, 'Chaotic scattering and the n-bounce resonance in solitary-wave interactions,' Phys. Rev. Lett. 98, 104103 (2007).",
            "[8] N. S. Manton, K. Oles, T. Romanczukiewicz, and A. Wereszczynski, 'Collective coordinate model of phi^4 kink collisions,' PRL 127, 071601 (2021).",
            "[9] M. Buttiker and R. Landauer, 'Nucleation theory of overdamped soliton motion,' Phys. Rev. A 23, 1397 (1981).",
            "[10] M. Inoue and S. G. Chung, 'Bion Dissociation in Sine-Gordon System,' J. Phys. Soc. Jpn. 46, 1594 (1979).",
            "[11] F. C. Simas, A. R. Gomes, K. Z. Nobrega, and J. C. R. E. Oliveira, 'Suppression of two-bounce windows in kink-antikink collisions,' JHEP 09, 104 (2016).",
            "[12] M. Mukhopadhyay and T. Vachaspati, 'Resonance structures in kink-antikink scattering in a quantum vacuum,' Phys. Rev. D 107, 116017 (2023)."
        ]
        y_r = 0.320
        for r_line in refs:
            ax.text(0.05, y_r, r_line, fontsize=6.6, color="#263238", ha="left", va="top")
            y_r -= 0.021

        pdf.savefig(fig)
        plt.close(fig)

    print(f"\nSuccessfully compiled standalone 4-page Paper #1 PDF: {out_pdf}")


if __name__ == "__main__":
    build_paper1_pdf()
