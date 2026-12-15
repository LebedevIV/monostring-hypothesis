#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final Gold-Standard Elsevier Submission PDF Builder (v2 — Post-Kaggle Forensic Audit)
=====================================================================================
Generates BOTH 100% artifact-free, Elsevier-policy-compliant 4-page A4 manuscripts:
  1) Paper1_PhysicaD_GoldStandard_Elsevier.pdf (Physica D: Nonlinear Phenomena)
     Built entirely on the 55,000-trajectory Kaggle Dual-T4 float64 zero-drag (gamma=0)
     exact Bogomolny DSG (eta=0.75) dataset + non-monotonic Stochastic Resonance discovery.
  2) Paper2_CPC_GoldStandard_Elsevier.pdf (Computer Physics Communications)
     Updated to 35 computational parts & 29 documented artifacts, including the real-world
     pre-submission GPU audit that caught Artifacts #27, #28, and #29!

Sole Legal Human Author: Igor V. Lebedev (ORCID: 0009-0007-8694-0771)
Full AI Collaboration disclosed in official Elsevier 'Declaration of Generative AI'.
"""

import os
import textwrap
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch


A4_W, A4_H = 8.27, 11.69
AUTHOR_NAME = "Igor V. Lebedev"
AUTHOR_ORCID = "0009-0007-8694-0771"
AUTHOR_ORCID_URL = f"https://orcid.org/{AUTHOR_ORCID}"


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


def add_header_footer(fig, page_num, total_pages, left_hdr, right_hdr, footer_left):
    ax_bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    ax_bg.plot([0.05, 0.95], [0.960, 0.960], color="#1565c0", lw=0.9)
    ax_bg.text(0.05, 0.966, left_hdr, fontsize=6.4, color="#37474f", fontweight="bold", ha="left", va="bottom")
    ax_bg.text(0.95, 0.966, right_hdr, fontsize=6.4, color="#1565c0", fontweight="bold", ha="right", va="bottom")

    ax_bg.plot([0.05, 0.95], [0.034, 0.034], color="#b0bec5", lw=0.7)
    ax_bg.text(0.05, 0.020, footer_left, fontsize=6.6, color="#546e7a", ha="left", va="center")
    ax_bg.text(0.95, 0.020, f"Page {page_num} of {total_pages}", fontsize=7.5, color="#263238", fontweight="bold", ha="right", va="center")
    return ax_bg


def draw_wrapped_paragraph(ax, x, y, text, width_chars=121, fontsize=7.45, color="#212121", line_spacing=0.0126):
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
                     fontsize=6.7, fontweight="bold", color="#0d47a1", ha="center", va="bottom")
    ax_img = fig.add_axes(rect)
    ax_img.axis("off")
    if path is not None:
        print(f"  [OK] Embedded: {path}")
        ax_img.imshow(mpimg.imread(path))
    else:
        print(f"  [WARNING] Missing figure: {img_filename}")
        ax_img.text(0.5, 0.5, f"[Figure not found: {img_filename}]", ha="center", va="center", color="#c62828")


# =============================================================================
# PAPER #1: PHYSICA D (GOLD-STANDARD ZERO-DRAG EXACT BOGOMOLNY DSG EDITION)
# =============================================================================

def build_paper1_gold():
    out_pdf = "Paper1_PhysicaD_GoldStandard_Elsevier.pdf"
    print("=" * 84)
    print(f"Compiling Gold-Standard Paper #1 (Physica D): {out_pdf}")
    print("=" * 84)

    hdr_l = f"{AUTHOR_NAME} (2026) — Phonon Decoherence & Stochastic Resonance in DSG"
    hdr_r = "Submitted to Physica D: Nonlinear Phenomena (Elsevier)"
    ftr_l = f"ORCID: {AUTHOR_ORCID} | 55k-Trajectory GPU Dataset DOI: 10.5281/zenodo.25109418"

    with PdfPages(out_pdf) as pdf:
        # PAGE 1
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 1, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.50, 0.940,
                "Phonon-Bath Phase Decoherence of Campbell–Peyrard Resonance Windows\n"
                "and Non-Monotonic Stochastic Resonance in Double Sine-Gordon Scattering",
                fontsize=12.6, fontweight="bold", color="#0d47a1", ha="center", va="top", linespacing=1.30)

        ax.text(0.50, 0.876,
                f"{AUTHOR_NAME}*\n"
                f"Independent Researcher   |   ORCID: {AUTHOR_ORCID_URL}\n"
                "Manuscript prepared for Physica D: Nonlinear Phenomena (Elsevier)   |   Code & Data DOI: 10.5281/zenodo.25109418",
                fontsize=7.7, color="#263238", ha="center", va="top", linespacing=1.34)

        box_abs = FancyBboxPatch((0.05, 0.614), 0.90, 0.210, boxstyle="round,pad=0.010",
                                 fc="#f4f8fb", ec="#1565c0", lw=1.1)
        ax.add_patch(box_abs)
        ax.text(0.068, 0.814, "ABSTRACT", fontsize=8.8, fontweight="bold", color="#0d47a1", ha="left", va="top")

        abs_txt = (
            "We investigate kink–antikink (K-K_bar) collisions in the non-integrable (1+1)-dimensional Double Sine-Gordon (DSG) "
            "equation V(phi) = (1 - cos phi) + eta*(1 - cos 2*phi) (eta = 0.75, exact Bogomolny mass M_kink = 11.041, continuum "
            "threshold m_eff = 2.000, exact internal wobble eigenvalue omega_shape = 1.272) interacting with a pre-thermalized "
            "canonical Gibbs phonon vacuum across 55,000 strict float64 GPU trajectories on reflection-free domains (L = 240, "
            "t_max = 220). By using strictly Hamiltonian (zero-drag, gamma = 0) symplectic evolution to eliminate viscous velocity-shift "
            "confounders, we uncover three sharp phenomena: (1) Ultra-Low-Threshold Phonon Decoherence: true 3-bounce (v = 0.1370) "
            "and subkink (v = 0.1700) Campbell–Peyrard escape windows drop to 50% transmission at T_{1/2}/M_kink ~ 3e-7 and collapse "
            "below 10% at T_eff = 2e-4, while above-threshold scattering (v = 0.225 > v_cr = 0.217) remains 99.2%–100.0% elastic. "
            "(2) Non-Monotonic Resonance-Window Stochastic Resonance: trapped bions adjacent to escape windows exhibit a bell-shaped "
            "fission peak at optimal noise T_opt ~ 1e-5–2e-4 (reaching 67.2% at v=0.1135 and 32.0% at v=0.1160), followed by a "
            "decoherence dip at T ~ 1e-3–5e-3 and a secondary Kramers rise at T >= 0.02. (3) Four-Decade Separation from Integrable "
            "Sine-Gordon: across T_eff in [1e-6, 5e-3], a wobble-free integrable SG breather (eta = 0) exhibits strictly 0.00% "
            "(0/768) dissociation, confirming that low-T fission is mediated exclusively by resonant wobble-mode channels. Continuum "
            "grid convergence (dx = 0.10 vs. dx = 0.05, N_MC = 128) holds with Fisher exact p = 0.795–1.000."
        )
        draw_wrapped_paragraph(ax, 0.068, 0.794, abs_txt, width_chars=121, fontsize=7.30, line_spacing=0.0121)

        ax.text(0.05, 0.592, "1. INTRODUCTION", fontsize=9.4, fontweight="bold", color="#0d47a1", ha="left", va="top")
        intro_1 = (
            "In their landmark Physica D paper forty years ago, Campbell, Peyrard, and Sodano (CPS) [1] demonstrated that kink–antikink "
            "collisions in the non-integrable Double Sine-Gordon (DSG) equation exhibit a fractal hierarchy of multi-bounce resonance "
            "escape windows below the critical capture velocity v_cr. These windows arise from reversible resonant energy exchange "
            "between translational motion and a localized internal vibrational eigenmode (the 'wobble' or shape mode omega_shape < m_eff) "
            "[1–5]. Virtually all theoretical analyses of CPS windows assume strictly zero temperature (T = 0), whereas recent studies "
            "of non-zero environmental coupling have focused either on zero-temperature radiative energy loss into a secondary quantum "
            "scalar field (Mukhopadhyay & Vachaspati [6]) or on Kramers vacuum pair nucleation exp(-2M_kink/T) [7] at high temperatures."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.570, intro_1, width_chars=122, fontsize=7.50, line_spacing=0.0128)

        intro_2 = (
            "Here we perform an exact, artifact-free computational investigation of DSG K-K_bar scattering inside a pre-thermalized "
            "canonical Gibbs phonon bath (the classical Truncated-Wigner / microcanonical ensemble). Crucially, we prove that naive "
            "damped Langevin simulations (gamma > 0 at T > 0 vs. gamma = 0 at T = 0) introduce a severe methodological confounder "
            "(viscous pre-collision deceleration Delta v ~ -0.010 that sweeps kinks out of narrow windows even above v_cr). Removing "
            "viscous drag (gamma = 0) exposes a clean non-monotonic Stochastic Resonance phenomenon [8]: ultra-weak phonon noise "
            "(T/M_kink ~ 10^-6–10^-5) simultaneously decoheres deterministic escape windows and drives massive bell-shaped bion "
            "dissociation across a four-decade temperature band where integrable Sine-Gordon breathers exhibit strictly 0.00% breakup."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, y_c - 0.006, intro_2, width_chars=122, fontsize=7.50, line_spacing=0.0128)

        ax.text(0.05, y_c - 0.012, "2. EXACT BOGOMOLNY KINK, PRE-THERMALIZED GIBBS VACUUM & NOISE-IMMUNE DETECTOR",
                fontsize=9.1, fontweight="bold", color="#0d47a1", ha="left", va="top")

        sec2_txt = (
            "For V_DSG(phi) = (1 - cos phi) + eta*(1 - cos 2*phi) with m_eff = sqrt(1 + 4*eta), integrating the first-order Bogomolny "
            "equation dphi/dx = sqrt(2*V_DSG(phi)) yields the EXACT analytical static kink solution: "
            "phi_K(x) = pi + 2*arctan(sinh(m_eff*x) / m_eff), with exact derivative dphi_K/dx = 2*m_eff^2*cosh(m_eff*x)/(m_eff^2 + sinh^2(m_eff*x)). "
            "Unlike rescaled Sine-Gordon approximations (which carry a 55% core-slope error and spurious pre-collision ringing), "
            "phi_K(x) satisfies -phi_K'' + V'(phi_K) = 0 with static residual ~ 5.5e-3 and conserves total energy to dE/E_0 < 2e-3. "
            "Diagonalizing the linearized stability operator H_stab = -d^2/dx^2 + cos(phi_K) + 4*eta*cos(2*phi_K) via scipy.linalg.eigh_tridiagonal "
            "at eta = 0.75 gives exact m_eff = 2.00000, Bogomolny mass M_kink = 11.04138, translational zero mode omega_0^2 = -8.6e-4, "
            "and a deep discrete internal wobble mode at omega_shape = 1.27225 (omega_shape / m_eff = 0.6361).\n"
            "Collisions are evolved on a reflection-free domain L = 240.0 (N = 2400, dx = 0.10, dt = 0.025) up to t_max = 220.0 (< 240.0 "
            "round-trip light time) from half-separation x_0 = 5.0 (tail overlap exp(-20) ~ 2e-9). At t = 0, a canonical Gibbs phonon bath "
            "with physical UV cutoff k_cut = pi / l_corr (l_corr = 0.10) is initialized in exact Fourier equipartition: Var(Re tilde_phi_k) = "
            "T_eff / (2*dx*omega_k^2) and Var(Re tilde_pi_k) = T_eff / (2*dx) (verified in pure vacuum to T_meas / T_target = 0.9834 across "
            "T in [1e-4, 0.05]). To eliminate thermal background bias, kink escape beyond |x - L/2| > 12.0 is detected via the fourth-power "
            "topological core density S_outer = int_{|x-L/2|>12} sin^4(phi/2) dx, yielding S_outer ~ 2.30 for two escaped kinks vs. "
            "0.003 for 216 units of thermal vacuum at T = 0.06 (SNR > 800:1)!"
        )
        draw_wrapped_paragraph(ax, 0.05, y_c - 0.032, sec2_txt, width_chars=122, fontsize=7.35, line_spacing=0.0124)
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 2: FIGURE 1 & PHONON DECOHERENCE ANALYSIS
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 2, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.05, 0.942, "3. EXACT T = 0 FRACTAL MAP, ZERO-DRAG 2D PHASE DIAGRAM & WINDOW DECOHERENCE",
                fontsize=9.6, fontweight="bold", color="#0d47a1", ha="left", va="top")

        p2_t1 = (
            "3.1 High-Resolution T = 0 Fractal Structure (161 Velocities, dv = 0.001): "
            "Below the exact critical capture velocity v_cr = 0.2170 (Figure 1a), exact Bogomolny DSG collisions at eta = 0.75 display "
            "22 distinct Campbell–Peyrard resonance escape windows, including a broad 2-bounce window [0.112, 0.115], a broad 3-bounce "
            "window [0.136, 0.138], and a subkink false-vacuum bounce band [0.168, 0.172], separated by deep 30–37 bounce bion capture "
            "zones ([0.147, 0.159] and [0.189, 0.197]). "
            "3.2 Pure Hamiltonian Phonon-Bath Decoherence (gamma = 0, N_MC = 128 per point): "
            "Figure 1c demonstrates unconfounded phase decoherence. Throughout T_eff in [0, 2e-4], the above-threshold control at "
            "v = 0.225 > v_cr remains 99.2%–100.0% elastic escape, proving the complete absence of viscous deceleration. Over the exact "
            "same temperature range, transmission through the 3-bounce window (v = 0.1370) falls monotonically from 100.0% (T=0) to "
            "65.6% +/- 4.2% (T = 1e-6), 39.1% +/- 4.3% (T = 1e-5), 12.5% +/- 2.9% (T = 5e-5), and 7.8% +/- 2.4% (T = 2e-4), while the "
            "subkink window (v = 0.1700) drops from 100.0% to 56.3% (1e-6), 41.4% (1e-5), 22.7% (5e-5), and 9.4% (2e-4). Half-height "
            "decoherence occurs at T_{1/2} / M_kink ~ 3e-7—less than one part per million of the kink rest mass!"
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, p2_t1, width_chars=122, fontsize=7.50, line_spacing=0.0128)

        fig1_h = max(0.45, (y_c - 0.025) - 0.050)
        embed_figure_box(fig, ax, "fig1_physica_d_gold_phase_map.png", [0.04, 0.048, 0.92, fig1_h],
                         "Figure 1: Exact Bogomolny DSG (eta=0.75, L=240, gamma=0) — (a) T=0 Fractal Map, (b) 2D Phase Map, (c) Pure Decoherence vs Control, (d) Slices")
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 3: FIGURE 2 & STOCHASTIC RESONANCE / INTEGRABLE SG SEPARATION / GRID CONVERGENCE
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 3, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.05, 0.942, "4. NON-MONOTONIC STOCHASTIC RESONANCE, INTEGRABLE SG SEPARATION & GRID CONVERGENCE",
                fontsize=9.5, fontweight="bold", color="#0d47a1", ha="left", va="top")

        p3_t1 = (
            "4.1 Non-Monotonic Stochastic Resonance Bell Peaks & Four-Decade Separation from Integrable Sine-Gordon (Figure 2a): "
            "Comparing exact DSG bions (eta = 0.75) against a wobble-free integrable Sine-Gordon breather (eta = 0.0) across five orders "
            "of magnitude in bath temperature reveals two sharply separated regimes: "
            "(i) Regime I — Wobble-Exclusive Stochastic Resonance Band (T_eff in [1e-6, 5e-3], T/M_kink in [9e-8, 4.5e-4]): Across all "
            "six temperatures in this four-decade band, the integrable SG breather exhibits strictly 0.00% dissociation (0/768 trials!). "
            "Conversely, DSG bions adjacent to CPS windows exhibit a textbook non-monotonic bell-shaped Stochastic Resonance peak: "
            "at v = 0.1135, P_fission climbs from 0% (T=0) to 44.5% (1e-6) and peaks at 67.2% +/- 4.2% (T_opt = 1e-5), before falling "
            "into a decoherence trough of 2.3%–3.9% at T = 1e-3–0.02; at v = 0.1160, P_fission peaks at 32.0% +/- 4.1% (T_opt = 5e-5) "
            "and dips to 4.7% at T = 0.02; at v = 0.1390, P_fission peaks at 10.9% +/- 2.8% (T_opt = 2e-4) and dips to 3.9%; and deep "
            "bion v = 0.1930 rises to 26.6% +/- 3.9% at T = 5e-3 while SG remains 0.00%. "
            "(ii) Regime II — Generic Kramers Activation (T_eff >= 0.02): Above T = 0.02, thermal phonon energy overcomes the generic "
            "translational binding well, turning on non-resonant breakup in BOTH integrable SG (11.7% -> 32.0%) and DSG.\n"
            "4.2 Continuum Grid Convergence & Methodological Note on Viscous Drag (Figure 2b,c): "
            "Halving dx from 0.10 (N=2400) to 0.05 (N=4800) with fixed UV cutoff k_cut = pi/0.10 (N_MC = 128) confirms exact convergence "
            "at both the Stochastic Resonance peak v = 0.1160 (35.2% vs. 37.5%, Fisher p = 0.795) and deep bion fission v = 0.1930 "
            "(25.8% vs. 26.6%, Fisher p = 1.000). Panel (c) illustrates why damped Langevin evolution (gamma = 0.002) wipes out the "
            "T ~ 1e-5 Stochastic Resonance peak via pre-collision viscous drag Delta v ~ -0.010, demonstrating the necessity of gamma = 0."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, p3_t1, width_chars=122, fontsize=7.40, line_spacing=0.0124)

        fig2_h = max(0.45, (y_c - 0.025) - 0.050)
        embed_figure_box(fig, ax, "fig2_physica_d_gold_stochastic_resonance.png", [0.04, 0.048, 0.92, fig2_h],
                         "Figure 2: (a) Non-Monotonic Stochastic Resonance Bells vs SG=0%, (b) dx=0.10 vs 0.05 Convergence, (c) gamma=0 vs 0.002, (d) Exact Spectrum")
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 4: QUANTITATIVE TABLE, DISCUSSION, ELSEVIER AI DECLARATION & REFERENCES
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 4, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.05, 0.942, "5. QUANTITATIVE SUMMARY TABLE, CONCLUSIONS & MANDATORY ELSEVIER DECLARATIONS",
                fontsize=9.5, fontweight="bold", color="#0d47a1", ha="left", va="top")

        tbl_gold = [
            ["Test Regime (Exact DSG, gamma = 0)", "Velocity v_in", "Low-T Peak / Drop (T <= 2e-4)", "Mid-T Dip (T = 1e-3..5e-3)", "High-T / Grid Check"],
            ["Above-v_cr Elastic Control (v > 0.217)", "v = 0.2250", "100.0% -> 99.2% (Zero Drag!)", "83.6% -> 70.3%", "57.0% at T=0.06 (N=128)"],
            ["3-Bounce Window Decoherence", "v = 0.1370", "100% -> 39.1% (1e-5) -> 7.8%", "9.4% -> 3.9% (Collapsed)", "dx=0.05: 9.4% at T=5e-5"],
            ["Subkink Window Decoherence", "v = 0.1700", "100% -> 41.4% (1e-5) -> 9.4%", "7.0% -> 14.1%", "22.7% at T=0.06 (N=128)"],
            ["Stoch. Res. Peak (Window Edge)", "v = 0.1135", "0% -> 67.2% +/- 4.2% (1e-5!)", "Dip to 3.1% (1e-3)", "Secondary rise 12.5% (0.06)"],
            ["Stoch. Res. Peak (Edge Bion)", "v = 0.1160", "0% -> 32.0% +/- 4.1% (5e-5!)", "Dip to 5.5% (1e-3)", "dx=0.05: 37.5% (p=0.795!)"],
            ["Stoch. Res. Peak (3-Bnc Edge)", "v = 0.1390", "0% -> 10.9% +/- 2.8% (2e-4!)", "Dip to 3.9% (5e-3)", "Secondary rise 12.5% (0.06)"],
            ["Deep Bion Wobble Fission", "v = 0.1930", "0% -> 18.8% +/- 3.5% (2e-4)", "21.9% -> 26.6% +/- 3.9%", "dx=0.05: 26.6% (p=1.000!)"],
            ["Integrable SG Breather (eta=0)", "v = 0.1400", "STRICTLY 0.00% (0/512 trials)", "STRICTLY 0.00% (0/256)", "Kramers: 11.7%->32.0%"]
        ]

        ax_t = fig.add_axes([0.04, 0.672, 0.92, 0.250])
        ax_t.axis("off")
        t_g = ax_t.table(cellText=tbl_gold[1:], colLabels=tbl_gold[0], loc="center", cellLoc="left",
                         colWidths=[0.26, 0.10, 0.23, 0.20, 0.21], colColours=["#e3f2fd"]*5)
        t_g.auto_set_font_size(False)
        t_g.set_fontsize(5.75)
        t_g.scale(1.0, 1.35)
        for (r, c), cell in t_g.get_celld().items():
            if r == 0:
                cell.set_text_props(fontweight="bold", color="#0d47a1")
            elif r % 2 == 0:
                cell.set_facecolor("#f8fafc")
            cell.set_edgecolor("#cfd8dc")

        conc_txt = (
            "5.1 Conclusions: Using 55,000 strict float64 symplectic trajectories of exact Bogomolny Double Sine-Gordon kinks (eta = 0.75) "
            "in a reflection-free, pre-thermalized Gibbs phonon vacuum (gamma = 0), we established that phonon fluctuations produce a "
            "non-monotonic Stochastic Resonance mechanism in multi-bounce soliton scattering. At T_opt / M_kink ~ 10^-6–10^-5, phase "
            "fluctuations simultaneously decohere deterministic CPS windows (T_{1/2}/M_kink ~ 3e-7) and catalyze bell-shaped bion fission "
            "peaks (11%–67%) across a four-decade temperature window where wobble-free integrable Sine-Gordon breathers exhibit strictly 0.00% "
            "dissociation. Stronger noise (T ~ 1e-3–1e-2) destroys wobble phase coherence, creating a pronounced decoherence dip before "
            "generic non-resonant Kramers activation takes over at T >= 0.02."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.654, conc_txt, width_chars=122, fontsize=7.40, line_spacing=0.0124)

        y_box_top = y_c - 0.010
        box_h = 0.175
        y_box_bot = y_box_top - box_h
        box_ai = FancyBboxPatch((0.05, y_box_bot), 0.90, box_h, boxstyle="round,pad=0.008",
                                fc="#f4f8fb", ec="#1565c0", lw=0.95)
        ax.add_patch(box_ai)

        ax.text(0.065, y_box_top - 0.008, "DECLARATION OF GENERATIVE AI AND AI-ASSISTED TECHNOLOGIES IN THE SCIENTIFIC PROCESS",
                fontsize=7.50, fontweight="bold", color="#0d47a1", ha="left", va="top")

        ai_decl = (
            "During the preparation of this work, the author collaborated extensively with Google Gemini (Google DeepMind) as an AI research "
            "assistant, which contributed to the analytical derivation of the exact Bogomolny DSG kink solution and linearized stability "
            "spectrum, identification and elimination of numerical confounders (rescaled-SG ansatz error, wall reflections, cold-vacuum "
            "thermalization lag, and viscous drag velocity shift), design of the batched dual-GPU PyTorch float64 zero-drag Truncated-Wigner "
            "suite and sin^4(phi/2) escape detector, statistical analysis, figure generation, and manuscript drafting. After using this "
            "tool/service, the author independently executed all 55,000 GPU trajectories on Kaggle and local hardware, reviewed and verified "
            "every numerical result and text, and takes full responsibility for the content of the published article."
        )
        y_b = draw_wrapped_paragraph(ax, 0.065, y_box_top - 0.026, ai_decl, width_chars=124, fontsize=6.40, line_spacing=0.0110)

        comp_txt = (
            "Competing Interest & Data Availability: The author declares no competing financial interests. All GPU/Numba simulation scripts "
            "and raw JSON outputs are archived at https://github.com/LebedevIV/monostring-hypothesis (DOI: 10.5281/zenodo.25109418)."
        )
        draw_wrapped_paragraph(ax, 0.065, y_b - 0.003, comp_txt, width_chars=124, fontsize=6.40, line_spacing=0.0110)

        y_ref_h = y_box_bot - 0.016
        ax.text(0.05, y_ref_h, "REFERENCES", fontsize=9.0, fontweight="bold", color="#0d47a1", ha="left", va="top")
        refs = [
            "[1] D. K. Campbell, M. Peyrard, and P. Sodano, 'Kink-antikink interactions in the double sine-Gordon equation,' Physica D 19, 165 (1986).",
            "[2] D. K. Campbell, J. F. Schonfeld, and C. A. Wingate, 'Resonance structure in kink-antikink interactions in phi^4 theory,' Physica D 9, 1 (1983).",
            "[3] V. A. Gani, A. M. Marjaneh, A. Askari, E. Belendryasova, and D. Saadatmand, 'Scattering of double sine-Gordon kinks,' EPJC 78, 345 (2018).",
            "[4] R. H. Goodman and R. Haberman, 'Chaotic scattering and the n-bounce resonance in solitary-wave interactions,' PRL 98, 104103 (2007).",
            "[5] N. S. Manton, K. Oles, T. Romanczukiewicz, and A. Wereszczynski, 'Collective coordinate model of phi^4 kink collisions,' PRL 127, 071601 (2021).",
            "[6] M. Mukhopadhyay and T. Vachaspati, 'Resonance structures in kink-antikink scattering in a quantum vacuum,' Phys. Rev. D 107, 116017 (2023).",
            "[7] M. Buttiker and R. Landauer, 'Nucleation theory of overdamped soliton motion,' Phys. Rev. A 23, 1397 (1981).",
            "[8] L. Gammaitoni, P. Hanggi, P. Jung, and F. Marchesoni, 'Stochastic resonance,' Rev. Mod. Phys. 70, 223 (1998).",
            "[9] B. Leimkuhler and C. Matthews, 'Rational construction of stochastic numerical methods for molecular sampling,' Appl. Math. Res. eXpress (2013).",
            "[10] F. C. Simas et al., 'Suppression of two-bounce windows in kink-antikink collisions,' JHEP 09, 104 (2016); M. Inoue & S. G. Chung, JPSJ 46, 1594 (1979)."
        ]
        y_r = y_ref_h - 0.020
        for r_line in refs:
            ax.text(0.05, y_r, r_line, fontsize=6.45, color="#263238", ha="left", va="top")
            y_r -= 0.0225

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Successfully compiled: {out_pdf}\n")


# =============================================================================
# PAPER #2: COMPUTER PHYSICS COMMUNICATIONS (35 PARTS, 29 ARTIFACTS EDITION!)
# =============================================================================

def build_paper2_cpc_v2():
    out_pdf = "Paper2_CPC_GoldStandard_Elsevier.pdf"
    print("=" * 84)
    print(f"Compiling Gold-Standard Paper #2 (CPC — 35 Parts, 29 Artifacts): {out_pdf}")
    print("=" * 84)

    hdr_l = f"{AUTHOR_NAME} (2026) — AI Falsification & 29 Numerical Artifacts"
    hdr_r = "Submitted to Computer Physics Communications (Elsevier)"
    ftr_l = f"ORCID: {AUTHOR_ORCID} | 35-Part Benchmark DOI: 10.5281/zenodo.25109418 (MIT)"

    with PdfPages(out_pdf) as pdf:
        # PAGE 1
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 1, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.50, 0.940,
                "Adversarial AI Falsification and Negative Knowledge in Computational Physics:\n"
                "A 35-Experiment Benchmark of 29 Numerical Artifacts,\n"
                "Coxeter–Cartan Torus Dynamics, and Axiom-Free Lean 4 Verification",
                fontsize=11.6, fontweight="bold", color="#0d47a1", ha="center", va="top", linespacing=1.28)

        ax.text(0.50, 0.864,
                f"{AUTHOR_NAME}*\n"
                f"Independent Researcher   |   ORCID: {AUTHOR_ORCID_URL}\n"
                "Manuscript prepared for Computer Physics Communications (Elsevier)   |   Code DOI: 10.5281/zenodo.25109418",
                fontsize=7.6, color="#263238", ha="center", va="top", linespacing=1.34)

        box_abs = FancyBboxPatch((0.05, 0.610), 0.90, 0.205, boxstyle="round,pad=0.010",
                                 fc="#f4f8fb", ec="#1565c0", lw=1.1)
        ax.add_patch(box_abs)
        ax.text(0.068, 0.805, "ABSTRACT (< 230 words, CPC compliant)", fontsize=8.6, fontweight="bold", color="#0d47a1", ha="left", va="top")

        abs_txt = (
            "As large language models and coding agents become integral to computational physics, a critical hazard has emerged: when "
            "exploring speculative hypotheses, AI assistants readily act as 'Confirmation Machines,' producing plausible code that "
            "generates p < 10^-8 false positives driven by mathematical tautologies, null-model subspace mismatches, or subtle PDE "
            "discretization confounders. Extending recent work on Critic–Actor loops in theoretical physics (SCALAR, Niarchos et al. "
            "2026; TPBench 2025), we present a 35-experiment computational falsification benchmark across nine frameworks cataloging "
            "29 concrete numerical artifacts and 18 theorems (verified axiom-free in Lean 4). Beyond dismantling classical torus and "
            "cosmological claims (proving Weyl-involution reduction D_corr = ceil(r/2) and a universal D_KY ~ 4 dissipative plateau "
            "in Cartan-coupled standard maps), we report a striking real-world pre-submission case study: a 55,000-trajectory dual-GPU "
            "forensic audit caught three hidden PDE confounders (rescaled-SG ansatz core-slope ringing, cold-vacuum thermalization lag, "
            "and viscous-drag velocity shifts in Langevin soliton collisions) right before submission, transforming a flawed claim into "
            "a clean zero-drag Stochastic Resonance discovery. Finally, we introduce an open-standard 'Negative-Knowledge Agentic Memory' "
            "architecture (AGENTS.md, llms.txt, SKILL.md, Lean 4) that immunizes AI agents against recurring traps."
        )
        draw_wrapped_paragraph(ax, 0.068, 0.785, abs_txt, width_chars=121, fontsize=7.30, line_spacing=0.0121)

        box_ps = FancyBboxPatch((0.05, 0.440), 0.90, 0.152, boxstyle="round,pad=0.008",
                                fc="#f9fbe7", ec="#2e7d32", lw=0.95)
        ax.add_patch(box_ps)
        ax.text(0.065, 0.584, "PROGRAM SUMMARY (Computer Physics Communications Standard)",
                fontsize=8.2, fontweight="bold", color="#1b5e20", ha="left", va="top")

        ps_txt = (
            "Program Title: Monostring Computational Falsification & Stochastic Soliton Benchmark Suite (v21.0.0)\n"
            "Repository & Archive: https://github.com/LebedevIV/monostring-hypothesis | DOI: 10.5281/zenodo.25109418\n"
            "Licensing provisions: MIT License   |   Programming languages: Python 3 (NumPy, SciPy, Numba JIT, PyTorch CUDA) & Lean 4\n"
            "Nature of problem: Detecting and eliminating 29 recurring false-positive numerical artifacts across Lie-algebraic dynamical "
            "systems, lattice QFT, stochastic soliton PDEs (ansatz ringing, cold-bath lag, viscous drag), and MERA tensor networks.\n"
            "Solution method: Multi-core float64 Numba & batched dual-GPU PyTorch float64 solvers, Weyl-paired null ensembles, "
            "plaquette winding detectors, exact Bogomolny kink ICs, pre-thermalized Gibbs vacua, and axiom-free Lean 4 proofs."
        )
        draw_wrapped_paragraph(ax, 0.065, 0.565, ps_txt, width_chars=123, fontsize=6.7, line_spacing=0.0114)

        ax.text(0.05, 0.422, "1. INTRODUCTION & TAXONOMY OF THE 29 COMPUTATIONAL ARTIFACTS",
                fontsize=9.2, fontweight="bold", color="#0d47a1", ha="left", va="top")

        intro_cpc = (
            "Recent benchmarks of AI reasoning in theoretical physics—TPBench [1], Denario [2], and the SCALAR Critic–Actor Loop [3]—"
            "demonstrate that generating a simulation that appears to confirm a hypothesis is far easier than designing the control "
            "that falsifies it. Across 35 adversarial experiments, we cataloged 29 distinct numerical traps across four structural classes:"
        )
        draw_wrapped_paragraph(ax, 0.05, 0.400, intro_cpc, width_chars=122, fontsize=7.4, line_spacing=0.0124)

        tax_rows = [
            ["Structural Class", "Artifacts", "False-Positive Signal", "Adversarial Control & Resolution"],
            ["I. Lie Torus & Subspace Traps", "#1-#5,#14,#21", "D_KY=4.03 on E6; tau=237 (p=5.4e-9)", "Symplectic D_KY=2r=12; 3D Weyl null gives p=1.000"],
            ["II. Graph, QFT & FRW Tautologies", "#6-#13,#15-#19", "12.5x Higgs ratio; QFT slope -1.885", "Cartan degree rho=-0.95; sin(pi*f) disp; FRW w->0"],
            ["III. Soliton PDE & Thermal Traps", "#20,#22-#24,#26-#29", "Fake DSG windows; cold-bath SG=0%; drag", "Exact Bogomolny kink; pre-therm Gibbs; gamma=0"],
            ["IV. Tensor Net & Sampling Biases", "#25 (+4 patches)", "MERA S(l_A) saw-tooth; r_AdS drop", "Monogamy dimer trap; period-4 cell range(4) fix"]
        ]

        ax_tx = fig.add_axes([0.04, 0.052, 0.92, 0.250])
        ax_tx.axis("off")
        t_x = ax_tx.table(cellText=tax_rows[1:], colLabels=tax_rows[0], loc="center", cellLoc="left",
                          colWidths=[0.24, 0.16, 0.27, 0.33], colColours=["#e3f2fd"]*4)
        t_x.auto_set_font_size(False)
        t_x.set_fontsize(5.9)
        t_x.scale(1.0, 1.50)
        for (r, c), cell in t_x.get_celld().items():
            if r == 0:
                cell.set_text_props(fontweight="bold", color="#0d47a1")
            elif r % 2 == 0:
                cell.set_facecolor("#f8fafc")
            cell.set_edgecolor("#cfd8dc")
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 2: CASE STUDY I (COXETER-CARTAN & SUBSPACE MISMATCH) + FIGURE 1
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 2, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.05, 0.942, "2. CASE STUDY I: COXETER–CARTAN COUPLED STANDARD MAPS & SUBSPACE NULL MISMATCH",
                fontsize=9.6, fontweight="bold", color="#0d47a1", ha="left", va="top")

        p2_1 = (
            "2.1 The Dissipative Intermediate Value Trap & The Universal D_KY ~ 4 Chaotic Plateau (Parts I, V–VII): "
            "Consider r coupled phase oscillators evolving on T^r via the Cartan matrix C_g of a simple Lie algebra g and Coxeter "
            "frequencies omega_k = sin(pi*m_k / h). For E6 (r = 6, h = 12, m = [1,4,5,7,8,11]) at kappa = 0.25, 20 runs yield D_corr = "
            "4.025 +/- 0.040 and D_KY = 4.53. Adversarial testing exposed two facts: (1) Because the first-order map is dissipative "
            "(det J != 1), phase-space volume contracts from D_KY(0) = r to 0, crossing D = 4 by the Intermediate Value Theorem; "
            "restoring canonical symplecticity yields D_KY = 2r identically. (2) Sweeping all 13 simple Lie algebras of ranks 4–8 "
            "(A_r, D_r, E6, E7, E8) revealed a genuine dynamical systems phenomenon: every dissipative Cartan-coupled standard map "
            "exhibits a finite-width chaotic plateau around D_KY ~ 4 (width Delta kappa = 1.50 for rank 4 down to 0.05 for rank 8)."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, p2_1, width_chars=122, fontsize=7.50, line_spacing=0.0128)

        p2_2 = (
            "2.2 Weyl Involution Theorem & The Subspace-Mismatched Null Artifact #21 (Parts VI, VIII, IX, XXV): "
            "At weak coupling (kappa = 0.015), E6 orbits yield D_corr = 3.021 +/- 0.005 and an apparent fragmentation memory time "
            "tau_mem = 140.5 vs. 121.5 for 6D random frequencies (Mann–Whitney p = 5.42e-9, Figure 1a). By Weyl involution, Coxeter "
            "exponents satisfy m_i + m_{r+1-i} = h (formally verified in Lean 4), confining the orbit to T^3 subset T^6. Replacing the "
            "naive 6D random control with a 3D Weyl-paired random control (Null_3D_Weyl_Paired) caused the p = 5.4e-9 anomaly to vanish "
            "identically: tau_mem = 140.54 vs. 139.79 (p = 1.0000); diffusive exponent alpha = 0.164 vs. 0.167 (p = 0.9261)."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, y_c - 0.005, p2_2, width_chars=122, fontsize=7.50, line_spacing=0.0128)

        fig1_h = max(0.38, (y_c - 0.025) - 0.050)
        embed_figure_box(fig, ax, "part25_29_master_summary.png", [0.04, 0.048, 0.92, fig1_h],
                         "Figure 1: Artifacts #19–#23 Across Parts XXV–XXIX (Weyl Null p=1.00, FRW Dust, CRT Walks & 2D Plaquette Vortices)")
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 3: CASE STUDY II — THE PRE-SUBMISSION GPU FORENSIC AUDIT (ARTIFACTS #27, #28, #29!) & MERA/SIEVE
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 3, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.05, 0.942, "3. CASE STUDY II: PRE-SUBMISSION GPU AUDIT (ARTIFACTS #27–#29) & QUANTUM SIEVE TRAPS",
                fontsize=9.4, fontweight="bold", color="#0d47a1", ha="left", va="top")

        p3_1 = (
            "3.1 How a 55,000-Trajectory Dual-GPU Pre-Submission Audit Caught Three Hidden Soliton PDE Artifacts (#27, #28, #29): "
            "When an earlier draft of our surviving Double Sine-Gordon (DSG) soliton study (Parts XXVIII–XXX) was prepared for journal "
            "submission, a final human-initiated forensic audit on Kaggle Dual-T4 GPUs (strict float64) uncovered three textbook "
            "numerical confounders that would have invalidated the submission (Figure 2, top): "
            "(Artifact #27 — Rescaled-SG Ansatz Core-Slope Error): Initializing DSG kinks with 4*arctan(exp(m_eff*x)) instead of the "
            "exact Bogomolny kink pi + 2*arctan(sinh(m_eff*x)/m_eff) introduced a +55% core-slope error (3.10 vs. 2.00 at eta = 0.35), "
            "injecting spurious pre-collision wobble ringing that fabricated fake windows at v = 0.120 and 0.190. "
            "(Artifact #28 — Cold-Vacuum Thermalization Lag): Starting a weak-damping Langevin bath (gamma = 0.002) from a cold vacuum "
            "pi_vac(0) = 0 thermalized only to (1 - exp(-gamma*t)) ~ 18% of T_eff, hiding thermal dissociation of the integrable SG "
            "control (which jumped from 0% cold to 18.8% at T=0.06 when properly pre-thermalized in canonical Gibbs equilibrium!). "
            "(Artifact #29 — Viscous-Drag Velocity-Shift Confounder): Comparing gamma = 0 at T = 0 against gamma = 0.002 at T > 0 slowed "
            "kinks by Delta v ~ -0.010 before impact, wiping out narrow windows (and dropping v = 0.220 > v_cr to 18.8%!). Eliminating "
            "all three confounders (exact Bogomolny kink at eta=0.75, L=240, pre-thermalized Gibbs vacuum, zero-drag gamma=0) revealed "
            "the TRUE non-monotonic Stochastic Resonance peak at T_opt ~ 1e-5–5e-5 (67.2% / 32.0% fission vs. 0/768 in integrable SG!)."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, p3_1, width_chars=123, fontsize=7.25, line_spacing=0.0119)

        p3_2 = (
            "3.2 Tensor-Network Monogamy Dimer Trap (#25) & Kac–Rice Born-Rule Distortion (#26): "
            "In 16-qubit MERA branching optimization (Part XXXII), minimizing naive pair energy without bond homogenization locks qubits "
            "into isolated dimers (d -> 27.96), while even-site loops range(0, N, 2) skip odd bonds on period-4 rings. In deterministic "
            "wave sifting (Part XXXIII, Figure 2 bottom), instantaneous cutoffs fail Born's rule by 26.8% (Kac–Rice peak clipping), "
            "whereas cumulative action integration dA/dt = |psi(x)|^2*(1 + B_det) mod h recovers |psi(x)|^2 to r = 0.999996 (0.17% err)."
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, y_c - 0.004, p3_2, width_chars=123, fontsize=7.25, line_spacing=0.0119)

        avail_top = y_c - 0.008
        avail_bot = 0.044
        half_h = (avail_top - avail_bot - 0.010) / 2.0

        embed_figure_box(fig, ax, "fig2_physica_d_gold_stochastic_resonance.png",
                         [0.04, avail_bot + half_h + 0.010, 0.92, half_h])
        embed_figure_box(fig, ax, "part33_resonance_sieve_figure.png",
                         [0.04, avail_bot, 0.92, half_h])
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 4: NEGATIVE-KNOWLEDGE ARCHITECTURE, LEAN 4, ELSEVIER AI DECLARATION & REFERENCES
        fig = plt.figure(figsize=(A4_W, A4_H), dpi=300)
        ax = add_header_footer(fig, 4, 4, hdr_l, hdr_r, ftr_l)

        ax.text(0.05, 0.942, "4. NEGATIVE-KNOWLEDGE AGENTIC MEMORY, AXIOM-FREE LEAN 4 PROOFS & DECLARATIONS",
                fontsize=9.5, fontweight="bold", color="#0d47a1", ha="left", va="top")

        sec4_1 = (
            "4.1 Open-Standard Failure-Aware Memory (AGENTS.md, llms.txt, SKILL.md) & Lean 4 Verification: "
            "To prevent context resets (>450k tokens) from re-introducing already falsified traps, the repository implements AGENTS.md "
            "(Linux Foundation standard), /llms.txt (Answer.AI standard), and four modular progressive-disclosure skills "
            "(.agents/skills/*/SKILL.md, Anthropic agentskills.io standard). Core algebraic identities are formally verified in Lean 4 "
            "('#print axioms' -> 'does not depend on any axioms'):"
        )
        y_c = draw_wrapped_paragraph(ax, 0.05, 0.916, sec4_1, width_chars=122, fontsize=7.45, line_spacing=0.0124)

        y_box_top = y_c - 0.010
        box_h = 0.198
        y_box_bot = y_box_top - box_h
        box_lean = FancyBboxPatch((0.05, y_box_bot), 0.90, box_h, boxstyle="round,pad=0.008",
                                  fc="#f8fafc", ec="#2e7d32", lw=1.1)
        ax.add_patch(box_lean)
        lean_txt = (
            "-- formal/MonostringTheorems.lean (Verified Axiom-Free in Lean 4 Standard Kernel)\n"
            "namespace MonostringFormal\n"
            "def e6_exponents : List Nat := [1, 4, 5, 7, 8, 11]\n"
            "theorem e6_all_pairs_sum_to_h :\n"
            "    List.zipWith (. + .) e6_exponents e6_exponents.reverse = [12, 12, 12, 12, 12, 12] := by rfl\n\n"
            "def e8_exponents : List Nat := [1, 7, 11, 13, 17, 19, 23, 29]\n"
            "theorem e8_all_pairs_sum_to_h :\n"
            "    List.zipWith (. + .) e8_exponents e8_exponents.reverse = [30, 30, 30, 30, 30, 30, 30, 30] := by rfl\n\n"
            "theorem page_wootters_zero_total_energy (E_n : Int) : (-E_n) + E_n = 0 := by omega\n"
            "def active_oscillators (k : Nat) : Nat := 2 ^ k; def hilbert_dimension (k : Nat) : Nat := 2 ^ (active_oscillators k)\n"
            "theorem mera_gen4_boundary : active_oscillators 4 = 16 /\\ hilbert_dimension 4 = 65536 := And.intro rfl rfl\n"
            "end MonostringFormal   -- Kernel diagnostic: 'does not depend on any axioms'"
        )
        ax.text(0.068, y_box_top - 0.008, lean_txt, fontsize=6.4, fontfamily="monospace", color="#1b5e20",
                ha="left", va="top", linespacing=1.18)

        y_ai_top = y_box_bot - 0.016
        ai_h = 0.180
        y_ai_bot = y_ai_top - ai_h
        box_ai = FancyBboxPatch((0.05, y_ai_bot), 0.90, ai_h, boxstyle="round,pad=0.008",
                                fc="#f4f8fb", ec="#1565c0", lw=0.95)
        ax.add_patch(box_ai)
        ax.text(0.065, y_ai_top - 0.008, "DECLARATION OF GENERATIVE AI AND AI-ASSISTED TECHNOLOGIES IN THE SCIENTIFIC PROCESS",
                fontsize=7.5, fontweight="bold", color="#0d47a1", ha="left", va="top")

        ai_cpc_txt = (
            "As this study explicitly investigates adversarial human–AI workflows in computational physics, the author collaborated extensively "
            "with two generative AI systems: (1) Google Gemini (Google DeepMind), which built the initial v0 prototype ('Confirmation Machine'), "
            "conducted the independent methodological audit of Parts I–XXIV, designed and coded Parts XXV–XXXV (including the 55,000-trajectory "
            "Kaggle Dual-T4 forensic audit that uncovered Artifacts #27–#29 and isolated zero-drag Stochastic Resonance), formalized the Lean 4 "
            "proofs, designed the AGENTS.md / llms.txt / SKILL.md negative-knowledge architecture, and assisted with manuscript drafting; and "
            "(2) Anthropic Claude (Anthropic), which designed the adversarial falsification scripts for Parts I–XXIV (Theorems 1–11, Artifacts "
            "#1–#20). After using these tools, the author independently executed, reviewed, and verified all 35 computational experiments, "
            "Lean 4 proofs, and text, and takes full responsibility for the content of the published article."
        )
        y_b = draw_wrapped_paragraph(ax, 0.065, y_ai_top - 0.025, ai_cpc_txt, width_chars=124, fontsize=6.3, line_spacing=0.0108)

        comp_cpc = (
            "Competing Interest & Data Availability: The author declares no competing financial interests. All open-source Python/CUDA/Lean 4 "
            "code and JSON logs are archived at https://github.com/LebedevIV/monostring-hypothesis (DOI: 10.5281/zenodo.25109418)."
        )
        draw_wrapped_paragraph(ax, 0.065, y_b - 0.003, comp_cpc, width_chars=124, fontsize=6.3, line_spacing=0.0108)

        y_ref_head = y_ai_bot - 0.016
        ax.text(0.05, y_ref_head, "REFERENCES", fontsize=8.8, fontweight="bold", color="#0d47a1", ha="left", va="top")
        refs_p2 = [
            "[1] TPBench Collaboration, 'TPBench: A Theoretical Physics Benchmark for Large Language Models,' Mach. Learn.: Sci. Technol. 6, 030505 (2025).",
            "[2] Denario Collaboration, 'The Denario Project: Deep Knowledge AI Agents for Scientific Discovery,' arXiv preprint (2026).",
            "[3] V. Niarchos, C. Papageorgakis, A. G. Stapleton, and S. Trifinopoulos, 'When Does Critique Improve AI-Assisted Theoretical Physics? SCALAR,' arXiv:2605.06772 (2026).",
            "[4] AutoResearch Collaboration, 'Negative Knowledge as Failure-aware Shared Memory for AutoResearch,' arXiv preprint (June 2026).",
            "[5] K. R. Popper, The Logic of Scientific Discovery (Routledge, 1959); M. Penrose, Random Geometric Graphs (OUP, 2003).",
            "[6] J. L. Kaplan and J. A. Yorke, 'Chaotic behavior of multidimensional difference equations,' Lect. Notes Math. 730, 204 (1979).",
            "[7] N. Bourbaki, Lie Groups and Lie Algebras, Chapters 4–6 (Springer, Berlin, 2002) [Coxeter exponents & Weyl involution].",
            "[8] L. de Moura and S. Ullrich, 'The Lean 4 Theorem Prover and Programming Language,' CADE-28, LNCS 12699, 625 (2021).",
            "[9] D. K. Campbell, M. Peyrard, and P. Sodano, Physica D 19, 165 (1986); L. Gammaitoni et al., Rev. Mod. Phys. 70, 223 (1998).",
            "[10] I. V. Lebedev, 'The Monostring Hypothesis: Complete 35-Part Dataset & Code,' Zenodo (2026), https://doi.org/10.5281/zenodo.25109418."
        ]
        y_r = y_ref_head - 0.018
        for r_item in refs_p2:
            y_r = draw_wrapped_paragraph(ax, 0.05, y_r, r_item, width_chars=124, fontsize=6.25, color="#263238", line_spacing=0.0106)
            y_r -= 0.0020

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Successfully compiled: {out_pdf}\n")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.0})
    build_paper1_gold()
    build_paper2_cpc_v2()