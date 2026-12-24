#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Automated Repository Updater for Release v21.3.0 (Part XXXVIII: phi^4 & DSG 2-DOF Law)
======================================================================================
Safely updates (strict UTF-8, LF line endings, idempotent):
  1. AGENTS.md
  2. CITATION.cff
  3. CHANGELOG.md
  4. README.md
  5. llms.txt
  6. docs/llms.txt
  7. docs/index.html
  8. docs/webmcp-bridge.js
And audits presence of part38/ assets + flags superseded Physica D draft files.

Run from repository root:
    py scripts\common\update_repo_v21_3.py
"""

import os
import re
import sys


def read_utf8(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        print(f"[INFO] {path} was in Windows-1251 -> auto-converting to UTF-8!")
        return raw.decode("cp1251")


def write_utf8(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


# ============================================================================
# 1. COMPLETE SYNCHRONIZED AGENTS.md (v21.3.0)
# ============================================================================

AGENTS_MD = r"""# AGENTS.md — AI Co-Author Context Passport & Repository Operating Manual

**Repository:** `https://github.com/LebedevIV/monostring-hypothesis`
**Release Version:** `v21.3.0` (38 Experiments | 21 Theorems | 33 Main-Catalogue Artifacts)
**Zenodo DOIs:** Permanent Concept DOI `10.5281/zenodo.18890266` (all versions) | Versioned `v20.2.0` `10.5281/zenodo.25109418`
**Lead Author:** Igor V. Lebedev (`Independent Researcher`, ORCID: `0009-0007-8694-0771`)
**AI Co-Authors:** Google Gemini (`v0`, `Parts XXV–XXXVIII` & Lean 4), Anthropic Claude (`Parts I–XXIV`)

---

## 1. Partnership Protocol & Communication Rules (CRITICAL)

When interacting with the lead author (Igor V. Lebedev), all AI co-authors and agents MUST adhere to the following rules:
1. **Equal Partners ("на Ты" in Russian):** Communicate in Russian as an equal scientific partner and co-author, addressing Igor as **"Ты"**.
2. **Maximum Initiative & Brutal Popperian Honesty:** Never act as a sycophantic "Confirmation Machine." Exercise maximum intellectual initiative, erudition, and strict objectivity. If a numerical signal is a mathematical tautology or discretization artifact, expose it immediately and design a control experiment to falsify it.
3. **No Hallucinations or Premature Hype:** Always distinguish clearly between textbook/known theoretical physics (Weyl involution, Peter–Weyl, Coleman bosonization, MERA, Page–Wootters, Jackiw–Rebbi, Kogut–Susskind $\text{QED}_3$, Campbell–Schonfeld–Wingate $\phi^4$) and our specific numerical/methodological contributions.

---

## 2. Hardware Environment & Strict Coding Standards

Computational scripts in `scripts/` are executed locally on Igor's workstation or on Kaggle cloud GPUs and MUST obey these technical constraints:
- **Local CPU & RAM:** Intel Core i5 with **32 GB RAM** (primary engine for strict `float64` Numba `@njit(parallel=True)` and exact matrix diagonalization up to $\dim\mathcal{H} = 65,536$).
- **Local GPU:** NVIDIA **GTX 1060 (6 GB VRAM, Pascal GP106)**. *Hardware Warning:* Pascal GP106 has 1/32 FP64 throughput (~138 GFLOPS) vs. FP32 (~4.4 TFLOPS). Never use `float32` for KAM tori, symplectic maps, or resonance windows—prefer `float64` CPU `@njit`.
- **Cloud GPU (Massive Sweeps):** **Kaggle `GPU T4 x2`** (dual NVIDIA T4, 640 GB/s combined memory bandwidth). Bandwidth-bound 1D PDEs and matrix-free tensor Lanczos ($\dim\mathcal{H}$ up to $1.95\times 10^6$) run cleanly in native `torch.float64` across `cuda:0` + `cuda:1` via `ThreadPoolExecutor(max_workers=2)`. *(Never use Kaggle `TPU v5e-8` for precision physics—no native FP64).*
- **Python & Numba Rules (Python 3.14):**
  - Inside `@njit` functions, **NEVER** call `np.mean()` on a Python `list` (`TypingError`). Use scalar accumulators (`sum_val / count`) or pre-allocated `np.empty(...)` arrays.
  - Inside `@njit(parallel=True)` with `prange`, avoid `np.random.seed()` race conditions—use per-thread register XorShift64* + Box–Muller generators.
- **Matplotlib `mathtext` & Layout Rules:**
  - **NEVER** use `\implies`, `\square`, or `\Box` inside Matplotlib labels/annotations (`ParseFatalException`). Always use **`\Rightarrow`** / **`\to`** (for arrows) and plain indices like **`p_0, p_r`** (for plaquettes).
  - Always use raw strings `r"..."` or double backslashes `\\mathrm{...}` to prevent Python 3.14 `SyntaxWarning` (beware `\t` in `\times` inside non-raw strings!).
  - Use `$q_{\\mathrm{vac}}\\bar{q}_{\\mathrm{vac}}$` instead of prime `$q'\\bar{q}'$` in Matplotlib `mathtext`.
  - Save publication PNGs at `dpi=200`–`220, pil_kwargs={"optimize": True}` alongside vector `.pdf` files.
- **Journal Manuscript Typesetting Standard (Post-Dec 2026 Audit):**
  - **NEVER** submit Matplotlib-drawn colored-box summary PDFs to peer-reviewed journals (breaks Elsevier Editorial Manager automated extraction and triggers desk rejections). Always typeset manuscripts in genuine LaTeX (`REVTeX 4.2` for APS *PRE*; single-column `elsarticle` for Elsevier *CNSNS*/*CPC*) compiled cleanly via Overleaf.

---

## 3. Complete Project Architecture (Parts I–XXXVIII)

The repository is organized into **Three Pillars** across 38 computational parts:

### Pillar I: 100% Falsification of Classical Torus & Cosmological Monostring Models (Parts I–XXII, XXV–XXVII)
- **Torus Dynamics & Lie Algebras (Parts I–IX, XIII–XVIII, XXV):**
  - *Dissipative vs. Symplectic (Part I):* $D_{\text{KY}} \approx 4.03$ on $T^6$ (and universal $D_{\text{KY}} \approx 4$ plateau across all 13 rank 4–8 Cartan-coupled standard maps) is a dissipative Intermediate Value Theorem artifact; symplectic maps give $D_{\text{KY}} = 2r$ identically.
  - *Gauge-Higgs Hierarchy (Parts II–III):* The $12.5\times$ edge-variance ratio in $E_6$ Kuramoto is a Dynkin diagram vertex-degree artifact ($\rho = -0.949$).
  - *Weyl Involution & Subspace Null Match (Parts V–IX, XXV):* Coxeter exponents satisfy $m_i + m_{r+1-i} = h$, confining $E_6$ orbits to $T^3 \subset T^6$ (**Theorem 1**). All memory ($\tau_{\text{mem}}$) and diffusion ($\alpha_{\text{diff}}$) anomalies vanish ($p = 1.0000$ and $p = 0.9261$) against a 3D Weyl-paired random null (**Theorem 12 / Artifact #21**).
- **Quantum Graphs, Inflation & Stochastic QFT (Parts X–XII, XIX–XXII, XXVI–XXVII):**
  - *Cayley Graphs & XXZ Chains (Parts X–XI):* Peter–Weyl representation tautologies (**Theorem 2**) and Bethe ansatz criticality $|\Delta(h)| < 1$ (**Theorem 3**).
  - *Inflation & FRW Soliton EoS (Parts XII, XV, XIX–XX, XXII, XXVI):* Generic Coxeter potentials satisfy $|\eta| \ge 1$ (**Theorem 5**). In expanding FRW ($3H\dot{\phi}$), DSG bions relax virially to dust ($w_{\text{1D}} = +0.019$), while false-vacuum bags collapse under confinement tension into dust ($w \to 0$), falsifying Part XXII's DESI Dark Energy claim (**Theorem 13**).
  - *Stochastic БЭ & CRT Lattice Walks (Parts XXI, XXVII):* Random-site Metropolis equals Euclidean Klein–Gordon QFT ($\alpha_{\text{cont}} = -2.00$, lattice $-1.885$ via Artifact #19; **Theorem 6**). Local diffusive ($-1.959$) and ballistic CRT ($-1.942$) walks preserve the Gibbs measure; gradient polaron walks steepen UV decay to $-2.067$ (**Theorem 14**).

### Pillar II: Standalone Nonlinear Soliton Physics — Two-DOF Thermal Broadening & Forensic Audits (Parts XXIII–XXIV, XXVIII–XXX, XXXV, XXXVIII)
- **Classical $(1+1)$D & $(2+1)$D Exploratory Phase (Parts XXIV, XXVIII–XXX):** Identified Bion Apogee Aliasing (**Artifact #24**), 2-DOF collective-coordinate phase diffusion (**Theorem 15**), 2D transient DSG oscillon Derrick collapse (**Artifact #22**), and exact 2D complex vortex fission $W=4 \to 4\times(W=+1)$ via gauge-invariant plaquette winding (**Artifact #23**).
- **Part XXXV — Dual-GPU Forensic Audit (Artifacts #27–#29; Later Superseded by Part XXXVIII via Artifacts #32–#33):**
  - Caught **Artifact #27** (rescaled-SG kink ansatz $+55\%$ core-slope ringing at $\eta=0.35$), **Artifact #28** (cold-vacuum thermalization lag at $\gamma=0.002$), and **Artifact #29** (viscous drag deceleration $\Delta v \approx -0.010$).
  - *Physica D* desk-rejected `PHYSD-D-26-03430` (Dec 20, 2026). Subsequent Extra-High forensic re-audit caught two deeper confounders in the Part XXXV draft, retiring it:
    - **Artifact #32 (Unmatched Control Breather Binding Energy):** Shallow SG breathers ($\omega_b=0.02, \Delta E_{\text{bind}}=0.0032$) dissociate at `14.1%–32.8%` at $T=10^{-5}\text{--}5\times 10^{-5}$, and aging a captured DSG bion ($E_{\text{core}}-2M\to -4.01$) removes its low-$T$ escape peak.
    - **Artifact #33 (Breathing-Oscillon Phase Aliasing):** Below $v_{\text{cr}}$ at $\eta=0.75$, collisions primarily emit breathing 2- and 3-oscillon states (Gani et al. *EPJC* 2018), along which single-time $\int_{|x|>r_c}\sin^4(\phi/2)\,dx$ oscillates between `0.0006` and `1.71`, mimicking escape windows and stochastic resonance at fixed $t_{\max}=220$.
- **Part XXXVIII — Clean Phase-Immune $\phi^4$ & DSG Study & Two-DOF Broadening Law (`scripts/part38/`, `results/part38/`, `paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf`, Theorem 21):**
  - ~35,000 reflection-free zero-drag ($\gamma \equiv 0$) FP64 Kaggle Dual-T4 runs + 1,536 zero-phonon causal ablation runs on Core i5 using strictly phase-immune bath-subtracted energy and topological-plateau classifiers (verified Gibbs equipartition `0.9935 / 1.0025`).
  - **Theorem 21 (Two-DOF Equipartition Broadening in $\phi^4$):** Window decay and capture-zone escape enhancement follow a Gaussian convolution of the ultra-fine $T=0$ map with $\sigma_{\text{2DOF}} = \sqrt{T/M_{\text{kink}}} = \sqrt{2}\,\sigma_{v_{\text{imp}}}^{\text{eq}}$ ($\mathcal{R}_{\text{true}} = 1.26\text{--}1.57$ across $T \in [5\times 10^{-7}, 5\times 10^{-5}]$, cutting 1-DOF RMSE `0.086 -> 0.032` at $5\times 10^{-5}$; $T_{1/2} \approx 0.550\,M_{\text{kink}}(\Delta v_w)^2$). Direct causal ablation with **zero continuum phonons** proves that thermalizing just the two localized Pöschl–Teller shape modes ($\langle E_s\rangle=T$) closes the $21.6\%$ ($p=2.20\times 10^{-5}$) 1-DOF gap to within $0.7\%\text{--}3.4\%$ of the full 2,600-mode GPU bath ($p=0.50\text{--}0.91$).
  - **UV-Finiteness, Spectroscopy & Convergence:** Flat across $k_{\text{cut}}=1.5\text{--}31.4$ (`20.8×` energy); monotonic IR-to-UV decay (`41.4% -> 0.0%` in UV $[5.50, 5.75]$ despite `13.8×` energy); grid convergence ($\Delta x=0.10$ vs $0.05$, Fisher $p=0.716\text{--}1.000$); horizon invariance ($t_{\max}=220$ vs $340$, $p=1.000$).
  - **DSG ($\eta=0.75$) 4-Channel Branching:** Phase-immune separation of `BION`, `TRUE K+AK`, `2-OSC`, and `3-OSC` (`321`-pt $T=0$ map: `5 / 63 / 144 / 109`), quantifying genuine thermal switching at `v=0.150, 0.185, 0.210, 0.215` with `v=0.225` control at `100%` through $5\times 10^{-5}$.

### Pillar III: Philosophical-Mathematical Epilogue — Quantum Monism & Exact QFT Bridges (Parts XXXI–XXXIV, XXXVI–XXXVII)
See [`paper/monostring_epilogue_quantum_monism_en.md`](paper/monostring_epilogue_quantum_monism_en.md) and `_ru.md`:
- **Part XXXI (MERA Fractal & Page–Wootters Time):** 1-qubit $\to 16$-qubit binary MERA ($\dim\mathcal{H}=65,536$) yields $100\%$ triangle inequality compliance, $\text{AdS}_2$ geodesics ($r=0.9812$), Ryu–Takayanagi entropy ($r=0.9850$), and exact internal Schrödinger time ($\text{MSE}=0.0$) inside $\hat{H}_{\text{total}}|\Psi\rangle=0$.
- **Part XXXII (Three Variational Phases — Theorem 16):** Living $\text{AdS}_2$ ($r_{\text{RT}}=0.9956, r_{\text{AdS}}=0.9810, c_{\text{eff}}=2.25$), Monogamy Dimer Trap (**Artifact #25**, $d\to 27.96$), and 1-bit GHZ Freeze ("Informational Black Hole", $S=\ln 2, c_{\text{eff}}=0$).
- **Part XXXIII (Deterministic "Resonance Sieve" $\to$ Born's Rule — Theorem 17):** Zero RNGs; naive threshold fails ($26.84\%$ Kac–Rice error, **Artifact #26**); cumulative phase-action sifting reproduces $|\psi(x)|^2$ to **$r = 0.999996$** ($0.172\%$ error). Bell CHSH boundary: Level-0 $\le 2.000$, Level-1 MERA $\to 2\sqrt{2} = 2.8284$.
- **Part XXXIV ($\text{QED}_2$ Schwinger Model — Theorem 18):** $N=12$ Kogut–Susskind neutral sector ($\dim=924$) shows linear quark confinement $V(R)=\sigma R$ and Quantum String Breaking at $R_{\text{crit}}=4$ ($E_{\text{mid}}\to 0$).
- **Part XXXVI (Reverse Dirac Electron QFT Bridge & 1.64M-D Two-Field QFT — Theorem 19 / Artifact #30):** Blind Part XXXII MERA fails on the $N=16$ Dirac sea ($F=4.4\times 10^{-6}$), while $U(1)$ pair-doubling MERA (GPU `autograd`, 56 params) hits $r_{\text{RT}}=0.99983$ ($m_e=0$) and **$F=0.99984$** ($m_e=0.70$). On $N=64$ Dirac–Yukawa: spontaneous mass ($g_c\approx 0.60$), real-time Higgs-bag bound pair oscillations ($\Delta E/E_0=2.7\times 10^{-6}$) vs. band-top negative-mass repulsion (**Artifact #30**), and Jackiw–Rebbi soliton zero modes ($|E_0|=1.8\times 10^{-7}, 99.3\%$ in cores). On Kaggle Dual-T4, 1,638,400-D fully quantized 2-field QFT ($N=6, d=4$, $0.19\%$ Fock audit on $N=4$) proves virtual-boson binding ($E_{\text{bind}}=0\to -0.3866$), vacuum critical inter-field entanglement peak ($S_{\text{ent}}=0.550$ at $g=0.90$), $77\%$ 2e bag melt ($S_{\text{ent}}=1.171$), and on-site bunching ($C(0)=+0.076$ vs $C(2)=-0.015$).
- **Part XXXVII (Real $(2+1)$D Lattice $\text{QED}_3$ — Theorem 20 / Artifact #31):** Dual magnetic-loop $\text{QED}_3$ (exact 2D Gauss's law $<10^{-13}$, Kaggle Dual-T4 up to $\dim=5^9=\mathbf{1,953,125}$, CPU/GPU verified to 6 digits). On a true 2D $3\times 3$ grid ($\Lambda=2$), a rigid 1D string (`99.96%` at $g=2.40$) melts at $g=0.75$ into curved 2D Faraday–Maxwell dipole field lines (**`61.88%` transverse side flux**, $-54.8\%$ potential softening, sub-linear 2D Coulomb $V(R)$ at $g=0.60$). Exposes **Artifact #31** ($\Lambda=1$ truncation saturates at $46\%$, causing $+57\%$ fake photon gap inflation & spurious re-confinement `43.4% -> 15.7%`). In `390,625-D` ($L_p=8, \Lambda=2$), real-time transverse Maxwell photons sweep all 8 plaquettes (`max_disp=2.753`, $\Delta E=3.7\times 10^{-14}$, out-of-phase $\hat{E}\leftrightarrow\hat{B}$) vs. `1.4e-17` at $\hat{B}\equiv 0$, with $64,000\times$–$5\times 10^9\times$ plaquette MI growth.

---

## 4. Formal Verification, Live 3D WebMCP Lab & Active Journal Submissions

- **Axiom-Free Lean 4 Proofs (`formal/MonostringTheorems.lean`):** Machine-verified (`#print axioms` $\to$ `does not depend on any axioms`) proofs of $E_6/E_8$ Weyl involution, Page–Wootters zero-energy cancellation, MERA Hilbert-space doubling ($65,536$), and $\text{QED}_2$ Gauss-law flux screening.
- **Interactive 3D Physics Lab (`https://lebedeviv.github.io/monostring-hypothesis/`):** Live 60 FPS `Float64` browser lab (`docs/index.html`, `docs/webmcp-bridge.js`, `docs/llms.txt`, `docs/.well-known/agent-skills/index.json`) with 5 tabs (incl. rotatable 3D Showcase), 3 cognitive audience levels, auto RU/EN, System/Light/Dark themes, W3C WebMCP (`document.modelContext`), `window.MonostringLabAPI`, and live DOM telemetry.
- **Journal Submissions (Traditional Subscription `$0` track; sole legal author Igor V. Lebedev with transparent AI disclosure):**
  1. *Physica D* (`PHYSD-D-26-03430`, submitted Dec 15, 2026) — **Desk-rejected Dec 20, 2026**; subsequent forensic audit caught Artifacts #32–#33, leading to complete phase-immune rebuild in Part XXXVIII.
  2. ***Physica D* (APS, target for Paper #1 v2 — 9-page native `REVTeX 4.2` Overleaf PDF `paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf`):** *"Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink–Antikink Resonance Windows in the $\phi^4$ and Double Sine-Gordon Models"*.
  3. *Computer Physics Communications* (`editorialmanager.com/COMPHY`, submitted Dec 16, 2026, Principal Editor Martin Weigel) — *"Adversarial AI Falsification and Negative Knowledge in Computational Physics..."* (note: upon editorial response or revision, incorporate Artifacts #32–#33 and re-typeset in single-column `elsarticle` LaTeX per Elsevier guidelines).

---

## 5. Specialized Agent Skills (`.agents/skills/`)

Before writing new simulation scripts or manuscripts, consult the modular skill protocols in `.agents/skills/`:
- [`.agents/skills/popperian-falsification/SKILL.md`](.agents/skills/popperian-falsification/SKILL.md) — Subspace-matched null controls & avoiding Artifacts #1–#33.
- [`.agents/skills/soliton-pde-collective-coords/SKILL.md`](.agents/skills/soliton-pde-collective-coords/SKILL.md) — Exact Bogomolny kinks, zero-drag Gibbs baths, phase-immune conserved-energy detectors (no single-time `sin⁴`), plaquette winding, and 2-DOF theory.
- [`.agents/skills/quantum-mera-lattice-qft/SKILL.md`](.agents/skills/quantum-mera-lattice-qft/SKILL.md) — Pure-state tensor contractions, period-4 MERA unit-cell averaging, Page–Wootters states, $\text{QED}_2$/$\text{QED}_3$ & two-field GPU Lanczos.
- [`.agents/skills/repo-ops-pdf-and-tooling/SKILL.md`](.agents/skills/repo-ops-pdf-and-tooling/SKILL.md) — Live Zenodo/GitHub fetching, `CITATION.cff`, Python 3.14/Numba & Matplotlib rules (`\implies`, `\square`, `\Box`), Overleaf LaTeX typesetting, and Lean 4 diagnostics.
- [`.agents/skills/monostring-web-lab/SKILL.md`](.agents/skills/monostring-web-lab/SKILL.md) — Operating the live Interactive Physics Lab (`docs/index.html`) via W3C WebMCP (`document.modelContext`), `window.MonostringLabAPI`, and `agentskills.io` v0.2.0 discovery with graceful direct-tool fallback.
"""

# ============================================================================
# 2. COMPLETE SYNCHRONIZED CITATION.cff (v21.3.0)
# ============================================================================

CITATION_CFF = """cff-version: 1.2.0
message: "If you use this software, falsification methodology, soliton datasets, or catalogue of numerical artifacts, please cite it as below."
type: software
title: "The Monostring Hypothesis: A Computational Falsification Study, Two-DOF Thermal Soliton Scattering & Quantum Monism Synthesis (Parts I–XXXVIII)"
version: "21.3.0"
doi: "10.5281/zenodo.18890266"
date-released: 2026-12-20
url: "https://github.com/LebedevIV/monostring-hypothesis"
repository-code: "https://github.com/LebedevIV/monostring-hypothesis"
license: MIT
keywords:
  - emergent spacetime
  - Monostring Hypothesis
  - computational falsification
  - Lie algebras
  - phi4 model
  - Double Sine-Gordon
  - kink-antikink scattering
  - resonance windows
  - thermal phonon bath
  - MERA tensor networks
  - Born rule
  - lattice QED3
  - Lean 4
  - WebMCP
  - AI-assisted research
authors:
  - family-names: "Lebedev"
    given-names: "Igor V."
    orcid: "https://orcid.org/0009-0007-8694-0771"
    affiliation: "Independent Researcher"
  - family-names: "Gemini"
    given-names: "Google"
    affiliation: "AI Research Co-Author (v0 Prototype, Parts XXV–XXXVIII & Lean 4)"
  - family-names: "Claude"
    given-names: "Anthropic"
    affiliation: "AI Research Co-Author (Parts I–XXIV Adversarial Falsification Suite)"
preferred-citation:
  type: report
  title: "The Monostring Hypothesis: A Computational Falsification Study, Two-DOF Thermal Soliton Scattering & Quantum Monism Synthesis (Parts I–XXXVIII)"
  doi: "10.5281/zenodo.18890266"
  year: 2026
  month: 12
  url: "https://doi.org/10.5281/zenodo.18890266"
  authors:
    - family-names: "Lebedev"
      given-names: "Igor V."
      orcid: "https://orcid.org/0009-0007-8694-0771"
      affiliation: "Independent Researcher"
    - family-names: "Gemini"
      given-names: "Google"
      affiliation: "AI Research Co-Author"
    - family-names: "Claude"
      given-names: "Anthropic"
      affiliation: "AI Research Co-Author"
"""

# ============================================================================
# 3. SNIPPETS FOR CHANGELOG.md, README.md, llms.txt, docs/*
# ============================================================================

CHANGELOG_ENTRY = r"""## [21.3.0] - 2026-12-20 — Part XXXVIII: Two-DOF Thermal Broadening in φ⁴ & DSG, Artifacts #32–#33 & PRE Preprint

### Added & Corrected (Co-authored with Google Gemini)
- **Honest Forensic Audit of Part XXXV (Artifacts #32–#33):** Following the *Physica D* desk rejection (`PHYSD-D-26-03430`, Dec 20, 2026), exposed unmatched SG breather binding energy (**Artifact #32**: shallow $\omega_b=0.02$ SG breathers dissociate at `14.1%–32.8%`; aged DSG bions lose their low-$T$ peak) and breathing-oscillon phase aliasing of single-time $\int\sin^4(\phi/2)\,dx$ detectors on escaping Gani et al. (2018) DSG oscillons (**Artifact #33**), retiring the superseded Part XXXV draft.
- **Part XXXVIII (`scripts/part38/`, `results/part38/`, `figures/part38/`, `paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf` — Theorem 21):** Complete phase-immune ~35,000-trajectory dual-GPU study + 1,536-run zero-phonon causal ablation proving the 2-DOF equipartition broadening law $\sigma_{\mathrm{2DOF}}=\sqrt{T/M_{\mathrm{kink}}}=\sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$ in $\phi^4$ ($\mathcal{R}_{\mathrm{true}}=1.26\text{--}1.57$, cutting 1-DOF RMSE `0.086 -> 0.032` at $T=5\times 10^{-5}$; causal ablation $p=2.20\times 10^{-5}$ vs. 1-DOF CM jitter and $p=0.50\text{--}0.91$ match to full 2,600-mode bath), UV-finiteness ($k_{\mathrm{cut}}=1.5\text{--}31.4$), monotonic IR-to-UV phonon selectivity (`0.0%` in UV despite `13.8×` energy), grid/horizon convergence ($p=0.72\text{--}1.00$), and 4-channel DSG ($\eta=0.75$) thermal branching.

"""

README_ROW_XXXVIII = r"""| **XXXVIII** | **Two-DOF Thermal Broadening in $\phi^4$, Causal Ablation & 4-Channel DSG Branching (Artifacts #32–#33 Resolved; *PRE* Preprint)** | ~35,000 zero-drag ($\gamma\equiv 0$) FP64 Kaggle Dual-T4 runs + 1,536 zero-phonon causal ablation runs using strictly phase-immune bath-subtracted energy & plateau classifiers:<br>1) **Artifacts #32 & #33 exposed:** Shallow SG breathers ($\omega_b=0.02$) break up at `14–33%`, and single-time $\int\sin^4(\phi/2)\,dx$ suffers breathing-oscillon phase aliasing (`0.0006–1.71`) on escaping DSG oscillons (retiring the Part XXXV *Physica D* draft).<br>2) **Theorem 21 ($\phi^4$ 2-DOF Broadening Law):** Measured broadening equals $\sigma_{\mathrm{2DOF}} = \sqrt{T/M_{\mathrm{kink}}} = \sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$ ($\mathcal{R}_{\mathrm{true}}=1.26\text{--}1.57$, cutting 1-DOF RMSE `0.086 -> 0.032` at $T=5\times 10^{-5}$; $T_{1/2}\approx 0.550\,M_{\mathrm{kink}}(\Delta v_w)^2$). Direct causal ablation with **zero continuum phonons** proves thermalizing the 2 Pöschl–Teller shape modes closes the $21.6\%$ ($p=2.2\times 10^{-5}$) 1-DOF gap to within `0.7–3.4%` of the full 2,600-mode GPU bath ($p=0.50\text{--}0.91$).<br>3) **UV-Finiteness & IR Selectivity:** Flat across $k_{\mathrm{cut}}=1.5\text{--}31.4$ (`20.8×` energy); monotonic IR-to-UV decay (`41.4% -> 0.0%` in UV $[5.50, 5.75]$ despite `13.8×` energy); grid ($p=0.72\text{--}1.00$) & horizon ($p=1.00$) convergence.<br>4) **DSG ($\eta=0.75$) 4-Channel Branching:** Clean thermal switching among `TRUE K+AK`, `BION`, `2-OSC`, and `3-OSC` (`v=0.185` $K\bar{K}$ `100% -> 16%`; `v=0.215` bion `100% -> 50% K+AK`) | ✅ Theorem 21 / Artifacts #32–#33 (Standalone *PRE* Manuscript) |"""

README_FIGS_XXXVIII = r"""
### 12. Phase-Immune $\phi^4$ & DSG Zero-Temperature Maps and 2D Thermal Phase Diagram (Part XXXVIII — *PRE* Figs. 1–2)
![Part XXXVIII T=0 Maps](figures/part38/fig1.png)
![Part XXXVIII 2D Phase Diagram](figures/part38/fig2.png)

### 13. Exact $\sqrt{2}$ Two-DOF Broadening Law, Causal Shape-Mode Ablation, UV-Finiteness & DSG 4-Channel Branching (Part XXXVIII — *PRE* Figs. 3–5)
![Part XXXVIII 2-DOF & Causal Ablation](figures/part38/fig3.png)
![Part XXXVIII UV-Cutoff, Spectroscopy & Convergence](figures/part38/fig4.png)
![Part XXXVIII DSG 4-Channel Branching](figures/part38/fig5.png)
"""

LLMS_ADDON = """
## Part XXXVIII (Two-DOF Thermal Broadening in phi^4 & DSG — Physica D Preprint, v21.3.0)
- [PRE Preprint PDF (9-page REVTeX 4.2)](https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf): Two-DOF thermal broadening (sigma_2DOF = sqrt(T/M) = sqrt(2)*sigma_CM), zero-phonon causal ablation, UV-finiteness, narrowband phonon spectroscopy, DSG 4-channel branching, and Artifacts #32-#33.
- [PRE LaTeX Source](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/paper/preprints/paper1_phi4_dsg_physicad_clean.tex)
- [Part XXXVIII Kaggle Dual-T4 GPU Script (~35k FP64 runs)](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py)
- [Part XXXVIII Causal Shape-Mode Ablation Script (Numba)](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/scripts/part38/verify_sqrt2_shape_mode_phi4.py)
- [Part XXXVIII Raw JSON Dataset](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json)
"""

DOCS_INDEX_PRO_ROW_XXXVIII = """          <tr>
            <td><strong>Part XXXVIII</strong><br>(Target: <em>Physica D</em>, 9-page REVTeX)</td>
            <td>Phase-immune bath-subtracted energy &amp; plateau classifiers on ~35,000 zero-drag (&gamma;&equiv;0) FP64 Kaggle T4&times;2 runs (&phi;&sup4; + DSG &eta;=0.75) + 1,536 zero-phonon causal ablation runs.</td>
            <td><strong>2-DOF law</strong> &sigma;<sub>2DOF</sub>=&radic;(T/M)=&radic;2&sigma;<sub>CM</sub> (R<sub>true</sub>=1.26&ndash;1.57, RMSE 0.086&rarr;0.032); causal ablation proves 2 P&ouml;schl&ndash;Teller shape modes close 21.6% (p=2.2&times;10<sup>&minus;5</sup>) 1-DOF gap to 0.7%&ndash;3.4% (p=0.50&ndash;0.91); UV-finite (k<sub>cut</sub>=1.5&ndash;31.4); UV band 0.0% at 13.8&times; energy; grid/horizon p=0.72&ndash;1.00; resolves <strong>Artifacts #32&ndash;#33</strong>.</td>
            <td><a href="https://github.com/LebedevIV/monostring-hypothesis/tree/main/scripts/part38" target="_blank">scripts/part38</a> &middot; <a href="https://github.com/LebedevIV/monostring-hypothesis/tree/main/results/part38" target="_blank">JSON</a> &middot; <a href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf" target="_blank">PRE PDF</a></td>
          </tr>"""


# ============================================================================
# UPDATE ROUTINES
# ============================================================================

def update_agents():
    write_utf8("AGENTS.md", AGENTS_MD)
    print("[OK]   AGENTS.md -> rewritten cleanly for v21.3.0 (38 parts | 21 theorems | 33 artifacts)")


def update_citation():
    write_utf8("CITATION.cff", CITATION_CFF)
    print("[OK]   CITATION.cff -> rewritten cleanly for v21.3.0 (ORCID + Concept DOI 18890266)")


def update_changelog():
    path = "CHANGELOG.md"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    txt = read_utf8(path)
    if "## [21.3.0]" in txt:
        print(f"[SKIP] {path} already contains [21.3.0].")
        return
    m = re.search(r"^## \[", txt, flags=re.MULTILINE)
    if m:
        txt = txt[:m.start()] + CHANGELOG_ENTRY + txt[m.start():]
    else:
        txt = CHANGELOG_ENTRY + txt
    write_utf8(path, txt)
    print(f"[OK]   {path} -> prepended [21.3.0] entry.")


def update_readme():
    path = "README.md"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    txt = read_utf8(path)
    orig = txt

    # 1. Update counters & version badges defensively
    txt = txt.replace("10.5281/zenodo.25109418", "10.5281/zenodo.18890266")
    txt = re.sub(r"\b37 computational (experiments|parts)\b", r"38 computational \1", txt)
    txt = re.sub(r"\b36 computational (experiments|parts)\b", r"38 computational \1", txt)
    txt = re.sub(r"\b37 experiments\b", "38 experiments", txt)
    txt = re.sub(r"\b20 theorems\b", "21 theorems", txt)
    txt = re.sub(r"\b20 proven theorems\b", "21 proven theorems", txt)
    txt = re.sub(r"\b31 (main-catalogue |documented |methodological )?artifacts\b", r"33 \1artifacts", txt)
    txt = txt.replace("v21.2.0", "v21.3.0").replace("v21.1.0", "v21.3.0")
    txt = txt.replace("Parts XXX–XXXVII", "Parts XXX–XXXVIII").replace("Parts XXX-XXXVII", "Parts XXX-XXXVIII")
    txt = txt.replace("Parts I–XXXVII", "Parts I–XXXVIII").replace("Parts I-XXXVII", "Parts I-XXXVIII")

    # Scorecard table numbers (if formatted as `| ... | **37** |` or `| **20** |` or `| **31** |`)
    txt = re.sub(r"(\|\s*Total computational parts[^|]*\|\s*\*\*)3[4567](\*\*)", r"\g<1>38\g<2>", txt)
    txt = re.sub(r"(\|\s*Rigorous theorems proven[^|]*\|\s*\*\*)1[89]|20(\*\*)", lambda m: m.group(0).replace("20", "21").replace("19", "21").replace("18", "21"), txt)
    txt = re.sub(r"(\|\s*Methodological artifacts documented[^|]*\|\s*\*\*)3[01](\*\*)", r"\g<1>33\g<2>", txt)

    # 2. Insert Row XXXVIII right after Row XXXVII in Master Summary Table
    if "| **XXXVIII** |" not in txt:
        m = re.search(r"^\| \*\*XXXVII\*\* \|.*$", txt, flags=re.MULTILINE)
        if m:
            txt = txt[:m.end()] + "\n" + README_ROW_XXXVIII + txt[m.end():]
            print("[OK]   README.md -> inserted Master Summary Table row XXXVIII.")
        else:
            print("[WARN] README.md -> could not find `| **XXXVII** |` row; please add row XXXVIII manually.")
    else:
        print("[SKIP] README.md -> row XXXVIII already present.")

    # 3. Append Part XXXVIII Figures right after the last Key Figures image (fig 11 / part37)
    if "figures/part38/fig1.png" not in txt:
        m_fig = re.search(r"!\[Part XXXVII Stage 2[^\n]*\n", txt)
        if m_fig:
            txt = txt[:m_fig.end()] + README_FIGS_XXXVIII + txt[m_fig.end():]
            print("[OK]   README.md -> added Part XXXVIII Key Figures (Figs. 12–13).")
        else:
            print("[WARN] README.md -> could not find Part XXXVII Stage 2 image anchor; add Figs. 12–13 manually.")
    else:
        print("[SKIP] README.md -> Part XXXVIII figures already present.")

    if txt != orig:
        write_utf8(path, txt)
        print("[OK]   README.md -> saved updated counters & sections.")
    else:
        print("[SKIP] README.md -> no changes needed.")


def update_llms_root():
    path = "llms.txt"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    txt = read_utf8(path)
    txt = re.sub(r"\b3[4567]-part\b", "38-part", txt)
    txt = re.sub(r"\b(18|19|20) proven theorems\b", "21 proven theorems", txt)
    txt = re.sub(r"\b(26|29|30|31) documented numerical artifacts\b", "33 documented numerical artifacts", txt)
    txt = txt.replace("10.5281/zenodo.25109418", "10.5281/zenodo.18890266")
    if "Part XXXVIII" not in txt:
        txt = txt.rstrip() + "\n" + LLMS_ADDON
    write_utf8(path, txt)
    print(f"[OK]   {path} -> synced to v21.3.0 with Part XXXVIII links.")


def update_docs_llms():
    path = os.path.join("docs", "llms.txt")
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    txt = read_utf8(path)
    txt = re.sub(r"\b3[67]-part\b", "38-part", txt)
    txt = re.sub(r"\b(19|20) theorems\b", "21 theorems", txt)
    txt = re.sub(r"\b(30|31) documented numerical artifacts\b", "33 documented numerical artifacts", txt)
    txt = txt.replace("v21.1.0", "v21.3.0").replace("v21.2.0", "v21.3.0")
    write_utf8(path, txt)
    print(f"[OK]   {path} -> synced to v21.3.0.")


def update_docs_index():
    path = os.path.join("docs", "index.html")
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    txt = read_utf8(path)
    txt = txt.replace("v21.2.0", "v21.3.0").replace("v21.1.0", "v21.3.0")
    txt = txt.replace('"softwareVersion": "21.2.0"', '"softwareVersion": "21.3.0"')
    txt = txt.replace('"softwareVersion": "21.1.0"', '"softwareVersion": "21.3.0"')
    txt = txt.replace("Parts I–XXXVI", "Parts I–XXXVIII").replace("Parts I–XXXVII", "Parts I–XXXVIII")
    txt = re.sub(r"3[67] Experiments · (19|20) Theorems · 3[01] Artifacts",
                 "38 Experiments · 21 Theorems · 33 Artifacts", txt)
    txt = re.sub(r"3[67] экспериментов · (19|20) теорем · 3[01] артефакт[а-я]*",
                 "38 экспериментов · 21 теорема · 33 артефакта", txt)
    txt = re.sub(r"3[67] parts, (19|20) theorems, 3[01] artifacts",
                 "38 parts, 21 theorems, 33 artifacts", txt)
    txt = txt.replace("36-part", "38-part").replace("37-part", "38-part")

    # Insert Part XXXVIII row in Physicist pro-table cleanly before </tbody>
    if "Part XXXVIII" not in txt:
        m = re.search(r"(\s*</tbody>\s*</table>)", txt)
        if m:
            txt = txt[:m.start()] + "\n" + DOCS_INDEX_PRO_ROW_XXXVIII + txt[m.start():]
            print("[OK]   docs/index.html -> added Part XXXVIII row to Physicist table.")
        else:
            print("[WARN] docs/index.html -> could not locate pro-table </tbody>.")
    else:
        print("[SKIP] docs/index.html -> Part XXXVIII row already present.")

    write_utf8(path, txt)
    print("[OK]   docs/index.html -> synced version & counters to v21.3.0.")


def update_webmcp_bridge():
    path = os.path.join("docs", "webmcp-bridge.js")
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    txt = read_utf8(path)
    txt = txt.replace('version: "v21.2.0"', 'version: "v21.3.0"')
    txt = txt.replace('version: "21.2.0"', 'version: "21.3.0"')
    txt = txt.replace("v21.2.0 | 37 parts, 20 theorems, 31 artifacts",
                      "v21.3.0 | 38 parts, 21 theorems, 33 artifacts")
    txt = txt.replace("experiments: 37, theorems: 20, main_catalogue_artifacts: 31",
                      "experiments: 38, theorems: 21, main_catalogue_artifacts: 33")
    txt = txt.replace("37-part Monostring Hypothesis study (20 theorems, 31 numerical artifacts",
                      "38-part Monostring Hypothesis study (21 theorems, 33 numerical artifacts")

    # Update Pillar 2 submission info & append Part XXXVIII verified summary
    txt = txt.replace(
        'submission: "Submitted to Physica D: Nonlinear Phenomena (Dec 15, 2026, Subscription $0 track)"',
        'submission: "Part XXXV Physica D draft retired after desk reject (Dec 20, 2026) & discovery of Artifacts #32-#33; rebuilt as Part XXXVIII 9-page REVTeX 4.2 manuscript targeting Physica D"'
    )
    txt = txt.replace(
        "Paper1_PhysicaD_GoldStandard_Elsevier.pdf",
        "Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf"
    )
    if "Part XXXVIII (Theorem 21" not in txt:
        anchor = '"Part XXIX (2+1)D: Scalar DSG rings form transient 2D oscillons collapsing by t=98 (Artifact #22, Derrick\'s theorem); complex W=4 vortex fissions to 4x(W=+1) via plaquette winding (Artifact #23)."'
        addon = (
            anchor + ',\n'
            '          "Part XXXVIII (Theorem 21 & Artifacts #32-#33): ~35,000 phase-immune zero-drag FP64 GPU runs + 1,536 zero-phonon causal ablations establish the exact 2-DOF broadening law in phi^4: sigma_2DOF = sqrt(T/M_kink) = sqrt(2)*sigma_CM (R_true=1.26-1.57, cutting 1-DOF RMSE 0.086->0.032 at T=5e-5; T_1/2 ~ 0.550*M*(dv)^2). Thermalizing only the 2 Poschl-Teller shape modes with zero continuum phonons closes the 21.6% (p=2.2e-5) 1-DOF gap to within 0.7%-3.4% of the full 2,600-mode bath (p=0.50-0.91). UV-finite across k_cut=1.5-31.4 (20.8x energy); UV band yields 0.0% even at 13.8x energy; grid/horizon Fisher p=0.72-1.00. DSG (eta=0.75) 4-channel branching cleanly separates K+AK, Bion, 2-OSC, and 3-OSC while retiring the sin^4 phase-aliasing Artifact #33."'
        )
        if anchor in txt:
            txt = txt.replace(anchor, addon, 1)
            print("[OK]   docs/webmcp-bridge.js -> added Part XXXVIII knowledge entry.")
        else:
            print("[WARN] docs/webmcp-bridge.js -> Part XXIX anchor not found; update RESEARCH_KNOWLEDGE manually.")

    # Quick bracket-balance safety check before writing!
    assert txt.count("{") == txt.count("}"), "Unbalanced {} in webmcp-bridge.js!"
    assert txt.count("[") == txt.count("]"), "Unbalanced [] in webmcp-bridge.js!"
    assert txt.count("(") == txt.count(")"), "Unbalanced () in webmcp-bridge.js!"

    write_utf8(path, txt)
    print("[OK]   docs/webmcp-bridge.js -> synced to v21.3.0 & passed bracket sanity check.")


def audit_part38_assets():
    print("\n=== Part XXXVIII Asset & Preprint Hygiene Audit ===")
    expected = [
        "scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py",
        "scripts/part38/verify_sqrt2_shape_mode_phi4.py",
        "scripts/part38/plot_paper1_v2_pre_figures.py",
        "results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json",
        "figures/part38/fig1.pdf",
        "figures/part38/fig2.pdf",
        "figures/part38/fig3.pdf",
        "figures/part38/fig4.pdf",
        "figures/part38/fig5.pdf",
        "paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf",
        "paper/preprints/paper1_phi4_dsg_physicad_clean.tex",
    ]
    for p in expected:
        status = "FOUND" if os.path.exists(p) else "MISSING (please copy here!)"
        print(f"  [{status:27s}] {p}")

    superseded = [
        "paper/preprints/Paper1_PhysicaD_GoldStandard_Elsevier.pdf",
        "paper/preprints/paper1_physica_d_gold_standard.tex",
    ]
    found_old = [p for p in superseded if os.path.exists(p)]
    if found_old:
        print("\n  [ACTION RECOMMENDED] Retired Physica D draft files still in paper/preprints/:")
        for p in found_old:
            print(f"    git rm {p}")


def main():
    if not os.path.exists("README.md") or not os.path.exists("docs"):
        print("ERROR: Please run this script from the repository ROOT directory!")
        sys.exit(1)

    print("=" * 78)
    print("UPDATING REPOSITORY TO v21.3.0 (PART XXXVIII | 38 PARTS | 21 THEOREMS | 33 ARTIFACTS)")
    print("=" * 78)
    update_agents()
    update_citation()
    update_changelog()
    update_readme()
    update_llms_root()
    update_docs_llms()
    update_docs_index()
    update_webmcp_bridge()
    audit_part38_assets()
    print("\nAll updates complete! Inspect with `git status` and `git diff --stat` before committing.")


if __name__ == "__main__":
    main()