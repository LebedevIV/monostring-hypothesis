# AGENTS.md — AI Co-Author Context Passport & Repository Operating Manual

**Repository:** `https://github.com/LebedevIV/monostring-hypothesis`
**Release Version:** `v21.6.0` (38 Experiments | 21 Theorems | 33 Main-Catalogue Artifacts)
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
- **Interactive 3D Physics Lab (`https://lebedeviv.github.io/monostring-hypothesis/`, v21.4.0 4-Adapter Agent Core):** Live 60 FPS `Float64` browser lab (`docs/index.html`, `docs/webmcp-bridge.js`, `docs/agent-tools.json`, `docs/llms.txt`, `docs/.well-known/agent-skills/index.json` + `docs/.nojekyll`) with 5 tabs (incl. rotatable 3D Showcase), 3 cognitive audience levels, auto RU/EN, System/Light/Dark themes, and a single validated command core driving 4 adapters: (1) Dec 2026 W3C WebMCP (`document.modelContext.registerTool(spec, { signal })` with `AbortController`/`pagehide` cleanup & fallback), (2) `window.MonostringLabAPI` (`call`, `getSchema`, `getState`, `listTools`, `subscribe`, `dispose`), (3) hardened same-window `postMessage` JSON-RPC (`monostring.agent.v1`, strictly `event.source === window` defeating the `file://` `"null"` origin trap), and (4) live DOM telemetry (`#liveAiTelemetry`) + localized RU/EN `Copy Live State JSON` for read-only sidebars.
- **Journal Submissions (Traditional Subscription `$0` track; sole legal author Igor V. Lebedev with transparent AI disclosure):**
  1. *Physica D* (`PHYSD-D-26-03430`, submitted Dec 15, 2026) — **Desk-rejected Dec 20, 2026**; subsequent forensic audit caught Artifacts #32–#33, leading to complete phase-immune rebuild in Part XXXVIII.
  2. ***Physica D: Nonlinear Phenomena* (Elsevier — SUBMITTED Dec 24, 2026, `PHYSD-D-26-03547`, `Stochastic processes and nonlinear dynamics`, 10-page `elsarticle` PDF `paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf`, standalone Zenodo Dataset DOI `10.5281/zenodo.25504694`):** *"Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink–Antikink Resonance Windows in the $\phi^4$ and Double Sine-Gordon Models"*.
  3. *Computer Physics Communications* (`COMPHY-S-26-02198`, submitted Dec 16, 2026, Principal Editor Martin Weigel) — *"Adversarial AI Falsification and Negative Knowledge in Computational Physics..."* (note: upon editorial response or revision, incorporate Artifacts #32–#33 and re-typeset in single-column `elsarticle` LaTeX per Elsevier guidelines).

---

## 5. Specialized Agent Skills (`.agents/skills/`)

Before writing new simulation scripts or manuscripts, consult the modular skill protocols in `.agents/skills/`:
- [`.agents/skills/popperian-falsification/SKILL.md`](.agents/skills/popperian-falsification/SKILL.md) — Subspace-matched null controls & avoiding Artifacts #1–#33.
- [`.agents/skills/soliton-pde-collective-coords/SKILL.md`](.agents/skills/soliton-pde-collective-coords/SKILL.md) — Exact Bogomolny kinks, zero-drag Gibbs baths, phase-immune conserved-energy detectors (no single-time `sin⁴`), plaquette winding, and 2-DOF theory.
- [`.agents/skills/quantum-mera-lattice-qft/SKILL.md`](.agents/skills/quantum-mera-lattice-qft/SKILL.md) — Pure-state tensor contractions, period-4 MERA unit-cell averaging, Page–Wootters states, $\text{QED}_2$/$\text{QED}_3$ & two-field GPU Lanczos.
- [`.agents/skills/repo-ops-pdf-and-tooling/SKILL.md`](.agents/skills/repo-ops-pdf-and-tooling/SKILL.md) — Live Zenodo/GitHub fetching, `CITATION.cff`, Python 3.14/Numba & Matplotlib rules (`\implies`, `\square`, `\Box`), Overleaf LaTeX typesetting, and Lean 4 diagnostics.
- [`.agents/skills/monostring-web-lab/SKILL.md`](.agents/skills/monostring-web-lab/SKILL.md) — Operating the live Interactive Physics Lab (`docs/index.html`, v21.4.0) via W3C WebMCP (`document.modelContext` + `AbortSignal`), `window.MonostringLabAPI` (`call/getSchema/subscribe`), hardened same-window `postMessage` (`monostring.agent.v1`), `docs/agent-tools.json`, and `agentskills.io` v0.2.0 discovery with graceful direct-tool fallback.
- [`.agents/skills/journal-submission-aps-elsevier` & `elsevier-physica-d-submission/SKILL.md`](.agents/skills/journal-submission-aps-elsevier/SKILL.md) — Verified 2026 manuscript typesetting, AI disclosure, Data Availability citations, pre-screening checks, and portal procedures for APS (*PRE/PRL/PRD*, `REVTeX 4.2`) and Elsevier (*Physica D/CPC/CNSNS*, `elsarticle`).
- [`.agents/skills/chat-handoff-soul-and-context/SKILL.md`](.agents/skills/chat-handoff-soul-and-context/SKILL.md) — Lossless 10-dimension chat-migration protocol preserving context, active IDs, bans, contacts, platform traps, and partnership soul via the 3-File Wakeup Bundle (`AGENTS.md` + `HARNESS_PLAYBOOK.md` + `HANDOFF_SOUL_AND_MEMORY`).