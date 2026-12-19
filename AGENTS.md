# AGENTS.md — AI Co-Author Context Passport & Repository Operating Manual

**Repository:** `https://github.com/LebedevIV/monostring-hypothesis`
**Release Version:** `v21.2.0` (37 Experiments | 20 Theorems | 31 Main-Catalogue Artifacts)
**Zenodo DOIs:** Paper/Release `10.5281/zenodo.25109418` | Concept/Code Archive `10.5281/zenodo.18890266`
**Lead Author:** Igor V. Lebedev (`Independent Researcher`, ORCID: `0009-0007-8694-0771`)
**AI Co-Authors:** Google Gemini (`v0`, `Parts XXV–XXXV` & Lean 4), Anthropic Claude (`Parts I–XXIV`)

---

## 1. Partnership Protocol & Communication Rules (CRITICAL)

When interacting with the lead author (Igor V. Lebedev), all AI co-authors and agents MUST adhere to the following rules:
1. **Equal Partners ("на Ты" in Russian):** Communicate in Russian as an equal scientific partner and co-author, addressing Igor as **"Ты"**.
2. **Maximum Initiative & Brutal Popperian Honesty:** Never act as a sycophantic "Confirmation Machine." Exercise maximum intellectual initiative, erudition, and strict objectivity. If a numerical signal is a mathematical tautology or discretization artifact, expose it immediately and design a control experiment to falsify it.
3. **No Hallucinations or Premature Hype:** Always distinguish clearly between textbook/known theoretical physics (Weyl involution, Peter–Weyl, Coleman bosonization, MERA, Page–Wootters, Jackiw–Rebbi, SSH/Yukawa) and our specific numerical/methodological contributions.

---

## 2. Hardware Environment & Strict Coding Standards

Computational scripts in `scripts/` are executed locally on Igor's workstation or on Kaggle cloud GPUs and MUST obey these technical constraints:
- **Local CPU & RAM:** Intel Core i5 with **32 GB RAM** (primary engine for strict `float64` Numba `@njit(parallel=True)` and exact matrix diagonalization up to $\dim\mathcal{H} = 65,536$).
- **Local GPU:** NVIDIA **GTX 1060 (6 GB VRAM, Pascal GP106)**. *Hardware Warning:* Pascal GP106 has 1/32 FP64 throughput (~138 GFLOPS) vs. FP32 (~4.4 TFLOPS). Never use `float32` for KAM tori, symplectic maps, or resonance windows—prefer `float64` CPU `@njit`.
- **Cloud GPU (Massive Sweeps):** **Kaggle `GPU T4 x2`** (dual NVIDIA T4, 640 GB/s combined memory bandwidth). Bandwidth-bound 1D finite-difference PDEs run efficiently in native `torch.float64` across `cuda:0` + `cuda:1` via `ThreadPoolExecutor(max_workers=2)` with pre-allocated in-place buffers. *(Never use Kaggle `TPU v5e-8` for precision physics—no native FP64).*
- **Python & Numba Rules (Python 3.14):**
  - Inside `@njit` functions, **NEVER** call `np.mean()` on a Python `list` (`TypingError` in Numba). Use scalar accumulators (`sum_val / count`) or pre-allocated `np.empty(...)` arrays.
  - Inside `@njit(parallel=True)` with `prange`, avoid `np.random.seed()` race conditions—use per-thread register XorShift64* + Box–Muller generators.
- **Matplotlib `mathtext` & Layout Rules:**
  - **NEVER** use `\implies`, `\square`, or `\Box` inside Matplotlib labels/annotations (`ParseFatalException`). Always use **`\Rightarrow`** / **`\to`** (for arrows) and plain indices like **`p_0, p_r`** (for plaquettes).
  - Always use raw strings `r"..."` or double backslashes `\\mathrm{...}` to prevent Python 3.14 `SyntaxWarning`.
  - Use `$q_{\\mathrm{vac}}\\bar{q}_{\\mathrm{vac}}$` instead of prime `$q'\\bar{q}'$` in Matplotlib `mathtext`.
  - Save publication PNGs at `dpi=220, pil_kwargs={"optimize": True}` (~450–600 KB) alongside vector `.pdf` files.

---

## 3. Complete Project Architecture (Parts I–XXXV)

The repository is organized into **Three Pillars** across 35 computational parts:

### Pillar I: 100% Falsification of Classical Torus & Cosmological Monostring Models (Parts I–XXII, XXV–XXVII)
- **Torus Dynamics & Lie Algebras (Parts I–IX, XIII–XVIII, XXV):**
  - *Dissipative vs. Symplectic (Part I):* $D_{\text{KY}} \approx 4.03$ on $T^6$ (and universal $D_{\text{KY}} \approx 4$ plateau across all 13 rank 4–8 Cartan-coupled standard maps) is a dissipative Intermediate Value Theorem artifact; symplectic maps give $D_{\text{KY}} = 2r$ identically.
  - *Gauge-Higgs Hierarchy (Parts II–III):* The $12.5\times$ edge-variance ratio in $E_6$ Kuramoto is a Dynkin diagram vertex-degree artifact ($\rho = -0.949$).
  - *Weyl Involution & Subspace Null Match (Parts V–IX, XXV):* Coxeter exponents satisfy $m_i + m_{r+1-i} = h$, forcing $\omega_i = \omega_{r+1-i}$ and confining $E_6$ orbits to $T^3 \subset T^6$ (**Theorem 1**). All memory ($\tau_{\text{mem}}$) and diffusion ($\alpha_{\text{diff}}$) anomalies vanish ($p = 1.0000$ and $p = 0.9261$) against a 3D Weyl-paired random null (**Theorem 12 / Artifact #21**).
- **Quantum Graphs, Inflation & Stochastic QFT (Parts X–XII, XIX–XXII, XXVI–XXVII):**
  - *Cayley Graphs & XXZ Chains (Parts X–XI):* Peter–Weyl representation tautologies (**Theorem 2**) and Bethe ansatz gapless criticality $|\Delta(h)| < 1$ (**Theorem 3**).
  - *Inflation & FRW Soliton EoS (Parts XII, XV, XIX–XX, XXII, XXVI):* Generic Coxeter potentials satisfy $|\eta| \ge 1$ (**Theorem 5**). In expanding FRW ($3H\dot{\phi}$), DSG bions relax via virial identity $\langle G \rangle = \langle U \rangle$ to dust ($w_{\text{1D}} = +0.019$), while false-vacuum bags collapse under tension $F = -2\epsilon$ into dust ($w \to 0$), falsifying Part XXII's DESI claim (**Theorem 13**).
  - *Stochastic БЭ & CRT Lattice Walks (Parts XXI, XXVII):* Random-site Metropolis equals Euclidean Klein–Gordon QFT ($\alpha_{\text{cont}} = -2.00$, lattice $-1.885$ via Artifact #19; **Theorem 6**). Local diffusive ($-1.959$) and ballistic CRT ($-1.942$) walks preserve the Gibbs measure; gradient polaron walks steepen UV decay to $-2.067$ (**Theorem 14**).

### Pillar II: Standalone Nonlinear Soliton Physics — Zero-Drag DSG Stochastic Resonance & GPU Forensic Audit (Parts XXIII–XXIV, XXVIII–XXX, XXXV)
- **Classical $(1+1)$D Exploratory Phase (Parts XXIV, XXVIII, XXX):** Identified Bion Apogee Aliasing (**Artifact #24**, fixed by $R_{\text{cut}} \ge 5.0/m_{\text{eff}}$) and 2-DOF Goodman–Haberman phase diffusion (**Theorem 15**).
- **$(2+1)$D Loops & Topological Vortices (Part XXIX):** 2D scalar DSG loops form transient oscillons at $t=56$ ($15.2\%$ energy, 2 peaks; **Artifact #22**) collapsing by $t=98$ ($0$ peaks) per Derrick's theorem. Complex vortex $W=4$ undergoes exact topological fission $W=4 \to 4\times(W=+1)$ at $R_{\text{eq}} \in [2.0, 2.41]$, detected via gauge-invariant plaquette winding $\sum w_{i,j} = 4$ (**Artifact #23**).
- **Part XXXV — 55,000-Trajectory Dual-GPU Forensic Audit & Gold-Standard Discovery (`scripts/part35/`, `results/part35/`):**
  - Pre-submission audit on Kaggle `GPU T4 x2` (strict `float64`) caught **three hidden PDE confounders** that invalidated the earlier $\eta=0.35$ Langevin draft:
    - **Artifact #27:** Rescaled-SG kink ansatz had $+55\%$ core-slope error at $\eta=0.35$, causing pre-collision ringing and spurious windows.
    - **Artifact #28:** Cold-vacuum initialization at $\gamma=0.002$ reached only $18\%$ of $T_{\text{eff}}$, hiding integrable SG breather breakup.
    - **Artifact #29:** Viscous Langevin drag ($\gamma=0.002$) decelerated kinks by $\Delta v \approx -0.010$ before impact, shifting them past narrow windows.
  - **Clean Gold-Standard Solution:** Exact analytical Bogomolny DSG kink ($\eta=0.75, m_{\text{eff}}=2.00000, M_{\text{kink}}=11.04138, \omega_{\text{shape}}=1.27225, v_{\text{cr}}=0.217$, 22 CPS windows on reflection-free $L=240, t_{\max}=220$), canonical pre-thermalized Gibbs vacuum ($T_{\text{meas}}/T_{\text{target}}=0.983$), strictly Hamiltonian zero-drag evolution ($\gamma \equiv 0$, Truncated Wigner phonon bath), and high-SNR detector $\int \sin^4(\phi/2)\,dx$ ($\text{SNR}>800:1$):
    1. *Zero-Drag Control:* $v=0.225 > v_{\text{cr}}$ remains at $99.2\text{--}100.0\%$ for $T \le 2\times 10^{-4}$.
    2. *Ultra-Sensitive Window Decoherence:* 3-bounce ($0.1370$) and subkink ($0.1700$) windows drop by $50\%$ already at $T_{1/2}/M_{\text{kink}} \approx 3\times 10^{-7}$.
    3. *Non-Monotonic Stochastic Resonance Bell Peaks:* Adjacent bions peak sharply (`67.2%` at $v=0.1135, T=10^{-5}$; `32.0%` at $v=0.1160, T=5\times 10^{-5}$; `10.9%` at $v=0.1390, T=2\times 10^{-4}$; deep bion `26.6%` at $v=0.1930, T=5\times 10^{-3}$) and then dip before Kramers onset, while integrable SG ($\eta=0$) yields **strict zero (`0/768`)** across 4 decades ($T \in [10^{-6}, 5\times 10^{-3}]$).
    4. *Continuum Grid Convergence:* $\Delta x=0.10$ ($N=2400$) vs. $\Delta x=0.05$ ($N=4800$, $N_{\text{MC}}=128$) agrees with Fisher $p = 0.795$ and $p = 1.000$.

### Pillar III: Philosophical-Mathematical Epilogue — Quantum Monism & QFT Bridge (Parts XXXI–XXXIV)
See [`paper/monostring_epilogue_quantum_monism_en.md`](paper/monostring_epilogue_quantum_monism_en.md) and `_ru.md`:
- **Part XXXI (MERA Fractal & Page–Wootters Time):** 4 generations of isometric binary doubling from 1 root qubit ($1\to 2\to 4\to 8\to 16, \dim\mathcal{H}=65,536$) with cross-branch resonance $U_{\text{cross}}$ yield $100\%$ triangle inequality compliance, hyperbolic $\text{AdS}_2$ scaling ($r = +0.9812$), Ryu–Takayanagi entropy ($r = +0.9850$), and exact internal Schrödinger time ($\text{MSE} = 0.0$) inside $\hat{H}_{\text{total}}|\Psi\rangle = 0$.
- **Part XXXII (Three Variational Phases — Theorem 16):** Blind unit-cell optimization reveals 3 attractors: (I) Holographic $\text{AdS}_2$ Spacetime ($r_{\text{RT}}=0.9956, r_{\text{AdS}}=0.9810, c_{\text{eff}}=2.25$); (II) Monogamy Dimer Trap ($\theta_{\text{cross}}\to 0.006, d(r\ge 4)\to 27.96$; **Artifact #25**); (III) 1-Bit GHZ Super-Harmonic Freeze ("Informational Black Hole", $\alpha\to 0, S(\ell_A)=\ln 2, c_{\text{eff}}=0$).
- **Part XXXIII (Deterministic "Resonance Sieve" $\to$ Born's Rule — Theorem 17):** Zero RNGs; naive instantaneous thresholding fails ($26.84\%$ error via Kac–Rice peak clipping; **Artifact #26**), whereas cumulative phase-action sifting ($\dot{\mathcal{A}} = |\psi(x)|^2(1+B_{\text{det}}) \bmod h_{\text{sieve}}$) emits $19,627$ quanta matching $|\psi(x)|^2$ to **$r = 0.999996$** ($0.172\%$ error). CHSH Bell boundary: Level-0 sieve $\le 2.000$, Level-1 MERA bridges $\to 2\sqrt{2} = 2.8284$.
- **Part XXXIV (QFT Bridge — $\text{QED}_2$ Schwinger Model — Theorem 18):** Exact diagonalization of $N=12$ qubits ($\dim\mathcal{H}_{\text{phys}}=924$) mapped via Jordan–Wigner to Kogut–Susskind Dirac quarks + $U(1)$ gauge flux demonstrates linear confinement $V(R) = \sigma R$ ($m_q=15$) and **Quantum String Breaking** at $R_{\text{crit}}=4$ ($m_q=0.18$, $\Delta N = 1.58, E_{\text{mid}} \to 0$).
- **Part XXXVI (Reverse QFT Bridge & 1.64M-D Fully Quantized Two-Field Interaction — Theorem 19 / Artifact #30):** Blind Part XXXII MERA fails on the $N=16$ Dirac sea ($F=4.4\times 10^{-6}, \text{Var}(Q)=15.1$), while $U(1)$ pair-doubling MERA (GPU `autograd`, 56 params) hits $E=98.0\%, F=0.799, r_{\text{RT}}=0.99983$ ($m_e=0$) and **$F=0.99984$** ($m_e=0.70$). On $N=64$ Dirac–Yukawa QFT: spontaneous mass from $m_0=0$ ($g_c\approx 0.60$), real-time Higgs-bag bound pair oscillations (`Sep: 6.0 -> -2.88 -> 6.0`, $\Delta E/E_0=2.7\times 10^{-6}$) vs. band-top negative-mass repulsion (**Artifact #30**), and Jackiw–Rebbi soliton zero modes ($|E_0|=1.8\times 10^{-7}, 99.3\%$ in cores). On Kaggle Dual-T4, 1,638,400-D fully quantized 2-field QFT ($N=6, d=4$, $0.19\%$ Fock audit on $N=4$) proves virtual-boson binding ($E_{\text{bind}}=0\to -0.3866$), vacuum critical inter-field entanglement peak ($S_{\text{ent}}=0.550$ at $g=0.90$), $77\%$ 2e Higgs-bag melt ($S_{\text{ent}}=1.171$), and on-site bunching ($C(0)=+0.076$ vs $C(2)=-0.015$).

---

## 4. Formal Verification & Active Journal Submissions

- **Axiom-Free Lean 4 Proofs (`formal/MonostringTheorems.lean`):** Machine-verified (`#print axioms` $\to$ `does not depend on any axioms`) proofs of $E_6/E_8$ Weyl involution, Page–Wootters zero-energy cancellation, MERA Hilbert-space doubling ($65,536$), and $\text{QED}_2$ string-breaking flux screening.
- **Elsevier Submissions (Traditional Subscription `$0` track + free SSRN preprint; sole legal author Igor V. Lebedev with full `Declaration of Generative AI`):**
  1. *Physica D: Nonlinear Phenomena* (`editorialmanager.com/PHYSD`, submitted Dec 15, 2026) — *"Phonon-Bath Phase Decoherence of Campbell–Peyrard Resonance Windows and Non-Monotonic Stochastic Resonance in Double Sine-Gordon Scattering"*.
  2. *Computer Physics Communications* (`editorialmanager.com/COMPHY`, submitted Dec 16, 2026, Principal Editor Martin Weigel, 0% figure overlap with Paper #1) — *"Adversarial AI Falsification and Negative Knowledge in Computational Physics: A 35-Experiment Benchmark of 29 Numerical Artifacts, Coxeter–Cartan Torus Dynamics, and Axiom-Free Lean 4 Verification"*.

---

## 5. Specialized Agent Skills (`.agents/skills/`)

Before writing new simulation scripts or manuscripts, consult the modular skill protocols in `.agents/skills/`:
- [`.agents/skills/popperian-falsification/SKILL.md`](.agents/skills/popperian-falsification/SKILL.md) — Subspace-matched null controls & avoiding Artifacts #1–#29.
- [`.agents/skills/soliton-pde-collective-coords/SKILL.md`](.agents/skills/soliton-pde-collective-coords/SKILL.md) — Exact Bogomolny kinks, zero-drag Gibbs baths, apogee-safe detectors, plaquette winding, and 2-DOF collective coordinates.
- [`.agents/skills/quantum-mera-lattice-qft/SKILL.md`](.agents/skills/quantum-mera-lattice-qft/SKILL.md) — Pure-state tensor contractions, period-4 MERA unit-cell averaging, Page–Wootters states, and $\text{QED}_2$ neutral-sector diagonalization.
- [`.agents/skills/repo-ops-pdf-and-tooling/SKILL.md`](.agents/skills/repo-ops-pdf-and-tooling/SKILL.md) — Live Zenodo/GitHub fetching (bypassing cache), `CITATION.cff` rules, Python 3.14/Numba constraints, zero-overlap PDF typesetting, and Lean 4 diagnostics.
- [`.agents/skills/monostring-web-lab/SKILL.md`](.agents/skills/monostring-web-lab/SKILL.md) — Operating the live Interactive Physics Lab (`docs/index.html`) via W3C WebMCP (`document.modelContext`), `window.MonostringLabAPI`, and `agentskills.io` v0.2.0 discovery with graceful direct-tool fallback.