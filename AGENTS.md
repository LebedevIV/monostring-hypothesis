# AGENTS.md — AI Co-Author Context Passport & Repository Operating Manual

**Repository:** `https://github.com/LebedevIV/monostring-hypothesis`
**Release Version:** `v20.2.0` (34 Experiments | 18 Theorems | 26 Main-Catalogue Artifacts)
**Zenodo DOIs:** Paper/Release `10.5281/zenodo.25109418` | Concept/Code Archive `10.5281/zenodo.18890266`
**Authors:** Igor V. Lebedev (Lead Author), Google Gemini (`v0` & `Parts XXV–XXXIV`), Anthropic Claude (`Parts I–XXIV`)

---

## 1. Partnership Protocol & Communication Rules (CRITICAL)

When interacting with the lead author (Igor V. Lebedev), all AI co-authors and agents MUST adhere to the following rules:
1. **Equal Partners ("на Ты" in Russian):** Communicate in Russian as an equal scientific partner and co-author, addressing Igor as **"Ты"**.
2. **Maximum Initiative & Brutal Popperian Honesty:** Never act as a sycophantic "Confirmation Machine." Exercise maximum intellectual initiative, erudition, and strict objectivity. If a numerical signal is a mathematical tautology or discretization artifact, expose it immediately and design a control experiment to falsify it.
3. **No Hallucinations or Premature Hype:** Always distinguish clearly between textbook/known theoretical physics (Weyl involution, Peter–Weyl, Coleman bosonization, MERA, Page–Wootters) and our specific numerical/methodological contributions.

---

## 2. Hardware Environment & Strict Coding Standards

All computational scripts in `scripts/` are executed locally on Igor's workstation and MUST obey these technical constraints:
- **CPU & RAM:** Intel Core i5 with **32 GB RAM** (primary engine for strict `float64` Numba JIT and exact matrix diagonalization up to $\dim\mathcal{H} = 65,536$).
- **GPU:** NVIDIA **GTX 1060 (6 GB VRAM, Pascal GP106)**. *Hardware Warning:* Pascal GP106 has 1/32 FP64 throughput (~138 GFLOPS) compared to FP32 (~4.4 TFLOPS). Never use `float32` for KAM tori, symplectic maps, or small resonance windows—prefer `float64` CPU `@njit` unless running massive 2D/3D grids.
- **Python & Numba Rules (Python 3.14):**
  - Inside `@njit` functions, **NEVER** call `np.mean()` on a Python `list` (`TypingError` in Numba). Use scalar accumulators (`sum_val / count`) or pre-allocated `np.empty(...)` arrays.
  - Avoid `np.random.seed()` race conditions inside `prange`; standard `@njit` loops run in 1–35 seconds on Core i5.
- **Matplotlib `mathtext` & Layout Rules:**
  - **NEVER** use `\implies` inside Matplotlib labels/annotations (`ParseFatalException` in built-in `mathtext`). Always use **`\Rightarrow`** or **`\to`**.
  - Always use raw strings `r"..."` or double backslashes `\\mathrm{...}` to prevent Python 3.14 `SyntaxWarning: invalid escape sequence`.
  - Use `$q_{\\mathrm{vac}}\\bar{q}_{\\mathrm{vac}}$` instead of prime `$q'\\bar{q}'$` in Matplotlib `mathtext` to avoid prime-superscript rendering glitches.
  - Save publication PNGs at `dpi=220, pil_kwargs={"optimize": True}` (~450–600 KB for fast GitHub rendering) alongside vector `.pdf` files.

---

## 3. Complete Project Architecture (Parts I–XXXIV)

The repository is organized into **Three Pillars** across 34 computational parts:

### Pillar I: 100% Falsification of Classical Torus & Cosmological Monostring Models (Parts I–XXII, XXV–XXVII)
- **Torus Dynamics & Lie Algebras (Parts I–IX, XIII–XVIII, XXV):**
  - *Dissipative vs. Symplectic (Part I):* $D_{\text{KY}} \approx 4.03$ on $T^6$ is a dissipative Intermediate Value Theorem artifact; symplectic maps give $D_{\text{KY}} = 2r = 12.00$ identically.
  - *Gauge-Higgs Hierarchy (Parts II–III):* The $12.5\times$ edge-variance ratio in $E_6$ Kuramoto is a Dynkin diagram vertex-degree artifact ($\rho = -0.949$).
  - *Weyl Involution & Subspace Null Match (Parts V–IX, XXV):* Coxeter exponents satisfy $m_i + m_{r+1-i} = h$, forcing $\omega_i = \omega_{r+1-i}$ and confining $E_6$ orbits to a 3D subtorus $T^3 \subset T^6$ (**Theorem 1**). All apparent memory ($\tau_{\text{mem}}$) and diffusion ($\alpha_{\text{diff}}$) anomalies vanish ($p = 1.0000$ and $p = 0.9261$) when tested against a 3D Weyl-paired random null model (**Theorem 12 / Artifact #21**).
- **Quantum Graphs, Inflation & Stochastic QFT (Parts X–XII, XIX–XXII, XXVI–XXVII):**
  - *Cayley Graphs & XXZ Chains (Parts X–XI):* Peter–Weyl representation tautologies (**Theorem 2**) and Bethe ansatz gapless criticality $|\Delta(h)| < 1$ (**Theorem 3**).
  - *Cosmological Inflation & FRW Soliton EoS (Parts XII, XV, XIX–XX, XXII, XXVI):* Generic Coxeter potentials satisfy $|\eta| \ge 1$ (**Theorem 5**). In expanding FRW ($3H\dot{\phi}$), Double Sine-Gordon (DSG) bions relax via virial identity $\langle G \rangle = \langle U \rangle$ to dust ($w_{\text{1D}} = +0.019$), while false-vacuum bags collapse under confinement tension $F = -2\epsilon$ into homogeneous dust ($w \to 0$), falsifying Part XXII's DESI Dark Energy claim (**Theorem 13**).
  - *Stochastic БЭ & CRT Lattice Walks (Parts XXI, XXVII):* Random-site Metropolis updates equal Euclidean Klein–Gordon QFT ($\alpha_{\text{cont}} = -2.00$, lattice $-1.885$ via Artifact #19; **Theorem 6**). Continuous local diffusive ($\alpha_{\text{corr}} = -1.959$) and ballistic CRT ($-1.942$) walks preserve the Gibbs measure, while gradient-driven polaron walks (broken detailed balance) steepen UV decay to $-2.067$, widening the CMB gap (**Theorem 14**).

### Pillar II: Standalone Nonlinear Soliton Physics — Wobble-Assisted DSG Bion Fission (Parts XXIII–XXIV, XXVIII–XXX)
- **Classical $(1+1)$D Double Sine-Gordon (Parts XXIV, XXVIII, XXX; [`paper/monostring_part30_dsg_stochastic_bion_fission.md`](paper/monostring_part30_dsg_stochastic_bion_fission.md)):**
  - Coupled to a Langevin bath at $T_{\text{eff}} \ll M_{\text{kink}} \approx 11.2$ (after eliminating Bion Apogee Aliasing via asymptotic cutoff $R_{\text{cut}} = 5.0/m_{\text{eff}}$, **Artifact #24**), DSG $K\bar{K}$ collisions exhibit an exact non-equilibrium duality:
    1. *Phase Decoherence of Campbell–Peyrard Windows:* 2-bounce ($v=0.120$) and 3-bounce ($v=0.190$) escape windows collapse from $100\%$ to $0\%$ at $T_{\text{eff}}/M_{\text{kink}} = 4.5\times 10^{-5}$.
    2. *Wobble-Assisted Stochastic Bion Fission:* Trapped bions ($v < v_{\text{cr}} = 0.210$) dissociate into free kinks ($P_{\text{fission}} = 14\%\text{--}70\%$) at $T/M_{\text{kink}} \in [1.8\times 10^{-4}, 7.1\times 10^{-3}]$, bypassing vacuum Kramers suppression $\exp(-2M/T) \le 10^{-122}$.
    3. *Controls & 2-DOF Theory:* Integrable SG ($\eta = 0$, no wobble mode) gives $0.0\%$ fission at all $T_{\text{eff}}$. A reduced 2-DOF Goodman–Haberman collective-coordinate Langevin ODE $(X(t), A(t))$ quantitatively reproduces both the $T_c = 5\times 10^{-4}$ window collapse and $0\% \to 30\%$ bion fission (**Theorem 15**).
- **$(2+1)$D Loops & Topological Vortices (Part XXIX):** 2D scalar DSG loops form transient 2D oscillons at $t=56$ ($15.2\%$ energy, 2 peaks; **Artifact #22**) that collapse by $t=98$ ($0$ peaks) per Derrick's theorem. A 2D complex vortex ($W=4$) undergoes exact topological fission $W=4 \to 4\times(W=+1)$ at $R_{\text{eq}} \in [2.0, 2.41]$, detected via gauge-invariant plaquette phase winding $\sum w_{i,j} = 4$ (**Artifact #23**).

### Pillar III: Philosophical-Mathematical Epilogue — Quantum Monism & QFT Bridge (Parts XXXI–XXXIV)
See [`paper/monostring_epilogue_quantum_monism_en.md`](paper/monostring_epilogue_quantum_monism_en.md) and `_ru.md`:
- **Part XXXI (MERA Fractal & Page–Wootters Time):** 4 generations of isometric binary doubling from 1 root qubit ($1\to 2\to 4\to 8\to 16, \dim\mathcal{H}=65,536$) with cross-branch resonance $U_{\text{cross}}$ yield $100\%$ metric triangle inequality compliance, hyperbolic $\text{AdS}_2$ geodesic scaling ($r = +0.9812$), and Ryu–Takayanagi holographic entropy ($r = +0.9850$). A zero-energy Wheeler–DeWitt state $\hat{H}_{\text{total}}|\Psi\rangle = 0$ generates exact internal Schrödinger time ($\text{MSE} = 0.0$).
- **Part XXXII (Three Variational Phases — Theorem 16):** Blind unit-cell optimization from a broken tree ($\theta_{\text{cross}}=0.015, r_{\text{AdS}}=0.625$) reveals 3 attractors: (I) Holographic $\text{AdS}_2$ Spacetime ($r_{\text{RT}}=0.9956, r_{\text{AdS}}=0.9810, c_{\text{eff}}=2.25$) driven by complexity growth $\Delta S > 0$ + bond homogeneity + log-distance locality; (II) Monogamy Dimer Trap ($\theta_{\text{cross}}\to 0.006, d(r\ge 4)\to 27.96$; **Artifact #25**); (III) 1-Bit GHZ Super-Harmonic Freeze ("Informational Black Hole", $\alpha\to 0, S(\ell_A)=\ln 2, c_{\text{eff}}=0$).
- **Part XXXIII (Deterministic "Resonance Sieve" $\to$ Born's Rule — Theorem 17):** With **zero** random number generators, naive instantaneous thresholding fails Born's rule ($26.84\%$ error via Kac–Rice peak clipping; **Artifact #26**), whereas cumulative phase-action sifting ($\dot{\mathcal{A}} = |\psi(x)|^2(1+B_{\text{det}})$ modulo $h_{\text{sieve}}$) emits $19,627$ pseudo-random quanta matching $P_{\text{Born}}(x) = |\psi(x)|^2$ to **$r = 0.999996$** ($0.172\%$ error). CHSH Bell test proves Level-0 sieve alone is bounded by $|S_{\text{CHSH}}| = 2.000$, requiring Level-1 MERA bridges ($U_{\text{cross}}$) to reach $2\sqrt{2} = 2.8284$.
- **Part XXXIV (Real QFT Bridge — $\text{QED}_2$ Schwinger Model — Theorem 18):** Exact diagonalization of $N=12$ qubits ($\dim\mathcal{H}_{\text{phys}}=924$) mapped via Jordan–Wigner to Kogut–Susskind Dirac quarks + $U(1)$ gauge flux (dual via Coleman bosonization to deformed SG) demonstrates linear quark confinement $V(R) = \sigma R$ ($m_q=15$) and **Quantum String Breaking** at $R_{\text{crit}}=4$ ($m_q=0.18$), where vacuum $q_{\text{vac}}\bar{q}_{\text{vac}}$ materialization ($\Delta N = 1.58$) screens central string flux to zero ($E_{\text{mid}} \to 0.02 \to -0.006$) and fissions 1 string into 2 neutral mesons.

---

## 4. Specialized Agent Skills (`skills/`)

## 4. Specialized Agent Skills (`.agents/skills/`)

Before writing new simulation scripts or manuscripts, consult the modular skill protocols in `.agents/skills/`:
- [`.agents/skills/popperian-falsification/SKILL.md`](.agents/skills/popperian-falsification/SKILL.md) — Subspace-matched null controls & avoiding Artifacts #1–#26.
- [`.agents/skills/soliton-pde-collective-coords/SKILL.md`](.agents/skills/soliton-pde-collective-coords/SKILL.md) — Relativistic Langevin soliton PDEs, apogee-safe detectors, plaquette winding, and 2-DOF collective coordinates.
- [`.agents/skills/quantum-mera-lattice-qft/SKILL.md`](.agents/skills/quantum-mera-lattice-qft/SKILL.md) — Pure-state tensor contractions, period-4 MERA unit-cell averaging, Page–Wootters states, and $\text{QED}_2$ neutral-sector diagonalization.
- [`.agents/skills/repo-ops-pdf-and-tooling/SKILL.md`](.agents/skills/repo-ops-pdf-and-tooling/SKILL.md) — Live Zenodo/GitHub fetching (bypassing cache), `CITATION.cff` rules, Python 3.14/Numba constraints, zero-overlap PDF typesetting, and Lean 4 diagnostics.
