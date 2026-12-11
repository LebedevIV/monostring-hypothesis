# The Monostring Hypothesis: A Computational Falsification Study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19055145.svg)](https://doi.org/10.5281/zenodo.19055145)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19057198.svg)](https://doi.org/10.5281/zenodo.19057198)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**29 computational experiments across 7 mathematical frameworks → Complete Falsification of the Cosmological/Algebraic Monostring Hypothesis & Isolation of Non-Integrable / Topological Soliton Fission Mechanisms**

**Authors:** Igor V. Lebedev, Google Gemini (AI Research Co-Author: `v0` & `Parts XXV–XXIX`), Anthropic Claude (AI Research Co-Author: `Parts I–XXIV`)

---

## Overview

The **Monostring Hypothesis** (also formulated as the *Sole Oscillator* or *Single Protoelement / Базовый Элемент (БЭ)* conjecture; see [`paper/monostring_philosophy_en.md`](paper/monostring_philosophy_en.md)) proposes that 4D spacetime, gauge symmetries ($E_6, E_8$), quantum non-locality, cosmological inflation, and particle excitations emerge from the sequential state transitions of a single fundamental oscillating entity.

Instead of stopping at suggestive numerical coincidences (such as $D_{\text{KY}} \approx 4.03$, $D_{\text{corr}}(E_6) \approx 3.02$, a $12.5\times$ gauge hierarchy, or a $-1.885$ spectral slope), this repository documents an uncompromising **29-part Popperian falsification campaign**. Every positive signal was subjected to adversarial null controls, symplectic tests, cross-algebra sweeps, and analytical proofs until **100% of the cosmological and algebraic claims were falsified or reduced to mathematical tautologies**, leaving behind a rigorous catalogue of **14 theorems**, **23 documented numerical/methodological artifacts**, and **two genuine nonlinear soliton fission mechanisms** (Parts XXIII–XXIV, XXVIII–XXIX).

![Master Summary of Parts XXV–XXIX](figures/part25_29/part25_29_master_summary.png)

---

## Master Summary Table (Parts I–XXXI)

| Part | Title | Key Result | Status |
|---|---|---|---|
| **I** | **Coupled Standard Maps on $T^6$** | $D_{\text{KY}} \approx 4.03$ is a dissipative artifact (Intermediate Value Theorem); symplectic Hamiltonian map gives $D_{\text{KY}} = 2r = 12.00$ identically | ❌ Falsified (Artifact #1–5) |
| **II** | **Kuramoto & Gauge-Higgs on $T^6$** | Anisotropic synchronization (2 of 6 dims) yields a $12.5\times$ edge-variance gauge hierarchy (2 massive + 4 massless) | ⚠️ Artifact (see Part III) |
| **III** | **Quench Dynamics & Gauge Hierarchy** | The $12.5\times$ hierarchy is a trivial Cartan matrix vertex-degree artifact ($\rho = -0.949$ with Dynkin node degree) | ❌ Falsified (Artifact #6–8) |
| **IV** | **Spectral Dimension & Causal Graph** | $d_s \approx 3.85$ is a finite-$N$ saturation artifact ($d_s \to \infty$ as $N \to \infty$ on dense proximity graphs) | ❌ Falsified (Artifact #9–10) |
| **V** | **Correlation Dimension & $E_6$ Uniqueness** | $D_{\text{corr}}(E_6) = 3.021 \pm 0.005$ (quasi-3D subtorus); $d_s = 4.10$ at $k=8$ | ⚠️ Explained in Part IX |
| **VI** | **Fragmentation & Memory Time** | Daughter cloud entropy memory time $\tau \approx 237$ ($p < 0.0001$ vs. 6D random); shuffled frequencies destroy signal | ❌ Falsified in Part XXV (Artifact #21) |
| **VII** | **Cross-Algebra Scaling** | $D_{\text{corr}} = n_{\text{unique}}$ unique Coxeter frequencies identically across all simple Lie algebras | ✅ Theorem (see Part IX) |
| **VIII** | **Emergent Geodesic Structure** | Sub-diffusive wavepacket spreading $\alpha \approx 0.30$ in high-$\lambda$ sector; monotonic IPR gradient ($\rho = 1.0$) | ❌ Falsified in Part XXV (Artifact #21) |
| **IX** | **Analytical Proof: Weyl Involution** | Coxeter exponents satisfy $m_i + m_{r+1-i} = h$ always, forcing $\omega_i = \omega_{r+1-i}$ and confining orbits to $T^{n_{\text{unique}}} \subset T^r$ | ✅ Theorem 1 — Weyl degeneracy |
| **X-A** | **Quantum Walk on Cayley Graph ($S_4$)** | Spectral gaps and eigenvalue degeneracies are exact Peter–Weyl theorem group-representation tautologies | ✅ Theorem 2 / ❌ Tautology |
| **X-B** | **XXZ Spin Chain with Coxeter Anisotropy** | $\Delta(h) = \cos(\pi/h) \in (0,1)$ places all finite Coxeter groups inside the critical gapless Luttinger phase (Bethe ansatz) | ✅ Theorem 3 / ❌ Tautology |
| **XI** | **Discrete Dirac Walk on Coxeter Graphs** | No chiral fermion doubling evasion or Yukawa mass hierarchy beyond standard graph topology | ❌ Falsified |
| **XII** | **Effective Potential $V_{\text{eff}}(\phi)$** | Coarse-grained torus phase potential has no slow-roll plateau ($\eta_{\min} \approx 0.85$) | ❌ Falsified |
| **XIII** | **Non-Abelian Kuramoto on $SU(2)/SU(3)$** | Standard synchronization transitions with zero $E_6$ specificity | ❌ Falsified |
| **XIV** | **Diophantine KAM Stability** | $E_6$ frequency ratios lie in algebraic field $\mathbb{Q}(\sqrt{2},\sqrt{3})$ rather than maximally irrational KAM numbers; Weyl pairing dominates | ✅ Theorem 4 / ❌ Falsified |
| **XV** | **Blind Search for $V(\phi)$** | Systematic scan of trigonometric Coxeter potentials finds zero viable slow-roll inflation models | ❌ Falsified |
| **XVI** | **Cartan Matrix Dynamics ($E_8$)** | Dynamical spectrum of $C_{E_8}$ is statistically indistinguishable from random symmetric matrices ($p = 0.15$) | ❌ Falsified |
| **XVII** | **Coupled Map Lattice (1D/2D)** | Exhibits standard KPZ / Kuramoto universality classes; no algebraic signature | ❌ Falsified |
| **XVIII** | **Quantum $E_8$ Lattice** | Reproduces standard tight-binding band structure without emergent spacetime geometry | ❌ Falsified |
| **XIX** | **Cosmological FRW + Monostring Inflaton** | Slow-roll inflation impossible without inserting an ad-hoc flat potential by hand | ❌ Falsified |
| **XX** | **Bogoliubov Spectrum & Analytical Bound** | Rigorous bound: $\|\eta\| \ge 1$ for generic trigonometric Coxeter potentials | ✅ Theorem 5 / ❌ Falsified |
| **XXI** | **Stochastic БЭ = Euclidean QFT** | Random-site Metropolis БЭ $\equiv$ Euclidean Klein–Gordon QFT via detailed balance; slope $-1.885$ is lattice dispersion ($\sin(\pi f)\neq \pi f$) of continuum $-2.00$; CMB gap $= 1.85$ | ✅ Theorem 6 / ❌ Falsified (Artifact #19) |
| **XXII** | **Phenomenological Predictions** | 2/4 falsified (LIV, holographic bound); 1 tautology; 1 phenomenological claim: BH$\to$DE $w(z)\neq -1$ (DESI 2024) | ❌ Falsified microscopically in Part XXVI |
| **XXIII** | **Soliton Dynamics: Sine-Gordon & DNLS** | Integrable SG shows no fission; naive velocity boost $\pi_v = -v\partial_x\phi$ is an initialization artifact (#20); non-integrable DNLS confirms `ONE → MANY` breather fission | ❌ SG / ✅ DNLS Fission |
| **XXIV** | **Double Sine-Gordon (DSG) Solitons** | 3/4 confirmed at $T=0$: internal wobble mode $\omega_{\text{shape}} < M_{\text{vac}}$, bion capture below $v_{\text{cr}} \approx 0.19\text{--}0.21$, multi-bounce Campbell–Peyrard windows ($N_{\text{bounces}} = 2\text{--}5$); vacuum thermal nucleation $\exp(-2M/T)$ dead | ✅ 3/4 Confirmed (Classical $T=0$) |
| **XXV** | **Weyl-Paired & Diophantine Null Model Test** | Against 3D Weyl-paired random frequencies ($\omega_i = \omega_{7-i}$), all surviving $E_6$ signals from Parts VI & VIII vanish: $\tau_{\text{mem}} = 140.5$ vs. $139.8$ (**$p = 1.000$**), $\alpha_{\text{diff}} = 0.164$ vs. $0.167$ (**$p = 0.926$**), $D_{\text{corr}} = 3.06$ vs. $2.98$ ($p = 0.093$) | ✅ Theorem 12 / ❌ Last $E_6$ signals falsified (Artifact #21) |
| **XXVI** | **FRW Cosmological EoS of DSG Solitons** | Under Hubble damping $3H\dot{\phi}$, degenerate DSG bions ($v < v_{\text{cr}}$) relax to dust + wobble phonons ($w_{\text{1D}} = +0.019 \pm 0.001$); false-vacuum DSG bags collapse via confinement $F = -2\epsilon$ into coherent dust ($w_{\text{1D}} \to +0.009, w_{\text{3D}} \to -0.022$) | ✅ Theorem 13 / ❌ Part XXII DE falsified ($w \to 0$) |
| **XXVII** | **Non-Markovian CRT БЭ Walks vs. QFT** | Continuous nearest-neighbor diffusive ($\alpha_{\text{corr}} = -1.959$) and ballistic CRT ($-1.942$) БЭ walks preserve the Klein–Gordon spectrum ($-1.940$); active gradient-polaron walks (broken detailed balance) steepen UV decay to $-2.067$, widening the CMB gap ($1.63 \to 1.74$) | ✅ Theorem 14 / ❌ CRT walk cannot close CMB gap |
| **XXVIII** | **Thermal Survival of DSG Windows & Bion Fission** | 1) 2-bounce Campbell–Peyrard escape window ($v=0.120$) collapses by $93.8\%$ ($P: 1.00 \to 0.0625$) at microscopic noise $T_{\text{eff}}/M_{\text{kink}} = 4.5 \times 10^{-5}$ via wobble phase decoherence.<br>2) Weakly bound bions ($v=0.185$) undergo **Wobble-Assisted Stochastic Fission** ($P = 18.8\% \to 31.3\%$) at $T/M_{\text{kink}} \in [8.9 \times 10^{-4}, 7.1 \times 10^{-3}]$, bypassing vacuum suppression $\exp(-2M/T) \le 10^{-122}$ | ⚠️ Windows fragile; ✅ Stochastic Bion Fission confirmed |
| **XXIX** | **(2+1)D Derrick Collapse vs. Topological Fission** | In 2D, wobble-modulated DSG loops form transient 2D oscillons at $t=56$ ($15.2\%$ energy, 2 peaks vs. $1.9\%$ and 0 peaks for SG), but collapse by $t=98$ ($6.8\%$ energy, 0 peaks; Artifact #22). Conversely, a 2D complex vortex ($W=4$) undergoes exact topological fission `ONE (W=4) → FOUR (W=+1)` at $R_{\text{eq}} \in [2.00, 2.41]$, verified via gauge-invariant plaquette winding $\sum w_{i,j} = 4$ (Artifact #23) | ❌ 2D scalar DSG collapses / ✅ Topological $W=4\to 4\times 1$ fission confirmed |
| **XXX** | **Collective-Coordinate Theory & 2D Phase Map of DSG Bion Fission** | 1) Full (1+1)D PDE phase map $(v_{\text{in}}, T_{\text{eff}})$ after eliminating Bion Apogee Aliasing (Artifact #24) shows topological inversion: windows collapse ($100\% \to 0\%$) while trapped bions fission ($0\% \to 30\%\text{--}70\%$).<br>2) Integrable SG control ($\eta=0$, no wobble mode) gives $0.0\%$ fission at all $T_{\text{eff}}$.<br>3) Reduced 2-DOF Goodman–Haberman collective-coordinate Langevin ODE $(X(t), A(t))$ quantitatively reproduces both $T_c = 5\times 10^{-4}$ window collapse ($100\% \to 0\%$) and $0\% \to 30\%$ stochastic bion fission | ✅ Standalone Soliton Paper (PDE + 2-DOF ODE Theory) |
| **XXXI (Epilogue)** | **Quantum Monism: Isometric Fractal Branching (MERA) & Page–Wootters Time** | Translating the 4 philosophical postulates from classical $T^6$ orbits to a 1-qubit quantum fractal ($1\to 2\to 4\to 8\to 16, \dim\mathcal{H}=65,536$) yields:<br>1) $100\%$ metric triangle inequality compliance & hyperbolic $\text{AdS}_2$ geodesic scaling ($r = +0.981$);<br>2) Ryu–Takayanagi holographic entropy law ($r = +0.985$ with cross-branch resonance $U_{\text{cross}}$ vs. $0.690$ without);<br>3) Exact internal Schrödinger time ($\text{MSE} = 0.0$) inside a globally timeless zero-energy Wheeler–DeWitt state ($\hat{H}_{\text{total}}\|\Psi\rangle = 0$) | ✅ Philosophical-Mathematical Epilogue (Quantum Monism Synthesis) |
---

## What Survives After 29 Experiments

### 1. Rigorous Theorems (14 total — independent of the Monostring Hypothesis)
1. **Weyl Involution Dimensional Reduction (Part IX):** Coxeter exponents of any simple Lie algebra satisfy $m_i + m_{r+1-i} = h$, forcing $\sin(\pi m_i / h) = \sin(\pi m_{r+1-i} / h)$ and confining quasi-periodic torus orbits on $T^r$ to a subtorus of dimension $n_{\text{unique}} = \lceil r/2 \rceil$ ($D_{\text{corr}}(E_6) = 3$).
2. **Peter–Weyl Spectral Tautology on Cayley Graphs (Part X-A):** Spectral gaps and degeneracies of Coxeter Cayley graphs are rigid consequences of irreducible representation dimensions, not emergent spacetime geometry.
3. **Bethe Ansatz Criticality in Coxeter Spin Chains (Part X-B):** Mapping Coxeter numbers to XXZ anisotropy $\Delta(h) = \cos(\pi/h)$ places all finite Coxeter groups inside the critical gapless Luttinger-liquid regime $|\Delta| < 1$.
4. **Slow-Roll Impossibility on Compact Coxeter Potentials (Part XX):** Generic trigonometric potentials with Coxeter frequencies satisfy $|\eta| = M_{\text{Pl}}^2 |V''/V| \ge 1$, forbidding sustained inflation without fine-tuned flat plateaus.
5. **Equivalence of Ergodic Metropolis БЭ Sweeps to Euclidean QFT (Part XXI):** Any Markovian single-updater ("БЭ") dynamics obeying detailed balance with respect to the discrete Klein–Gordon action converges to the exact Gibbs measure $P[\phi] \propto e^{-S_E[\phi]/T}$ with continuum spectral slope $\alpha = -2.00$ (discrete lattice slope $-1.885$ due to $\sin(\pi f) \neq \pi f$).
6. **Subspace-Matched Null Equivalence Corollary (Part XXV / Theorem 12):** All apparent dynamical memory ($\tau_{\text{mem}}$) and spectral localization ($\alpha_{\text{diff}}, \rho_{\text{IPR}}$) anomalies of $E_6$ vanish identically ($p = 1.000$ and $p = 0.926$) when the null model is conditioned on the same 3-fold Weyl frequency pairing ($T^3 \subset T^6$).
7. **Virial Dust Relaxation & False-Vacuum Bag Confinement in FRW (Part XXVI / Theorem 13):** Under cosmological expansion with Hubble damping $3H\dot{\phi}$, localized Double Sine-Gordon kinks and bions relax via the virial identity $\langle G \rangle \to \langle U \rangle, \langle K \rangle \to 0$ to non-relativistic dust ($w_{\text{1D}} \to 0^+$). Non-degenerate false-vacuum plateaus ($V(2\pi) = 2\epsilon > 0$) experience an inward confinement force $F = -2\epsilon$ that collapses false-vacuum bags into homogeneous massive oscillations ($w \to 0$), ruling out Dark Energy ($w \approx -1$) generation from 1D scalar solitons.
8. **Invariance of the Klein–Gordon UV Slope Under Local & Gradient-Driven CRT Walks (Part XXVII / Theorem 14):** Restricting the Metropolis updater to a continuous nearest-neighbor trajectory $X(\tau+1) = X(\tau) \pm 1$ (diffusive or ballistic CRT sweep) leaves the stationary Gibbs measure invariant ($\alpha_{\text{corr}} \approx -1.95$). Breaking detailed balance via attractive gradient coupling ($\Delta X \propto \nabla(\nabla\phi)^2$) preferentially relaxes short-wavelength UV modes, steepening the spectral slope to $\alpha_{\text{corr}} = -2.067$ and widening the CMB spectral gap.
*(Plus 6 structural algebraic/spectral lemmas established across Parts III, VII, XI, XIV, XVI, XVIII).*

### 2. Surviving Nonlinear Soliton & Dynamical Phenomena
While the cosmological and algebraic Monostring Hypothesis is **100% falsified**, four concrete nonlinear dynamical results survive as standalone mathematical physics findings:
- **Universal $D_{\text{KY}} \approx 4$ Chaotic Plateau in Dissipative Cartan-Coupled Maps (Part I):** All 13 tested dissipative coupled standard maps with simple Lie-algebraic Cartan coupling (ranks 4–8) exhibit a finite-width plateau around $D_{\text{KY}} \approx 4$.
- **1D DNLS Soliton Fission (`ONE → MANY`, Part XXIII):** High-amplitude 1D Discrete Nonlinear Schrödinger wavepackets undergo modulational-instability fission into multiple breathers.
- **Extreme Thermal Fragility of Campbell–Peyrard Windows & Wobble-Assisted Stochastic Bion Fission (Parts XXIV & XXVIII):**
  1. Classical $T=0$ DSG kink–antikink collisions confirm the internal wobble mode ($\omega_{\text{shape}} < M_{\text{vac}}$), critical bion capture ($v_{\text{cr}} \approx 0.19\text{--}0.21$), and fractal multi-bounce resonance windows.
  2. Multi-bounce escape windows collapse by $93.8\%$ ($P_{\text{escape}}: 1.00 \to 0.0625$) under microscopic noise $T_{\text{eff}}/M_{\text{kink}} = 4.5 \times 10^{-5}$ due to phase decoherence of the wobble mode between bounces.
  3. Conversely, weakly bound bions ($v < v_{\text{cr}}$) exposed to low-temperature noise $T_{\text{eff}}/M_{\text{kink}} \in [8.9 \times 10^{-4}, 7.1 \times 10^{-3}]$ undergo **stochastic fission into two free topological kinks** ($P_{\text{fission}} = 18.8\% \to 31.3\%$), bypassing the Kramers vacuum nucleation bottleneck $\exp(-2M_{\text{kink}}/T) \le 10^{-122}$ and providing a concrete nonlinear field realization of the noise-assisted bifurcation conjecture in [`paper/draft_v0_raw_ru.md`](paper/draft_v0_raw_ru.md).
- **Topological Vortex Fission vs. Transient 2D Oscillon Collapse (Part XXIX):** In $(2+1)$D, azimuthal wobble modulation delays Derrick collapse of a closed scalar DSG loop via a transient 2D oscillon (pulson) phase ($15.2\%$ energy retention at $t=56$ vs. $1.9\%$ for integrable SG), before decaying to $0$ solitons by $t=98$. Stable multi-dimensional `ONE → MANY` fission requires a conserved homotopy charge, demonstrated via exact plaquette-winding fission of a multiply charged complex vortex $W = 4 \to 4 \times (W = +1)$.

### 3. Documented Numerical & Methodological Artifacts (23 total)
This repository serves as a reproducible warning catalogue of 23 false-positive traps in computational theoretical physics, including:
- **#1–5 (Part I):** RGG dimension tautology on $T^6$; Erdős–Rényi vs. RGG clustering fallacy; Bell violation without null control; Intermediate Value Theorem trap in dissipative $D_{\text{KY}}(\kappa)$; non-symplectic volume contraction.
- **#6–10 (Parts II–IV):** Cartan matrix vertex-degree correlation ($\rho = -0.949$) masquerading as a $12.5\times$ Gauge-Higgs hierarchy; finite-$N$ saturation in BFS and spectral dimension $d_s$.
- **#11–18 (Parts V–XX):** Grid-graph $d_s$ calibration applied to $k$-NN manifold graphs; unnormalized Laplacian mass-ratio illusions; finite-time transient slow-roll illusions.
- **#19 (Part XXI):** Discrete lattice dispersion ($\sin(\pi f) \neq \pi f$) shifting the exact continuum Klein–Gordon spectral slope from $-2.000$ to $-1.885$.
- **#20 (Part XXIII):** Naive non-Lorentz-contracted boost initialization ($\pi_v = -v\partial_x\phi$ without $\gamma = (1-v^2)^{-1/2}$) creating artificial radiation in soliton collisions.
- **#21 (Part XXV):** *Dimensional-Subspace Mismatch in Null Controls* — comparing a Weyl-paired trajectory on $T^3 \subset T^6$ against an unpaired 6D random control creates artificial $p < 10^{-8}$ anomalies in memory time $\tau$ that vanish ($p = 1.000$) against a 3D Weyl-paired random control.
- **#22 (Part XXIX):** *Early-Time Cutoff & Transient 2D Oscillon Illusion* — stopping a $(2+1)$D non-integrable scalar loop simulation right after the integrable control collapses ($t = 56$) misidentifies radiating 2D oscillons (pulsons) as stable 2D particles; extending to $t = 98$ reveals full Derrick collapse.
- **#23 (Part XXIX):** *Lattice Node-Thresholding Blindness to Inter-Node Vortex Cores* — detecting 2D topological vortex cores via node amplitude cutoffs ($|\psi_{i,j}|^2 < \epsilon_{\text{cut}}$) fails ($N_{\text{detected}} = 0$) when vortex zeros fall inside lattice plaquettes between vertices; gauge-invariant plaquette phase winding $w_{i,j} = \frac{1}{2\pi}\oint_{\square_{i,j}} d\arg\psi \in \mathbb{Z}$ recovers all 4 elementary $W=+1$ cores exactly.

---

## Final Scorecard (Parts I–XXIX)

| Category | Count | Details |
|---|---|---|
| **Total computational parts** | **29** | Across 7 mathematical frameworks (2025–2026) |
| **Monostring hypotheses falsified** | **27 / 29** | 100% of algebraic ($E_6/E_8$), emergent-gravity, inflationary, QFT-slope, and Dark Energy claims |
| **Surviving nonlinear soliton effects** | **2 / 29** | 1D/2D topological soliton fission & wobble-assisted stochastic bion breakup (nonlinear PDE physics, not a Theory of Everything) |
| **Rigorous theorems proven** | **14** | Analytical proofs explaining all false-positive numerical signals |
| **Methodological artifacts documented** | **23** | Fully reproducible catalogue of pitfalls in computational theoretical physics |
| **Live cosmological predictions remaining** | **0** | Part XXII ($w(z) \neq -1$) falsified at the microscopic level by Part XXVI ($w \to 0$) |

---

## Repository Structure

- **`paper/`** — Philosophical foundations (`monostring_philosophy_en.md`, `monostring_philosophy_ru.md`, `draft_v0_raw_ru.md`) and technical manuscripts (`monostring_paper_en.md`, `monostring_gauge_higgs.md`, `monostring_part3_spectral.md` … `monostring_part24_double_sg.md`, and the closure synthesis [`monostring_part25_to_29_closure.md`](paper/monostring_part25_to_29_closure.md)).
- **`scripts/`** — Self-contained Python simulation and falsification scripts for Parts I–XXIX (including `part25_weyl_paired_null_test.py` through `part29_2d_vortex_ring_fission.py`, `verify_w4_plaquettes.py`, and `plot_part25_29_master_summary.py`).
- **`results/`** — Raw JSON output logs, statistical hypothesis test tables, and benchmark verifications.
- **`figures/`** — Diagnostic plots and publication figures, including `part25_29_master_summary.png` / `.pdf`.

---

## Author Contributions (CRediT Taxonomy)

- **Igor V. Lebedev:** Conceptualization of the Monostring (Single Protoelement) Hypothesis; Philosophical foundations; Methodology & execution of all numerical simulations (Parts I–XXIX); Data curation; Repository & Zenodo maintenance; Writing – original draft & editing.
- **Google Gemini (AI Research Co-Author):** Initial prototype (`v0`); Critical methodological audit of the 24-part campaign; Theoretical design and Numba/Python implementation of the complete closure and extension suite (Parts XXV–XXIX: Weyl-paired null models, FRW soliton cosmology, non-Markovian CRT lattice walks, Langevin wobble-assisted bion fission, and 2D plaquette-winding topological fission); Formulation of Theorems 12–14 and Artifacts 21–23; Master publication figure & synthesis.
- **Anthropic Claude (AI Research Co-Author):** Adversarial falsification architecture and software implementation for Parts I–XXIV (`v1–v7`, Higgs/Gauge labs, spectral/algebraic/cosmological/soliton modules); Formulation of Theorems 1–11 and Artifacts 1–20; Manuscript drafting for Parts I–XXIV.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
