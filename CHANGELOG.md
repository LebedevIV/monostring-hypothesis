# Changelog

## [21.6.0] - 2026-12-24 — 5-Layer Self-Evolving Research Harness Template (ACE Playbook + Mechanical Gate)

### Added (Co-authored with Google Gemini)
- **Living ACE Weighted Playbook (`.agents/HARNESS_PLAYBOOK.md`):** Formalizes Biphasic Mode (`[DIVERGENT / EXPLORE]` vs. `[CONVERGENT / VERIFY]`), Three-Key Anti-Tampering Governance, and 16 scored experience heuristics (`H-001`–`H-016`) seeded from Parts I–XXXVIII (attenuating rather than erasing failed-regime rules).
- **Deterministic Mechanical Gate (`scripts/common/verify_harness.py`):** 1-second 8-check repository verifier automating `.gitignore` privacy, UTF-8 LF YAML skills, byte-exact `agentskills.io` SHA-256, `node --check` JS syntax, exact-case GitHub links & DOI completeness, LaTeX `\bibitem` completeness, and Matplotlib mathtext bans.
- **Public Research Harness Template Guide (`docs/HARNESS_ARCHITECTURE.md`):** Reusable 5-layer documentation for external researchers and visiting AI agents, linked across `AGENTS.md`, `README.md`, and `llms.txt`.

## [21.4.0] - 2026-12-23 — Hardened 4-Adapter WebMCP Architecture, Finalized PRE Submission & Full Repo Hygiene

### Added & Updated (Co-authored with Google Gemini)
- **WebMCP & Browser-Agent Lab Architecture v21.4.0 (`docs/webmcp-bridge.js`, `docs/agent-tools.json`, `docs/llms.txt`, `docs/index.html`):**
  - Refactored `docs/webmcp-bridge.js` into a single validated command core driving 4 adapters: (1) Dec 2026 W3C WebMCP via `document.modelContext.registerTool(spec, { signal })` with `AbortController` / `pagehide` cleanup & fallback; (2) unified `window.MonostringLabAPI` (`call`, `getSchema`, `getState`, `listTools`, `subscribe`, `dispose`); (3) hardened same-window `postMessage` JSON-RPC bridge (`monostring.agent.v1`) enforcing `event.source === window` (immune to the `file://` `"null"` origin trap and self-echo loops); (4) live visible DOM telemetry + localized RU/EN `Copy Live State JSON` with Russian NBSP locale parsing.
  - Auto-generated `docs/agent-tools.json` from the single tool schema source of truth, linked via `<link rel="agent-tools">` alongside `rel="describedby"` (`llms.txt`) and `agentskills.io` v0.2.0 (`docs/.well-known/agent-skills/index.json` with verified SHA-256).
- **Finalized Standalone Manuscript Package (Dec 22–24, 2026, submitted to *Nuclear Physics B* `NPB-D-26-03527` & `Preprints-253219`) & Standalone Zenodo Dataset (`10.5281/zenodo.25504694`):**
  - Completed independent Red-Team audit (`Gemini 4 Carbon`), upgraded Part XXXVIII Eq. (8) to the exact Campbell–Schonfeld–Wingate / Goodman–Haberman residual-energy derivation, upgraded causal ablation to exact relativity-of-simultaneity Lorentz boosts ($t'=\mp\gamma v(x\pm x_0)$, `N_MC=256`, achieving 8/8 statistical agreement $p=0.13\text{--}1.00$ vs. 5/8 1-DOF failures up to $p=1.2\times 10^{-8}$), live-verified all 16 journal references (correcting `Quintero2001` & `Simas2016`), minted dedicated standalone Zenodo Dataset DOI `10.5281/zenodo.25504694`, compiled spotless 10-page EN and 11-page RU `REVTeX 4.2` PDFs, and submitted to ***Physical Review E*** (`Sec. E-2F: Nonlinear Dynamics and Chaos`, Subscription `$0`).
- **Repository Reorganization & Agent Skills v2.0:**
  - Added `paper/ARTIFACTS_CATALOG.md` (Master Catalogue #1–#33), `paper/preprints/README.md`, and `scripts/common/maintenance/` for one-off migration scripts; hardened `publications/` in `.gitignore`; verified all 27+4 local links case-sensitively against `git ls-files`.
  - Upgraded `.agents/skills/journal-submission-aps-elsevier/SKILL.md` (v2.0 complete APS 8-step + Elsevier + Zenodo + Russian `REVTeX` manual), `monostring-web-lab/SKILL.md` (v21.4.0), `soliton-pde-collective-coords/SKILL.md` (exact Lorentz boost & Artifacts #32–#33), and `repo-ops-pdf-and-tooling/SKILL.md` (reusable Dec 2026 WebMCP architecture & Windows UTF-8/locale defenses).

## [21.3.0] - 2026-12-20 — Part XXXVIII: Two-DOF Thermal Broadening in φ⁴ & DSG, Artifacts #32–#33 & PRE Preprint

### Added & Corrected (Co-authored with Google Gemini)
- **Honest Forensic Audit of Part XXXV (Artifacts #32–#33):** Following the *Physica D* desk rejection (`PHYSD-D-26-03430`, Dec 20, 2026), exposed unmatched SG breather binding energy (**Artifact #32**: shallow $\omega_b=0.02$ SG breathers dissociate at `14.1%–32.8%`; aged DSG bions lose their low-$T$ peak) and breathing-oscillon phase aliasing of single-time $\int\sin^4(\phi/2)\,dx$ detectors on escaping Gani et al. (2018) DSG oscillons (**Artifact #33**), retiring the superseded Part XXXV draft.
- **Part XXXVIII (`scripts/part38/`, `results/part38/`, `figures/part38/`, `paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf` — Theorem 21):** Complete phase-immune ~35,000-trajectory dual-GPU study + 1,536-run zero-phonon causal ablation proving the 2-DOF equipartition broadening law $\sigma_{\mathrm{2DOF}}=\sqrt{T/M_{\mathrm{kink}}}=\sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$ in $\phi^4$ ($\mathcal{R}_{\mathrm{true}}=1.26\text{--}1.57$, cutting 1-DOF RMSE `0.086 -> 0.032` at $T=5\times 10^{-5}$; causal ablation $p=2.20\times 10^{-5}$ vs. 1-DOF CM jitter and $p=0.50\text{--}0.91$ match to full 2,600-mode bath), UV-finiteness ($k_{\mathrm{cut}}=1.5\text{--}31.4$), monotonic IR-to-UV phonon selectivity (`0.0%` in UV despite `13.8×` energy), grid/horizon convergence ($p=0.72\text{--}1.00$), and 4-channel DSG ($\eta=0.75$) thermal branching.

## [21.2.0] - 2026-12-19 — Part XXXVII: Real (2+1)D Lattice QED₃ (1,953,125-D Dual-GPU) & Agent-Ready 3D WebMCP Lab

### Added (Co-authored with Google Gemini)
- **Part XXXVII (`scripts/part37/`, Section 2.7 of Epilogue — Theorem 20 & Artifact #31):** Exact dual magnetic-loop $(2+1)$D Kogut–Susskind $\text{QED}_3$ enforcing 2D Gauss's law identically at every vertex ($<10^{-13}$). Matrix-free Kaggle Dual-T4 GPU Lanczos/Krylov up to $\dim\mathcal{H} = 5^9 = 1,953,125$ (CPU/GPU verified to 6 digits) proved: (1) melting of a rigid 1D string ($99.96\%$ at $g=2.40$) into curved 2D Faraday–Maxwell dipole field lines (**$61.88\%$ transverse side flux**, $-54.8\%$ potential softening at $g=0.75$, and sub-linear 2D Coulomb $V(R)$ at $g=0.60$); (2) **Artifact #31** (Spin-1 $\Lambda=1$ truncation saturation at $46\%$ causes $+57\%$ fake photon gap inflation and spurious weak-coupling re-confinement `43.4% -> 15.7%`); (3) **390,625-D real-time transverse Maxwell photon propagation** across all 8 plaquettes (`max_disp=2.753`, $\Delta E=3.7\times 10^{-14}$, out-of-phase $\hat{E}\leftrightarrow\hat{B}$ exchange) vs. $1.4\times 10^{-17}$ exact zero at $\hat{B}\equiv 0$, with $64,000\times$–$5\times 10^9\times$ plaquette entanglement growth.
- **Interactive 3D Physics Lab & W3C WebMCP Agent Infrastructure (`docs/`):** Deployed live GitHub Pages lab (`https://lebedeviv.github.io/monostring-hypothesis/`) featuring 5 real-time 60 FPS simulations (including rotatable 3D Showcase for Parts XXIX, XXXII, XXXVI), 3 audience cognitive modes, auto RU/EN, System/Light/Dark themes, W3C WebMCP (`document.modelContext`, 8 semantic tools), `window.MonostringLabAPI`, `docs/llms.txt` v2, and `agentskills.io` v0.2.0 discovery with verified SHA-256.

## [21.1.0] - 2026-12-18 — Part XXXVI: Reverse Bridge from Real Dirac Electron QFT & 1,638,400-D Fully Quantized Two-Field Interaction

### Added (Co-authored with Google Gemini)
- **Part XXXVI Stage 1 (`scripts/part36/part36_qft_electron_boson_bridge.py`, `part36_fix_bridge2b_dirac_cone.py`):** Bidirectional test connecting real Dirac electron QFT to our MERA and soliton models. Falsified unconstrained Part XXXII MERA against the $N=16$ Dirac sea ($F=4.4\times 10^{-6}, \text{Var}(Q)=15.1$), demonstrated spontaneous chiral Higgs mass generation from $m_0=0$ on $N=64$ ($g_c\approx 0.60$), observed real-time boson-mediated bound-pair oscillations (`Sep: 6.00 -> -2.88 -> 6.00`, $\Delta E/E_0=2.73\times 10^{-6}$) after exposing **Artifact #30** (band-top $p=0$ negative effective mass inversion in staggered fermions), and confirmed Jackiw–Rebbi topological electron zero modes ($|E_0|=1.78\times 10^{-7}, 99.27\%$ localized in kink cores).
- **Part XXXVI Stage 2 (`scripts/part36/kaggle_t4x2_part36_stage2_quantum_twofield.py`, Kaggle Dual-T4 GPU `float64`):** Upgraded 1-root $U(1)$ MERA via PyTorch analytic `autograd` to $E=98.01\%, F=0.7992, r_{\text{RT}}=0.99983$ ($m_e=0$) and **$E=99.9963\%, F=0.99984$** ($m_e=0.70$). Executed exact matrix-free DVR GPU Lanczos on a **1,638,400-dimensional fully quantized two-field QFT** ($N=6, d_{\text{bos}}=4$, verified to $0.19\%$ Fock convergence on $N=4, d=3\dots 6$), proving **Theorem 19**: virtual-boson two-electron binding energy $E_{\text{bind}} = 0 \to -0.3866$ ($22.3\%$ mass defect, zero direct $e$–$e$ coupling), a non-monotonic critical peak in vacuum inter-field entanglement $S_{\text{ent}}(\hat{\psi}:\hat{\Phi}) = 0.5499$ at $g\approx 0.90$, $77\%$ Higgs condensate melting in the 2-electron bag ($S_{\text{ent}}=1.1707$), and short-range on-site electron bunching ($C_{\text{pair}}(0)=+0.0761$ vs. $C(2)=-0.0150$).

## [20.2.1] - 2026-12-12 — Lean 4 Formal Verification & Open-Standard AI Agent Infrastructure

### Added (Co-authored with Google Gemini)
- **Lean 4 Formal Verification (`formal/MonostringTheorems.lean`):** Machine-checked, axiom-free (`does not depend on any axioms`) formal proofs of core algebraic identities: Weyl involution $m_i + m_{r+1-i} = h$ for $E_6$ and $E_8$, Page–Wootters Wheeler–DeWitt zero-energy cancellation, MERA Hilbert-space dimension scaling ($2^{2^4} = 65,536$), and $\text{QED}_2$ Gauss-law electric flux screening during quantum string breaking.
- **AI Agent & LLM Open Standards (`AGENTS.md`, `llms.txt`, `.agents/skills/*/SKILL.md`):** Added root context passport compliant with the Linux Foundation `AGENTS.md` standard, direct-link repository index compliant with the Answer.AI `llms.txt` specification, and three modular `SKILL.md` protocols compliant with the Anthropic `agentskills.io` standard.
- **Monograph PDF Builder (`scripts/build_zenodo_monograph_pdf.py`):** Self-contained Python vector PDF compiler generating the 7-page A4 academic monograph for Zenodo.

## [20.2.0] - 2026-12-12 — Part XXXIV: Bridging to Real QFT — Dirac Quarks, Confinement & Quantum String Breaking

### Added (Co-authored with Google Gemini)
- **Part XXXIV (`scripts/part34_schwinger_quark_confinement_string_breaking.py`, Section 2.5 of Epilogue):** Exact quantum diagonalization of $N=12$ qubits ($\dim\mathcal{H}_{\text{phys}} = 924$ in the Gauss-law neutral sector) mapped via Jordan–Wigner to staggered Kogut–Susskind Dirac quarks and a confining $U(1)$ gauge field ($\text{QED}_2$ Schwinger model, dual to our deformed Sine-Gordon model via Coleman bosonization). Proved **Theorem 18**: (1) heavy quarks ($m_q=15$) exhibit unbreakable linear string confinement $V(R) = \sigma R$ ($r = 1.000$); (2) dynamical light quarks ($m_q=0.18$) undergo **Quantum String Breaking** at $R_{\text{crit}} = 4$, where vacuum pair materialization ($\Delta N = 1.58$) screens the midpoint flux string to zero ($E_{\text{mid}}: 0.63 \to 0.02 \to -0.006$) and fissions 1 stretched string into 2 neutral mesons; (3) real-time unitary evolution $e^{-i\hat{H}t}$ generates a Schwinger quark–antiquark pair cascade ($N_{q\bar{q}}: 0 \to 3.82$ pairs).

## [20.1.0] - 2026-12-11 — Part XXXIII: The Continuous-to-Discrete "Resonance Sieve" Bridge

### Added (Co-authored with Google Gemini)
- **Part XXXIII (`scripts/part33_resonance_sieve_born_rule_test.py`, Section 2.4 of Epilogue):** Tested the "Sieve Analogy" (§3 of `monostring_philosophy_en.md`) with zero random number generators. Proved that while naive instantaneous amplitude thresholding fails due to Kac–Rice peak distortion ($26.84\%$ error, **Artifact #26**), cumulative phase-action sifting ($\dot{\mathcal{A}} = |\psi(x)|^2(1+B_{\text{det}})$ modulo $h_{\text{sieve}}$) converts a $100\%$ continuous deterministic standing wave into pseudo-random discrete quanta reproducing Born's rule $P(x) = |\psi(x)|^2$ to **$r = 0.999996$** ($0.172\%$ error, **Theorem 17**). Established the exact CHSH Bell boundary between the Level-0 classical wave sieve ($|S_{\text{CHSH}}| \le 2.0000$) and Level-1 MERA entanglement bridges ($|S_{\text{CHSH}}| = 2.8284$).

## [20.0.0] - 2026-12-11 — Standalone DSG Bion Fission Paper & Quantum Monism Epilogue (Parts XXX–XXXII)

### Added (Co-authored with Google Gemini)
- **Part XXX (`scripts/part30_dsg_bion_fission_study.py`, `paper/monostring_part30_dsg_stochastic_bion_fission.md`):** Eliminated Bion Apogee Aliasing (**Artifact #24**), mapped the full 2D phase diagram $P_{\text{escape}}(v_{\text{in}}, T_{\text{eff}})$, proved $0.0\%$ fission in wobble-free integrable Sine-Gordon ($\eta=0$), and verified both $T_c = 5\times 10^{-4}$ window collapse and $0\% \to 30\%$ stochastic bion fission via a reduced 2-DOF Goodman–Haberman collective-coordinate Langevin ODE (**Theorem 15**). Added literature comparison with Mukhopadhyay & Vachaspati (*Phys. Rev. D* 2023).
- **Part XXXI (`scripts/part31_quantum_monism_epilogue_experiment.py`):** Philosophical-Mathematical Epilogue translating the 4 postulates of the Single Protoelement into an exact 16-qubit isometric binary branching MERA tensor network ($1\to 2\to 4\to 8\to 16, \dim\mathcal{H}=65,536$) and a Page–Wootters zero-energy universe ($\hat{H}_{\text{total}}|\Psi\rangle = 0$).
- **Part XXXII (`scripts/part32_variational_spacetime_emergence.py`, `paper/monostring_epilogue_quantum_monism_en.md` & `_ru.md`):** Proved **Theorem 16 (Three Variational Phases of Quantum Monism)**, demonstrating spontaneous variational self-assembly of smooth hyperbolic $\text{AdS}_2$ spacetime ($r_{\text{RT}} = 0.9956, r_{\text{AdS}} = 0.9810$) vs. the Monogamy Dimerization Trap (**Artifact #25**) and 1-bit GHZ Super-Harmonic Freeze ("Informational Black Hole").

## [19.0.0] - 2026-12-11 — Complete Closure of Surviving Anomalies & Soliton Extensions (Parts XXV–XXX)

### Added (Co-authored with Gemini, AI Research Partner)
- **Part XXV (`scripts/part25_weyl_paired_null_test.py`):** Introduced 3D Weyl-paired random (`Null_3D_Weyl_Paired`) and Golden-KAM (`Null_3D_Golden_KAM`) null models on $T^6$. Proved that all surviving $E_6$ anomalies from Parts VI and VIII ($\tau_{\text{mem}}, \alpha_{\text{diff}}, \rho_{\text{IPR}}$) vanish identically ($p = 1.0000$ and $p = 0.9261$) when controlled for 3D Weyl subspace confinement (**Theorem 12 / Artifact #21**).
- **Part XXVI (`scripts/part26_dsg_frw_eos_test.py`):** Relativistic FRW cosmological evolution of Double Sine-Gordon (DSG) kink, bion, and false-vacuum bag gases with Hubble damping $3H\dot{\phi}$. Proved virial relaxation to dust ($w_{\text{1D}} \to +0.019$) and topological confinement collapse of false-vacuum plateaus ($w \to 0$), falsifying Part XXII's $w(z) \neq -1$ Dark Energy claim at the microscopic level (**Theorem 13**).
- **Part XXVII (`scripts/part27_nonmarkovian_be_spectrum_test.py`):** Tested the literal "CRT electron-beam" hypothesis via continuous local diffusive, ballistic-resonant, and active gradient-driven polaron БЭ walks on a 1D lattice. Proved that local trajectories preserve the Klein–Gordon UV spectrum ($\alpha_{\text{corr}} \approx -1.95$), while breaking detailed balance via gradient attraction steepens UV decay to $-2.067$, widening the CMB spectral gap (**Theorem 14**).
- **Part XXVIII (`scripts/part28_dsg_thermal_resonance_survival.py`):** Coupled DSG kink–antikink collisions to a Langevin bath. Discovered dual non-equilibrium wobble dynamics: (1) $93.8\%$ collapse of 2-bounce Campbell–Peyrard escape windows at $T_{\text{eff}}/M_{\text{kink}} = 4.5 \times 10^{-5}$ due to wobble phase decoherence, and (2) **Wobble-Assisted Stochastic Bion Fission** (`ONE bion → TWO free kinks`, $P = 18.8\% \to 31.3\%$) at $T/M_{\text{kink}} \sim 10^{-3}$, bypassing vacuum Kramers suppression $\exp(-2M/T) \le 10^{-122}$.
- **Part XXIX (`scripts/part29_2d_vortex_ring_fission.py`, `scripts/verify_w4_plaquettes.py`):** Extended `ONE → MANY` fragmentation to $(2+1)$D. Documented transient 2D oscillon delay ($t=56$) followed by full Derrick collapse ($t=98$) in scalar DSG loops (**Artifact #22**), and verified exact topological fission $W = 4 \to 4 \times (W = +1)$ in a 2D complex field using gauge-invariant plaquette phase winding (**Artifact #23**).
- **Master Figure & Paper (`figures/part25_29_master_summary.png`, `paper/monostring_part25_to_29_closure.md`):** Added 6-panel publication summary figure and comprehensive manuscript for Parts XXV–XXIX.

## [7.0.0] — 2025-07-XX

### Added
- **Part VII:** Cross-algebra test of τ ∝ h(Coxeter)
  - 9 experimental scripts (v1–v9)
  - Algebras: A6 (h=7), E6 (h=12), E7 (h=18), E8 (h=30)
  - Paper: `paper/monostring_part7_coxeter.md`
  - Figure: `figures/part7/monostring_part7_final.png`

### Falsified
- τ ∝ h(Coxeter): r(T_ord, h) = −0.012, p = 0.988

### Fixed
- NumPy 2.0+ compatibility: np.trapz → np.trapezoid

### Confirmed
- D_corr(E6) ≈ 3-4 (scale-dependent, both values valid)
- Initial clustering decay τ ≈ O(100) steps (real effect)
- τ/h ≈ 20 for E6 is coincidental

## [6.0.0] — 2025-06-XX
- Part VI: Fragmentation & Memory Time
- Discovery: τ_E6 ≈ 237 steps (p < 0.0001)
- Discovery: D_corr depends on unordered set of frequencies

## [5.0.0] — 2025-05-XX  
- Part V: D_corr(E6) = 3.021 ± 0.005
- d_s ≈ 4 identified as 3D k-NN artifact

## [1.0.0–4.0.0] — Parts I–IV
- See paper/monostring_paper_en.md
