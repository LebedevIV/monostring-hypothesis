---
name: mosaic-theory-consistency-protocol
description: Enforces a disciplined 6-rule theoretical-physics synthesis protocol—inspired by frontier AI-assisted physics workflows (arXiv:2612.30255 / GPT-Ada, Hamiltonian lattice QFT) and 38 parts of Popperian falsification—to advance step-by-step into unknown territory while keeping every link strictly consistent, mechanically verified, and free of hidden interface contradictions. Use whenever designing a new theoretical bridge, extending a multi-part physics chain, or auditing cross-part consistency.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "21.5.0"
---

# Mosaic Theory Consistency Protocol (Ada / Popperian Step-by-Step Synthesis)

> **Core Loop:** *Propose candidate link → Bound by hand → Perturb across 4 axes → Check cross-link interfaces → Verify mechanically on 2 engines (+ Lean 4) → Cold Red-Team audit by a second model.*

Never build Link $N+1$ on top of an unverified or handwaved Link $N$. Every piece of the theoretical mosaic must survive independently AND lock cleanly into its neighbors without hidden symmetry, dimensionality, or sign contradictions.

---

## 1. The Six Mandatory Rules of Consistent Exploration

### Rule 1 — Explicit Assumption Ledger (Per-Link Contract)
Every new Part, theorem, or theoretical bridge MUST declare three explicit lists before any claim is accepted:
1. **Assumed Inputs / Regime:** Exact Hamiltonian, dimensionality, boundary conditions, symmetries, continuum/EFT regime, and truncation cutoffs ($\Delta x, \Lambda, d_{\text{bos}}, k_{\text{cut}}$).
2. **Exact Verified Claim:** Strictly scoped to what the equations and data actually prove (never extrapolate $(1+1)$D or $(2+1)$D toy models into $(3+1)$D Standard Model claims).
3. **Explicit Non-Claims:** State clearly what is *not* proved (e.g., *"Lean 4 certifies the exact algebraic identity, not physical 4D existence"*; *"classical Gibbs equipartition is tested, not quantum Bose–Einstein statistics"*).

### Rule 2 — By-Hand Analytical Estimate FIRST, Heavy Numerics SECOND
Never trust a GPU/CPU black-box number until you derive a simple back-of-the-envelope analytical scaling law, conservation bound, or equipartition expectation value:
- Compare simulation output against the by-hand estimate **before** celebrating.
- Treat any factor-of-$\sqrt{2}$ or factor-of-$2$ discrepancy as a high-priority diagnostic clue (e.g., missing CM reduced-mass factor $T/(2M)$ vs. $T/M$, or a second active thermal degree of freedom such as the Pöschl–Teller shape mode).
- If a simulation cannot pass its exact analytical limiting case ($g=0$, $\hat{B}=0$, $\eta=0$, $T=0$) to machine or statistical precision, STOP and debug the code before proceeding.

### Rule 3 — Four-Axis Stability & Irrelevant-Operator Audit
To ensure a signal is a real physical law rather than a fine-tuned numerical coincidence or detector artifact, test every candidate link across **four orthogonal perturbations**:
1. **UV / Discretization Axis:** Halve lattice spacing ($\Delta x \to \Delta x/2$), raise UV cutoff ($k_{\text{cut}}$), or increase local Hilbert truncation ($\Lambda \to \Lambda+1$, $d_{\text{bos}} \to d_{\text{bos}}+2$) while auditing boundary occupation $P_{\text{bound}}$ (prevents Artifact #31).
2. **IR / Horizon Axis:** Double domain size $L$ and integration horizon $t_{\max}$ (catches reflection echoes and single-time breathing phase aliasing like Artifact #33).
3. **Operator / Model Perturbation Axis:** Perturb the Hamiltonian with small irrelevant operators or test a second independent model in the same universality class (e.g., $\phi^4$ alongside DSG) to confirm robustness.
4. **Matched-Subspace & Matched-Energy Null Control:** Always construct a null control matching exact effective manifold dimension (e.g., 3D Weyl-paired null, Artifact #21), exact binding energy (shallow SG breather $\omega_b=0.02$, Artifact #32), and exact causal mechanism (zero-phonon causal ablation).

### Rule 4 — Global Interface Compatibility Check (Stitching Link $A \to$ Link $B$)
Before claiming that Part $A$ connects to Part $B$ in a unified physical genesis, audit **four hard interface invariants**:
1. **Symmetry Compatibility:** Does Link $A$ preserve the exact symmetries required by Link $B$? *(Example: blind MERA violated $U(1)$ charge conservation $\text{Var}(Q)=15.1$ and failed on the Dirac sea $F=4.4\times 10^{-6}$; enforcing $U(1)$ neutral pair-doubling immediately bridged them to $F=0.99984$.)*
2. **Dimensionality & Degree-of-Freedom Compatibility:** Does Link $A$'s spatial dimension support Link $B$'s excitations? *(Example: $d-2 \le 0$ forbids transverse photons in $(1+1)$D, requiring $(2+1)$D plaquettes in Part XXXVII.)*
3. **Sign, Dispersion & Frame Compatibility:** Do effective masses, canonical commutators, and Lorentz boosts match across modules? *(Example: band-top $p=0$ negative mass #30; exact relativity-of-simultaneity slice $t' = \mp\gamma v(x\pm x_0)$ eliminating $87\times$ spurious momentum kick.)*
4. **The No-Handwaving Rupture Rule:** If Link $A$ mathematically contradicts Link $B$, **NEVER** bridge the gap with rhetorical metaphors. Mark Link $A$ as `🔴 Falsified` or `⚠️ Symmetry-Constrained`, record the artifact in `paper/ARTIFACTS_CATALOG.md`, and construct a clean replacement.

### Rule 5 — Dual-Engine Mechanical Verification
Verify every cornerstone result by at least **two independent computational or formal tracks**:
- Cross-check GPU solvers (PyTorch CUDA FP64) against independent CPU solvers (SciPy sparse CSR, Numba `@njit`, Peschel correlation matrices, or exact diagonalization) to $10^{-6}$–$10^{-12}$.
- Formalize exact discrete/algebraic invariants (involution pairings, zero-energy cancellations, Hilbert-space dimensions, Gauss-law flux screening) in axiom-free **Lean 4** (`#print axioms` $\to$ `does not depend on any axioms`).

### Rule 6 — Cold Multi-Model Red-Team Audit (Dual-AI Team Protocol)
Before locking a link into the repository or submitting a manuscript:
1. Give an **independent second model** (e.g., Carbon auditing Neon, or vice versa) **ONLY** the standalone math/PDF and core `.py` scripts—with **zero** philosophical backstory or emotional framing—instructed to act as a hostile referee hunting for factors of 2, sign errors, discretization mismatches, reference paraphrases, and submission optics traps.
2. **Mechanically Verify the Auditor's Claims Too:** Never blindly accept a Red-Team critique either—write a 2-second `float64` audit script to test every disputed claim directly (keeping real catches like exact $t'$ simultaneity boosts and rejecting false alarms like misread ratios).

---

## 2. Mandatory Link Contract Template (Fill Before Closing Any New Part)

```text
LINK CONTRACT — Part [N]: [Short Title]
- Epistemic Status: [🟣 Hypothesis | 🔴 Falsified | 🟡 Mathematical Model | 🟢 Verified Physics]
- Assumed Axioms / Regime: [...]
- By-Hand Estimate vs. Computed Value: [...]
- 4-Axis Audit: [UV/Cutoff: PASS] | [IR/Horizon: PASS] | [Model/Op: PASS] | [Matched Null: PASS]
- Interface Check vs. Previous Parts: [Symmetries OK | Dimension OK | Signs/Frames OK]
- Dual-Engine / Lean 4 Check: [Engine 1 vs Engine 2 agreement / Lean 4 theorem]
- Cold Red-Team Audit Summary: [Issues caught & mechanically verified]
- Explicit Non-Claims (What Is NOT Proved): [...]
```

## 3. Epistemic Honesty Stamps (Mandatory in Papers, Storyboards & Web Labs)
Always distinguish the four epistemic tiers visually and verbally:
🟣 Hypothesis — Philosophical motivation or open conjecture (unproved).
🔴 Falsified — Explicitly refuted by controlled computation or theorem (archived as negative knowledge).
🟡 Mathematical Model / Bridge — Reproduces target scaling/laws under explicit idealizations or boundaries (e.g., e.g., MERA AdS2, zero-RNG Sieve within Bell ∣S∣≤2).
🟢 Verified Physics — Exact lattice QFT or standalone nonlinear PDE result passing all 4 stability axes and dual-engine checks.