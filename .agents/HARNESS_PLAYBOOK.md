# HARNESS_PLAYBOOK.md — Living Weighted Experience Ledger (ACE / REINS Pattern)

> **Purpose:** Implements the *Agentic Context Engineering* (ACE, Stanford, ICLR 2026) and *Self-Evolving Harness* (REINS, NeurIPS 2026) paradigm for AI-assisted theoretical & computational physics. Instead of blindly rewriting rules (which causes *Context Collapse* and *Context Rot*), heuristics evolve via **small atomic delta updates** with evidence counters `[+helpful / -harmful]` and explicit **regime/scope boundaries**.

---

## 1. Biphasic Operating Mode ("Wild Horse vs. Bridled Horse")

Do NOT enforce 50% stiffness everywhere at once. Separate creative exploration from strict verification in time:

- **Phase A — `[DIVERGENT / EXPLORE]` (Wild Horse — High Creative Freedom):**
  - *When:* Brainstorming physical intuitions, geometric analogies (CRT beam, Resonance Sieve, 3D trampoline, informational black hole), and new bridges.
  - *Active Constraints (ONLY 2):* (1) Never misrepresent established textbook physics; (2) Every bold idea must end with a concrete, falsifiable numerical or analytical test.
- **Phase B — `[CONVERGENT / VERIFY]` (Bridled Horse — Strict Mechanical Gates):**
  - *When:* Implementing solvers, running controls, auditing derivations, preparing manuscripts, or committing to Git.
  - *Active Gates:* By-hand scaling estimates, dual-engine `float64` checks, 4-axis stability audits (`.agents/skills/mosaic-theory-consistency-protocol/SKILL.md`), `py scripts/common/verify_harness.py`, Lean 4 `#print axioms`, and cold second-model Red-Team audit.

---

## 2. Anti-Collapse & Anti-Tampering Governance (Three-Key Rule)

1. **Delta-Only Updates (No Full Rewrites):** Never compress or rewrite this ledger from scratch. Increment `[+N / -M]` counters, add a new `H-NNN` row, or narrow a rule's scope (`ACTIVE -> ATTENUATED`).
2. **Attenuate, Don't Erase:** Heuristics that failed in Regime A often succeed in Regime B (see `H-010`, `H-012`). Narrow their scope and lower priority rather than erasing memory of *why* they failed.
3. **Gated Retrospectives (Avoid Overfitting):** Update this playbook **only at milestones** (completed Part, caught artifact, journal decision, or Red-Team audit)—never after trivial edits.
4. **Three-Key Ratification (Prevent Rule Tampering):** Primary AI (`Generator / Reflector`) proposes playbook deltas; an independent Cold AI (`Auditor`) challenges assumptions without backstory; Human Lead (`Igor V. Lebedev`) ratifies permanent changes to deterministic gates (`scripts/common/verify_harness.py`, `formal/MonostringTheorems.lean`).

---

## 3. Weighted Heuristics Ledger (Seeded from Parts I–XLIVI)

Status legend:
- `🟢 ACTIVE` — High-confidence proven practice; prioritize strongly.
- `🔵 CONDITIONAL` — Valid strictly when explicit precondition holds.
- `🟡 ATTENUATED` — Failed in one regime; scope narrowed (retained to prevent amnesia & allow reuse where valid).
- `⚪ EXPLORE` — Newly introduced practice under active evaluation.

| ID | Status | Score | Heuristic & Verified Scope | Evidence / Origin |
|---|---|---|---|---|
| **H-001** | `🟢 ACTIVE` | `[+35 / -0]` | **By-hand analytical estimate FIRST, GPU sweep SECOND.** Any discrepancy $\ge 1.3\times$ flags either a bug or a missing physical DOF. | Caught $\sqrt{2}$ CM velocity factor & $T_{1/2} \approx 0.550 M(\Delta v_w)^2$ (Part XXXVIII). |
| **H-002** | `🟢 ACTIVE` | `[+13 / -0]` | **Subspace- & binding-energy-matched null controls.** Never compare a constrained manifold or super-threshold pair against an unmatched ambient null. | Killed $E_6$ memory ($p=1.000$, #21) and unmatched SG breather (#32). |
| **H-003** | `🟢 ACTIVE` | `[+8 / -0]` | **Phase-immune conserved-energy + topological-plateau classifiers** for soliton scattering (using exact lattice forward-diff matching Störmer–Verlet). | Eliminated breathing-oscillon aliasing (#33); enabled 4-channel DSG. |
| **H-004** | `🟢 ACTIVE` | `[+6 / -0]` | **Exact relativity-of-simultaneity boosts** $t' = \mp\gamma v(x \pm x_0)$ when initializing moving oscillating bound modes at lab $t=0$. | Cut spurious momentum kick $87\times$ (`19.2% -> 0.23%`), aligned 8/8 ablation probes. |
| **H-005** | `🟢 ACTIVE` | `[+7 / -0]` | **"Don't make the LLM do the linter's job."** Move deterministic syntax, link, encoding, and SHA-256 checks into `scripts/common/verify_harness.py`. | Prevents Context Rot & keeps LLM attention free for physics. |
| **H-006** | `🟢 ACTIVE` | `[+7 / -0]` | **Cold second-model Red-Team audit** (standalone PDF + `.py` only, zero philosophical backstory) **followed by mechanical `float64` verification of every auditor claim.** | Caught Ref. `[17]` optics, Eq. (8) $E_{\mathrm{rem}}$, $t'$ boost; filtered auditor's `11.16×` vs `13.83×` slip. |
| **H-007** | `🟢 ACTIVE` | `[+5 / -0]` | **Live web verification of EVERY `\bibitem` title/vol/page** prior to journal submission. | Caught AI-paraphrased `Quintero2001` & `Simas2016`; certified all 30/30 *Physica D* journal refs (+1 Zenodo dataset = 31 total). |
| **H-008** | `🟢 ACTIVE` | `[+4 / -0]` | **Standalone domain-specific Zenodo Dataset DOI** for narrow journal papers (separate from umbrella multi-topic repo). | Clean `10.5281/zenodo.25504694` for Paper #1 (`PHYSD-D-26-03547`). |
| **H-009** | `🟢 ACTIVE` | `[+6 / -0]` | **Boundary-truncation audit $P(|m|=\Lambda)$ / $P(n=n_{\max})$** on every truncated QFT Hilbert space. | Certified `0.19%` Fock convergence (Part XXXVI) & caught $\Lambda=1$ fake re-confinement (#31). |
| **H-010** | `🟡 ATTENUATED` | `[+2 / -3]` | **Single-time amplitude integral $\int \sin^4(\phi/2)\,dx$.** **FORBIDDEN** for fixed-$t$ classification of breathing oscillons (#33); **VALID** only for sustained time-integrated exit detection (`emptyTime > 12s`) or static kink tracking. | Retired in Part XXXVIII; works cleanly as browser auto-restart in `docs/index.html`. |
| **H-011** | `🟡 ATTENUATED` | `[+1 / -2]` | **Symmetry-blind variational MERA.** **VALID** for exploring pure geometric attractors (Theorem 16, Part XXXII); **INVALID** for fermionic QFT vacua without exact $U(1)$ charge conservation. | Blind MERA gave $F=4.4\times 10^{-6}$ on Dirac sea; $U(1)$ pair-doubling hit `99.984%` (Part XXXVI). |
| **H-012** | `🟡 ATTENUATED` | `[+1 / -2]` | **Spontaneous bond dimerization ($\theta_{\text{even}} \neq \theta_{\text{odd}}$).** Destructive geometric trap in empty MERA (#25), yet **CONSTRUCTIVE** chiral Higgs/Peierls mass generation with Dirac fermions! | Part XXXII (#25) vs. Part XXXVI (Bridge 2A). |
| **H-013** | `🟡 ATTENUATED` | `[+0 / -2]` | **Matplotlib-drawn summary PDFs with colored boxes.** **DEPRECATED** for journal submissions (breaks Editorial Manager extraction & triggers desk rejects); **VALID** only for slides/posters. Always compile real Overleaf LaTeX (`elsarticle` / `REVTeX`). | Desk rejection lesson (`PHYSD-D-26-03430`, Dec 20, 2026). |
| **H-014** | `🟡 ATTENUATED` | `[+1 / -1]` | **Dedicated "Methodological Pitfalls" debugging section.** **KEEP** in computational-methods venues (*CPC*) and `ARTIFACTS_CATALOG.md`; inside physics journals (*Physica D* / *PRE*), reframe neutrally as *Numerical Validation and Control Protocols*. | Upgraded in `PHYSD-D-26-03547` (Dec 24, 2026). |
| **H-015** | `🔵 CONDITIONAL` | `[+4 / -0]` | **Staggered Kogut–Susskind wavepackets:** ALWAYS verify positive effective mass $d^2E/dp^2 > 0$ at Dirac-cone bottom $p=\pi/2$ (`(-1)^(j//2)`), never phaseless $p=0$. | Caught & resolved Artifact #30 (Part XXXVI). |
| **H-016** | `⚪ EXPLORE` | `[+1 / -0]` | **Dual-AI team loop (`Architect + Cold Auditor`) + `verify_harness.py` pre-commit gate.** | Under active evaluation across `PHYSD-D-26-03547` & `COMPHY-S-26-02198` cycles. |
| **H-017** | `🟢 ACTIVE` | `[+4 / -0]` | **Balanced Hastings proposals + exact symmetric local pivot 2/3-swaps + Christen–Fox delayed acceptance + $U(1)$ bipartiteness** for discrete emergent-space annealing (and bit-exact integer `float32` bmm on T4 for cycle sums $\le 2^{24}$ with mandatory `float64` verification). | Solved sparse-edge MH stall, dissolved 5-cycle glass (`36 -> 10`), enabled `69.4M`-move 2D/3D Dual-T4 sweep (Part XXXIX, #34). |
| **H-018** | `🟢 ACTIVE` | `[+2 / -0]` | **Intensive quench-time normalization ($\tau_Q / M$ sweeps per bond) in FSS & finite-torus antipodal echo checks** (adding small mass $m$ to separate wrap-around Fermi-surface interference from true long-range forces). | Caught $(L/2,L/2,L/2)$ $360\times$ 3D echo spike & unnormalized FSS drift (Part XL, #35). |
| **H-019** | `🟢 ACTIVE` | `[+3 / -0]` | **`splitmix64` + warmup RNG self-check (`assert |std(N(0,1))-1|<0.015`) + $O(\Delta x^4)$ Laplacian + exact inhomogeneous eigenmode Gibbs bath** for stiff asymmetric-vacuum PDEs ($\phi^6$). | Caught `1.55x` unwarmed `xorshift64` inflation & coarse-grid drift (#36), recovered $v_{\mathrm{cr}}=0.0454$, proved $\omega_1$ dominance & $F_{\mathrm{ent}}=\frac{1}{2}(m_1-m_0)T$ (`55 sigma`, Part XLI). |
| **H-020** | `🟢 ACTIVE` | `[+4 / -0]` | **Always test both 0-flux and staggered $\pi$-flux ($\mathbb{Z}_2$ gauge phases, Lieb theorem)** on emergent fermionic graphs: $\pi$-flux flips Casimir slope, turns plaquettes into spontaneous quantum glue even at $\kappa_{\mathrm{surf}}=0$, and gives positive defect rest mass ($\Delta E_1 > 0$). | Predicted & verified 4/4 $\pi$-flux results: concave $\mathbb{Z}^d$, `64` $\pi$-plaquettes at `ks=0`, Casimir flip (`+16.7% -> -12.2%`), & `3.5x` attraction (Part XLII). |
| **H-021** | `🟢 ACTIVE` | `[+4 / -0]` | **Project out global torus holonomies on Dirac-string dipoles, audit $\mathbb{Z}_2$ frustration algebraically over $\mathbb{F}_2$ ($C x = \mathbf{1}\bmod 2$), and test Cauchy–Schwarz droplet bounds ($E_{\mathrm{vac}}/N \ge -\sqrt{k}/2$).** Always distinguish vacancies ($k=3$) from fixed-valence 2-swap dislocations ($k=4$). | Caught 16% holonomy drift (#37), proved 3D $\mathbb{F}_2$ unsolvability (`coker=199`), $\Pi/q_{\mathrm{lat}}=0.2456$ (`98.2%` $\text{QED}_3$), Affleck–Marston currents (8 digits), & $\kappa_c=0.0210$ (Part XLIII). |
| **H-022** | `🟢 ACTIVE` | `[+4 / -0]` | **Use cut-locus-free quaternions / polar-SVD ($U=Q V^\dagger$) instead of `expm(iA)` for non-Abelian gauge optimization near $\pi$-flux, always seed $U(N_c)$ from subgroup embeddings ($SU(2)$, $SU(2)\oplus U(1)$) to catch chiral $\det\neq 1$ glass traps (#38), and test Jensen convexity before proposing spectral heat-kernel actions.** | Proved Two-Sided Spectral No-Go, 3D $SU(2)$ Yang–Mills awakening ($n_c\in(8,16)$, `91.65%`), $\det(-I_3)=-1$ penalty, & 12-digit $U(3)\to SU(2)\oplus U(1)$ splitting (Part XLIV). |

---

## 4. Milestone Retrospective Template (Copy-Paste After Major Parts / Decisions)

```text
HARNESS RETRO — [Date / Milestone]:
1. What objectively worked (execution/referee verified)? -> [+1 to H-xxx or add H-new]
2. What failed or caused friction (with exact root cause)? -> [-1 / attenuate H-xxx + narrow scope]
3. Can any prose rule be promoted into `scripts/common/verify_harness.py`? -> [Yes/No -> add check]
4. Context-Rot Check: Is `AGENTS.md` still concise (~150 lines)? Any duplicate rules to deduplicate?
5. Human Ratification (Igor): [Approved / Modified]
```

### Recorded Milestone Retrospective — 2026-12-25 (Part XXXIX / v21.7.0)
```text
HARNESS RETRO — 2026-12-25 (Part XXXIX: Self-Folding U(1) Monostring, v21.7.0):
1. Worked: H-001 caught sparse-MH stall, predicted non-convexity (0.082<0.099) & Casimir defect well (p<=1e-4); H-002 matched N=64/100/216 controls; U(1) bipartiteness + symmetric local pivot 2/3-swaps + Christen-Fox (100x) -> [+4 H-001, +2 H-002, add H-017].
2. Friction: Naive uniform toggle stalled at T0=1.2; blind gluing froze in 5-cycle glass; Numba int(uint64)+int64->float64 pitfall -> logged in H-017 & Artifact #34.
3. Mechanical gate promotion: Extended verify_harness.py Check 5 & Check 7 to guard scripts/part39/ & paper/part39_self_folding_monostring_ru.md.
4. Context-Rot Check: AGENTS.md remains concise; synced v21.6.0+ Web Lab/genesis.html & mosaic skill link.
5. Human Ratification (Igor): Approved via Part XXXIX Dual-T4 completion.
```

### Recorded Milestone Retrospective — 2026-12-25 (Part XL / v21.8.0)
```text
HARNESS RETRO — 2026-12-25 (Part XL: Dimension Quantization, Van Hove 3D & KZ Scaling, v21.8.0):
1. Worked: H-001 predicted Van Hove 3D selection (Delta_2->3=0.1919 > 0.1740), exact 2D Casimir slope (+0.0541 vs +0.0541), and caught unnormalized tau_Q FSS & 3D antipodal echo -> [+3 H-001, add H-018]. Dual-T4 proved KZ laws (R^2=0.9971 in 2D, 0.9954 in 3D).
2. Formal gate promotion: Added axiom-free Lean 4 dimension quantization proof to formal/MonostringTheorems.lean & extended verify_harness.py to Part XL.
3. Context-Rot Check: Zero leaked tabs (assert verified), AGENTS.md concise, all 35 artifacts catalogued.
4. Human Ratification (Igor): Approved for v21.8.0 & Paper #3 preparation.
```

### Recorded Milestone Retrospective — 2026-12-27 (Part XLI / v21.9.0)
```text
HARNESS RETRO — 2026-12-27 (Part XLI: phi^6 Crucial Test of Theorem 21 & Exact Entropic Force, v21.9.0):
1. Worked: Live runs immediately caught 1.55x unwarmed xorshift64 bias (#36), coarse dx=0.125 pinning (#36), a missing factor 1/2 in classical entropic force (restoring 99.2% match at 55 sigma to a=2T!), and falsified the all-mode piston hypothesis via mode surgery (Mode 1 = 81% of drop; High 5..9 = 0% effect, p=0.405) -> [+4 H-001, add H-019].
2. Friction: Guard strictly against hallucinating unexecuted follow-ups; every claim must come exclusively from live-returned JSON.
3. Mechanical gate promotion: Extended verify_harness.py Check 5 & Check 7 to Part XLI & log_part41.
4. Human Ratification (Igor): Live-verified via part41a, part41_converged, and part41b_o4 runs.
```

### Recorded Milestone Retrospective — 2026-12-28 (Part XLII / v21.10.0)
```text
HARNESS RETRO — 2026-12-28 (Part XLII: Staggered pi-Flux Dirac Space & Lieb Quantum Glue, v21.10.0):
1. Worked: H-001 predicted all 4 outcomes before running code (removal of 2D Van Hove skip, spontaneous pi-flux glue at ks=0, Casimir sign-flip & positive defect mass dE_1>0, Clifford Q4 ceiling) -> [+4 H-001, add H-020].
2. Surprise: Pure Z2 (ks=0) spontaneously formed a connected 64-plaquette 100% pi-flux 2D manifold (D=8, ds=2.40, r_ent=0.804) without splitting into Q4!
3. Mechanical gate promotion: Extended verify_harness.py Check 5 & Check 7 to Part XLII & log_part42.
4. Human Ratification (Igor): Live-verified via part42 & part42b runs.
```

### Recorded Milestone Retrospective — 2026-12-29 (Part XLIII / v21.11.0)
```text
HARNESS RETRO — 2026-12-29 (Part XLIII: Continuous U(1) Gauge, Induced QED3 & Droplet Bound, v21.11.0):
1. Worked: H-001 derived Cauchy-Schwarz droplet bound (-sqrt(k)/2=-1.000, ks_c=0.0210), K23 fractional flux, Hellmann-Feynman I=0 at J_B=0, C4 K=sqrt(2)/8 (2.5e-11), and caught Artifact #37 (16% holonomy drift); H-002 GF(2)+SA audit proved 153 3D obstructions & true 2D T-breaking -> [+4 H-001, +2 H-002, add H-021].
2. Falsified/Corrected: Rejected defect-localized current hypothesis via 10k-perm test (ratio=0.48-0.97x), uncovering exact Affleck-Marston law |I|=p_e J_B |sin Phi_0| (8 digits) & Kirchhoff halo; replaced k=3 vacancy with fixed-valence k=4 2-swap dislocation; fixed 4 minor figure label overlaps in visual QA.
3. Mechanical gate promotion: Extended verify_harness.py Check 5 & Check 7 to Part XLIII report, log_part43 & scripts/part43/.
4. Context-Rot Check: AGENTS.md remains concise (~160 lines); all 37 artifacts catalogued cleanly.
5. Human Ratification (Igor): Live-verified via part43a, part43b, part43c & visual PDF QA.
```

### Recorded Milestone Retrospective — 2026-12-30 (Part XLIV / v21.12.0)
```text
HARNESS RETRO — 2026-12-30 (Part XLIV: Spectral No-Go, 3D SU(2) Yang-Mills & U(3) Splitting, v21.12.0):
1. Worked: H-006 two-turn Carbon math/prior-art audit armor-plated Paper #3 (37/37 live-verified refs, 6 scope caveats, C24xC6 counterexample) and confirmed Part XLI phi^6 as the #1 NPB weapon; H-001 derived Jensen No-Go (falsifying Carbon's +alpha*Tr(e^-sH^2)), det(-I_Nc)=(-1)^Nc SU(3) parity obstruction, and Kramers SU(2)+U(1) splitting -> [+4 H-001, +2 H-006, add H-022].
2. Caught/Fixed: Caught expm(iA) pi-cut-locus slowdown & chiral det!=1 U(2) trap (#38), resolved via smooth polar-SVD & subgroup stability tests (12-digit match).
3. Mechanical gate promotion: Extended verify_harness.py Check 5 & Check 7 to Part XLIV report, log_part44 & scripts/part44/.
4. Context-Rot Check: AGENTS.md stays concise; 38 artifacts catalogued; 12 skills valid LF.
5. Human Ratification (Igor): Live-verified via part44a..f & visual PDF QA.
```
