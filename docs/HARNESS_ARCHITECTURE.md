# 5-Layer Self-Evolving Research Harness — Open-Science Template (`v21.6.0`)

> **Core Equation (2026 Harness Engineering):** `Scientific Agent = Frozen LLM + Self-Evolving Research Harness`
>
> This repository serves both as a 38-part computational theoretical-physics investigation (**21 theorems · 33 documented numerical artifacts · axiom-free Lean 4**) and as a **forkable, production-tested template** for researchers and AI agents seeking maximum creative exploration *without* sacrificing mathematical rigor, reproducibility, or intellectual honesty.

---

## 1. Why a Research Harness? (Taming the Horse Without Breaking Its Spirit)

A frontier LLM without a harness behaves like an untamed horse: brilliantly creative, yet prone to sycophancy ("Confirmation Machine"), subtle factor-of-2 slips, AI-paraphrased references, and context bloat (*Context Rot*). Conversely, burying an LLM under 500 lines of rigid static prohibitions suffocates exploration and degrades reasoning.

Our architecture resolves the **Freedom vs. Rigor paradox** through **five lightweight layers** grounded in 2026 research (*ACE — Agentic Context Engineering*, Stanford ICLR 2026; *REINS*, NeurIPS 2026; *Context Rot* studies):

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ Layer 5: Multi-Model Red-Team & Human Three-Key Governance                │
│   Primary Architect (Neon) + Cold Auditor (Carbon) + Human Lead (Ratifier)│
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 4: Deterministic Mechanical Verifier Gate ("Never use LLM as linter")│
│   scripts/common/verify_harness.py (1s gate) + formal/MonostringTheorems  │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 3: Living Weighted Playbook (ACE Delta Ledger, Attenuate Not Erase) │
│   .agents/HARNESS_PLAYBOOK.md ([+helpful / -harmful] + Biphasic Mode)     │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Modular Just-in-Time Domain Skills (agentskills.io Open Standard)│
│   .agents/skills/*/SKILL.md (7-8 skills loaded strictly on demand)        │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Thin Always-Loaded Router (Prevents Context Rot)                 │
│   AGENTS.md (~150-line passport) + llms.txt + paper/ARTIFACTS_CATALOG.md  │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. How the Five Layers Work Together

1. **Layer 1 — Thin Router (`AGENTS.md` & `llms.txt`):**
   Always loaded at session start. Keeps context lean by holding core collaboration rules, hardware limits, project map, and pointers to specialized skills—never bloated with repetitive logs.
2. **Layer 2 — Just-in-Time Domain Skills (`.agents/skills/*/SKILL.md`):**
   Follows the open `agentskills.io` YAML frontmatter specification. An agent loads ONLY the skill needed for the current task:
   - `popperian-falsification` — Subspace-matched null controls & avoiding Artifacts #1–#33;
   - `soliton-pde-collective-coords` — Exact Bogomolny profiles, zero-drag Gibbs baths, exact Lorentz $t'$ boosts, phase-immune energy classifiers;
   - `quantum-mera-lattice-qft` — Pure-state MERA contractions, Page–Wootters, $\text{QED}_2/\text{QED}_3$, matrix-free GPU DVR Lanczos;
   - `mosaic-theory-consistency-protocol` — 6-rule Ada/Silverstein/Craig step-by-step synthesis & cross-part interface checking;
   - `journal-submission-aps-elsevier` — Battle-tested 2026 APS (`REVTeX 4.2`), Elsevier (`elsarticle`), and Zenodo (`InvenioRDM`) workflows;
   - `monostring-web-lab` — Operating the live 2D/3D browser lab via W3C WebMCP (`document.modelContext` + `AbortSignal`), `window.MonostringLabAPI`, and hardened same-window `postMessage`;
   - `repo-ops-pdf-and-tooling` — Python 3.14/Numba, Matplotlib bans, Windows UTF-8/CP1251 defenses, Lean 4, and reusable WebMCP patterns.
3. **Layer 3 — Living Weighted Playbook (`.agents/HARNESS_PLAYBOOK.md`):**
   - **Biphasic Mode:** Explicitly separates **Phase A (`[DIVERGENT / EXPLORE]`)** (high creative freedom, geometric intuition, zero micro-nitpicking) from **Phase B (`[CONVERGENT / VERIFY]`)** (strict controls, exact algebra, mechanical gates).
   - **ACE Delta Ledger:** Rules evolve by small atomic increments (`[+helpful / -harmful]`) at major milestones—never rewritten wholesale (preventing *Context Collapse*). Failed ideas are **attenuated and scope-narrowed** (`🟡 ATTENUATED`), not erased, because a mechanism that fails in one regime (e.g. dimerization #25 in empty MERA) can become essential in another (chiral Higgs mass generation in Part XXXVI)!
4. **Layer 4 — Deterministic Mechanical Verifier (`scripts/common/verify_harness.py` + Lean 4):**
   Every check a computer can run deterministically is removed from prose prompts and enforced in 1 second of code: `.gitignore` privacy for private correspondence (`publications/`), UTF-8 LF + YAML checks on all skills, cryptographic SHA-256 verification of `docs/.well-known/agent-skills/index.json`, `node --check` on JS, Linux case-sensitive link & complete-DOI auditing, LaTeX `\bibitem` citation completeness, and Matplotlib/Numba ban scanning—complemented by axiom-free **Lean 4** (`formal/MonostringTheorems.lean`).
5. **Layer 5 — Cold Multi-Model Red-Team & Three-Key Human Governance:**
   Before freezing a major milestone or submitting a manuscript, an independent second AI model (given *only* the standalone PDF + `.py` scripts, zero project backstory) audits algebra, code, and references; every audit claim is then verified mechanically in `float64`, and the human lead ratifies any change to permanent verifier gates (preventing AI *Rule Tampering*).

---

## 3. Operating Protocol for Visiting AI Agents (Claude / Gemini / Codex / Cursor)

If you are an AI agent entering this repository (or a fork using this template), follow this 4-step loop:
1. **Read First:** `AGENTS.md` -> `.agents/HARNESS_PLAYBOOK.md` (check active `🟢` & attenuated `🟡` heuristics).
2. **Load Just-in-Time Skill:** Open ONLY the relevant `.agents/skills/<skill>/SKILL.md` for the current task.
3. **Declare Phase:** Explicitly work in `[DIVERGENT / EXPLORE]` during ideation, then switch to `[CONVERGENT / VERIFY]` before coding/claiming results.
4. **Pass Mechanical Gate Before Commit:** Run `py scripts/common/verify_harness.py` from repository root and confirm **8/8 PASS** (0 FAIL). At major milestones, propose a concise **ACE Delta** for `.agents/HARNESS_PLAYBOOK.md` for human ratification.

---

## 4. How Other Researchers Can Reuse This Template (5-Minute Quickstart)

1. Copy four lightweight artifacts into your own research repository:
   - `AGENTS.md` *(adapt Section 2 hardware & Section 3 architecture to your field)*,
   - `.agents/HARNESS_PLAYBOOK.md` *(reset Section 3 ledger with your domain heuristics)*,
   - `.agents/skills/` *(keep `popperian-falsification`, `mosaic-theory-consistency-protocol`, `journal-submission-aps-elsevier`, and add your domain skills)*,
   - `scripts/common/verify_harness.py` *(adapt Check 7 to your language/tooling)*!
2. Keep private editorial correspondence in a git-ignored `publications/` folder and public author preprints in `paper/preprints/`.
3. Archive clean, domain-focused Zenodo datasets per paper alongside your full lab archive.
