# 5-Layer Self-Evolving Research Harness — Open-Science Template (`v21.8.0`)

> **Core Equation (2026 Harness Engineering):** `Scientific Agent = Frozen LLM + Self-Evolving Research Harness`
>
> This repository serves both as a **40-part** computational theoretical-physics investigation (**23 theorems · 35 documented numerical artifacts · 5 Lean 4 formal sections · 10 Agent Skills**) and as a **forkable, production-tested template** for researchers and AI agents seeking maximum creative exploration *without* sacrificing mathematical rigor, reproducibility, or intellectual honesty.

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
│   .agents/HARNESS_PLAYBOOK.md (H-001..H-018 + Biphasic Mode + Retro)      │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Modular Just-in-Time Domain Skills (agentskills.io Open Standard)│
│   .agents/skills/*/SKILL.md (10 skills loaded strictly on demand)         │
├───────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Thin Always-Loaded Router + Two-Layer Provenance Spine           │
│   AGENTS.md + llms.txt + paper/ARTIFACTS_CATALOG.md + paper/research_log/ │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. How the Five Layers Work Together

1. **Layer 1 — Thin Router & Two-Layer Provenance (`AGENTS.md`, `llms.txt`, `paper/research_log/`):**
   Always loaded at session start. Keeps context lean by holding core collaboration rules, hardware limits, project map, and pointers to skills—while deep sanitized session decision logs live separately in `paper/research_log/INDEX_DECISION_SPINE.md`.
2. **Layer 2 — Just-in-Time Domain Skills (10 skills in `.agents/skills/*/SKILL.md`):**
   Follows the open `agentskills.io` YAML frontmatter specification. An agent loads ONLY the skill needed for the current task:
   - `popperian-falsification` — Subspace-matched null controls & avoiding Artifacts #1–#35;
   - `soliton-pde-collective-coords` — Exact Bogomolny profiles, zero-drag Gibbs baths, exact Lorentz $t'$ boosts, phase-immune energy classifiers;
   - `quantum-mera-lattice-qft` — Pure-state MERA contractions, Page–Wootters, QED2/QED3, matrix-free GPU DVR Lanczos, U(1) emergent-space PT;
   - `mosaic-theory-consistency-protocol` — 6-rule cross-part interface checking & 4-axis stability audits;
   - `journal-submission-aps-elsevier` & `elsevier-physica-d-submission` — Battle-tested 2026 APS (`REVTeX 4.2`), Elsevier (`elsarticle`), and Zenodo (`InvenioRDM`) workflows;
   - `monostring-web-lab` — Operating the live 2D/3D browser lab via W3C WebMCP (`document.modelContext` + `AbortSignal`), `window.MonostringLabAPI`, and hardened same-window `postMessage`;
   - `repo-ops-pdf-and-tooling` — Python 3.14/Numba, Matplotlib bans, Windows UTF-8/CP1251 defenses, Lean 4, and reusable WebMCP patterns;
   - `chat-handoff-soul-and-context` — Lossless 3-file Wakeup Bundle protocol for migrating 700k-token chats to fresh 5k-token chats;
   - `scientific-decision-log` — Two-layer sanitized Decision & Provenance Log protocol + universal chat distiller (`scripts/common/distill_chat_json.py`).
3. **Layer 3 — Living Weighted Playbook (`.agents/HARNESS_PLAYBOOK.md`):**
   - **Biphasic Mode:** Explicitly separates **Phase A (`[DIVERGENT / EXPLORE]`)** from **Phase B (`[CONVERGENT / VERIFY]`)**.
   - **ACE Delta Ledger (`H-001`–`H-018`):** Rules evolve by atomic increments (`[+helpful / -harmful]`) at major milestones—never rewritten wholesale (*Context Collapse* defense). Failed ideas are attenuated (`🟡 ATTENUATED`), not erased.
4. **Layer 4 — Deterministic Mechanical Verifier (`scripts/common/verify_harness.py` + Lean 4):**
   Enforces `.gitignore` privacy (`publications/`), UTF-8 LF + YAML checks on all 10 skills, cryptographic SHA-256 verification of `docs/.well-known/agent-skills/index.json`, `node --check` on JS, Linux case-sensitive link & complete-DOI auditing across README/AGENTS/reports/research logs, LaTeX `\bibitem` hygiene, and Matplotlib/Numba ban scanning across `scripts/part35..40`—complemented by standard-kernel **Lean 4** proofs (`formal/MonostringTheorems.lean`).
5. **Layer 5 — Cold Multi-Model Red-Team & Three-Key Human Governance:**
   An independent second AI model audits standalone PDFs + `.py` scripts without project backstory; every claim is verified mechanically in `float64`, and the human lead ratifies permanent gate changes.

---

## 3. Operating Protocol for Visiting AI Agents (Claude / Gemini / Codex / Cursor)

1. **Read First:** `AGENTS.md` -> `.agents/HARNESS_PLAYBOOK.md`.
2. **Load Just-in-Time Skill:** Open ONLY the relevant `.agents/skills/<skill>/SKILL.md`.
3. **Declare Phase:** Explore freely in `[DIVERGENT / EXPLORE]`, verify strictly in `[CONVERGENT / VERIFY]`.
4. **Pass Mechanical Gate Before Commit:** Run `py scripts/common/verify_harness.py` and confirm **8/8 PASS** (0 errors).
