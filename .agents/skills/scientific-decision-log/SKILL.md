---
name: scientific-decision-log
description: Generates two-layer, strictly sanitized Scientific Decision & Provenance Logs (Executive Spine + Deep Provenance Record) in paper/research_log/ before archiving or compacting long AI research chats.
---

# Skill: Scientific Decision & Provenance Log (`paper/research_log/`)

## Purpose
Preserves full scientific provenance—human visionary intuitions, by-hand analytical bounds (`H-001`), rejected alternatives (*Negative Provenance*), caught artifacts, and verified numerical/formal results—without polluting the public repository with raw multi-hundred-thousand-token chat dumps, debug tracebacks, or private correspondence.

## Two-Layer Repository Architecture (+ Private Layer 0)
- **Layer 0 (Private, strictly git-ignored):** `publications/chat_archives/` — raw unedited chat exports retained locally only.
- **Layer 1 (Compact Navigation Spine):** `paper/research_log/INDEX_DECISION_SPINE.md` — master summary table of all research sessions/chats for 2-minute onboarding by referees, readers, and AI agents.
- **Layer 2 (Deep Provenance Records):** `paper/research_log/log_partXX_YY_<slug>.md` — detailed, sanitized, self-contained scientific decision logs with an Executive Summary at the top and unabridged `Fork N` analyses below.

## Mandatory Sanitization & Honesty Rules
1. **Zero Privacy Leaks:** Never include personal emails, messaging handles, private correspondence with external researchers, journal submission IDs, cover letters, rejection details, or local workstation paths.
2. **Zero Debug Noise:** Omit Python/Numba/LaTeX tracebacks, syntax fixes, compliments, and casual banter.
3. **Zero Hype / Strict Popperian Separation:** Explicitly distinguish textbook physics, falsified hypotheses, caught artifacts (`#XX`), and mechanically verified numerical/formal outcomes. Never recall numbers from memory—cite only verified outputs.

## Workflow Before Context Cleanup / Chat Archiving
1. Copy the standardized prompt from [`.agents/skills/scientific-decision-log/PROMPT_TEMPLATE.md`](PROMPT_TEMPLATE.md) into the chat being archived (Gemini or Claude).
2. Save the generated deep log into `paper/research_log/log_partXX_YY_<slug>.md` (UTF-8, LF).
3. Append the generated 1-line summary row into `paper/research_log/INDEX_DECISION_SPINE.md`.
4. Run `py scripts/common/verify_harness.py` to certify exact case-sensitive links, UTF-8 hygiene, and zero privacy leaks before committing.
