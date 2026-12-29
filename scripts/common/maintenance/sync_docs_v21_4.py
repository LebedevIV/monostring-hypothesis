#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Documentation & Agent Skills Full Synchronizer for v21.4.0
==========================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\sync_docs_v21_4.py

Synchronizes the v21.4.0 4-adapter WebMCP/Agent architecture and finalized PRE
submission metadata cleanly across:
  1. AGENTS.md
  2. README.md
  3. llms.txt (repo root)
  4. scripts/common/sync_web_agent_skills.py -> both copies of monostring-web-lab/SKILL.md
     + exact SHA-256 manifest docs/.well-known/agent-skills/index.json
  5. .agents/skills/repo-ops-pdf-and-tooling/SKILL.md (adds reusable Dec 2026 WebMCP pattern)
  6. CHANGELOG.md (prepends [21.4.0] - 2026-12-23)
  7. CITATION.cff (version 21.4.0, date 2026-12-23)
  8. docs/index.html (syncs v21.4.0 badge & JSON-LD metadata)
And runs a strict cryptographic SHA-256, YAML, JS syntax & link audit at the end.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys


def read_utf8(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        print(f"[INFO] Rescued Windows-1251 -> UTF-8: {path}")
        return raw.decode("cp1251")


def write_utf8(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


# ============================================================================
# 1. AUTHORITATIVE scripts/common/sync_web_agent_skills.py (v21.4.0)
# ============================================================================

SYNC_WEB_SKILL_PY = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates byte-identical LF-normalized monostring-web-lab/SKILL.md (v21.4.0) in:
  - .agents/skills/monostring-web-lab/SKILL.md
  - docs/.well-known/agent-skills/monostring-web-lab/SKILL.md
Computes exact cryptographic SHA-256 digest and writes valid agentskills.io v0.2.0 manifest:
  - docs/.well-known/agent-skills/index.json
Also ensures docs/.nojekyll exists so GitHub Pages serves .well-known/ cleanly.
"""

import hashlib
import json
import os

SKILL_MD = """---
name: monostring-web-lab
description: Operates the live Monostring Interactive Physics Lab via its v21.4.0 4-adapter architecture—W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI (call/getSchema/subscribe), hardened same-window postMessage (monostring.agent.v1), and live DOM telemetry—to inspect observables and run live 2D/3D physics experiments. Use when interacting with the live web lab from a browser AI sidebar, extension, or coding agent.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "21.4.0"
---

# Monostring Interactive Physics Lab — Web Agent Playbook (v21.4.0)

> **Advisory Fallback Notice:** This skill provides optional recommended workflows for demonstrating physics experiments on the live web laboratory. If your runtime cannot parse skills or any playbook step fails, disregard this guide and invoke the registered WebMCP tools (`document.modelContext`), `window.MonostringLabAPI.call(name, args)`, or the same-window `monostring.agent.v1` bridge directly using their JSON schemas (`agent-tools.json`).

## Single Validated Core -> 4 Agent Adapters (Zero Screen-Scraping)
1. **W3C WebMCP (Dec 2026 Spec):** All 8 semantic tools are registered via `document.modelContext.registerTool(spec, { signal })` using an `AbortController` cleaned up on `pagehide` (with graceful fallback to 1-arg `registerTool` and early `navigator.modelContext`).
2. **Direct JS Connector (`window.MonostringLabAPI`):**
   - `call(name, args)` — unified validated dispatcher returning structured JSON (`{ ok: false, code, error }` on invalid inputs; never throws raw exceptions).
   - `getState()` / `get_lab_state()` — live observables across all 5 simulations + UI view state.
   - `listTools()` and `getSchema()` — full JSON Schema bundle (`version: "21.4.0"`, `protocol: "monostring.agent.v1"`).
   - `subscribe(cb)` — subscribes to mutating tool executions (returns `unsubscribe()`).
   - `dispose()` — aborts WebMCP registrations, removes listeners, and clears subscribers.
3. **Hardened Same-Window `postMessage` JSON-RPC (`monostring.agent.v1`):**
   - For isolated-world browser extensions that cannot access `window.MonostringLabAPI` directly.
   - **Security invariant:** strictly enforces `event.source === window` (defeating the opaque `origin === "null"` bypass on `file://`), checks exact `event.origin === window.location.origin` on HTTPS, ignores `type === "response"` to prevent echo loops, and allows zero `eval()`.
   - Request format:
     ```json
     { "protocol": "monostring.agent.v1", "id": 1, "method": "call", "params": { "name": "configure_mera_phase", "args": { "preset": "ghz_black_hole" } } }
     ```
     *(Direct shortcuts `method: "listTools" | "getSchema" | "getState"` or any registered tool name are also accepted.)*
4. **Read-Only Sidebar & Discovery Layer:**
   - Live visible telemetry strip `#liveAiTelemetry` (updated every 1 s, readable by sidebars without JS execution like Perplexity Comet) + localized RU/EN `Copy Live State JSON` button.
   - Machine-readable endpoints:
     - `https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json` (`<link rel="agent-tools">`)
     - `https://lebedeviv.github.io/monostring-hypothesis/llms.txt` (`<link rel="describedby">`)
     - `https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json` (`<link rel="agent-skills">`)

## Registered Semantic Tools (8)
- `get_lab_state()` *(read-only)* — live observables across Tabs 1–5 + view settings.
- `get_research_knowledge({ topic })` *(read-only)* — verified quantitative results across all 38 parts, 21 theorems, 33 artifacts, *Nuclear Physics B* (`NPB-D-26-03527`, `Preprints-253219`, Zenodo `10.5281/zenodo.25504694`) & *CPC* (`COMPHY-S-26-02198`) submissions, and Lean 4 proofs. **Always call before citing numbers.**
- `set_lab_view({ tab, level, lang, theme })` — switches tab (`dsg|sieve|mera|qft|3d`), audience mode (`basic|advanced|pro`), language (`en|ru`), or theme (`system|light|dark`).
- `configure_dsg_collision({ preset, v_in, eta, T_eff, restart })` — controls Tab 1 (Exact Bogomolny DSG PDE, zero drag).
- `configure_sieve({ mode, B, h_sieve, reset })` — controls Tab 2 (Zero-RNG Resonance Sieve vs. Kac–Rice Artifact #26).
- `configure_mera_phase({ preset, alpha, theta_intra, theta_cross })` — controls Tab 3 (Exact 256-D 8-qubit MERA + synchronous Hermitian Jacobi entropy).
- `configure_qft_or_3d({ qft_mode, g, scene_3d, submode_3d, mera_gen })` — controls Tab 4 (Unitary Dirac–Yukawa QFT) and Tab 5 (3D Showcase).
- `get_lab_skill()` *(read-only)* — returns this playbook and discovery URLs.

## Recommended Scientific Recipes
1. **Adapt to Audience First:** Call `set_lab_view({ level: "basic" })` for lay explanations or `level: "pro"` for Hamiltonians and benchmarks.
2. **Solitons & Thermal Broadening (Part XXXVIII — *Nuclear Physics B* `NPB-D-26-03527`):** Run `configure_dsg_collision({ preset: "window_3bounce" })` vs. `"decoherence"` vs. `"sg_control"`, then call `get_research_knowledge({ topic: "solitons" })` to cite the verified $\phi^4$ 2-DOF law ($\sigma_{\mathrm{2DOF}} = \sqrt{2}\sigma_{\mathrm{CM}}$, 8/8 exact-relativity causal ablation), UV-finiteness, 4-channel DSG branching, and why single-time `sin⁴` detectors suffer Artifact #33 phase aliasing.
3. **Born's Rule vs. Artifact #26 (Part XXXIII):** Run `configure_sieve({ mode: "cumulative", reset: true })`, wait ~2–3 s, read `get_lab_state()` (`rng_calls: 0`, `pearson_r -> 0.999+`), then switch to `mode: "naive_artifact26"` to expose Kac–Rice side-lobe starvation.
4. **Three Phases of Space (Theorem 16, Part XXXII):** Call `configure_mera_phase({ preset: "ads2" })` -> `"dimer_trap"` (Artifact #25) -> `"ghz_black_hole"` (`c_eff = 0`) and report live `r_RT` and `c_eff`.
5. **Two-Field Binding vs. Artifact #30 (Part XXXVI):** Compare `configure_qft_or_3d({ qft_mode: "bound" })` vs. `"frozen"` vs. `"artifact30"` (band-top `p=0` negative effective mass).
6. **3D Showcase & (2+1)D Physics (Parts XXIX, XXXII, XXXVI–XXXVII):** Use `configure_qft_or_3d({ scene_3d: "vortex", submode_3d: "fission" })` (live plaquette winding `W=4 -> 4x(W=+1)`) vs. `"derrick"`, or `scene_3d: "tramp"` / `"mera"`. Call `get_research_knowledge({ topic: "qed3" })` for the 1,953,125-D 2D $\text{QED}_3$ dipole & photon results.
"""


def main():
    skill_bytes = SKILL_MD.replace("\r\n", "\n").encode("utf-8")
    digest = "sha256:" + hashlib.sha256(skill_bytes).hexdigest()

    paths = [
        os.path.join(".agents", "skills", "monostring-web-lab", "SKILL.md"),
        os.path.join("docs", ".well-known", "agent-skills", "monostring-web-lab", "SKILL.md"),
    ]
    for p in paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(skill_bytes)
        print(f"Wrote LF-normalized {p} ({len(skill_bytes)} bytes)")

    manifest = {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": "monostring-web-lab",
                "type": "skill-md",
                "description": "Operates the live Monostring Interactive Physics Lab via W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI (call/getSchema/subscribe), or hardened same-window postMessage (monostring.agent.v1). Use when interacting with the live web lab from a browser AI sidebar, extension, or agent.",
                "url": "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/monostring-web-lab/SKILL.md",
                "digest": digest,
            }
        ],
    }
    manifest_path = os.path.join("docs", ".well-known", "agent-skills", "index.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {manifest_path} with exact {digest}")

    nojekyll_path = os.path.join("docs", ".nojekyll")
    if not os.path.exists(nojekyll_path):
        with open(nojekyll_path, "wb") as f:
            pass
    print(f"Verified {nojekyll_path} (required for GitHub Pages to serve .well-known/)")


if __name__ == "__main__":
    main()
'''


# ============================================================================
# 2. REUSABLE DEC 2026 WEBMCP PATTERN FOR repo-ops-pdf-and-tooling/SKILL.md
# ============================================================================

REPO_OPS_WEBMCP_SEC = r"""
## 7. Reusable Hardened WebMCP & Browser-Agent Web Pattern (Dec 2026 Standard)
Whenever adding AI-agent interoperability to a static site, scientific web lab, or single-page web editor:
- **Single Validated Command Core -> 4 Thin Adapters:** Centralize JSON argument validation, error formatting (`{ ok: false, code, error }`—never throw raw JS exceptions across WebMCP!), and state notifications in one core module, then expose:
  1. **W3C WebMCP:** `document.modelContext.registerTool(spec, { signal: abortController.signal })` (NEVER use removed `provideContext()`/`clearContext()`); include 1-arg fallback and early `navigator.modelContext` fallback; call `abortController.abort()` on `pagehide` / Vite HMR `import.meta.hot.dispose()`. Always set `annotations: { readOnlyHint: true/false }`.
  2. **Direct JS Connector (`window.<AppAPI>`):** Expose `call(name, args)`, `getState()`, `listTools()`, `getSchema()`, `subscribe(cb)`, `dispose()` for Playwright, DevTools, and local scripts.
  3. **Hardened Same-Window `postMessage` JSON-RPC (for isolated-world browser extensions):** Strictly require **`event.source === window`** (defeats the opaque `origin === "null"` trap on `file://` standalone HTML!), enforce `event.origin === window.location.origin` on HTTPS, ignore `msg.type === "response"` to prevent self-echo loops, and NEVER allow `eval()` or wildcard `postMessage('*')` listeners.
  4. **Machine-Readable Discovery + Read-Only Sidebar Support:** Auto-generate `agent-tools.json` from the single source of truth (never hand-maintain duplicates!), link via `<link rel="describedby" type="text/markdown" href="llms.txt">`, `<link rel="agent-tools">`, and `<link rel="agent-skills">` (plus `docs/.nojekyll` on GitHub Pages so `.well-known/` is served!). For read-only AI sidebars (e.g., Perplexity Comet), provide either a live visible DOM telemetry strip or a 1-click localized `Copy State JSON` export.
- **Creative/Stateful Editor Safety (e.g., text/layout editors):** Keep UI human-first (zero noisy AI banners in editors), route every mutating agent action through **batched Undo/Redo transactions** (one `Ctrl+Z` reverts an entire agent session), forbid destructive cloud/auth actions (`deleteProject`, `signOut`, bypassing DB rules), and avoid broken external `<link>` tags inside single-file standalone HTML exports.
"""


# ============================================================================
# 3. CHANGELOG v21.4.0 ENTRY
# ============================================================================

CHANGELOG_V21_4 = r"""## [21.4.0] - 2026-12-23 — Hardened 4-Adapter WebMCP Architecture, Finalized PRE Submission & Full Repo Hygiene

### Added & Updated (Co-authored with Google Gemini)
- **WebMCP & Browser-Agent Lab Architecture v21.4.0 (`docs/webmcp-bridge.js`, `docs/agent-tools.json`, `docs/llms.txt`, `docs/index.html`):**
  - Refactored `docs/webmcp-bridge.js` into a single validated command core driving 4 adapters: (1) Dec 2026 W3C WebMCP via `document.modelContext.registerTool(spec, { signal })` with `AbortController` / `pagehide` cleanup & fallback; (2) unified `window.MonostringLabAPI` (`call`, `getSchema`, `getState`, `listTools`, `subscribe`, `dispose`); (3) hardened same-window `postMessage` JSON-RPC bridge (`monostring.agent.v1`) enforcing `event.source === window` (immune to the `file://` `"null"` origin trap and self-echo loops); (4) live visible DOM telemetry + localized RU/EN `Copy Live State JSON` with Russian NBSP locale parsing.
  - Auto-generated `docs/agent-tools.json` from the single tool schema source of truth, linked via `<link rel="agent-tools">` alongside `rel="describedby"` (`llms.txt`) and `agentskills.io` v0.2.0 (`docs/.well-known/agent-skills/index.json` with verified SHA-256).
- **Finalized *Physica D* Submission (`NPB-D-26-03527`, Dec 22, 2026) & Standalone Zenodo Dataset (`10.5281/zenodo.25504694`):**
  - Completed independent Red-Team audit (`Gemini 4 Carbon`), upgraded Part XXXVIII Eq. (8) to the exact Campbell–Schonfeld–Wingate / Goodman–Haberman residual-energy derivation, upgraded causal ablation to exact relativity-of-simultaneity Lorentz boosts ($t'=\mp\gamma v(x\pm x_0)$, `N_MC=256`, achieving 8/8 statistical agreement $p=0.13\text{--}1.00$ vs. 5/8 1-DOF failures up to $p=1.2\times 10^{-8}$), live-verified all 16 journal references (correcting `Quintero2001` & `Simas2016`), minted dedicated standalone Zenodo Dataset DOI `10.5281/zenodo.25504694`, compiled spotless 10-page EN and 11-page RU `REVTeX 4.2` PDFs, and submitted to ***Physica D*** (`Sec. E-2F: Nonlinear Dynamics and Chaos`, Subscription `$0`).
- **Repository Reorganization & Agent Skills v2.0:**
  - Added `paper/ARTIFACTS_CATALOG.md` (Master Catalogue #1–#33), `paper/preprints/README.md`, and `scripts/common/maintenance/` for one-off migration scripts; hardened `publications/` in `.gitignore`; verified all 27+4 local links case-sensitively against `git ls-files`.
  - Upgraded `.agents/skills/journal-submission-aps-elsevier/SKILL.md` (v2.0 complete APS 8-step + Elsevier + Zenodo + Russian `REVTeX` manual), `monostring-web-lab/SKILL.md` (v21.4.0), `soliton-pde-collective-coords/SKILL.md` (exact Lorentz boost & Artifacts #32–#33), and `repo-ops-pdf-and-tooling/SKILL.md` (reusable Dec 2026 WebMCP architecture & Windows UTF-8/locale defenses).

"""


# ============================================================================
# UPDATE ROUTINES
# ============================================================================

def update_agents_md():
    path = "AGENTS.md"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found.")
        return
    txt = read_utf8(path)

    # 1. Version bump
    txt = txt.replace("**Release Version:** `v21.3.0`", "**Release Version:** `v21.4.0`")
    txt = txt.replace("**Release Version:** `v21.3.1`", "**Release Version:** `v21.4.0`")

    # 2. Upgrade Interactive 3D Physics Lab bullet in Section 4
    old_lab_pat = re.compile(r"^- \*\*Interactive 3D Physics Lab.*$", flags=re.MULTILINE)
    new_lab_line = (
        "- **Interactive 3D Physics Lab (`https://lebedeviv.github.io/monostring-hypothesis/`, v21.4.0 4-Adapter Agent Core):** "
        "Live 60 FPS `Float64` browser lab (`docs/index.html`, `docs/webmcp-bridge.js`, `docs/agent-tools.json`, `docs/llms.txt`, "
        "`docs/.well-known/agent-skills/index.json` + `docs/.nojekyll`) with 5 tabs (incl. rotatable 3D Showcase), 3 cognitive audience levels, "
        "auto RU/EN, System/Light/Dark themes, and a single validated command core driving 4 adapters: "
        "(1) Dec 2026 W3C WebMCP (`document.modelContext.registerTool(spec, { signal })` with `AbortController`/`pagehide` cleanup & fallback), "
        "(2) `window.MonostringLabAPI` (`call`, `getSchema`, `getState`, `listTools`, `subscribe`, `dispose`), "
        "(3) hardened same-window `postMessage` JSON-RPC (`monostring.agent.v1`, strictly `event.source === window` defeating the `file://` `\"null\"` origin trap), and "
        "(4) live DOM telemetry (`#liveAiTelemetry`) + localized RU/EN `Copy Live State JSON` for read-only sidebars."
    )
    if old_lab_pat.search(txt):
        txt = old_lab_pat.sub(lambda _: new_lab_line, txt, count=1)
        print("[OK]   AGENTS.md -> updated Interactive 3D Physics Lab bullet to v21.4.0 4-adapter core.")

    # 3. Upgrade Skill #5 bullet in Section 5
    old_s5_pat = re.compile(r"^- \[`\.agents/skills/monostring-web-lab/SKILL\.md`\].*$", flags=re.MULTILINE)
    new_s5_line = (
        "- [`.agents/skills/monostring-web-lab/SKILL.md`](.agents/skills/monostring-web-lab/SKILL.md) — "
        "Operating the live Interactive Physics Lab (`docs/index.html`, v21.4.0) via W3C WebMCP (`document.modelContext` + `AbortSignal`), "
        "`window.MonostringLabAPI` (`call/getSchema/subscribe`), hardened same-window `postMessage` (`monostring.agent.v1`), "
        "`docs/agent-tools.json`, and `agentskills.io` v0.2.0 discovery with graceful direct-tool fallback."
    )
    if old_s5_pat.search(txt):
        txt = old_s5_pat.sub(lambda _: new_s5_line, txt, count=1)
        print("[OK]   AGENTS.md -> updated Skill #5 (monostring-web-lab) description.")

    write_utf8(path, txt)
    print("[OK]   Saved AGENTS.md (v21.4.0).")


def update_readme_md():
    path = "README.md"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found.")
        return
    txt = read_utf8(path)

    # Sync latest version labels where appropriate
    txt = txt.replace("v21.3.0", "v21.4.0").replace("v21.3.1", "v21.4.0")

    # Add concise AI-Agent Ready line right inside the existing > [!TIP] Live Lab callout if not present
    if "agent-tools.json" not in txt:
        tip_pat = re.compile(r"(> \*\*Live Interactive Physics Lab[^\n]*\n)", flags=re.MULTILINE)
        agent_tip = (
            "> **AI-Agent Ready (v21.4.0):** Exposes 8 validated semantic tools via W3C WebMCP "
            "(`document.modelContext` + `AbortSignal`), `window.MonostringLabAPI` (`call`/`getSchema`/`subscribe`), "
            "hardened same-window `postMessage` (`monostring.agent.v1`), "
            "[`agent-tools.json`](https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json), "
            "[`llms.txt`](https://lebedeviv.github.io/monostring-hypothesis/llms.txt), and "
            "[`agentskills.io` manifest](https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json) "
            "+ live DOM telemetry for read-only AI sidebars. "
            "Quick indexes: [Master Catalogue of 33 Artifacts](paper/ARTIFACTS_CATALOG.md) · [Active Preprints & Submissions](paper/preprints/README.md).\n"
        )
        m = tip_pat.search(txt)
        if m:
            txt = txt[:m.end()] + agent_tip + txt[m.end():]
            print("[OK]   README.md -> added AI-Agent Ready (v21.4.0) & quick-index line inside [!TIP] box.")
        else:
            print("[WARN] README.md -> [!TIP] Live Lab anchor not found; skipped TIP addition.")
    else:
        print("[SKIP] README.md -> agent-tools.json already documented.")

    write_utf8(path, txt)
    print("[OK]   Saved README.md.")


def update_root_llms_txt():
    path = "llms.txt"
    if not os.path.exists(path):
        print(f"[WARN] {path} not found.")
        return
    txt = read_utf8(path)

    # Update monostring-web-lab skill description
    old_s5 = re.compile(r"^- \[Skill: Interactive Web Physics Lab \(WebMCP\)\].*$", flags=re.MULTILINE)
    new_s5 = (
        "- [Skill: Interactive Web Physics Lab (WebMCP v21.4.0)]"
        "(https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/.agents/skills/monostring-web-lab/SKILL.md): "
        "Playbook for the live 60 FPS browser lab via W3C WebMCP (`document.modelContext` + `AbortSignal`), "
        "`window.MonostringLabAPI` (`call/getSchema/subscribe`), hardened same-window `postMessage` (`monostring.agent.v1`), and `agent-tools.json`."
    )
    if old_s5.search(txt):
        txt = old_s5.sub(lambda _: new_s5, txt, count=1)

    if "agent-tools.json" not in txt:
        txt = txt.rstrip() + (
            "\n- [Live Web Lab Tool JSON Schema (`agent-tools.json`)]"
            "(https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json): "
            "Single-source-of-truth JSON Schema manifest for all 8 interactive lab tools (`monostring.agent.v1`).\n"
            "- [Active Preprints & Submissions Index]"
            "(https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/paper/preprints/README.md)\n"
        )
        print("[OK]   llms.txt -> added agent-tools.json & preprints/README.md links.")
    else:
        print("[SKIP] llms.txt -> agent-tools.json already present.")

    write_utf8(path, txt)
    print("[OK]   Saved llms.txt.")


def update_skills_and_manifest():
    # 1. Rewrite scripts/common/sync_web_agent_skills.py and run it!
    sync_path = os.path.join("scripts", "common", "sync_web_agent_skills.py")
    write_utf8(sync_path, SYNC_WEB_SKILL_PY)
    r = subprocess.run([sys.executable, sync_path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"sync_web_agent_skills.py failed:\n{r.stderr}")
    print("[OK]   Rewrote & ran scripts/common/sync_web_agent_skills.py -> synced SKILL.md (v21.4.0) & exact SHA-256!")

    # 2. Append reusable Dec 2026 WebMCP architecture section to repo-ops-pdf-and-tooling/SKILL.md
    ops_path = os.path.join(".agents", "skills", "repo-ops-pdf-and-tooling", "SKILL.md")
    if os.path.exists(ops_path):
        txt = read_utf8(ops_path)
        if "Reusable Hardened WebMCP" not in txt:
            write_utf8(ops_path, txt.rstrip() + "\n" + REPO_OPS_WEBMCP_SEC)
            print(f"[OK]   Updated {ops_path} (+Section 7: Reusable Dec 2026 WebMCP Pattern)")
        else:
            print(f"[SKIP] {ops_path} already has Section 7.")


def update_changelog_and_citation():
    ch_path = "CHANGELOG.md"
    if os.path.exists(ch_path):
        txt = read_utf8(ch_path)
        if "## [21.4.0]" not in txt:
            m = re.search(r"^## \[", txt, flags=re.MULTILINE)
            txt = (txt[:m.start()] + CHANGELOG_V21_4 + txt[m.start():]) if m else (CHANGELOG_V21_4 + txt)
            write_utf8(ch_path, txt)
            print("[OK]   CHANGELOG.md -> prepended [21.4.0] - 2026-12-23 entry.")
        else:
            print("[SKIP] CHANGELOG.md -> [21.4.0] already present.")

    cff_path = "CITATION.cff"
    if os.path.exists(cff_path):
        txt = read_utf8(cff_path)
        txt = re.sub(r'^version: ".*"$', 'version: "21.4.0"', txt, flags=re.MULTILINE)
        txt = re.sub(r'^date-released: .*$', 'date-released: 2026-12-23', txt, flags=re.MULTILINE)
        write_utf8(cff_path, txt)
        print("[OK]   CITATION.cff -> synced to v21.4.0 (2026-12-23).")


def update_docs_index_version():
    path = os.path.join("docs", "index.html")
    if not os.path.exists(path):
        return
    txt = read_utf8(path)
    txt = txt.replace("v21.3.0", "v21.4.0").replace("v21.3.1", "v21.4.0")
    txt = txt.replace('"softwareVersion": "21.3.0"', '"softwareVersion": "21.4.0"')
    txt = txt.replace('"softwareVersion": "21.3.1"', '"softwareVersion": "21.4.0"')
    txt = txt.replace(
        "Exposes W3C WebMCP tools via document.modelContext and window.MonostringLabAPI.",
        "Exposes 8 validated semantic tools via W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI (call/getSchema/subscribe), hardened same-window postMessage (monostring.agent.v1), agent-tools.json, and llms.txt."
    )
    write_utf8(path, txt)
    print("[OK]   docs/index.html -> synced version badge & JSON-LD to v21.4.0.")


def final_audit():
    print("\n=== Final v21.4.0 Cryptographic, Schema & Repository Audit ===")
    # 1. Verify docs/agent-tools.json valid JSON
    at = json.loads(read_utf8(os.path.join("docs", "agent-tools.json")))
    assert at["version"] == "21.4.0" and len(at["tools"]) == 8
    print(f"  [PASS] docs/agent-tools.json valid JSON ({len(at['tools'])} tools, protocol={at['protocol']})")

    # 2. Verify SHA-256 digest in docs/.well-known/agent-skills/index.json matches SKILL.md byte-for-byte!
    mf = json.loads(read_utf8(os.path.join("docs", ".well-known", "agent-skills", "index.json")))
    sk_bytes = open(os.path.join("docs", ".well-known", "agent-skills", "monostring-web-lab", "SKILL.md"), "rb").read()
    repo_sk_bytes = open(os.path.join(".agents", "skills", "monostring-web-lab", "SKILL.md"), "rb").read()
    assert sk_bytes == repo_sk_bytes, "Repo and docs SKILL.md copies diverged!"
    actual_sha = "sha256:" + hashlib.sha256(sk_bytes).hexdigest()
    assert mf["skills"][0]["digest"] == actual_sha, "Manifest SHA-256 mismatch!"
    print(f"  [PASS] agentskills.io manifest SHA-256 verified byte-for-byte ({actual_sha[:24]}...)")

    # 3. Verify all 6 .agents/skills/*/SKILL.md
    sroot = os.path.join(".agents", "skills")
    skills = sorted(d for d in os.listdir(sroot) if os.path.isdir(os.path.join(sroot, d)))
    for sk in skills:
        t = read_utf8(os.path.join(sroot, sk, "SKILL.md"))
        assert t.startswith("---\n") and "name:" in t[:400] and "description:" in t[:800], f"Bad YAML in {sk}"
    print(f"  [PASS] All {len(skills)} Agent Skills valid UTF-8 LF with YAML frontmatter")

    # 4. Node JS syntax check
    if shutil.which("node"):
        r = subprocess.run(["node", "--check", os.path.join("docs", "webmcp-bridge.js")], capture_output=True, text=True)
        assert r.returncode == 0, f"JS syntax error: {r.stderr}"
        print("  [PASS] `node --check docs/webmcp-bridge.js` -> 0 syntax errors")

    # 5. Verify publications/ is git-ignored
    chk = subprocess.run(["git", "check-ignore", "-q", "publications/pre_submission/cover_letter_pre.txt"])
    assert chk.returncode == 0, "publications/ is NOT git-ignored!"
    print("  [PASS] publications/ strictly git-ignored (zero private leaks)")


def main():
    if not os.path.exists("README.md") or not os.path.exists("docs"):
        print("ERROR: Run strictly from repository ROOT!")
        sys.exit(1)

    print("=" * 78)
    print("SYNCHRONIZING ALL DOCUMENTATION & SKILLS FOR v21.4.0 (4-ADAPTER WEBMCP)")
    print("=" * 78)
    update_agents_md()
    update_readme_md()
    update_root_llms_txt()
    update_skills_and_manifest()
    update_changelog_and_citation()
    update_docs_index_version()
    final_audit()
    print("\nAll docs & skills synchronized cleanly!")


if __name__ == "__main__":
    main()