#!/usr/bin/env python3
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
