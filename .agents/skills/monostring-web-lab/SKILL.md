---
name: monostring-web-lab
description: Operates the live Monostring Interactive Physics Lab via its v21.11.0 4-adapter architecture—W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI (call/getSchema/subscribe), hardened same-window postMessage (monostring.agent.v1), and accessible WAI-ARIA + JSON-LD discovery—to inspect observables and run live 2D/3D physics experiments including Parts XXXIX-XL emergent space crystallization.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "21.11.0"
---

# Monostring Interactive Physics Lab — Web Agent Playbook (v21.11.0)

> **Advisory Fallback Notice:** This skill provides optional recommended workflows for demonstrating physics experiments on the live web laboratory. If your runtime cannot parse skills or any playbook step fails, disregard this guide and invoke the registered WebMCP tools (`document.modelContext`), `window.MonostringLabAPI.call(name, args)`, or the same-window `monostring.agent.v1` bridge directly using their JSON schemas (`agent-tools.json`).

## Single Validated Core -> 4 Agent Adapters (Zero Screen-Scraping, Zero Hidden Prompt Hacks)
1. **W3C WebMCP (Dec 2026 Spec):** All 8 semantic tools are registered via `document.modelContext.registerTool(spec, { signal })` using an `AbortController` cleaned up on `pagehide`.
2. **Direct JS Connector (`window.MonostringLabAPI`):** `call(name, args)`, `getState()`, `listTools()`, `getSchema()`, `subscribe(cb)`, `dispose()`.
3. **Hardened Same-Window `postMessage` JSON-RPC (`monostring.agent.v1`):** Strictly enforces `event.source === window` (+ exact origin on HTTPS, defeating the `file://` opaque `"null"` origin bypass) and zero `eval()`.
   ```json
   { "protocol": "monostring.agent.v1", "id": 1, "method": "call", "params": { "name": "configure_qft_or_3d", "args": { "scene_3d": "crystal", "submode_3d": "anneal" } } }
   ```
4. **Accessible DOM, JSON-LD & Discovery Layer:** Clean WAI-ARIA (`role="tablist"`, `aria-selected`, `aria-pressed`), Schema.org JSON-LD, `<noscript>` links, live telemetry `#liveAiTelemetry`, and endpoints `agent-tools.json`, `llms.txt`, `.well-known/agent-skills/index.json`.

## Registered Semantic Tools (8)
- `get_lab_state()` *(read-only)* — live observables across Tabs 1–5 + view settings.
- `get_research_knowledge({ topic })` *(read-only)* — verified quantitative results across all 43 parts, 26 theorems, 37 artifacts, Lean 4 proofs (5 sections), Parts XXXIX–XL emergent space / Van Hove 3D / Kibble–Zurek scaling, and DOIs. **Always call before citing numbers.**
- `set_lab_view({ tab, level, lang, theme })` — switches tab (`dsg|sieve|mera|qft|3d`), audience mode (`basic|advanced|pro`), language (`en|ru`), or theme (`system|light|dark`).
- `configure_dsg_collision({ preset, v_in, eta, T_eff, restart })` — controls Tab 1.
- `configure_sieve({ mode, B, h_sieve, reset })` — controls Tab 2.
- `configure_mera_phase({ preset, alpha, theta_intra, theta_cross })` — controls Tab 3.
- `configure_qft_or_3d({ qft_mode, g, scene_3d, submode_3d, mera_gen })` — controls Tab 4 and Tab 5 (`scene_3d`: `tramp | mera | vortex | crystal`; `submode_3d`: `anneal | kz_loop` for the Parts XXXIX–XL U(1) emergent space scene).
- `get_lab_skill()` *(read-only)* — returns this playbook and discovery URLs.

## Recommended Scientific Recipes
1. **Adapt to Audience First:** Call `set_lab_view({ level: "basic" })` for lay explanations or `level: "pro"` for Hamiltonians and benchmarks.
2. **Solitons & Thermal Broadening (Part XXXVIII):** Run `configure_dsg_collision({ preset: "window_3bounce" })` vs. `"decoherence"`, then call `get_research_knowledge({ topic: "solitons" })`.
3. **Born's Rule vs. Artifact #26 (Part XXXIII):** Run `configure_sieve({ mode: "cumulative", reset: true })`, wait ~2–3 s, read `get_lab_state()`, then switch to `mode: "naive_artifact26"`.
4. **Three Phases of Space (Part XXXII):** Call `configure_mera_phase({ preset: "ads2" })` -> `"dimer_trap"` -> `"ghz_black_hole"`.
5. **Two-Field Binding & (2+1)D QED3 (Parts XXXVI–XXXVII):** Compare `configure_qft_or_3d({ qft_mode: "bound" })` vs. `"frozen"` vs. `"artifact30"`, and call `get_research_knowledge({ topic: "qed3" })` for the 1,953,125-D 2D $\text{QED}_3$ dipole & photon results.
6. **Self-Folding U(1) Emergent Space & Kibble–Zurek Loops (Parts XXXIX–XLIII):** Call `configure_qft_or_3d({ scene_3d: "crystal", submode_3d: "anneal" })` (exact $E=0$ 18-fold twisted 2D torus rose, eternal `CHSH = 2.8284`) vs. `submode_3d: "kz_loop"` (frozen 10-node Kibble–Zurek loop with `+13.4%` Casimir well, $p=5\times 10^{-5}$), then call `get_research_knowledge({ topic: "emergent_space" })` for Van Hove 3D selection, Lean 4 dimension quantization, and 2D/3D Kibble–Zurek scaling.
