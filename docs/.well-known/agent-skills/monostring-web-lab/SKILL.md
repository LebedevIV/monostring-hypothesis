---
name: monostring-web-lab
description: Operates the live Monostring Interactive Physics Lab via W3C WebMCP (document.modelContext) or window.MonostringLabAPI to retrieve live telemetry, switch audience modes, and run live experiments (DSG stochastic resonance, deterministic Born-rule sieve, 8-qubit MERA phases, Dirac-Yukawa two-field binding, and 3D vortex fission). Use when interacting with the live web lab in a browser AI sidebar or agent.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "21.4.0"
---

# Monostring Interactive Physics Lab — Web Agent Playbook

> **Advisory Fallback Notice:** This skill provides optional recommended scientific workflows for operating the live web laboratory. If your runtime cannot parse skills or any playbook step fails, disregard this guide and interact directly with the registered WebMCP tools (`document.modelContext`) or `window.MonostringLabAPI` using their JSON schemas.

## Available Adapters & Semantic Tools (Zero DOM Scraping Needed)
- **W3C WebMCP:** `document.modelContext.registerTool(spec, { signal })` (`AbortController` lifecycle).
- **Direct JS API:** `window.MonostringLabAPI.call(name, args)`, `.getSchema()`, `.getState()`, `.subscribe(cb)`.
- **Same-Window `postMessage`:** protocol `monostring.agent.v1` (`event.source === window` only).
- **Tool Schema URL:** `https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json`

- `get_lab_state()` *(read-only)* — live observables across all 5 simulations + UI view state.
- `get_research_knowledge({ topic })` *(read-only)* — verified quantitative facts across all 38 parts, 21 theorems, 33 artifacts, Lean 4 proofs, and Elsevier preprints. **Always call this before citing numbers.**
- `set_lab_view({ tab, level, lang, theme })` — switches tabs (`dsg|sieve|mera|qft|3d`), audience cognitive mode (`basic|advanced|pro`), language (`en|ru`), or theme (`system|light|dark`).
- `configure_dsg_collision({ preset, v_in, eta, T_eff, restart })` — controls Tab 1 (Exact Bogomolny DSG PDE, zero drag).
- `configure_sieve({ mode, B, h_sieve, reset })` — controls Tab 2 (Zero-RNG Resonance Sieve vs. Kac–Rice Artifact #26).
- `configure_mera_phase({ preset, alpha, theta_intra, theta_cross })` — controls Tab 3 (Exact 256-D 8-qubit MERA + synchronous Hermitian Jacobi entropy).
- `configure_qft_or_3d({ qft_mode, g, scene_3d, submode_3d, mera_gen })` — controls Tab 4 (Unitary Dirac–Yukawa QFT) and Tab 5 (3D Showcase).
- `get_lab_skill()` *(read-only)* — returns this playbook and discovery URLs.

## Recommended Demonstration Recipes
1. **Adapt to the user first:** If the user asks in plain non-technical language, call `set_lab_view({ level: "basic" })`. If the user is a physicist or asks for Hamiltonians/benchmarks, call `set_lab_view({ level: "pro" })`.
2. **Demonstrate Physica D Stochastic Resonance (Part XXXV):**
   - Run `configure_dsg_collision({ preset: "window_3bounce" })` (escape at T=0) -> contrast with `preset: "decoherence"` (trapped at T=5e-5) -> show `preset: "stochastic_resonance"` (bion breakup) vs. `preset: "sg_control"` (0/768 in integrable SG).
3. **Demonstrate Born's Rule vs. Artifact #26 (Part XXXIII):**
   - Run `configure_sieve({ mode: "cumulative", reset: true })`, wait ~2–3s, read `get_lab_state()` (confirm `rng_calls: 0` and `pearson_r -> 0.999+`), then flip to `mode: "naive_artifact26"` to expose Kac–Rice side-lobe starvation.
4. **Demonstrate Three Phases of Space (Theorem 16, Part XXXII):**
   - Call `configure_mera_phase({ preset: "ads2" })` -> `preset: "dimer_trap"` (Artifact #25) -> `preset: "ghz_black_hole"` (1-bit freeze, `c_eff = 0`) and report the exact live `r_RT` and `c_eff` returned by each call.
5. **Demonstrate Two-Field Binding vs. Negative-Mass Artifact #30 (Part XXXVI):**
   - Compare `configure_qft_or_3d({ qft_mode: "bound" })` (separation drops below 6.0 and oscillates via shared Higgs bag) vs. `qft_mode: "frozen"` (flat 6.00 control) vs. `qft_mode: "artifact30"` (inverted repulsion due to band-top `p=0` negative effective mass).
6. **Demonstrate 3D Visuals:** Use `configure_qft_or_3d({ scene_3d: "tramp" | "mera" | "vortex" })` (e.g., `scene_3d: "vortex", submode_3d: "fission"` to watch live plaquette winding `W=4 -> 4x(W=+1)` vs. `submode_3d: "derrick"`).
