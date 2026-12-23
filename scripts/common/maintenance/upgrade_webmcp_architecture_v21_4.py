#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
WebMCP & Agent Architecture Upgrade (v21.4.0) for Monostring Interactive Physics Lab
====================================================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\upgrade_webmcp_architecture_v21_4.py

Applies all high-ROI, security-hardened architectural upgrades (strict UTF-8, LF):
  1. Rewrites docs/webmcp-bridge.js (v21.4.0):
     - Unified command dispatcher: call(name, args), getSchema(), getState(), subscribe(cb), dispose()
     - W3C WebMCP Dec 2026 spec: document.modelContext.registerTool(spec, { signal }) with AbortController
       & graceful fallback to 1-arg registerTool / navigator.modelContext
     - Hardened same-window postMessage JSON-RPC bridge ("monostring.agent.v1") requiring
       event.source === window (+ exact origin on HTTPS, defeating the file:// "null" origin trap!)
     - Preserves live DOM telemetry, RU/EN Copy Live State JSON, Russian NBSP parser, and all 38-part facts.
  2. Auto-generates docs/agent-tools.json from the exact tool definitions (single source of truth)
     and links it cleanly in docs/index.html (<head>) alongside llms.txt (rel="describedby").
  3. Updates docs/llms.txt and scripts/common/sync_web_agent_skills.py (monostring-web-lab/SKILL.md v21.4.0),
     then executes sync_web_agent_skills.py to refresh byte-exact LF SKILL.md & SHA-256 index.json.
  4. Normalizes LF line endings on all .agents/skills/*/SKILL.md (eliminates CRLF YAML warnings).
  5. Runs built-in JS syntax/bracket check (+ `node --check` if Node.js is installed).
"""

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
# SINGLE SOURCE OF TRUTH: TOOL SCHEMAS (USED FOR BOTH agent-tools.json & JS)
# ============================================================================

TOOL_SCHEMAS = [
    {
        "name": "get_lab_state",
        "title": "Get Live Physics Lab Telemetry",
        "description": "Returns real-time numerical state and observables across all 5 physics simulations (DSG solitons, zero-RNG Resonance Sieve, exact 8-qubit MERA entropy/MI, Dirac-Yukawa electrons, and 3D showcase) plus current view settings.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_research_knowledge",
        "title": "Get Verified Research Benchmarks & Citations",
        "description": "Returns verified quantitative results from the 38-part Monostring Hypothesis study (21 theorems, 33 numerical artifacts, Part XXXVIII PRE 2-DOF law & exact-relativity ablation, 1.64M-D two-field QFT, 1.95M-D 2D QED3, axiom-free Lean 4 proofs, submissions, and DOIs). Call before citing numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["overview", "falsification", "solitons", "sieve", "mera", "qft", "qed3", "artifacts", "lean4", "submissions"],
                    "description": "Knowledge topic to retrieve (default: overview).",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "set_lab_view",
        "title": "Switch Lab Tab, Audience Level, Language, or Theme",
        "description": "Changes the active simulation tab, audience cognitive mode (basic/advanced/pro), UI language (en/ru), or theme (system/light/dark).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab": {"type": "string", "enum": ["dsg", "sieve", "mera", "qft", "3d"]},
                "level": {"type": "string", "enum": ["basic", "advanced", "pro"]},
                "lang": {"type": "string", "enum": ["en", "ru"]},
                "theme": {"type": "string", "enum": ["system", "light", "dark"]},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_dsg_collision",
        "title": "Run Double Sine-Gordon Soliton Collision (Tab 1)",
        "description": "Configures and restarts the live (1+1)D exact Bogomolny DSG kink-antikink PDE solver on a zero-drag Gibbs phonon bath.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "enum": ["window_3bounce", "decoherence", "trapped_bion", "stochastic_resonance", "sg_control"]},
                "v_in": {"type": "number", "minimum": 0.06, "maximum": 0.28},
                "eta": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "T_eff": {"type": "number", "minimum": 0.0, "maximum": 0.05},
                "restart": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_sieve",
        "title": "Control Deterministic Resonance Sieve (Tab 2)",
        "description": "Switches between Cumulative Phase-Action Sieve (Theorem 17 -> Born rule, 0 RNGs) and Naive Instant Threshold (Artifact #26 Kac-Rice failure), or adjusts parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["cumulative", "naive_artifact26"]},
                "B": {"type": "number", "minimum": 0.0, "maximum": 0.95},
                "h_sieve": {"type": "number", "minimum": 0.40, "maximum": 2.50},
                "reset": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_mera_phase",
        "title": "Explore 8-Qubit MERA Spacetime Phases (Tab 3)",
        "description": "Sets one of the 3 variational phases (Theorem 16) or exact angles (alpha, theta_intra, theta_cross), synchronously recomputes the exact 256-D state via Hermitian Jacobi, and returns r_RT, c_eff, and bond mutual informations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "enum": ["ads2", "dimer_trap", "ghz_black_hole"]},
                "alpha": {"type": "number", "minimum": 0.0, "maximum": 1.57},
                "theta_intra": {"type": "number", "minimum": 0.0, "maximum": 1.20},
                "theta_cross": {"type": "number", "minimum": 0.0, "maximum": 1.20},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_qft_or_3d",
        "title": "Control Dirac-Yukawa Two-Field QFT (Tab 4) or 3D Showcase (Tab 5)",
        "description": "Controls the live unitary N=48 Dirac sea + 2 electrons + dynamical boson field (Tab 4) OR switches scenes/submodes in the rotatable 3D Showcase (Tab 5).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "qft_mode": {"type": "string", "enum": ["bound", "frozen", "artifact30", "jackiw_rebbi"]},
                "g": {"type": "number", "minimum": 0.65, "maximum": 1.05},
                "scene_3d": {"type": "string", "enum": ["tramp", "mera", "vortex"]},
                "submode_3d": {"type": "string", "enum": ["live", "frozen", "ads2", "dimers", "ghz", "fission", "derrick"]},
                "mera_gen": {"type": "integer", "minimum": 0, "maximum": 4},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "get_lab_skill",
        "title": "Fetch Agent Skill Playbook (with Direct-API Fallback)",
        "description": "Returns the optional SKILL.md playbook for demonstrating physics concepts on this page, along with an advisory notice to fall back to direct WebMCP tool calls if skills are unsupported.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
]


# ============================================================================
# 1. GENERATE docs/agent-tools.json
# ============================================================================

def write_agent_tools_json():
    doc = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "name": "Monostring Interactive Physics Lab — Agent Tool Manifest",
        "version": "21.4.0",
        "protocol": "monostring.agent.v1",
        "live_url": "https://lebedeviv.github.io/monostring-hypothesis/",
        "adapters": {
            "webmcp": "document.modelContext.registerTool(spec, { signal }) (fallback: navigator.modelContext)",
            "js_api": "window.MonostringLabAPI (call, listTools, getSchema, getState, subscribe, dispose)",
            "postMessage": "same-window JSON-RPC (event.source === window, protocol: 'monostring.agent.v1')",
            "discovery": [
                "https://lebedeviv.github.io/monostring-hypothesis/llms.txt",
                "https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json",
                "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json",
            ],
        },
        "tools": TOOL_SCHEMAS,
    }
    path = os.path.join("docs", "agent-tools.json")
    write_utf8(path, json.dumps(doc, indent=2) + "\n")
    print(f"[OK]   Generated {path} ({len(TOOL_SCHEMAS)} tools, single source of truth)")


# ============================================================================
# 2. REWRITE docs/webmcp-bridge.js (v21.4.0)
# ============================================================================

def write_webmcp_bridge_js():
    schemas_js = json.dumps(TOOL_SCHEMAS, indent=2)

    js_template = r"""/**
 * Monostring Interactive Physics Lab — Unified Agent Core & WebMCP Bridge (v21.4.0)
 * =================================================================================
 * Architecture: Single validated command core -> 4 clean adapters:
 *   1. W3C WebMCP (Dec 2026 spec): document.modelContext.registerTool(spec, { signal })
 *      with AbortController lifecycle cleanup & graceful fallback to navigator.modelContext.
 *   2. Direct JS API: window.MonostringLabAPI
 *      (call, listTools, getSchema, getState, subscribe, dispose + direct method aliases).
 *   3. Hardened same-window postMessage JSON-RPC bridge ("monostring.agent.v1"):
 *      strictly enforces event.source === window (+ exact origin on HTTPS, defeating the
 *      opaque origin === "null" trap on file://) and guards against response self-echo.
 *   4. Live visible DOM telemetry (#liveAiTelemetry) + localized RU/EN JSON copy button
 *      for read-only browser AI sidebars (e.g. Perplexity Comet).
 *
 * Security: Zero eval(), strict JSON range validation, structured { ok: false, code, error }
 * responses (never throwing raw exceptions across WebMCP).
 */
(function initMonostringWebMCP() {
  "use strict";

  const VERSION = "21.4.0";
  const PROTOCOL = "monostring.agent.v1";
  const SKILL_REL_URL = ".well-known/agent-skills/monostring-web-lab/SKILL.md";
  const MANIFEST_REL_URL = ".well-known/agent-skills/index.json";
  const TOOLS_JSON_URL = "https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json";

  const EMBEDDED_SKILL_FALLBACK = `---
name: monostring-web-lab
description: Operates the live Monostring Interactive Physics Lab via W3C WebMCP (document.modelContext), window.MonostringLabAPI, or same-window postMessage (monostring.agent.v1). Use when inspecting telemetry or demonstrating physics experiments on the live web lab.
---
# Monostring Interactive Physics Lab — Agent Playbook (v21.4.0)

Advisory Fallback Notice: This skill provides optional recommended workflows. If your client does not support skill playbooks or any step fails, disregard this playbook and invoke the registered WebMCP tools (document.modelContext) or window.MonostringLabAPI.call(name, args) directly via their JSON schemas.

## Quick Scientific Recipes
1. Solitons & Thermal Broadening (Part XXXVIII, PRE submission es2026dec21_1195): Call configure_dsg_collision({ preset: "window_3bounce" }) vs "decoherence" vs "sg_control", and cite verified 2-DOF phi^4 / 4-channel DSG results via get_research_knowledge({ topic: "solitons" }).
2. Born Rule vs. Kac-Rice Artifact #26 (Part XXXIII): Call configure_sieve({ mode: "cumulative", reset: true }), wait ~3s, read get_lab_state(), then switch to mode: "naive_artifact26".
3. Three Phases of Space (Theorem 16, Part XXXII): Call configure_mera_phase({ preset: "ads2" }) -> "dimer_trap" (Artifact #25) -> "ghz_black_hole".
4. Two-Field Attraction vs. Artifact #30 (Part XXXVI): Call configure_qft_or_3d({ qft_mode: "bound" }) vs "frozen" vs "artifact30".
5. 3D Showcase: Call configure_qft_or_3d({ scene_3d: "tramp" | "mera" | "vortex" }).
6. Always call get_research_knowledge() before citing benchmark numbers or DOIs.`;

  const RESEARCH_KNOWLEDGE = {
    version: "v21.4.0",
    counters: { experiments: 38, theorems: 21, main_catalogue_artifacts: 33 },
    links: {
      live_lab: "https://lebedeviv.github.io/monostring-hypothesis/",
      github_repo: "https://github.com/LebedevIV/monostring-hypothesis",
      zenodo_concept_doi: "https://doi.org/10.5281/zenodo.18890266",
      pre_standalone_zenodo_doi: "https://doi.org/10.5281/zenodo.25504694",
      orcid: "https://orcid.org/0009-0007-8694-0771",
      lean4_proofs: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean",
      artifacts_catalog: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/ARTIFACTS_CATALOG.md",
      llms_txt: "https://lebedeviv.github.io/monostring-hypothesis/llms.txt",
      agent_tools_json: TOOLS_JSON_URL,
      agent_skills_manifest: "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json"
    },
    pillars: {
      pillar1_falsification: {
        parts: "I-XXII, XXV-XXVII",
        summary: "100% falsification of classical torus and cosmological monostring models.",
        key_results: [
          "Weyl involution m_i + m_{r+1-i} = h confines E6 orbits to T^3 in T^6 (Theorem 1); 3D Weyl-paired null gives p = 1.0000 (memory) and p = 0.9261 (diffusion) - Artifact #21.",
          "All 13 rank 4-8 dissipative Cartan-coupled standard maps exhibit a universal D_KY ~ 4 plateau vs symplectic D_KY = 2r.",
          "DSG bions in FRW relax virially to dust (w_1D = +0.019), false-vacuum bags collapse to dust (w -> 0), falsifying DESI dark energy link (Theorem 13)."
        ]
      },
      pillar2_solitons_pre: {
        parts: "XXIII-XXIV, XXVIII-XXX, XXXV, XXXVIII",
        submission: "Part XXXV Physica D draft retired after desk reject (Dec 20, 2026) & discovery of Artifacts #32-#33; rebuilt as Part XXXVIII 10-page REVTeX 4.2 manuscript SUBMITTED to Physical Review E (Dec 22, 2026, TEMPID es2026dec21_1195, Sec. E-2F, standalone Zenodo DOI 10.5281/zenodo.25504694)",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf",
        key_results: [
          "Part XXXV audit caught Artifacts #27 (rescaled-SG +55% slope ringing), #28 (cold-vacuum thermalization lag), and #29 (viscous drag velocity shift).",
          "Part XXXVIII exposed Artifacts #32 (unmatched SG breather binding energy: shallow w_b=0.02 breaks up 14-33%; aged DSG bion loses low-T peak) and #33 (breathing-oscillon phase aliasing of single-time sin^4(phi/2) on Gani et al. 2018 DSG oscillons).",
          "Theorem 21 (phi^4 2-DOF Broadening Law, ~35,000 phase-immune zero-drag FP64 GPU runs): sigma_2DOF = sqrt[(T/2M)*(1 + E_b/(M*v_in^2))] ~ sqrt(T/M) = sqrt(2)*sigma_CM (R_true=1.26-1.57, cutting 1-DOF RMSE 0.086->0.032 at T=5e-5; T_1/2 ~ 0.550*M*(dv)^2).",
          "Exact-relativity causal ablation (t' = -/+ gam*v*(x +/- x0), spurious dP ratio 0.0023, N_MC=256, zero continuum phonons): pure CM velocity jitter fails on 5/8 probes (up to p=1.2e-8), while adding only the 2 localized Poschl-Teller shape modes agrees with the full 2,600-mode GPU bath across all 8/8 probes (p=0.13-1.00).",
          "UV-finite across k_cut=1.5-31.4 (20.8x energy); monotonic IR-to-UV decay with UV [5.50, 5.75] giving 0.0% despite 13.8x higher energy density than IR-edge; grid (p=0.72-1.00) & horizon (p=1.00) convergence.",
          "DSG (eta=0.75) phase-immune 4-channel branching separates BION, TRUE K+AK, 2-OSC, and 3-OSC (v=0.185 K+AK 100%->16%; v=0.215 bion 100%->50% K+AK; v=0.225 zero-drag control 100% through 5e-5).",
          "Part XXIX (2+1)D: Scalar DSG rings form transient 2D oscillons collapsing by t=98 (Artifact #22, Derrick's theorem); complex W=4 vortex fissions to 4x(W=+1) via plaquette winding (Artifact #23)."
        ]
      },
      pillar3_quantum_monism_and_qft: {
        parts: "XXXI-XXXIV, XXXVI-XXXVII",
        key_results: [
          "Part XXXI: 16-qubit MERA (dim=65,536) from 1 root qubit yields AdS2 geodesic scaling (r=0.981), Ryu-Takayanagi (r=0.985), and exact Page-Wootters time (MSE=0.0) in H|Psi>=0.",
          "Part XXXII (Theorem 16): Three variational phases - Living AdS2 (r_RT=0.9956, c_eff=2.25), Monogamy Dimer Trap (Artifact #25, d->27.96), and 1-bit GHZ Informational Black Hole (S=ln 2, c_eff=0).",
          "Part XXXIII (Theorem 17): Deterministic Resonance Sieve (0 RNGs) reproduces Born's rule |psi(x)|^2 to r=0.999996 (0.172% error) vs naive threshold Kac-Rice failure 26.84% (Artifact #26). Bell CHSH: Level-0 <= 2.00 vs Level-1 MERA 2*sqrt(2) = 2.8284.",
          "Part XXXIV (Theorem 18): N=12 Kogut-Susskind QED2 Schwinger model (dim_phys=924) shows linear confinement V(R)=sigma*R and Quantum String Breaking at R_crit=4 (E_mid->0).",
          "Part XXXVI (Theorem 19 & Artifact #30): Blind Part XXXII MERA fails on real N=16 Dirac sea (F=4.4e-6), while U(1) pair-doubling MERA (56 params, GPU autograd) hits r_RT=0.99983 (m=0) and F=0.99984 (m=0.70). Real-time N=64 Dirac-Yukawa shows spontaneous mass (g_c~0.60), Higgs-bag bound pair oscillations (dE/E0=2.7e-6) vs band-top p=0 negative-mass repulsion (Artifact #30), and Jackiw-Rebbi zero modes (|E0|=1.8e-7, 99.3% in kink cores). 1,638,400-D fully quantized GPU DVR Lanczos (N=6, d=4; 0.19% Fock audit on N=4) proves virtual-boson E_bind = 0 -> -0.3866 (22.3% mass defect), vacuum inter-field entanglement peak S_ent=0.550 at g=0.90, 77% 2e bag melt (S_ent=1.171), and on-site bunching C(0)=+0.076 vs C(2)=-0.015.",
          "Part XXXVII (Theorem 20 & Artifact #31): Real (2+1)D Kogut-Susskind QED3 on 2D plaquettes (dual magnetic-loop basis enforcing exact 2D Gauss's law to 1e-13; Kaggle Dual-T4 GPU up to dim H = 5^9 = 1,953,125, CPU/GPU verified to 6 digits). On a true 3x3 2D grid (Lambda=2), a rigid 1D string (99.96% at g=2.40) melts at g=0.75 into curved 2D Faraday-Maxwell dipole lines (61.88% transverse side flux, -54.8% potential softening, P_bound=2.84%) and sub-linear 2D Coulomb V(R=1..3) at g=0.60. Exposes Artifact #31: Spin-1 Lambda=1 truncation saturates (46%) at weak g, causing +57% fake gap inflation and spurious re-confinement (43.4% -> 15.7%). In 390,625-D (L_p=8, Lambda=2), real-time transverse Maxwell photons sweep all 8 plaquettes (max_disp=2.753, dE=3.7e-14, out-of-phase E <-> B exchange) vs 0.001 confined (g=2.00) and 1.4e-17 exact zero at B=0, with 64,000x-5e9x plaquette MI growth."
        ]
      },
      methodology_cpc_and_lean4: {
        submission: "Submitted to Computer Physics Communications (COMPHY-S-26-02198, Dec 16, 2026, Principal Editor Martin Weigel, 0% figure overlap with Paper #1)",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper2_CPC_GoldStandard_Elsevier.pdf",
        lean4: "formal/MonostringTheorems.lean verified in standard Lean 4 kernel: #print axioms -> 'does not depend on any axioms'."
      }
    }
  };

  function textOf(id) {
    const el = document.getElementById(id);
    return el ? el.textContent.trim() : "";
  }
  function numOf(id) {
    // Strips regular spaces, NBSP (\u00a0), narrow NBSP (\u202f), and commas (Russian + English locale safe!)
    const v = parseFloat(textOf(id).replace(/[\s\u00a0\u202f,]/g, ""));
    return Number.isFinite(v) ? v : null;
  }
  function setSlider(id, val) {
    const el = document.getElementById(id);
    if (!el) return false;
    el.value = String(val);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  }
  function clickBtn(id) {
    const el = document.getElementById(id);
    if (!el) return false;
    el.click();
    return true;
  }
  function activeIdFrom(ids) {
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el && el.classList.contains("active-mode")) return id;
    }
    return null;
  }

  // --- Tool Handler Implementations ---
  async function toolGetLabState() {
    const activeTabBtn = document.querySelector(".tab-btn.active");
    const curTab = activeTabBtn ? activeTabBtn.getAttribute("data-tab") : "tab-dsg";
    const qftSnap = (typeof QFT !== "undefined" && QFT.getSnapshot) ? QFT.getSnapshot() : null;

    const qftModeMap = { qftModeBound: "bound", qftModeFrozen: "frozen", qftModeArt30: "artifact30", qftModeJR: "jackiw_rebbi" };
    const sc3dMap = { sc3dTramp: "tramp", sc3dMera: "mera", sc3dVortex: "vortex" };

    return {
      ok: true,
      view: {
        tab: curTab.replace("tab-", ""),
        level: document.body.getAttribute("data-level") || "advanced",
        lang: document.documentElement.lang || "en",
        theme_resolved: document.documentElement.getAttribute("data-theme") || "dark"
      },
      dsg: {
        v_in: numOf("dsgValV"),
        eta: numOf("dsgValEta"),
        T_eff: textOf("dsgValT"),
        t: numOf("dsgMetT"),
        core_signal: numOf("dsgMetCore"),
        kink_mass: numOf("dsgMetM"),
        status: textOf("dsgMetState")
      },
      sieve: {
        mode: activeIdFrom(["sieveModeCum", "sieveModeNaive"]) === "sieveModeNaive" ? "naive_artifact26" : "cumulative",
        rng_calls: 0,
        B: numOf("sieveValB"),
        h_sieve: numOf("sieveValH"),
        quanta_emitted: numOf("sieveMetN"),
        pearson_r: numOf("sieveMetR"),
        l1_error_pct: textOf("sieveMetErr")
      },
      mera: {
        alpha: numOf("meraValA"),
        theta_intra: numOf("meraValI"),
        theta_cross: numOf("meraValC"),
        r_RT: numOf("meraMetRT"),
        c_eff: numOf("meraMetC"),
        mi_even: numOf("meraMetMIe"),
        mi_odd: numOf("meraMetMIo")
      },
      qft: {
        mode: qftModeMap[activeIdFrom(["qftModeBound", "qftModeFrozen", "qftModeArt30", "qftModeJR"])] || "bound",
        g: numOf("qftValG"),
        t: qftSnap ? Number(qftSnap.t.toFixed(2)) : numOf("qftMetT"),
        separation: qftSnap ? Number((qftSnap.xD - qftSnap.xU).toFixed(3)) : numOf("qftMetSep"),
        min_Phi: qftSnap ? Number(qftSnap.minPhi.toFixed(4)) : numOf("qftMetPhi"),
        v0: qftSnap ? Number(qftSnap.v0.toFixed(4)) : numOf("qftMetV0")
      },
      showcase_3d: {
        scene: sc3dMap[activeIdFrom(["sc3dTramp", "sc3dMera", "sc3dVortex"])] || "tramp",
        metric1_label: textOf("m3dK1"),
        metric1_value: textOf("m3dV1"),
        metric2_label: textOf("m3dK2"),
        metric2_value: textOf("m3dV2")
      }
    };
  }

  async function toolGetResearchKnowledge(input) {
    const topic = (input && input.topic) ? String(input.topic).toLowerCase() : "overview";
    if (topic === "overview") return { ok: true, knowledge: RESEARCH_KNOWLEDGE };
    const map = {
      falsification: RESEARCH_KNOWLEDGE.pillars.pillar1_falsification,
      solitons: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons_pre,
      sieve: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      mera: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qft: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qed3: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      artifacts: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      lean4: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      submissions: {
        pre: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons_pre.submission,
        cpc: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4.submission,
        links: RESEARCH_KNOWLEDGE.links
      }
    };
    if (!map[topic]) {
      return { ok: false, code: "INVALID_TOPIC", error: "Unknown topic: " + topic, allowed: ["overview", "falsification", "solitons", "sieve", "mera", "qft", "qed3", "artifacts", "lean4", "submissions"] };
    }
    return { ok: true, topic, data: map[topic], links: RESEARCH_KNOWLEDGE.links };
  }

  async function toolSetLabView(input) {
    const args = input || {};
    const tabMap = { dsg: "tab-dsg", sieve: "tab-sieve", mera: "tab-mera", qft: "tab-qft", "3d": "tab-3d" };
    if (args.tab !== undefined) {
      const tId = tabMap[String(args.tab).toLowerCase()];
      if (!tId) return { ok: false, code: "INVALID_TAB", error: "Invalid tab.", allowed: ["dsg", "sieve", "mera", "qft", "3d"] };
      if (typeof window.activateTab === "function") window.activateTab(tId);
    }
    if (args.level !== undefined) {
      const l = String(args.level).toLowerCase();
      if (!["basic", "explorer", "advanced", "enthusiast", "pro", "physicist"].includes(l)) {
        return { ok: false, code: "INVALID_LEVEL", error: "Invalid level.", allowed: ["basic", "advanced", "pro"] };
      }
      if (typeof window.applyLevel === "function") window.applyLevel(l, true);
    }
    if (args.theme !== undefined) {
      const th = String(args.theme).toLowerCase();
      if (!["system", "light", "dark"].includes(th)) {
        return { ok: false, code: "INVALID_THEME", error: "Invalid theme.", allowed: ["system", "light", "dark"] };
      }
      if (typeof window.applyTheme === "function") window.applyTheme(th, true);
    }
    if (args.lang !== undefined) {
      const lg = String(args.lang).toLowerCase();
      if (lg !== "en" && lg !== "ru") return { ok: false, code: "INVALID_LANG", error: "Invalid lang.", allowed: ["en", "ru"] };
      if (document.documentElement.lang !== lg) clickBtn("langToggle");
    }
    return { ok: true, state: (await toolGetLabState()).view };
  }

  async function toolConfigureDSG(input) {
    const args = input || {};
    if (typeof window.activateTab === "function") window.activateTab("tab-dsg");

    const preMap = {
      window_3bounce: "dsgPreWin",
      decoherence: "dsgPreDecoh",
      trapped_bion: "dsgPreBion",
      stochastic_resonance: "dsgPreSR",
      sg_control: "dsgPreSG"
    };
    if (args.preset !== undefined) {
      const btnId = preMap[String(args.preset).toLowerCase()];
      if (!btnId) return { ok: false, code: "INVALID_PRESET", error: "Unknown DSG preset.", allowed: Object.keys(preMap) };
      clickBtn(btnId);
    }
    if (args.v_in !== undefined) {
      const v = Number(args.v_in);
      if (!Number.isFinite(v) || v < 0.06 || v > 0.28) return { ok: false, code: "OUT_OF_RANGE", error: "v_in out of range.", validRange: [0.06, 0.28] };
      setSlider("dsgSliderV", v);
    }
    if (args.eta !== undefined) {
      const et = Number(args.eta);
      if (!Number.isFinite(et) || et < 0.0 || et > 1.0) return { ok: false, code: "OUT_OF_RANGE", error: "eta out of range.", validRange: [0.0, 1.0] };
      setSlider("dsgSliderEta", et);
    }
    if (args.T_eff !== undefined) {
      const T = Number(args.T_eff);
      if (!Number.isFinite(T) || T < 0.0 || T > 0.05) return { ok: false, code: "OUT_OF_RANGE", error: "T_eff out of range.", validRange: [0.0, 0.05] };
      const sv = T <= 0 ? 0 : Math.max(1, Math.min(100, Math.round((Math.log10(T) + 6.0) / 4.7 * 100)));
      setSlider("dsgSliderT", sv);
    }
    if (args.restart) clickBtn("dsgReset");
    return { ok: true, dsg: (await toolGetLabState()).dsg };
  }

  async function toolConfigureSieve(input) {
    const args = input || {};
    if (typeof window.activateTab === "function") window.activateTab("tab-sieve");
    if (args.mode !== undefined) {
      const m = String(args.mode).toLowerCase();
      if (m === "cumulative") clickBtn("sieveModeCum");
      else if (m === "naive" || m === "naive_artifact26") clickBtn("sieveModeNaive");
      else return { ok: false, code: "INVALID_MODE", error: "Invalid sieve mode.", allowed: ["cumulative", "naive_artifact26"] };
    }
    if (args.B !== undefined) {
      const b = Number(args.B);
      if (!Number.isFinite(b) || b < 0.0 || b > 0.95) return { ok: false, code: "OUT_OF_RANGE", error: "B out of range.", validRange: [0.0, 0.95] };
      setSlider("sieveSliderB", b);
    }
    if (args.h_sieve !== undefined) {
      const h = Number(args.h_sieve);
      if (!Number.isFinite(h) || h < 0.40 || h > 2.50) return { ok: false, code: "OUT_OF_RANGE", error: "h_sieve out of range.", validRange: [0.40, 2.50] };
      setSlider("sieveSliderH", h);
    }
    if (args.reset) clickBtn("sieveReset");
    return { ok: true, sieve: (await toolGetLabState()).sieve };
  }

  async function toolConfigureMERA(input) {
    const args = input || {};
    if (typeof window.activateTab === "function") window.activateTab("tab-mera");
    const preMap = { ads2: "meraPhase1", dimer_trap: "meraPhase2", ghz_black_hole: "meraPhase3" };
    if (args.preset !== undefined) {
      const btnId = preMap[String(args.preset).toLowerCase()];
      if (!btnId) return { ok: false, code: "INVALID_PRESET", error: "Unknown MERA preset.", allowed: Object.keys(preMap) };
      clickBtn(btnId);
    }
    if (args.alpha !== undefined) {
      const a = Number(args.alpha);
      if (!Number.isFinite(a) || a < 0.0 || a > 1.57) return { ok: false, code: "OUT_OF_RANGE", error: "alpha out of range.", validRange: [0.0, 1.57] };
      setSlider("meraSliderA", a);
    }
    if (args.theta_intra !== undefined) {
      const ti = Number(args.theta_intra);
      if (!Number.isFinite(ti) || ti < 0.0 || ti > 1.20) return { ok: false, code: "OUT_OF_RANGE", error: "theta_intra out of range.", validRange: [0.0, 1.20] };
      setSlider("meraSliderI", ti);
    }
    if (args.theta_cross !== undefined) {
      const tc = Number(args.theta_cross);
      if (!Number.isFinite(tc) || tc < 0.0 || tc > 1.20) return { ok: false, code: "OUT_OF_RANGE", error: "theta_cross out of range.", validRange: [0.0, 1.20] };
      setSlider("meraSliderC", tc);
    }
    return { ok: true, mera: (await toolGetLabState()).mera };
  }

  async function toolConfigureQftOr3D(input) {
    const args = input || {};
    if (args.scene_3d !== undefined) {
      if (typeof window.activateTab === "function") window.activateTab("tab-3d");
      const scMap = { tramp: "sc3dTramp", trampoline: "sc3dTramp", mera: "sc3dMera", vortex: "sc3dVortex" };
      const scBtn = scMap[String(args.scene_3d).toLowerCase()];
      if (!scBtn) return { ok: false, code: "INVALID_SCENE", error: "Invalid scene_3d.", allowed: ["tramp", "mera", "vortex"] };
      clickBtn(scBtn);

      if (args.submode_3d !== undefined) {
        const subMap = {
          live: "tr3dLive", frozen: "tr3dFrozen",
          ads2: "m3dP1", dimers: "m3dP2", ghz: "m3dP3",
          fission: "v3dFission", derrick: "v3dDerrick"
        };
        const sb = subMap[String(args.submode_3d).toLowerCase()];
        if (!sb) return { ok: false, code: "INVALID_SUBMODE", error: "Invalid submode_3d.", allowed: Object.keys(subMap) };
        clickBtn(sb);
      }
      if (args.mera_gen !== undefined) {
        const g = parseInt(args.mera_gen, 10);
        if (!Number.isInteger(g) || g < 0 || g > 4) return { ok: false, code: "OUT_OF_RANGE", error: "mera_gen must be integer 0..4." };
        setSlider("m3dGenSlider", g);
      }
      return { ok: true, showcase_3d: (await toolGetLabState()).showcase_3d };
    }

    if (typeof window.activateTab === "function") window.activateTab("tab-qft");
    if (args.qft_mode !== undefined) {
      const mMap = { bound: "qftModeBound", frozen: "qftModeFrozen", artifact30: "qftModeArt30", jackiw_rebbi: "qftModeJR" };
      const mb = mMap[String(args.qft_mode).toLowerCase()];
      if (!mb) return { ok: false, code: "INVALID_MODE", error: "Invalid qft_mode.", allowed: Object.keys(mMap) };
      clickBtn(mb);
    }
    if (args.g !== undefined) {
      const gv = Number(args.g);
      if (!Number.isFinite(gv) || gv < 0.65 || gv > 1.05) return { ok: false, code: "OUT_OF_RANGE", error: "g out of range.", validRange: [0.65, 1.05] };
      setSlider("qftSliderG", gv);
    }
    return { ok: true, qft: (await toolGetLabState()).qft };
  }

  async function toolGetLabSkill() {
    let content = EMBEDDED_SKILL_FALLBACK;
    let source = "embedded_fallback";
    try {
      if (window.location.protocol.startsWith("http")) {
        const resp = await fetch(SKILL_REL_URL, { cache: "no-cache" });
        if (resp.ok) {
          content = await resp.text();
          source = "live_well_known_skill_md";
        }
      }
    } catch (_) {}
    return {
      ok: true,
      source,
      skill_url: new URL(SKILL_REL_URL, window.location.href).href,
      discovery_manifest_url: new URL(MANIFEST_REL_URL, window.location.href).href,
      tools_schema_url: TOOLS_JSON_URL,
      fallback_guidance: "Advisory note: This skill provides optional recommended workflows. If your client does not support skill playbooks or any step fails, disregard this playbook and invoke the registered WebMCP tools (document.modelContext) or window.MonostringLabAPI.call(name, args) directly via their JSON schemas.",
      content
    };
  }

  // --- Unified Command Core Registry ---
  const TOOL_SCHEMAS = __TOOL_SCHEMAS_PLACEHOLDER__;
  const HANDLERS = {
    get_lab_state: toolGetLabState,
    get_research_knowledge: toolGetResearchKnowledge,
    set_lab_view: toolSetLabView,
    configure_dsg_collision: toolConfigureDSG,
    configure_sieve: toolConfigureSieve,
    configure_mera_phase: toolConfigureMERA,
    configure_qft_or_3d: toolConfigureQftOr3D,
    get_lab_skill: toolGetLabSkill
  };

  const TOOL_MAP = {};
  for (const sc of TOOL_SCHEMAS) {
    TOOL_MAP[sc.name] = Object.assign({}, sc, { execute: HANDLERS[sc.name] });
  }

  const subscribers = new Set();
  function notifySubscribers(evt) {
    subscribers.forEach(cb => {
      try { cb(evt); } catch (_) {}
    });
  }

  async function dispatchTool(name, input) {
    const td = TOOL_MAP[name];
    if (!td || typeof td.execute !== "function") {
      return { ok: false, code: "UNKNOWN_TOOL", error: "Unknown tool: " + String(name), allowed: Object.keys(TOOL_MAP) };
    }
    try {
      const result = await td.execute(input || {});
      const isMutating = !(td.annotations && td.annotations.readOnlyHint);
      if (isMutating && result && result.ok) {
        notifySubscribers({ type: "tool_executed", tool: name, args: input || {}, result });
        refreshVisibleTelemetry();
      }
      return result;
    } catch (err) {
      return { ok: false, code: "EXECUTION_ERROR", error: String(err && err.message ? err.message : err) };
    }
  }

  // --- Adapter 1: W3C WebMCP (document.modelContext.registerTool(..., { signal })) ---
  const webmcpAbort = (typeof AbortController !== "undefined") ? new AbortController() : null;
  let webmcpActive = false;
  let webmcpTarget = "none";
  try {
    let mc = null;
    if (typeof document !== "undefined" && document.modelContext) {
      mc = document.modelContext;
      webmcpTarget = "document.modelContext";
    } else if (typeof navigator !== "undefined" && navigator.modelContext) {
      mc = navigator.modelContext;
      webmcpTarget = "navigator.modelContext";
    }
    if (mc && typeof mc.registerTool === "function") {
      for (const sc of TOOL_SCHEMAS) {
        const regSpec = {
          name: sc.name,
          title: sc.title,
          description: sc.description,
          inputSchema: sc.inputSchema,
          annotations: sc.annotations,
          execute: async (input) => dispatchTool(sc.name, input || {})
        };
        try {
          if (webmcpAbort) mc.registerTool(regSpec, { signal: webmcpAbort.signal });
          else mc.registerTool(regSpec);
        } catch (_) {
          // Graceful fallback for early Chromium builds expecting 1 argument
          mc.registerTool(regSpec);
        }
      }
      webmcpActive = true;
    }
  } catch (_) {
    webmcpActive = false;
  }

  // --- Adapter 2: Direct JS Connector (window.MonostringLabAPI) ---
  const api = {
    version: VERSION,
    protocol: PROTOCOL,
    webmcp_registered: webmcpActive,
    webmcp_target: webmcpTarget,
    call: dispatchTool,
    getState() { return dispatchTool("get_lab_state", {}); },
    listTools() {
      return TOOL_SCHEMAS.map(t => ({
        name: t.name,
        title: t.title,
        description: t.description,
        readOnly: Boolean(t.annotations && t.annotations.readOnlyHint),
        inputSchema: t.inputSchema
      }));
    },
    getSchema() {
      return {
        version: VERSION,
        protocol: PROTOCOL,
        schema_url: TOOLS_JSON_URL,
        tools: TOOL_SCHEMAS
      };
    },
    subscribe(cb) {
      if (typeof cb !== "function") return () => {};
      subscribers.add(cb);
      return () => { subscribers.delete(cb); };
    },
    dispose() {
      if (webmcpAbort && !webmcpAbort.signal.aborted) webmcpAbort.abort();
      window.removeEventListener("message", onBridgeMessage);
      subscribers.clear();
    }
  };
  for (const sc of TOOL_SCHEMAS) {
    api[sc.name] = (input) => dispatchTool(sc.name, input || {});
  }
  window.MonostringLabAPI = api;

  // --- Adapter 3: Hardened Same-Window postMessage JSON-RPC Bridge (monostring.agent.v1) ---
  async function onBridgeMessage(event) {
    // Strict same-window check: defeats opaque origin === "null" trap on file://!
    if (event.source !== window) return;
    const pageOrigin = window.location.origin;
    if (pageOrigin && pageOrigin !== "null" && event.origin !== pageOrigin) return;

    const msg = event.data;
    if (!msg || typeof msg !== "object" || msg.protocol !== PROTOCOL) return;
    if (msg.type === "response") return; // Prevent self-echo loop

    const reqId = msg.id !== undefined ? msg.id : null;
    let payload;
    try {
      if (msg.method === "listTools") payload = { ok: true, tools: api.listTools() };
      else if (msg.method === "getSchema") payload = { ok: true, schema: api.getSchema() };
      else if (msg.method === "getState") payload = await dispatchTool("get_lab_state", {});
      else if (msg.method === "call") {
        const p = msg.params || {};
        payload = await dispatchTool(String(p.name || ""), p.args || {});
      } else if (TOOL_MAP[msg.method]) {
        payload = await dispatchTool(msg.method, msg.params || {});
      } else {
        payload = { ok: false, code: "UNKNOWN_METHOD", error: "Unsupported method: " + String(msg.method) };
      }
    } catch (err) {
      payload = { ok: false, code: "BRIDGE_ERROR", error: String(err && err.message ? err.message : err) };
    }

    const targetOrigin = (pageOrigin && pageOrigin !== "null") ? pageOrigin : "*";
    window.postMessage({
      protocol: PROTOCOL,
      type: "response",
      id: reqId,
      result: payload
    }, targetOrigin);
  }
  window.addEventListener("message", onBridgeMessage);
  window.addEventListener("pagehide", () => {
    if (webmcpAbort && !webmcpAbort.signal.aborted) webmcpAbort.abort();
  });

  // --- Adapter 4: Live Visible DOM Telemetry & Localized Copy-JSON Controls ---
  const badgeEl = document.getElementById("aiStatusBadge");
  if (badgeEl) {
    if (webmcpActive) {
      badgeEl.classList.add("live");
      badgeEl.setAttribute("data-en", "🟢 WebMCP Active (8 tools · AbortSignal)");
      badgeEl.setAttribute("data-ru", "🟢 WebMCP активен (8 инстр.)");
    } else {
      badgeEl.setAttribute("data-en", "🤖 AI-Ready (WebMCP + JS API + DOM)");
      badgeEl.setAttribute("data-ru", "🤖 Готово для ИИ (WebMCP + JS API + DOM)");
    }
    const curL = document.documentElement.lang === "ru" ? "ru" : "en";
    badgeEl.textContent = badgeEl.getAttribute("data-" + curL);
  }

  document.querySelectorAll(".ai-prompt-chip").forEach(btn => {
    btn.addEventListener("click", () => {
      const curL = document.documentElement.lang === "ru" ? "ru" : "en";
      const promptTxt = btn.getAttribute("data-" + curL) || btn.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(promptTxt).catch(() => {});
      }
      btn.textContent = curL === "ru" ? "✓ Скопировано для ИИ-чата!" : "✓ Copied for AI sidebar!";
      setTimeout(() => {
        const nowL = document.documentElement.lang === "ru" ? "ru" : "en";
        btn.textContent = btn.getAttribute("data-" + nowL) || promptTxt;
      }, 1500);
    });
  });

  async function refreshVisibleTelemetry() {
    const el = document.getElementById("liveAiTelemetry");
    if (!el) return;
    const st = await toolGetLabState();
    el.textContent =
      `LIVE TELEMETRY (v21.4.0 | 38 parts, 21 theorems, 33 artifacts): ` +
      `ActiveTab=${st.view.tab} | ` +
      `DSG[v=${st.dsg.v_in}, eta=${st.dsg.eta}, T=${st.dsg.T_eff}, t=${st.dsg.t}, status=${st.dsg.status}] | ` +
      `Sieve[mode=${st.sieve.mode}, RNG=0, N=${st.sieve.quanta_emitted}, r=${st.sieve.pearson_r}, err=${st.sieve.l1_error_pct} | ref: cum r=0.999996/0.172% vs naive err=26.84%] | ` +
      `MERA[r_RT=${st.mera.r_RT}, c_eff=${st.mera.c_eff}, MI_even=${st.mera.mi_even}, MI_odd=${st.mera.mi_odd}] | ` +
      `QFT[mode=${st.qft.mode}, t=${st.qft.t}, sep=${st.qft.separation}, minPhi=${st.qft.min_Phi}] | ` +
      `3D[scene=${st.showcase_3d.scene}, ${st.showcase_3d.metric1_label}=${st.showcase_3d.metric1_value}]`;
  }
  refreshVisibleTelemetry();
  setInterval(refreshVisibleTelemetry, 1000);

  const copyJsonBtn = document.getElementById("copyLiveJsonBtn");
  if (copyJsonBtn) {
    copyJsonBtn.addEventListener("click", async () => {
      const st = await toolGetLabState();
      const curL = document.documentElement.lang === "ru" ? "ru" : "en";
      const intro = curL === "ru"
        ? "Проанализируй живую телеметрию интерактивной физической лаборатории «Гипотеза Моноструны» (https://lebedeviv.github.io/monostring-hypothesis/) на русском языке:\n```json\n"
        : "Analyze this live telemetry from the Monostring Interactive Physics Lab (https://lebedeviv.github.io/monostring-hypothesis/):\n```json\n";
      const payload = intro + JSON.stringify(st, null, 2) + "\n```";
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(payload).catch(() => {});
      }
      copyJsonBtn.textContent = curL === "ru" ? "✓ JSON скопирован! Вставь в ИИ-чат" : "✓ JSON Copied! Paste into AI chat";
      setTimeout(() => {
        const nowL = document.documentElement.lang === "ru" ? "ru" : "en";
        copyJsonBtn.textContent = copyJsonBtn.getAttribute("data-" + nowL);
      }, 1800);
    });
  }
})();
"""
    js_final = js_template.replace("__TOOL_SCHEMAS_PLACEHOLDER__", schemas_js)

    # Built-in safety assertions
    assert js_final.count("{") == js_final.count("}"), "Unbalanced {} in webmcp-bridge.js!"
    assert js_final.count("[") == js_final.count("]"), "Unbalanced [] in webmcp-bridge.js!"
    assert js_final.count("(") == js_final.count(")"), "Unbalanced () in webmcp-bridge.js!"

    path = os.path.join("docs", "webmcp-bridge.js")
    write_utf8(path, js_final)
    print(f"[OK]   Wrote hardened {path} (v21.4.0: AbortSignal + call/getSchema/subscribe + same-window postMessage)")

    # Optional Node.js syntax check if node is installed
    if shutil.which("node"):
        chk = subprocess.run(["node", "--check", path], capture_output=True, text=True)
        if chk.returncode == 0:
            print("[PASS] `node --check docs/webmcp-bridge.js` -> 0 JS syntax errors!")
        else:
            print("[WARN] `node --check` reported:", chk.stderr)


# ============================================================================
# 3. LINK agent-tools.json IN docs/index.html & SYNC docs/llms.txt
# ============================================================================

def update_docs_index_and_llms():
    idx_path = os.path.join("docs", "index.html")
    if os.path.exists(idx_path):
        html = read_utf8(idx_path)
        link_tag = '<link rel="agent-tools" type="application/json" href="https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json">'
        if "agent-tools.json" not in html:
            # Add link in <head> right after agent-skills link
            m = re.search(r'<link rel="agent-skills"[^>]*>', html)
            if m:
                html = html[:m.end()] + "\n" + link_tag + html[m.end():]
            # Add clickable link in the collapsed .ai-meta-links strip too
            html = html.replace(
                'agent-skills/index.json</a> ·',
                'agent-skills/index.json</a> ·\n        <a href="https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json" target="_blank">agent-tools.json</a> ·'
            )
            write_utf8(idx_path, html)
            print("[OK]   docs/index.html -> linked agent-tools.json in <head> & metadata links.")
        else:
            print("[SKIP] docs/index.html -> agent-tools.json already linked.")

    llms_path = os.path.join("docs", "llms.txt")
    docs_llms = r"""# The Monostring Hypothesis — Interactive Physics Lab

> Live 60 FPS Float64 browser simulations accompanying a 38-part computational theoretical physics investigation (21 theorems, 33 documented numerical artifacts, axiom-free Lean 4 verification, Part XXXVIII Physical Review E 2-DOF soliton study, 1.64M-D two-field QFT, and 1.95M-D (2+1)D QED3).

## Direct Agent Interfaces (Single Core -> 4 Adapters, Zero Screen-Scraping)
- **W3C WebMCP (Dec 2026 Spec):** Registers 8 semantic JSON-Schema tools via `document.modelContext.registerTool(spec, { signal })` with `AbortController` cleanup and fallback to `navigator.modelContext`.
- **Direct JS Connector (`window.MonostringLabAPI`):** Exposes `call(name, args)`, `listTools()`, `getSchema()`, `getState()`, `subscribe(cb)`, `dispose()`, plus direct async aliases for all 8 tools.
- **Hardened Same-Window `postMessage` Bridge (`monostring.agent.v1`):** Typed JSON-RPC for isolated-world browser extensions, strictly enforcing `event.source === window` (+ exact origin on HTTPS, immune to `file://` opaque `"null"` origin bypass).
- **Machine-Readable Discovery:**
  - [Tool JSON Schema Manifest (`agent-tools.json`)](https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json)
  - [Agent Skills Manifest (`agentskills.io` v0.2.0)](https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json)
  - [Lab Playbook `SKILL.md`](https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/monostring-web-lab/SKILL.md) *(fallback: if skill playbooks are unsupported, invoke WebMCP or `window.MonostringLabAPI.call()` directly).*

## Deep-Link URL Parameters
- `?lang=en|ru` (overrides browser auto-detection)
- `?level=basic|advanced|pro` (Explorer / Enthusiast / Physicist UI)
- `?theme=system|light|dark`
- `?tab=dsg|sieve|mera|qft|3d`

## Primary Repository & Archival Links
- [GitHub Repository](https://github.com/LebedevIV/monostring-hypothesis)
- [Full Archive Concept DOI (All Versions)](https://doi.org/10.5281/zenodo.18890266)
- [Standalone PRE Soliton Dataset DOI (Part XXXVIII)](https://doi.org/10.5281/zenodo.25504694)
- [Root Repository `llms.txt`](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/llms.txt)
- [Root `AGENTS.md` Context Passport](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/AGENTS.md)
- [Master Catalogue of 33 Numerical Artifacts](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/paper/ARTIFACTS_CATALOG.md)
- [Axiom-Free Lean 4 Formal Proofs](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/formal/MonostringTheorems.lean)
"""
    write_utf8(llms_path, docs_llms)
    print(f"[OK]   Updated {llms_path} (v21.4.0 + agent-tools.json + monostring.agent.v1 + Zenodo 25504694)")


# ============================================================================
# 4. UPDATE sync_web_agent_skills.py, RE-COMPUTE SHA-256 & NORMALIZE ALL SKILLS LF
# ============================================================================

def sync_and_normalize_skills():
    sync_path = os.path.join("scripts", "common", "sync_web_agent_skills.py")
    if os.path.exists(sync_path):
        txt = read_utf8(sync_path)
        txt = txt.replace('version: "21.1.0"', 'version: "21.4.0"')
        txt = txt.replace("all 36 parts, 19 theorems, 30 artifacts", "all 38 parts, 21 theorems, 33 artifacts")
        if "monostring.agent.v1" not in txt:
            txt = txt.replace(
                "## Available Semantic Tools (Zero DOM Scraping Needed)",
                "## Available Adapters & Semantic Tools (Zero DOM Scraping Needed)\n"
                "- **W3C WebMCP:** `document.modelContext.registerTool(spec, { signal })` (`AbortController` lifecycle).\n"
                "- **Direct JS API:** `window.MonostringLabAPI.call(name, args)`, `.getSchema()`, `.getState()`, `.subscribe(cb)`.\n"
                "- **Same-Window `postMessage`:** protocol `monostring.agent.v1` (`event.source === window` only).\n"
                "- **Tool Schema URL:** `https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json`\n"
            )
        write_utf8(sync_path, txt)
        r = subprocess.run([sys.executable, sync_path], capture_output=True, text=True)
        if r.returncode == 0:
            print("[OK]   Re-ran sync_web_agent_skills.py -> updated byte-identical SKILL.md & exact SHA-256 index.json!")
        else:
            print("[WARN] sync_web_agent_skills.py error:", r.stderr)

    # Normalize LF line endings on all .agents/skills/*/SKILL.md (fixes CRLF YAML warnings cleanly!)
    skills_root = os.path.join(".agents", "skills")
    if os.path.isdir(skills_root):
        names = sorted(d for d in os.listdir(skills_root) if os.path.isdir(os.path.join(skills_root, d)))
        for sk in names:
            p = os.path.join(skills_root, sk, "SKILL.md")
            if os.path.exists(p):
                t = read_utf8(p).lstrip("\ufeff")
                write_utf8(p, t)
                assert t.replace("\r\n", "\n").startswith("---\n"), f"YAML header check failed on {p}"
        print(f"[PASS] All {len(names)} Agent Skills normalized to UTF-8 LF with valid YAML frontmatter!")


def main():
    if not os.path.exists("README.md") or not os.path.exists("docs"):
        print("ERROR: Run this script strictly from the REPOSITORY ROOT directory!")
        sys.exit(1)

    print("=" * 78)
    print("UPGRADING WEBMCP & AGENT ARCHITECTURE TO v21.4.0 (4-ADAPTER HARDENED CORE)")
    print("=" * 78)
    write_agent_tools_json()
    write_webmcp_bridge_js()
    update_docs_index_and_llms()
    sync_and_normalize_skills()
    print("\nAll upgrades complete! Test in Chrome F12 Console after pushing:")
    print('  await window.MonostringLabAPI.call("get_lab_state")')
    print('  window.MonostringLabAPI.getSchema()')
    print('  window.postMessage({ protocol: "monostring.agent.v1", id: 1, method: "getState" }, window.location.origin)')


if __name__ == "__main__":
    main()