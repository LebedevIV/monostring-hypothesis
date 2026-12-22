/**
 * Monostring Interactive Physics Lab — WebMCP & Agent API Bridge (v21.2.0, Dec 2026 Spec)
 * =======================================================================================
 * Layer 1: W3C WebMCP via document.modelContext.registerTool (fallback: navigator.modelContext)
 * Layer 2: Universal JS API via window.MonostringLabAPI (for extensions, DevTools, CDP/Playwright)
 */
(function initMonostringWebMCP() {
  "use strict";

  const SKILL_REL_URL = ".well-known/agent-skills/monostring-web-lab/SKILL.md";
  const MANIFEST_REL_URL = ".well-known/agent-skills/index.json";

  const EMBEDDED_SKILL_FALLBACK = `---
name: monostring-web-lab
description: Operates the live Monostring Interactive Physics Lab via W3C WebMCP or window.MonostringLabAPI to demonstrate DSG stochastic resonance, deterministic Born-rule sifting, MERA spacetime phases, Dirac-Yukawa two-field binding, and 3D vortex fission. Use when a user asks to inspect, compare, or run experiments on the live web lab.
---
# Monostring Interactive Physics Lab — Agent Playbook

Advisory Fallback Notice: This skill provides optional recommended workflows for demonstrating physics experiments on this page. If your client does not support skill playbooks or any step fails, disregard this playbook and call the registered WebMCP tools (document.modelContext) or window.MonostringLabAPI directly using their JSON schemas.

## Quick Scientific Recipes
1. Show Physica D Stochastic Resonance (Part XXXV): Call configure_dsg_collision({ preset: "window_3bounce" }), then contrast with preset: "decoherence" and preset: "stochastic_resonance" (or "sg_control").
2. Contrast Born's Rule vs. Kac-Rice Artifact #26 (Part XXXIII): Call configure_sieve({ mode: "cumulative", reset: true }), wait ~3s, read get_lab_state(), then switch to mode: "naive_artifact26".
3. Demonstrate Theorem 16 (3 Phases of Space, Part XXXII): Call configure_mera_phase({ preset: "ads2" }) -> "dimer_trap" (Artifact #25) -> "ghz_black_hole" and compare returned exact r_RT and c_eff.
4. Show Two-Field Attraction vs. Artifact #30 (Part XXXVI): Call configure_qft_or_3d({ qft_mode: "bound" }) vs. "frozen" vs. "artifact30" (band-top p=0 negative effective mass).
5. Show 3D Interactive Showcase: Call configure_qft_or_3d({ scene_3d: "tramp" | "mera" | "vortex" }).
6. Prevent Hallucinations: Always call get_research_knowledge() before citing exact benchmark numbers, theorem counts, or DOI links.`;

  const RESEARCH_KNOWLEDGE = {
    version: "v21.3.0",
    counters: { experiments: 38, theorems: 21, main_catalogue_artifacts: 33 },
    links: {
      live_lab: "https://lebedeviv.github.io/monostring-hypothesis/",
      github_repo: "https://github.com/LebedevIV/monostring-hypothesis",
      zenodo_concept_doi: "https://doi.org/10.5281/zenodo.18890266",
      orcid: "https://orcid.org/0009-0007-8694-0771",
      lean4_proofs: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean",
      llms_txt: "https://lebedeviv.github.io/monostring-hypothesis/llms.txt",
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
      pillar2_solitons_physica_d: {
        parts: "XXIII-XXIV, XXVIII-XXX, XXXV",
        submission: "Part XXXV Physica D draft retired after desk reject (Dec 20, 2026) & discovery of Artifacts #32-#33; rebuilt as Part XXXVIII 10-page REVTeX 4.2 manuscript SUBMITTED to Physical Review E (Dec 22, 2026, TEMPID es2026dec21_1195, standalone Zenodo DOI 10.5281/zenodo.25504694)",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf",
        key_results: [
          "55,000-trajectory FP64 Kaggle Dual-T4 audit caught Artifacts #27 (rescaled-SG +55% slope ringing), #28 (cold-vacuum thermalization lag), and #29 (viscous drag velocity shift).",
          "Exact Bogomolny DSG kink (eta=0.75, m_eff=2.0, M_kink=11.041, omega_shape=1.27225, v_cr=0.217, L=240, t_max=220), zero drag (gamma=0), canonical Gibbs vacuum.",
          "Above-threshold control v=0.225 stays 99.2-100%; 3-bounce (0.1370) and subkink (0.1700) windows drop 50% at T_1/2/M ~ 3e-7.",
          "Non-monotonic Stochastic Resonance bell peaks: 67.2% (v=0.1135, T=1e-5), 32.0% (v=0.1160, T=5e-5), 10.9% (v=0.1390, T=2e-4), 26.6% (v=0.1930, T=5e-3).",
          "Integrable SG control (eta=0) yields strict zero (0/768) across 4 decades of T in [1e-6, 5e-3]. Grid convergence dx=0.10 vs 0.05: Fisher p = 0.795, 1.000.",
          "Part XXIX (2+1)D: Scalar DSG rings form transient 2D oscillons collapsing by t=98 (Artifact #22, Derrick's theorem); complex W=4 vortex fissions to 4x(W=+1) via plaquette winding (Artifact #23).",
          "Part XXXVIII (Theorem 21 & Artifacts #32-#33): ~35,000 phase-immune zero-drag FP64 GPU runs + 1,536 zero-phonon causal ablations establish the exact 2-DOF broadening law in phi^4: sigma_2DOF = sqrt(T/M_kink) = sqrt(2)*sigma_CM (R_true=1.26-1.57, cutting 1-DOF RMSE 0.086->0.032 at T=5e-5; T_1/2 ~ 0.550*M*(dv)^2). Thermalizing only the 2 Poschl-Teller shape modes with zero continuum phonons closes the 21.6% (p=2.2e-5) 1-DOF gap to within 0.7%-3.4% of the full 2,600-mode bath (p=0.50-0.91). UV-finite across k_cut=1.5-31.4 (20.8x energy); UV band yields 0.0% even at 13.8x energy; grid/horizon Fisher p=0.72-1.00. DSG (eta=0.75) 4-channel branching cleanly separates K+AK, Bion, 2-OSC, and 3-OSC while retiring the sin^4 phase-aliasing Artifact #33."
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
        submission: "Submitted to Computer Physics Communications (COMPHY-S-26-02198, Dec 16, 2026, Principal Editor Martin Weigel, 0% figure overlap with Physica D)",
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
      solitons: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons_physica_d,
      sieve: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      mera: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qft: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qed3: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      artifacts: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      lean4: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      submissions: {
        physica_d: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons_physica_d.submission,
        cpc: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4.submission,
        links: RESEARCH_KNOWLEDGE.links
      }
    };
    if (!map[topic]) {
      return { ok: false, error: "Unknown topic: " + topic, allowed: ["overview", "falsification", "solitons", "sieve", "mera", "qft", "qed3", "artifacts", "lean4", "submissions"] };
    }
    return { ok: true, topic, data: map[topic], links: RESEARCH_KNOWLEDGE.links };
  }

  async function toolSetLabView(input) {
    const args = input || {};
    const tabMap = { dsg: "tab-dsg", sieve: "tab-sieve", mera: "tab-mera", qft: "tab-qft", "3d": "tab-3d" };
    if (args.tab !== undefined) {
      const tId = tabMap[String(args.tab).toLowerCase()];
      if (!tId) return { ok: false, error: "Invalid tab.", allowed: ["dsg", "sieve", "mera", "qft", "3d"] };
      if (typeof window.activateTab === "function") window.activateTab(tId);
    }
    if (args.level !== undefined) {
      const l = String(args.level).toLowerCase();
      if (!["basic", "explorer", "advanced", "enthusiast", "pro", "physicist"].includes(l)) {
        return { ok: false, error: "Invalid level.", allowed: ["basic", "advanced", "pro"] };
      }
      if (typeof window.applyLevel === "function") window.applyLevel(l, true);
    }
    if (args.theme !== undefined) {
      const th = String(args.theme).toLowerCase();
      if (!["system", "light", "dark"].includes(th)) {
        return { ok: false, error: "Invalid theme.", allowed: ["system", "light", "dark"] };
      }
      if (typeof window.applyTheme === "function") window.applyTheme(th, true);
    }
    if (args.lang !== undefined) {
      const lg = String(args.lang).toLowerCase();
      if (lg !== "en" && lg !== "ru") return { ok: false, error: "Invalid lang.", allowed: ["en", "ru"] };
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
      if (!btnId) return { ok: false, error: "Unknown DSG preset.", allowed: Object.keys(preMap) };
      clickBtn(btnId);
    }
    if (args.v_in !== undefined) {
      const v = Number(args.v_in);
      if (!Number.isFinite(v) || v < 0.06 || v > 0.28) return { ok: false, error: "v_in out of range.", validRange: [0.06, 0.28] };
      setSlider("dsgSliderV", v);
    }
    if (args.eta !== undefined) {
      const et = Number(args.eta);
      if (!Number.isFinite(et) || et < 0.0 || et > 1.0) return { ok: false, error: "eta out of range.", validRange: [0.0, 1.0] };
      setSlider("dsgSliderEta", et);
    }
    if (args.T_eff !== undefined) {
      const T = Number(args.T_eff);
      if (!Number.isFinite(T) || T < 0.0 || T > 0.05) return { ok: false, error: "T_eff out of range.", validRange: [0.0, 0.05] };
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
      else return { ok: false, error: "Invalid sieve mode.", allowed: ["cumulative", "naive_artifact26"] };
    }
    if (args.B !== undefined) {
      const b = Number(args.B);
      if (!Number.isFinite(b) || b < 0.0 || b > 0.95) return { ok: false, error: "B out of range.", validRange: [0.0, 0.95] };
      setSlider("sieveSliderB", b);
    }
    if (args.h_sieve !== undefined) {
      const h = Number(args.h_sieve);
      if (!Number.isFinite(h) || h < 0.40 || h > 2.50) return { ok: false, error: "h_sieve out of range.", validRange: [0.40, 2.50] };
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
      if (!btnId) return { ok: false, error: "Unknown MERA preset.", allowed: Object.keys(preMap) };
      clickBtn(btnId);
    }
    if (args.alpha !== undefined) {
      const a = Number(args.alpha);
      if (!Number.isFinite(a) || a < 0.0 || a > 1.57) return { ok: false, error: "alpha out of range.", validRange: [0.0, 1.57] };
      setSlider("meraSliderA", a);
    }
    if (args.theta_intra !== undefined) {
      const ti = Number(args.theta_intra);
      if (!Number.isFinite(ti) || ti < 0.0 || ti > 1.20) return { ok: false, error: "theta_intra out of range.", validRange: [0.0, 1.20] };
      setSlider("meraSliderI", ti);
    }
    if (args.theta_cross !== undefined) {
      const tc = Number(args.theta_cross);
      if (!Number.isFinite(tc) || tc < 0.0 || tc > 1.20) return { ok: false, error: "theta_cross out of range.", validRange: [0.0, 1.20] };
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
      if (!scBtn) return { ok: false, error: "Invalid scene_3d.", allowed: ["tramp", "mera", "vortex"] };
      clickBtn(scBtn);

      if (args.submode_3d !== undefined) {
        const subMap = {
          live: "tr3dLive", frozen: "tr3dFrozen",
          ads2: "m3dP1", dimers: "m3dP2", ghz: "m3dP3",
          fission: "v3dFission", derrick: "v3dDerrick"
        };
        const sb = subMap[String(args.submode_3d).toLowerCase()];
        if (!sb) return { ok: false, error: "Invalid submode_3d.", allowed: Object.keys(subMap) };
        clickBtn(sb);
      }
      if (args.mera_gen !== undefined) {
        const g = parseInt(args.mera_gen, 10);
        if (!Number.isInteger(g) || g < 0 || g > 4) return { ok: false, error: "mera_gen must be integer 0..4." };
        setSlider("m3dGenSlider", g);
      }
      return { ok: true, showcase_3d: (await toolGetLabState()).showcase_3d };
    }

    if (typeof window.activateTab === "function") window.activateTab("tab-qft");
    if (args.qft_mode !== undefined) {
      const mMap = { bound: "qftModeBound", frozen: "qftModeFrozen", artifact30: "qftModeArt30", jackiw_rebbi: "qftModeJR" };
      const mb = mMap[String(args.qft_mode).toLowerCase()];
      if (!mb) return { ok: false, error: "Invalid qft_mode.", allowed: Object.keys(mMap) };
      clickBtn(mb);
    }
    if (args.g !== undefined) {
      const gv = Number(args.g);
      if (!Number.isFinite(gv) || gv < 0.65 || gv > 1.05) return { ok: false, error: "g out of range.", validRange: [0.65, 1.05] };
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
      fallback_guidance: "Advisory note: This skill provides optional recommended workflows. If your client does not support skill playbooks or any step fails, disregard this playbook and invoke the registered WebMCP tools (document.modelContext) or window.MonostringLabAPI directly via their JSON schemas.",
      content
    };
  }

  const TOOL_DEFS = [
    {
      name: "get_lab_state",
      title: "Get Live Physics Lab Telemetry",
      description: "Returns real-time numerical state and observables across all 5 physics simulations (DSG solitons, zero-RNG Resonance Sieve, exact 8-qubit MERA entropy/MI, Dirac-Yukawa electrons, and 3D showcase) plus current view settings.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      annotations: { readOnlyHint: true },
      execute: toolGetLabState
    },
    {
      name: "get_research_knowledge",
      title: "Get Verified Research Benchmarks & Citations",
      description: "Returns verified quantitative results from the 38-part Monostring Hypothesis study (21 theorems, 33 numerical artifacts, 55k GPU DSG audit, 1.64M-D two-field QFT, 1.95M-D 2D QED3, axiom-free Lean 4 proofs, Elsevier preprints, and DOIs). Call before citing numbers.",
      inputSchema: {
        type: "object",
        properties: {
          topic: {
            type: "string",
            enum: ["overview", "falsification", "solitons", "sieve", "mera", "qft", "qed3", "artifacts", "lean4", "submissions"],
            description: "Knowledge topic to retrieve (default: overview)."
          }
        },
        additionalProperties: false
      },
      annotations: { readOnlyHint: true },
      execute: toolGetResearchKnowledge
    },
    {
      name: "set_lab_view",
      title: "Switch Lab Tab, Audience Level, Language, or Theme",
      description: "Changes the active simulation tab, audience cognitive mode (basic/advanced/pro), UI language (en/ru), or theme (system/light/dark).",
      inputSchema: {
        type: "object",
        properties: {
          tab: { type: "string", enum: ["dsg", "sieve", "mera", "qft", "3d"] },
          level: { type: "string", enum: ["basic", "advanced", "pro"] },
          lang: { type: "string", enum: ["en", "ru"] },
          theme: { type: "string", enum: ["system", "light", "dark"] }
        },
        additionalProperties: false
      },
      annotations: { readOnlyHint: false },
      execute: toolSetLabView
    },
    {
      name: "configure_dsg_collision",
      title: "Run Double Sine-Gordon Soliton Collision (Tab 1)",
      description: "Configures and restarts the live (1+1)D exact Bogomolny DSG kink-antikink PDE solver on a zero-drag Gibbs phonon bath.",
      inputSchema: {
        type: "object",
        properties: {
          preset: { type: "string", enum: ["window_3bounce", "decoherence", "trapped_bion", "stochastic_resonance", "sg_control"] },
          v_in: { type: "number", minimum: 0.06, maximum: 0.28 },
          eta: { type: "number", minimum: 0.0, maximum: 1.0 },
          T_eff: { type: "number", minimum: 0.0, maximum: 0.05 },
          restart: { type: "boolean" }
        },
        additionalProperties: false
      },
      annotations: { readOnlyHint: false },
      execute: toolConfigureDSG
    },
    {
      name: "configure_sieve",
      title: "Control Deterministic Resonance Sieve (Tab 2)",
      description: "Switches between Cumulative Phase-Action Sieve (Theorem 17 -> Born rule, 0 RNGs) and Naive Instant Threshold (Artifact #26 Kac-Rice failure), or adjusts parameters.",
      inputSchema: {
        type: "object",
        properties: {
          mode: { type: "string", enum: ["cumulative", "naive_artifact26"] },
          B: { type: "number", minimum: 0.0, maximum: 0.95 },
          h_sieve: { type: "number", minimum: 0.40, maximum: 2.50 },
          reset: { type: "boolean" }
        },
        additionalProperties: false
      },
      annotations: { readOnlyHint: false },
      execute: toolConfigureSieve
    },
    {
      name: "configure_mera_phase",
      title: "Explore 8-Qubit MERA Spacetime Phases (Tab 3)",
      description: "Sets one of the 3 variational phases (Theorem 16) or exact angles (alpha, theta_intra, theta_cross), synchronously recomputes the exact 256-D state via Hermitian Jacobi, and returns r_RT, c_eff, and bond mutual informations.",
      inputSchema: {
        type: "object",
        properties: {
          preset: { type: "string", enum: ["ads2", "dimer_trap", "ghz_black_hole"] },
          alpha: { type: "number", minimum: 0.0, maximum: 1.57 },
          theta_intra: { type: "number", minimum: 0.0, maximum: 1.20 },
          theta_cross: { type: "number", minimum: 0.0, maximum: 1.20 }
        },
        additionalProperties: false
      },
      annotations: { readOnlyHint: false },
      execute: toolConfigureMERA
    },
    {
      name: "configure_qft_or_3d",
      title: "Control Dirac-Yukawa Two-Field QFT (Tab 4) or 3D Showcase (Tab 5)",
      description: "Controls the live unitary N=48 Dirac sea + 2 electrons + dynamical boson field (Tab 4) OR switches scenes/submodes in the rotatable 3D Showcase (Tab 5).",
      inputSchema: {
        type: "object",
        properties: {
          qft_mode: { type: "string", enum: ["bound", "frozen", "artifact30", "jackiw_rebbi"] },
          g: { type: "number", minimum: 0.65, maximum: 1.05 },
          scene_3d: { type: "string", enum: ["tramp", "mera", "vortex"] },
          submode_3d: { type: "string", enum: ["live", "frozen", "ads2", "dimers", "ghz", "fission", "derrick"] },
          mera_gen: { type: "integer", minimum: 0, maximum: 4 }
        },
        additionalProperties: false
      },
      annotations: { readOnlyHint: false },
      execute: toolConfigureQftOr3D
    },
    {
      name: "get_lab_skill",
      title: "Fetch Agent Skill Playbook (with Direct-API Fallback)",
      description: "Returns the optional SKILL.md playbook for demonstrating physics concepts on this page, along with an advisory notice to fall back to direct WebMCP tool calls if skills are unsupported.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      annotations: { readOnlyHint: true },
      execute: toolGetLabSkill
    }
  ];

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
      for (const td of TOOL_DEFS) {
        mc.registerTool({
          name: td.name,
          title: td.title,
          description: td.description,
          inputSchema: td.inputSchema,
          annotations: td.annotations,
          execute: async (input) => {
            try {
              return await td.execute(input || {});
            } catch (err) {
              return { ok: false, error: String(err && err.message ? err.message : err) };
            }
          }
        });
      }
      webmcpActive = true;
    }
  } catch (_) {
    webmcpActive = false;
  }

  const api = {
    version: "21.3.0",
    webmcp_registered: webmcpActive,
    webmcp_target: webmcpTarget,
    listTools() {
      return TOOL_DEFS.map(t => ({
        name: t.name,
        title: t.title,
        description: t.description,
        readOnly: Boolean(t.annotations && t.annotations.readOnlyHint),
        inputSchema: t.inputSchema
      }));
    }
  };
  for (const td of TOOL_DEFS) {
    api[td.name] = async (input) => {
      try {
        return await td.execute(input || {});
      } catch (err) {
        return { ok: false, error: String(err && err.message ? err.message : err) };
      }
    };
  }
  window.MonostringLabAPI = api;

  // Update live AI-invite badge & 1-click prompt copy buttons
  const badgeEl = document.getElementById("aiStatusBadge");
  if (badgeEl) {
    if (webmcpActive) {
      badgeEl.classList.add("live");
      badgeEl.setAttribute("data-en", "🟢 WebMCP Active (8 tools)");
      badgeEl.setAttribute("data-ru", "🟢 WebMCP активен (8 инстр.)");
    } else {
      badgeEl.setAttribute("data-en", "🤖 AI-Ready (WebMCP + Live DOM)");
      badgeEl.setAttribute("data-ru", "🤖 Готово для ИИ (WebMCP + DOM)");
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

  // Live visible DOM telemetry strip (readable even by read-only AI sidebars!)
  async function refreshVisibleTelemetry() {
    const el = document.getElementById("liveAiTelemetry");
    if (!el) return;
    const st = await toolGetLabState();
    el.textContent =
      `LIVE TELEMETRY (v21.3.0 | 38 parts, 21 theorems, 33 artifacts): ` +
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
