/**
 * Monostring Interactive Physics Lab — Unified Agent Core & WebMCP Bridge (v21.12.0)
 * =================================================================================
 * Single validated command core -> 4 clean adapters (zero eval, zero hidden DOM prompts):
 *   1. W3C WebMCP (Dec 2026 spec): document.modelContext.registerTool(spec, { signal })
 *   2. Direct JS API: window.MonostringLabAPI (call, listTools, getSchema, getState, subscribe, dispose)
 *   3. Hardened same-window postMessage JSON-RPC ("monostring.agent.v1", strictly event.source === window)
 *   4. Visible DOM telemetry (#liveAiTelemetry) + localized RU/EN JSON copy button
 */
(function initMonostringWebMCP() {
  "use strict";

  const VERSION = "21.12.0";
  const PROTOCOL = "monostring.agent.v1";
  const SKILL_REL_URL = ".well-known/agent-skills/monostring-web-lab/SKILL.md";
  const MANIFEST_REL_URL = ".well-known/agent-skills/index.json";
  const TOOLS_JSON_URL = "https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json";

  const EMBEDDED_SKILL_FALLBACK = "Monostring Interactive Physics Lab Agent Playbook (v21.12.0). Fetch full SKILL.md from .well-known/agent-skills/monostring-web-lab/SKILL.md or call registered WebMCP tools directly via agent-tools.json.";

  const RESEARCH_KNOWLEDGE = {
    version: "v21.12.0",
    counters: { experiments: 44, theorems: 27, main_catalogue_artifacts: 38, agent_skills: 12 },
    links: {
      live_lab: "https://lebedeviv.github.io/monostring-hypothesis/",
      genesis_film: "https://lebedeviv.github.io/monostring-hypothesis/genesis.html",
      github_repo: "https://github.com/LebedevIV/monostring-hypothesis",
      zenodo_concept_doi: "https://doi.org/10.5281/zenodo.18890266",
      soliton_dataset_doi: "https://doi.org/10.5281/zenodo.25504694",
      orcid: "https://orcid.org/0009-0007-8694-0771",
      lean4_proofs: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean",
      artifacts_catalog: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/ARTIFACTS_CATALOG.md",
      research_log_index: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/research_log/INDEX_DECISION_SPINE.md",
      harness_architecture: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/docs/HARNESS_ARCHITECTURE.md",
      llms_txt: "https://lebedeviv.github.io/monostring-hypothesis/llms.txt",
      agent_tools_json: TOOLS_JSON_URL,
      agent_skills_manifest: "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json"
    },
    pillars: {
      pillar1_falsification: {
        parts: "I-XXII, XXV-XXVII",
        summary: "100% falsification of classical torus and cosmological monostring models (Theorems 1-14, Artifacts #1-#21).",
        key_results: [
          "Weyl involution m_i + m_{r+1-i} = h confines E6 orbits to T^3 in T^6 (Theorem 1); 3D Weyl-paired null gives p = 1.0000 (memory) and p = 0.9261 (diffusion) - Artifact #21.",
          "DSG bions in FRW relax virially to dust (w_1D = +0.019), false-vacuum bags collapse to dust (w -> 0), falsifying DESI dark energy link (Theorem 13)."
        ]
      },
      pillar2_solitons: {
        parts: "XXIII-XXIV, XXVIII-XXX, XXXV, XXXVIII, XLI",
        submission: "Part XXXVIII 10-page elsarticle manuscript submitted to Physica D (NPB-D-26-03527, standalone Zenodo DOI 10.5281/zenodo.25504694).",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf",
        key_results: [
          "Theorem 21 (phi^4 2-DOF Broadening Law, ~35,000 phase-immune zero-drag FP64 GPU runs): sigma_2DOF = sqrt[(T/2M)*(1 + E_b/(M*v_in^2))] ~ sqrt(T/M) = sqrt(2)*sigma_CM (R_true=1.26-1.57, cutting 1-DOF RMSE 0.086->0.032 at T=5e-5; T_1/2 ~ 0.550*M*(dv)^2).",
          "Exact-relativity causal ablation (t' = -/+ gam*v*(x +/- x0), N_MC=256, zero continuum phonons): pure CM velocity jitter fails on 5/8 probes (up to p=1.2e-8), while adding only the 2 localized Poschl-Teller shape modes agrees with the full 2,600-mode GPU bath across all 8/8 probes (p=0.13-1.00).",
          "UV-finite across k_cut=1.5-31.4 (20.8x energy); monotonic IR-to-UV decay with UV [5.50, 5.75] giving 0.0% despite 13.83x higher energy density; DSG (eta=0.75) 4-channel branching; resolves Artifacts #27-#29 and #32-#33.",
          "Part XLI (Theorem 24 & #36): Crucial phi^6 test (0 single-kink shape modes, O(dx^4), splitmix64): single lowest collective cavity mode omega_1=1.021 drives 81% of full 2,558-mode bath drop (71.9%->49.0% vs 43.8%, p=1.85e-3; 5 upper cavity modes transparent, p=0.405); exact zero-parameter entropic force F_ent=0.5*(m1-m0)*T (a=2T) verified to 99.2% (55 sigma) vs 0 in phi^4."
        ]
      },
      pillar3_quantum_monism_and_qft: {
        parts: "XXXI-XXXIV, XXXVI-XXXVII",
        key_results: [
          "Parts XXXI-XXXII (Theorem 16): 16-qubit MERA (65,536-D) -> Living AdS2 (r_RT=0.9956, c_eff=2.25) vs Monogamy Dimer Trap (#25) vs 1-bit GHZ Black Hole (S=ln 2, c_eff=0); exact Page-Wootters time (MSE=0).",
          "Part XXXIII (Theorem 17): Deterministic Resonance Sieve (0 RNGs) reproduces Born's rule to r=0.999996 (0.172% error) vs naive threshold 26.84% (#26). Bell CHSH: Level-0 <= 2.00 vs Level-1 MERA 2*sqrt(2)=2.8284.",
          "Part XXXIV (Theorem 18): N=12 QED2 Schwinger model shows linear confinement V(R)=sigma*R and Quantum String Breaking at R_crit=4 (E_mid->0).",
          "Part XXXVI (Theorem 19 & #30): U(1) pair-doubling MERA hits r_RT=0.99983 (m=0) and F=0.99984 (m=0.70) vs blind F=4.4e-6; 1,638,400-D fully quantized two-field GPU QFT gives E_bind=-0.3866, vacuum S_ent peak 0.550 -> 1.171 (77% melt), Jackiw-Rebbi |E0|=1.8e-7.",
          "Part XXXVII (Theorem 20 & #31): 1,953,125-D (5^9) (2+1)D lattice QED3 melts 1D string into 61.88% transverse 2D Faraday dipole flux (-54.8% softening); 390,625-D real-time transverse Maxwell photons sweep 8 plaquettes (max_disp=2.753, dE=3.7e-14) vs 1.4e-17 at B=0."
        ]
      },
      pillar3_emergent_space_39_40: {
        parts: "XXXIX-XL, XLII-XLIV",
        theorems: "Theorems 22-23, 25-27 | Artifacts #34-#35, #37-#38 | Lean 4 Sections 5-6 (Dimension Quantization, F2 Obstruction & Hadamard Ceiling)",
        key_results: [
          "Part XXXIX (Theorem 22 & #34): Zero-hidden-coordinate self-folding U(1) monostring. Balanced MH verifies k=0 (T0>1), ideal EPR dimers (k=1, CHSH_vac=2*sqrt(2)=2.8284 at 0.30<T0<1), and finite valence k*(T0)~(0.45/T0)^2. Dual monogamy + U(1) bipartiteness dissolves blind 5-cycle glass (#34) and self-crystallizes 2D space (N=64: 8/8 seeds, 62-63/64 plaquettes, d_s=2.43-2.45 = 99.8% torus, CHSH=2.770, ER=EPR 1.97e15x; N=100: 91/100 plaquettes) and true bulk 3D (N=216=6^3, strict p0=4: err2 6622->630, 589/648 3D faces, d_s=3.83 vs 3.64, CHSH=2.565, 69.4M Dual-T4 GPU moves).",
          "Frozen Kibble-Zurek topological loops (10-node closed loop at err2=10 in 2D) obey a universal Casimir & entanglement law across 2D (N=64,100) and bulk 3D (N=216, 6-step staircase p_e=1..6): under-glued defect bonds bind +13.4%-16.7% deeper and hold +28.5%-36.7% excess mutual information (p<=1e-4), while lifting Dirac zero modes (14->2..8) and weakly scattering free waves (P_inf=0.94x, no Jackiw-Rebbi localization).",
          "Part XL (Theorem 23 & #35): Dimension-blind zero discrete curvature R_uv = p_uv - max(0, (k_u+k_v)/2 - 2) = 0 mathematically forbids all odd valences (machine-verified in Lean 4 standard kernel: not (2 | k*(k-2))), quantizing flat spaces strictly to integer dimensions k=2d.",
          "Van Hove 3D Selection: 2D log-singularity at E=0 pushes d=2 off the convex hull (Delta_1->2=0.1740 < Delta_2->3=0.1919 > Delta_3->4=0.1422), giving d=3 a 5.1x wider tension stability window T0 in (0.1422, 0.1829) than d=4.",
          "Zero-parameter Kesten-McKay L2 cubic theory predicts 2D Casimir slope +0.0541/plaq matching empirical +0.0541 to 4 digits; 3D transverse dislocation attraction V=-0.0133 drives loop assembly (catching finite-torus antipodal echo #35).",
          "Dynamical Kibble-Zurek power laws (Kaggle Dual-T4, 1,312 independent quenches): rho_sq ~ tau_Q^(-0.224+-0.005) (R^2=0.9971) in 2D N=100 and tau_Q^(-0.290+-0.018) (R^2=0.9885) in bulk 3D N=216=6^3; intensive FSS (tau_Q/M=400) yields 18.8%-26.6% exact zero-defect (E=0) flat twisted 2D tori at N=36 (E_vac/N=-0.8101, r_ent=0.861, eternal CHSH=2.8284).",
          "Part XLII (Theorem 25): Staggered pi-flux Dirac fermions (Z2 link signs) remove 2D Van Hove skip (+18.2%-22.0% Lieb gain, concave Z^d staircase), spontaneously nucleate 64 pi-plaquettes even at ks=0 (GCC=100%, D=8, ds=2.40, r_ent=0.804), mirror-flip Casimir bond contrast (+16.7% -> -12.2%, MI +36.7% -> -23.4%, p=1e-4), stabilize dislocations with positive rest mass (dE_1=+0.22..+0.34), and boost two-defect attraction 3.5x.",
          "Part XLIII (Theorem 26 & #37): Continuous U(1) link phases J_ij=exp(i*theta_ij) spontaneously quantize to 100% pi-flux on flat 2D/3D tori (incl. emergent N=36 E=0) yet break T-symmetry on all KZ crystals (GF(2) unsolvability (rank 390/589, coker=199) in bulk 3D N=216, -3.955 below Z2-SA). Exact M x M Hessians certify induced continuum QED3 (Pi(q)/q_lat=0.2456 = 98.2% of exact 0.25 on T2_16x16 at m=0; local Maxwell g_eff^-2~0.119 at m=1) matched 98.5%-99.5% by coordinate-free N=100 crystal across 3,600 Dirac strings after removing finite-torus holonomy drift (#37). Bare Wilson coupling J_B unifies pi-flux and 0-flux through an Affleck-Marston staggered chiral phase (|I|=p_e*J_B*|sin Phi_0| to 8 digits, Zero-Casimir J_B,Cas~0.073, k=4 dislocation mass flip +0.160->-0.077), while Lean 4 Cauchy-Schwarz bound (E/N >= -1, K44/Q4) sets global stability above ks_c=0.0210.",
          "Part XLIV (Theorem 27 & #38): Proves Two-Sided Spectral No-Go for heat-kernel actions (Jensen Q4/C24xC6 for alpha>0; amorphous expanders for alpha<0; Hubbard U_H=5..8 suppresses C24xC6 by 87%-99%). Discovers 3-stage 3D gauge awakening Z2->U(1)->SU(2) Yang-Mills (n_c in (8,16), tachyonic U(1)->SU(2) instability -0.511/color on 3D N=216, 91.65% non-Abelian, max c_NA=1.963). Proves det(-I_3)=-1 bars pure SU(3) from Lieb pi-flux (+4.25 penalty), while cut-locus-free polar-SVD (#38) shows U(2)->SU(2) and U(3)->SU(2)+U(1) splitting exact to 12 digits."
        ]
      },
      methodology_cpc_and_lean4: {
        submission: "Submitted to Computer Physics Communications (COMPHY-S-26-02198); 5-layer self-evolving ACE harness (verify_harness.py 8/8 PASS, 12 skills, Two-Layer paper/research_log/).",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper2_CPC_GoldStandard_Elsevier.pdf",
        lean4: "formal/MonostringTheorems.lean verified on standard Lean 4 kernel (0 errors, 0 sorry): Weyl involution, Page-Wootters, MERA 2^16, QED2 Gauss screening, Part XL odd-valence prohibition / even-dimension quantization, and Part XLIII F2 flux obstruction, inductive Cauchy-Schwarz k=4 Hadamard ceiling, flat-vs-Q4 threshold (ks_c=0.0210), and Kirchhoff staggered current conservation."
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
    const sc3dMap = { sc3dTramp: "tramp", sc3dMera: "mera", sc3dVortex: "vortex", sc3dCrystal: "crystal" };

    return {
      ok: true,
      view: {
        tab: curTab.replace("tab-", ""),
        level: document.body.getAttribute("data-level") || "advanced",
        lang: document.documentElement.lang || "en",
        theme_resolved: document.documentElement.getAttribute("data-theme") || "dark"
      },
      dsg: {
        v_in: numOf("dsgValV"), eta: numOf("dsgValEta"), T_eff: textOf("dsgValT"),
        t: numOf("dsgMetT"), core_signal: numOf("dsgMetCore"), kink_mass: numOf("dsgMetM"), status: textOf("dsgMetState")
      },
      sieve: {
        mode: activeIdFrom(["sieveModeCum", "sieveModeNaive"]) === "sieveModeNaive" ? "naive_artifact26" : "cumulative",
        rng_calls: 0, B: numOf("sieveValB"), h_sieve: numOf("sieveValH"),
        quanta_emitted: numOf("sieveMetN"), pearson_r: numOf("sieveMetR"), l1_error_pct: textOf("sieveMetErr")
      },
      mera: {
        alpha: numOf("meraValA"), theta_intra: numOf("meraValI"), theta_cross: numOf("meraValC"),
        r_RT: numOf("meraMetRT"), c_eff: numOf("meraMetC"), mi_even: numOf("meraMetMIe"), mi_odd: numOf("meraMetMIo")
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
        scene: sc3dMap[activeIdFrom(["sc3dTramp", "sc3dMera", "sc3dVortex", "sc3dCrystal"])] || "tramp",
        metric1_label: textOf("m3dK1"), metric1_value: textOf("m3dV1"),
        metric2_label: textOf("m3dK2"), metric2_value: textOf("m3dV2")
      }
    };
  }

  async function toolGetResearchKnowledge(input) {
    const topic = (input && input.topic) ? String(input.topic).toLowerCase() : "overview";
    if (topic === "overview") return { ok: true, knowledge: RESEARCH_KNOWLEDGE };
    const map = {
      falsification: RESEARCH_KNOWLEDGE.pillars.pillar1_falsification,
      solitons: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons,
      sieve: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      mera: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qft: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qed3: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      emergent_space: RESEARCH_KNOWLEDGE.pillars.pillar3_emergent_space_39_40,
      artifacts: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      lean4: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      submissions: {
        physica_d: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons.submission,
        cpc: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4.submission,
        links: RESEARCH_KNOWLEDGE.links
      }
    };
    if (!map[topic]) {
      return { ok: false, code: "INVALID_TOPIC", error: "Unknown topic: " + topic, allowed: Object.keys(map) };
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
      window_3bounce: "dsgPreWin", decoherence: "dsgPreDecoh",
      trapped_bion: "dsgPreBion", stochastic_resonance: "dsgPreSR", sg_control: "dsgPreSG"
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
      const scMap = { tramp: "sc3dTramp", trampoline: "sc3dTramp", mera: "sc3dMera", vortex: "sc3dVortex", crystal: "sc3dCrystal" };
      const scBtn = scMap[String(args.scene_3d).toLowerCase()];
      if (!scBtn) return { ok: false, code: "INVALID_SCENE", error: "Invalid scene_3d.", allowed: ["tramp", "mera", "vortex", "crystal"] };
      clickBtn(scBtn);

      if (args.submode_3d !== undefined) {
        const subMap = {
          live: "tr3dLive", frozen: "tr3dFrozen",
          ads2: "m3dP1", dimers: "m3dP2", ghz: "m3dP3",
          fission: "v3dFission", derrick: "v3dDerrick",
          anneal: "cr3dRose", kz_loop: "cr3dKZ"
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
      fallback_guidance: "Optional playbook; invoke WebMCP or window.MonostringLabAPI.call(name, args) directly if skills are unsupported.",
      content
    };
  }

  const TOOL_SCHEMAS = [
  {
    "name": "get_lab_state",
    "title": "Get Live Physics Lab Telemetry",
    "description": "Returns real-time numerical state and observables across all 5 physics simulations (DSG solitons, zero-RNG Resonance Sieve, exact 8-qubit MERA, Dirac-Yukawa electrons, and 4-scene 3D showcase including Parts XXXIX-XL U(1) emergent space) plus current view settings.",
    "inputSchema": {
      "type": "object",
      "properties": {},
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": true
    }
  },
  {
    "name": "get_research_knowledge",
    "title": "Get Verified Research Benchmarks & Citations",
    "description": "Returns verified quantitative results from the 44-part Monostring Hypothesis study (27 theorems, 38 numerical artifacts, Part XXXVIII 2-DOF law, 1.64M-D two-field QFT, 1.95M-D 2D QED3, Parts XXXIX-XL U(1) 2D/3D space crystallization, Van Hove 3D selection, Kibble-Zurek scaling, Lean 4 proofs, and DOIs). Call before citing numbers.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "topic": {
          "type": "string",
          "enum": [
            "overview",
            "falsification",
            "solitons",
            "sieve",
            "mera",
            "qft",
            "qed3",
            "emergent_space",
            "artifacts",
            "lean4",
            "submissions"
          ],
          "description": "Knowledge topic to retrieve (default: overview)."
        }
      },
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": true
    }
  },
  {
    "name": "set_lab_view",
    "title": "Switch Lab Tab, Audience Level, Language, or Theme",
    "description": "Changes the active simulation tab, audience cognitive mode (basic/advanced/pro), UI language (en/ru), or theme (system/light/dark).",
    "inputSchema": {
      "type": "object",
      "properties": {
        "tab": {
          "type": "string",
          "enum": [
            "dsg",
            "sieve",
            "mera",
            "qft",
            "3d"
          ]
        },
        "level": {
          "type": "string",
          "enum": [
            "basic",
            "advanced",
            "pro"
          ]
        },
        "lang": {
          "type": "string",
          "enum": [
            "en",
            "ru"
          ]
        },
        "theme": {
          "type": "string",
          "enum": [
            "system",
            "light",
            "dark"
          ]
        }
      },
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": false
    }
  },
  {
    "name": "configure_dsg_collision",
    "title": "Run Double Sine-Gordon Soliton Collision (Tab 1)",
    "description": "Configures and restarts the live (1+1)D exact Bogomolny DSG kink-antikink PDE solver on a zero-drag Gibbs phonon bath.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "preset": {
          "type": "string",
          "enum": [
            "window_3bounce",
            "decoherence",
            "trapped_bion",
            "stochastic_resonance",
            "sg_control"
          ]
        },
        "v_in": {
          "type": "number",
          "minimum": 0.06,
          "maximum": 0.28
        },
        "eta": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0
        },
        "T_eff": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 0.05
        },
        "restart": {
          "type": "boolean"
        }
      },
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": false
    }
  },
  {
    "name": "configure_sieve",
    "title": "Control Deterministic Resonance Sieve (Tab 2)",
    "description": "Switches between Cumulative Phase-Action Sieve (Theorem 17 -> Born rule, 0 RNGs) and Naive Instant Threshold (Artifact #26 Kac-Rice failure), or adjusts parameters.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "mode": {
          "type": "string",
          "enum": [
            "cumulative",
            "naive_artifact26"
          ]
        },
        "B": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 0.95
        },
        "h_sieve": {
          "type": "number",
          "minimum": 0.4,
          "maximum": 2.5
        },
        "reset": {
          "type": "boolean"
        }
      },
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": false
    }
  },
  {
    "name": "configure_mera_phase",
    "title": "Explore 8-Qubit MERA Spacetime Phases (Tab 3)",
    "description": "Sets one of the 3 variational phases (Theorem 16) or exact angles, synchronously recomputes the exact 256-D state via Hermitian Jacobi, and returns r_RT, c_eff, and bond mutual informations.",
    "inputSchema": {
      "type": "object",
      "properties": {
        "preset": {
          "type": "string",
          "enum": [
            "ads2",
            "dimer_trap",
            "ghz_black_hole"
          ]
        },
        "alpha": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.57
        },
        "theta_intra": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.2
        },
        "theta_cross": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.2
        }
      },
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": false
    }
  },
  {
    "name": "configure_qft_or_3d",
    "title": "Control Dirac-Yukawa Two-Field QFT (Tab 4) or 4-Scene 3D Showcase (Tab 5)",
    "description": "Controls the live unitary N=48 Dirac sea + 2 electrons + dynamical boson field (Tab 4) OR switches scenes/submodes in the rotatable 3D Showcase (Tab 5: tramp, mera, vortex, or crystal for Parts XXXIX-XL U(1) emergent space).",
    "inputSchema": {
      "type": "object",
      "properties": {
        "qft_mode": {
          "type": "string",
          "enum": [
            "bound",
            "frozen",
            "artifact30",
            "jackiw_rebbi"
          ]
        },
        "g": {
          "type": "number",
          "minimum": 0.65,
          "maximum": 1.05
        },
        "scene_3d": {
          "type": "string",
          "enum": [
            "tramp",
            "mera",
            "vortex",
            "crystal"
          ]
        },
        "submode_3d": {
          "type": "string",
          "enum": [
            "live",
            "frozen",
            "ads2",
            "dimers",
            "ghz",
            "fission",
            "derrick",
            "anneal",
            "kz_loop"
          ]
        },
        "mera_gen": {
          "type": "integer",
          "minimum": 0,
          "maximum": 4
        }
      },
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": false
    }
  },
  {
    "name": "get_lab_skill",
    "title": "Fetch Agent Skill Playbook (with Direct-API Fallback)",
    "description": "Returns the optional SKILL.md playbook for demonstrating physics concepts on this page, along with an advisory notice to fall back to direct WebMCP tool calls if skills are unsupported.",
    "inputSchema": {
      "type": "object",
      "properties": {},
      "additionalProperties": false
    },
    "annotations": {
      "readOnlyHint": true
    }
  }
];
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
    subscribers.forEach(cb => { try { cb(evt); } catch (_) {} });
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
          name: sc.name, title: sc.title, description: sc.description,
          inputSchema: sc.inputSchema, annotations: sc.annotations,
          execute: async (input) => dispatchTool(sc.name, input || {})
        };
        try {
          if (webmcpAbort) mc.registerTool(regSpec, { signal: webmcpAbort.signal });
          else mc.registerTool(regSpec);
        } catch (_) {
          mc.registerTool(regSpec);
        }
      }
      webmcpActive = true;
    }
  } catch (_) {
    webmcpActive = false;
  }

  const api = {
    version: VERSION,
    protocol: PROTOCOL,
    webmcp_registered: webmcpActive,
    webmcp_target: webmcpTarget,
    call: dispatchTool,
    getState() { return dispatchTool("get_lab_state", {}); },
    listTools() {
      return TOOL_SCHEMAS.map(t => ({
        name: t.name, title: t.title, description: t.description,
        readOnly: Boolean(t.annotations && t.annotations.readOnlyHint),
        inputSchema: t.inputSchema
      }));
    },
    getSchema() {
      return { version: VERSION, protocol: PROTOCOL, schema_url: TOOLS_JSON_URL, tools: TOOL_SCHEMAS };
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

  async function onBridgeMessage(event) {
    if (event.source !== window) return;
    const pageOrigin = window.location.origin;
    if (pageOrigin && pageOrigin !== "null" && event.origin !== pageOrigin) return;

    const msg = event.data;
    if (!msg || typeof msg !== "object" || msg.protocol !== PROTOCOL) return;
    if (msg.type === "response") return;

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
    window.postMessage({ protocol: PROTOCOL, type: "response", id: reqId, result: payload }, targetOrigin);
  }
  window.addEventListener("message", onBridgeMessage);
  window.addEventListener("pagehide", () => {
    if (webmcpAbort && !webmcpAbort.signal.aborted) webmcpAbort.abort();
  });

  const badgeEl = document.getElementById("aiStatusBadge");
  if (badgeEl) {
    if (webmcpActive) {
      badgeEl.classList.add("live");
      badgeEl.setAttribute("data-en", "WebMCP Active (8 tools)");
      badgeEl.setAttribute("data-ru", "WebMCP активен (8 инстр.)");
    } else {
      badgeEl.setAttribute("data-en", "WebMCP + JS API Ready");
      badgeEl.setAttribute("data-ru", "WebMCP + JS API готовы");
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
      `LIVE TELEMETRY (v21.12.0 | 44 parts, 27 theorems, 38 artifacts): ` +
      `ActiveTab=${st.view.tab} | ` +
      `DSG[v=${st.dsg.v_in}, eta=${st.dsg.eta}, T=${st.dsg.T_eff}, t=${st.dsg.t}, status=${st.dsg.status}] | ` +
      `Sieve[mode=${st.sieve.mode}, RNG=0, N=${st.sieve.quanta_emitted}, r=${st.sieve.pearson_r}, err=${st.sieve.l1_error_pct}] | ` +
      `MERA[r_RT=${st.mera.r_RT}, c_eff=${st.mera.c_eff}] | ` +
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
      const fence = "`" + "`" + "`";
      const intro = curL === "ru"
        ? "Проанализируй живую телеметрию интерактивной физической лаборатории «Гипотеза Моноструны» (https://lebedeviv.github.io/monostring-hypothesis/) на русском языке:\n" + fence + "json\n"
        : "Analyze this live telemetry from the Monostring Interactive Physics Lab (https://lebedeviv.github.io/monostring-hypothesis/):\n" + fence + "json\n";
      const payload = intro + JSON.stringify(st, null, 2) + "\n" + fence;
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
