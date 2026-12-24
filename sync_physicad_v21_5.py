#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Cross-Audit Fixer & v21.5.0 Full Repository Synchronizer
========================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\sync_physicad_v21_5.py

Fixes all 7 issues caught in the Neon <-> Carbon cross-audit (strict UTF-8, LF):
  1. Fixes truncated `https://doi.org` links and Dec 18 -> Dec 20 date in paper/preprints/README.md
     (auto-detects whether the Russian translation PDF is also present in paper/preprints/).
  2. Fixes mixed PRE/Physica D metadata (`REVTeX 4.2`, `Sec. E-2F`, `Dec 22`) in docs/webmcp-bridge.js
     and syncs docs/agent-tools.json + scripts/common/sync_web_agent_skills.py (exact SHA-256!).
  3. Updates AGENTS.md to v21.5.0: fixes exact N_MC=256 (8/8, p=1.2e-8) ablation stats, logs
     APS PRE EZ12791 desk-screen transparently, documents docs/genesis.html + Site Shell v3,
     fixes mangled skill link, and registers ALL existing skills (incl. 7th Mosaic Protocol!).
  4. Syncs renamed Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf & PHYSD-D-26-03547 across
     docs/site-shell.js, docs/genesis.html, docs/index.html, docs/llms.txt, root llms.txt,
     README.md, CHANGELOG.md, and CITATION.cff (v21.5.0).
  5. Verifies JSON, SHA-256 manifest, all SKILL.md YAML frontmatters, `node --check`, and links!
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
        return raw.decode("cp1251")


def write_utf8(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


def detect_ru_pdf_name():
    for cand in (
        "Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening_ru.pdf",
        "Paper1_PRE_Phi4_DSG_Thermal_Broadening_ru.pdf",
        "Paper1_PRE_Phi4_DSG_Thermal_Broadening_RU.pdf",
    ):
        if os.path.exists(os.path.join("paper", "preprints", cand)):
            return cand
    return None


# ============================================================================
# 1. FIX paper/preprints/README.md (BROKEN DOI URLs + DEC 20 DATE + RU LINK)
# ============================================================================

def fix_preprints_readme():
    ru_pdf = detect_ru_pdf_name()
    ru_bullet = (
        f"<br>• [`{ru_pdf}`]({ru_pdf}) (11-page Russian translation)"
        if ru_pdf else ""
    )
    txt = f"""# Preprints & Active Journal Submissions (`paper/preprints/`)

Per official **Elsevier** sharing policies, author-prepared preprints are openly shared here for reproducibility and priority; final publisher-typeset Published Journal Articles (PJAs) are never uploaded under the traditional Subscription track.

| # | Manuscript | Target Journal & Status | Standalone Code/Data Archive |
|---|---|---|---|
| **Paper #1 (v3)** | **Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink–Antikink Resonance Windows in the $\\phi^4$ and Double Sine-Gordon Models**<br>• [`Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf`](Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf) (10-page `elsarticle` EN, 31 refs){ru_bullet}<br>• [`paper1_phi4_dsg_physicad_clean.tex`](paper1_phi4_dsg_physicad_clean.tex) | ***Physica D: Nonlinear Phenomena* (Elsevier)**<br>Full Length Article (`Stochastic processes and nonlinear dynamics`)<br>**Submitted Dec 24, 2026** (`PHYSD-D-26-03547`, Subscription `$0`, SSRN Preprint enabled) | Dedicated standalone Zenodo Dataset:<br>[`10.5281/zenodo.25504694`](https://doi.org/10.5281/zenodo.25504694)<br>Local mirror: `scripts/part38/`, `results/part38/`, `figures/part38/` |
| **Paper #2** | **Adversarial AI Falsification and Negative Knowledge in Computational Physics: A Benchmark of Numerical Artifacts, Coxeter–Cartan Torus Dynamics, and Axiom-Free Lean 4 Verification**<br>• [`Paper2_CPC_GoldStandard_Elsevier.pdf`](Paper2_CPC_GoldStandard_Elsevier.pdf)<br>• [`paper2_cpc_gold_standard.tex`](paper2_cpc_gold_standard.tex) | ***Computer Physics Communications* (Elsevier)**<br>**Submitted Dec 16, 2026** (`COMPHY-S-26-02198`, Principal Editor Martin Weigel, Subscription `$0`, 0% figure overlap with Paper #1) | Full repository Concept DOI:<br>[`10.5281/zenodo.18890266`](https://doi.org/10.5281/zenodo.18890266)<br>Lean 4 proofs: `formal/MonostringTheorems.lean` |

### Transparency Note on Superseded Drafts (Part XXXV & Intermediate APS Pre-Screen)
1. An exploratory DSG-only draft (`PHYSD-D-26-03430`, submitted Dec 15, 2026) was desk-rejected by *Physica D* on **Dec 20, 2026**. Our subsequent forensic audit uncovered two hidden numerical confounders—unmatched control breather binding energy (**Artifact #32**) and breathing-oscillon phase aliasing of single-time $\\int\\sin^4(\\phi/2)\\,dx$ detectors on escaping Gani et al. (2018) DSG oscillons (**Artifact #33**). That exploratory draft was immediately retired and rebuilt from the ground up as **Part XXXVIII**.
2. An intermediate `REVTeX 4.2` version of Part XXXVIII (`EZ12791`, submitted Dec 22, 2026) was declined at APS *Physical Review E* initial pre-screening on Dec 23, 2026 without external review. The manuscript was subsequently expanded to 31 verified references, reframed with a dedicated *Numerical Validation and Control Protocols* section, formatted in Elsevier `elsarticle`, and submitted to ***Physica D: Nonlinear Phenomena*** (`PHYSD-D-26-03547`, Dec 24, 2026).
"""
    write_utf8(os.path.join("paper", "preprints", "README.md"), txt)
    print(f"[OK]   paper/preprints/README.md -> fixed DOI URLs, Dec 20 date, transparent history (RU PDF: {ru_pdf or 'none'}).")


# ============================================================================
# 2. FIX docs/webmcp-bridge.js & docs/agent-tools.json
# ============================================================================

def fix_webmcp_and_tools():
    p_js = os.path.join("docs", "webmcp-bridge.js")
    if os.path.exists(p_js):
        js = read_utf8(p_js)
        js = js.replace('const VERSION = "21.4.0";', 'const VERSION = "21.5.0";')
        js = js.replace('version: "v21.4.0"', 'version: "v21.5.0"')
        js = js.replace("(v21.4.0)", "(v21.5.0)")
        js = js.replace("LIVE TELEMETRY (v21.4.0 |", "LIVE TELEMETRY (v21.5.0 |")
        js = js.replace(
            "1. Solitons & Thermal Broadening (Part XXXVIII, PRE submission PHYSD-D-26-03547):",
            "1. Solitons & Thermal Broadening (Part XXXVIII, Physica D submission PHYSD-D-26-03547):"
        )
        js = js.replace(
            'submission: "Part XXXV Physica D draft retired after desk reject (Dec 20, 2026) & discovery of Artifacts #32-#33; rebuilt as Part XXXVIII 10-page REVTeX 4.2 manuscript SUBMITTED to Physica D (Dec 22, 2026, PHYSD-D-26-03547, Sec. E-2F, standalone Zenodo DOI 10.5281/zenodo.25504694)"',
            'submission: "Part XXXV draft retired after desk reject (Dec 20, 2026) & discovery of Artifacts #32-#33; intermediate PRE EZ12791 desk-screened (Dec 23, 2026); rebuilt as Part XXXVIII 10-page elsarticle manuscript (31 refs) SUBMITTED to Physica D: Nonlinear Phenomena (Dec 24, 2026, PHYSD-D-26-03547, standalone Zenodo DOI 10.5281/zenodo.25504694)"'
        )
        js = js.replace(
            "Part XXXVIII PRE 2-DOF law & exact-relativity ablation",
            "Part XXXVIII Physica D (PHYSD-D-26-03547) 2-DOF law & exact-relativity ablation"
        )
        js = js.replace(
            "pre: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons_pre.submission,",
            "physica_d: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons_pre.submission,"
        )
        assert js.count("{") == js.count("}") and js.count("[") == js.count("]") and js.count("(") == js.count(")")
        write_utf8(p_js, js)
        print("[OK]   docs/webmcp-bridge.js -> fixed PRE/Physica D mixup (elsarticle, Dec 24, PHYSD-D-26-03547, v21.5.0).")

    p_at = os.path.join("docs", "agent-tools.json")
    if os.path.exists(p_at):
        at = read_utf8(p_at)
        at = at.replace('"version": "21.4.0"', '"version": "21.5.0"')
        at = at.replace(
            "Part XXXVIII PRE 2-DOF law & exact-relativity ablation",
            "Part XXXVIII Physica D (PHYSD-D-26-03547) 2-DOF law & exact-relativity ablation"
        )
        json.loads(at)
        write_utf8(p_at, at)
        print("[OK]   docs/agent-tools.json -> synced to v21.5.0 & PHYSD-D-26-03547.")


# ============================================================================
# 3. FIX AGENTS.md (EXACT N_MC=256 STATS, CLEAN SKILLS LIST INCL. 7TH SKILL!)
# ============================================================================

def fix_agents_md():
    p = "AGENTS.md"
    if not os.path.exists(p):
        return
    ag = read_utf8(p)

    # 1. Version bump
    ag = ag.replace("**Release Version:** `v21.4.0`", "**Release Version:** `v21.5.0`")

    # 2. Fix stale N_MC=192 ablation stats in Pillar II Part XXXVIII -> exact N_MC=256 (8/8!)
    ag = ag.replace(
        "+ 1,536 zero-phonon causal ablation runs on Core i5",
        "+ 2,048 exact-relativity zero-phonon causal ablation runs (`N_MC=256`, `t' = ∓γv(x±x₀)`, spurious `dP` ratio `0.0023`) on Core i5"
    )
    ag = ag.replace(
        "Direct causal ablation with **zero continuum phonons** proves that thermalizing just the two localized Pöschl–Teller shape modes ($\\langle E_s\\rangle=T$) closes the $21.6\\%$ ($p=2.20\\times 10^{-5}$) 1-DOF gap to within $0.7\\%\\text{--}3.4\\%$ of the full 2,600-mode GPU bath ($p=0.50\\text{--}0.91$).",
        "Exact-relativity causal ablation with **zero continuum phonons** (`N_MC=256`) proves that pure 1-DOF CM jitter fails on 5/8 probes at $T=10^{-5}, 5\\times 10^{-5}$ (up to $p=1.2\\times 10^{-8}$), whereas thermalizing solely the two localized Pöschl–Teller shape modes ($\\langle E_s\\rangle=T$) matches the full 2,600-mode GPU bath across all 8/8 probes ($p=0.13\\text{--}1.00$)."
    )

    # 3. Document genesis.html & Site Shell v3 in Section 4 Interactive Lab bullet
    if "genesis.html" not in ag:
        ag = ag.replace(
            "(`docs/index.html`, `docs/webmcp-bridge.js`,",
            "(`docs/index.html`, `docs/genesis.html`, `docs/site-shell.css/js`, `docs/webmcp-bridge.js`,"
        )

    # 4. Log APS PRE EZ12791 transparently in Section 4 Journal Submissions
    if "EZ12791" not in ag:
        ag = ag.replace(
            "  2. ***Physica D: Nonlinear Phenomena* (Elsevier — SUBMITTED Dec 24, 2026, `PHYSD-D-26-03547`",
            "  2. *Physical Review E* (`EZ12791`, submitted Dec 22, 2026) — **Declined at APS initial pre-screening Dec 23, 2026** (non-appealable; do not resubmit to APS); expanded to 31 verified references & formatted in `elsarticle`.\n"
            "  3. ***Physica D: Nonlinear Phenomena* (Elsevier — SUBMITTED Dec 24, 2026, `PHYSD-D-26-03547`"
        )
        ag = ag.replace(
            "  3. *Computer Physics Communications* (`COMPHY-S-26-02198`",
            "  4. *Computer Physics Communications* (`COMPHY-S-26-02198`"
        )

    # 5. Rebuild Section 5 Specialized Agent Skills cleanly from ACTUAL folders on disk!
    skill_descriptions = {
        "popperian-falsification": "Subspace-matched null controls & avoiding Artifacts #1–#33.",
        "soliton-pde-collective-coords": "Exact Bogomolny kinks, zero-drag Gibbs baths, phase-immune conserved-energy detectors (no single-time `sin⁴`), exact relativity-of-simultaneity boosts, plaquette winding, and 2-DOF theory.",
        "quantum-mera-lattice-qft": "Pure-state tensor contractions, period-4 MERA unit-cell averaging, Page–Wootters states, $\\text{QED}_2$/$\\text{QED}_3$ & two-field GPU Lanczos.",
        "repo-ops-pdf-and-tooling": "Live Zenodo/GitHub fetching, `CITATION.cff`, Python 3.14/Numba & Matplotlib rules (`\\implies`, `\\square`, `\\Box`), reusable Dec 2026 WebMCP pattern, Overleaf LaTeX typesetting, and Lean 4 diagnostics.",
        "monostring-web-lab": "Operating the live Interactive Physics Lab (`docs/index.html` & `docs/genesis.html`, v21.5.0) via W3C WebMCP (`document.modelContext` + `AbortSignal`), `window.MonostringLabAPI` (`call/getSchema/subscribe`), hardened same-window `postMessage` (`monostring.agent.v1`), `docs/agent-tools.json`, and `agentskills.io` v0.2.0 discovery.",
        "journal-submission-aps-elsevier": "Verified 2026 manuscript typesetting, AI disclosure, Data Availability citations, pre-screening checks, Zenodo standalone datasets, and portal procedures for APS (`REVTeX 4.2`) and Elsevier (`elsarticle`).",
        "elsevier-physica-d-submission": "Dedicated Elsevier *Physica D* `elsarticle` packaging, CRediT, Editorial Manager metadata, and compliance workflow.",
        "mosaic-theory-consistency-protocol": "Ada / Silverstein / Craig + Popperian 6-rule protocol for step-by-step theoretical synthesis (Assumption Ledger, By-Hand Estimate First, 4-Axis Stability Audit, Global Interface Compatibility Matrix, Dual-Engine Verification, and Cold Multi-Model Red-Team Audit).",
    }

    sroot = os.path.join(".agents", "skills")
    if os.path.isdir(sroot):
        found = sorted(d for d in os.listdir(sroot) if os.path.exists(os.path.join(sroot, d, "SKILL.md")))
        lines = ["## 5. Specialized Agent Skills (`.agents/skills/`)\n",
                 "Before writing new simulation scripts or manuscripts, consult the modular skill protocols in `.agents/skills/`:"]
        for sk in found:
            desc = skill_descriptions.get(sk, "Specialized workflow skill.")
            lines.append(f"- [`.agents/skills/{sk}/SKILL.md`](.agents/skills/{sk}/SKILL.md) — {desc}")
        sec5_new = "\n".join(lines) + "\n"
        m5 = re.search(r"## 5\. Specialized Agent Skills.*", ag, flags=re.DOTALL)
        if m5:
            ag = ag[:m5.start()] + sec5_new
            print(f"[OK]   AGENTS.md -> cleanly registered all {len(found)} skills on disk: {found}")

    write_utf8(p, ag)
    print("[OK]   Saved AGENTS.md (v21.5.0).")


# ============================================================================
# 4. SYNC ALL SITE & REPO LINKS TO Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf
# ============================================================================

def sync_all_site_and_repo_files():
    ru_pdf = detect_ru_pdf_name()
    new_pdf = "Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf"
    new_tex = "paper1_phi4_dsg_physicad_clean.tex"

    # A. docs/site-shell.js
    p_sh = os.path.join("docs", "site-shell.js")
    if os.path.exists(p_sh):
        s = read_utf8(p_sh)
        s = s.replace("Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf", new_pdf)
        s = s.replace("Physical Review E Preprint (EN PDF)", "Physica D Preprint (EN PDF · 31 refs)")
        s = s.replace("Препринт Physical Review E (EN PDF)", "Препринт Physica D (EN PDF · 31 ссыл.)")
        s = s.replace("PRE Manuscript Russian Translation (PDF)", "Soliton Paper Russian Translation (PDF)")
        s = s.replace("Перевод статьи для PRE на русский (PDF)", "Перевод солитонной статьи на русский (PDF)")
        s = s.replace("Standalone PRE Dataset (Zenodo 25504694)", "Standalone Soliton Dataset (Zenodo 25504694)")
        s = s.replace("Отдельный датасет PRE (Zenodo 25504694)", "Отдельный датасет статьи (Zenodo 25504694)")
        s = s.replace("v21.4.0", "v21.5.0")
        write_utf8(p_sh, s)
        print("[OK]   docs/site-shell.js -> updated preprint PDF link to Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf.")

    # B. docs/index.html
    p_idx = os.path.join("docs", "index.html")
    if os.path.exists(p_idx):
        h = read_utf8(p_idx)
        h = h.replace("Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf", new_pdf)
        h = h.replace("PRE PDF</a>", "Physica D PDF</a>")
        h = h.replace("(Submitted: <em>Phys. Rev. E</em>, Dec 22, 2026)",
                      "(Submitted: <em>Physica D</em>, Dec 24, 2026 · <code>PHYSD-D-26-03547</code>)")
        h = h.replace("Physical Review E (es2026dec21_1195)", "Physica D (PHYSD-D-26-03547)")
        h = h.replace("Physical Review E и CPC (v21.4.0)", "Physica D и CPC (v21.5.0)")
        h = h.replace("v21.4.0", "v21.5.0").replace('"softwareVersion": "21.4.0"', '"softwareVersion": "21.5.0"')
        write_utf8(p_idx, h)
        print("[OK]   docs/index.html -> synced Physica D (PHYSD-D-26-03547) & v21.5.0.")

    # C. docs/genesis.html
    p_gen = os.path.join("docs", "genesis.html")
    if os.path.exists(p_gen):
        g = read_utf8(p_gen)
        g = g.replace("Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf", new_pdf)
        g = g.replace("Submitted to Physical Review E", "Submitted to Physica D (PHYSD-D-26-03547)")
        g = g.replace("Подано в Physical Review E", "Подано в Physica D (PHYSD-D-26-03547)")
        g = g.replace("Physical Review E (Dec 22, 2026)", "Physica D (Dec 24, 2026, PHYSD-D-26-03547)")
        g = g.replace("Physical Review E 22 дек. 2026", "Physica D 24 дек. 2026 (PHYSD-D-26-03547)")
        g = g.replace("Phys. Rev. E Dec 22, 2026, TEMPID es2026dec21_1195", "Physica D Dec 24, 2026, PHYSD-D-26-03547")
        g = g.replace("Phys. Rev. E 22 дек. 2026, es2026dec21_1195", "Physica D 24 дек. 2026, PHYSD-D-26-03547")
        g = g.replace("Physical Review E (es2026dec21_1195,", "Physica D (PHYSD-D-26-03547,")
        g = g.replace("PRE Preprint PDF", "Physica D Preprint PDF")
        g = g.replace("Препринт PRE (PDF)", "Препринт Physica D (PDF)")
        g = g.replace("Clean PRE Dataset (Zenodo)", "Standalone Dataset (Zenodo)")
        g = g.replace("Датасет для PRE (Zenodo)", "Датасет статьи (Zenodo)")
        g = g.replace("Submitted: Phys. Rev. E", "Submitted: Physica D")
        g = g.replace("Physical Review E (Part XXXVIII · 2-DOF Law):", "Physica D (PHYSD-D-26-03547 · 2-DOF Law):")
        g = g.replace("🟢 PRE Physics", "🟢 Physica D")
        g = g.replace("🟢 Физика PRE", "🟢 Физика Physica D")
        g = g.replace("PRE Discovery", "Physica D Paper")
        g = g.replace("открытие для PRE", "статья для Physica D")
        g = g.replace("PRE 2-DOF", "2-DOF")
        g = g.replace("Physical Review E and Computer Physics Communications", "Physica D and Computer Physics Communications")
        g = g.replace("Physical Review E и Computer Physics Communications", "Physica D и Computer Physics Communications")
        g = g.replace("v21.4.0", "v21.5.0")
        write_utf8(p_gen, g)
        print("[OK]   docs/genesis.html -> synced Physica D (PHYSD-D-26-03547) & PDF link.")

    # D. docs/llms.txt & root llms.txt
    for lp in (os.path.join("docs", "llms.txt"), "llms.txt"):
        if os.path.exists(lp):
            t = read_utf8(lp)
            t = t.replace("Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf", new_pdf)
            t = t.replace("paper1_phi4_dsg_thermal_pre.tex", new_tex)
            t = t.replace("es2026dec21_1195", "PHYSD-D-26-03547")
            t = t.replace("Physical Review E Preprint", "Physica D Preprint (PHYSD-D-26-03547)")
            t = t.replace("PRE Preprint PDF (9-page REVTeX 4.2)", "Physica D Preprint PDF (10-page elsarticle, 31 refs)")
            t = t.replace("PRE LaTeX Source", "Physica D LaTeX Source (elsarticle)")
            t = t.replace("Physical Review E submission", "Physica D submission")
            if lp == "llms.txt" and "mosaic-theory-consistency-protocol" not in t:
                t = t.rstrip() + (
                    "\n- [Skill: Mosaic Theory Consistency Protocol (Ada / Popperian 6-Rule Loop)]"
                    "(https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/"
                    ".agents/skills/mosaic-theory-consistency-protocol/SKILL.md): "
                    "6-rule synthesis & cross-part interface verification protocol.\n"
                )
            write_utf8(lp, t)
            print(f"[OK]   {lp} -> synced to PHYSD-D-26-03547, new PDF/TeX & 7th skill.")

    # E. scripts/common/sync_web_agent_skills.py -> regenerate byte-identical SKILL.md & SHA-256!
    p_sync = os.path.join("scripts", "common", "sync_web_agent_skills.py")
    if os.path.exists(p_sync):
        sc = read_utf8(p_sync)
        sc = sc.replace("v21.4.0", "v21.5.0").replace('version: "21.4.0"', 'version: "21.5.0"')
        sc = sc.replace("*PRE* (`es2026dec21_1195`", "*Physica D* (`PHYSD-D-26-03547`")
        sc = sc.replace("*PRE* `es2026dec21_1195`", "*Physica D* `PHYSD-D-26-03547`")
        write_utf8(p_sync, sc)
        r = subprocess.run([sys.executable, p_sync], capture_output=True, text=True)
        assert r.returncode == 0, f"sync_web_agent_skills.py failed: {r.stderr}"
        print("[OK]   Re-ran sync_web_agent_skills.py -> updated SKILL.md (v21.5.0) & exact SHA-256 manifest!")

    # F. Root README.md, CHANGELOG.md, CITATION.cff
    if os.path.exists("README.md"):
        rm = read_utf8("README.md")
        rm = rm.replace("v21.4.0", "v21.5.0")
        rm = rm.replace("(Standalone *PRE* Manuscript)", "(Submitted to *Physica D* `PHYSD-D-26-03547`)")
        rm = rm.replace("*PRE* Preprint", "*Physica D* `PHYSD-D-26-03547`")
        rm = rm.replace("— *PRE* Figs.", "— *Physica D* Figs.")
        write_utf8("README.md", rm)
        print("[OK]   README.md -> synced to v21.5.0 & Physica D PHYSD-D-26-03547.")

    if os.path.exists("CHANGELOG.md"):
        ch = read_utf8("CHANGELOG.md")
        if "## [21.5.0]" not in ch:
            entry = (
                "## [21.5.0] - 2026-12-24 — Physica D Resubmission (`PHYSD-D-26-03547`), Genesis Film, Site Shell v3 & 7th Mosaic Skill\n\n"
                "### Added & Updated (Co-authored with Google Gemini Neon & Carbon)\n"
                "- **Paper #1 Submitted to *Physica D: Nonlinear Phenomena* (`PHYSD-D-26-03547`, Dec 24, 2026):** "
                "After APS *PRE* initial pre-screen decline (`EZ12791`, Dec 23), expanded Part XXXVIII manuscript to 31 live-verified references (including *Physica D* 2025), reframed Section 7 into *Numerical Validation and Control Protocols*, formatted in Elsevier `elsarticle` (`paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf`), with standalone Zenodo Dataset DOI `10.5281/zenodo.25504694`.\n"
                "- **8-Act Genesis Storyboard Film (`docs/genesis.html`) & Unified Site Shell v3 (`docs/site-shell.css`, `docs/site-shell.js`):** "
                "Added interactive documentary storyboard with `Full Journey` / `Crystal Cut` filter, `▶ Play Film` mode, 3 cognitive levels, and unified full-width sticky chrome + left non-shifting resizable navigation panel across `index.html` and `genesis.html`.\n"
                "- **7th Agent Skill (`.agents/skills/mosaic-theory-consistency-protocol/SKILL.md`):** "
                "Codified the 6-rule Ada/Silverstein/Craig + Popperian step-by-step synthesis and dual-AI Red-Team audit protocol; fixed cross-audit metadata links (`paper/preprints/README.md`, `webmcp-bridge.js`, `AGENTS.md`).\n\n"
            )
            m = re.search(r"^## \[", ch, flags=re.MULTILINE)
            ch = (ch[:m.start()] + entry + ch[m.start():]) if m else (entry + ch)
            write_utf8("CHANGELOG.md", ch)
            print("[OK]   CHANGELOG.md -> prepended [21.5.0] - 2026-12-24 entry.")

    if os.path.exists("CITATION.cff"):
        cff = read_utf8("CITATION.cff")
        cff = re.sub(r'^version: ".*"$', 'version: "21.5.0"', cff, flags=re.MULTILINE)
        cff = re.sub(r'^date-released: .*$', 'date-released: 2026-12-24', cff, flags=re.MULTILINE)
        write_utf8("CITATION.cff", cff)
        print("[OK]   CITATION.cff -> synced to v21.5.0 (2026-12-24).")


# ============================================================================
# 5. STRICT FINAL AUDIT (SHA-256 + YAML + NODE + LOCAL FILE LINKS)
# ============================================================================

def final_audit():
    print("\n=== Final v21.5.0 Forensic Integrity Audit ===")
    # 1. Verify paper/preprints/README.md has NO truncated `](https://doi.org)` links!
    pr = read_utf8(os.path.join("paper", "preprints", "README.md"))
    assert "](https://doi.org)" not in pr, "Truncated https://doi.org link still in paper/preprints/README.md!"
    print("  [PASS] paper/preprints/README.md -> all Zenodo DOI URLs complete & valid.")

    # 2. Verify SHA-256 manifest matches SKILL.md byte-for-byte
    mf = json.loads(read_utf8(os.path.join("docs", ".well-known", "agent-skills", "index.json")))
    b1 = open(os.path.join("docs", ".well-known", "agent-skills", "monostring-web-lab", "SKILL.md"), "rb").read()
    b2 = open(os.path.join(".agents", "skills", "monostring-web-lab", "SKILL.md"), "rb").read()
    assert b1 == b2 and mf["skills"][0]["digest"] == "sha256:" + hashlib.sha256(b1).hexdigest()
    print("  [PASS] agentskills.io SHA-256 verified byte-for-byte.")

    # 3. Verify all skills in .agents/skills/ have valid UTF-8 LF YAML
    sroot = os.path.join(".agents", "skills")
    skills = sorted(d for d in os.listdir(sroot) if os.path.exists(os.path.join(sroot, d, "SKILL.md")))
    for sk in skills:
        p = os.path.join(sroot, sk, "SKILL.md")
        t = read_utf8(p).lstrip("\ufeff")
        write_utf8(p, t)
        assert t.replace("\r\n", "\n").startswith("---\n") and "name:" in t[:400], f"Bad YAML in {sk}"
    print(f"  [PASS] All {len(skills)} Agent Skills valid UTF-8 LF: {skills}")

    # 4. Node JS syntax checks
    if shutil.which("node"):
        for fjs in ("docs/webmcp-bridge.js", "docs/site-shell.js"):
            r = subprocess.run(["node", "--check", fjs], capture_output=True, text=True)
            assert r.returncode == 0, f"JS syntax error in {fjs}: {r.stderr}"
            print(f"  [PASS] `node --check {fjs}` -> 0 syntax errors.")

    # 5. Check all local links in paper/preprints/README.md exist on disk
    for lk in re.findall(r"\[[^\]]*\]\(([^)#]+)\)", pr):
        if lk.startswith("http"):
            continue
        full = os.path.join("paper", "preprints", lk)
        assert os.path.exists(full), f"Broken local link in paper/preprints/README.md: {full}"
    print("  [PASS] All local file links in paper/preprints/README.md exist on disk.")


def main():
    if not os.path.exists("README.md") or not os.path.exists("docs"):
        print("ERROR: Run strictly from repository ROOT!")
        sys.exit(1)

    print("=" * 78)
    print("CROSS-AUDIT FIX & FULL REPO SYNC TO v21.5.0 (PHYSD-D-26-03547 + 7 SKILLS)")
    print("=" * 78)
    fix_preprints_readme()
    fix_webmcp_and_tools()
    fix_agents_md()
    sync_all_site_and_repo_files()
    final_audit()
    print("\nAll cross-audit fixes complete! Run `git status -u`, commit & push.")


if __name__ == "__main__":
    main()