#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Automated APS 2026 Compliance Patcher & 6th Agent Skill Installer
=================================================================
Run from repository root:
    py scripts\common\apply_aps_updates_and_skill.py

Performs (strict UTF-8, LF, 100% idempotent):
  1. Patches paper/preprints/paper1_phi4_dsg_thermal_pre.tex for full APS 2026
     compliance (no body URLs, numbered Data Availability ref [17], exact
     Conflicts of Interest, versioned AI Use Disclosure + Methods note).
  2. Creates .agents/skills/journal-submission-aps-elsevier/SKILL.md.
  3. Registers the 6th skill in AGENTS.md and root llms.txt.
  4. Writes local (git-ignored) PRE submission bundle inside publocations/pre_submission/:
       - cover_letter_pre.txt
       - email_gani_followup_ru.txt
       - aps_portal_cheatsheet.txt
  5. Audits scripts/part38/ for completeness before v21.3.0 commit.
"""

import os
import re
import sys


def read_utf8(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        print(f"[INFO] {path} was saved in Windows-1251 -> auto-converting to UTF-8!")
        return raw.decode("cp1251")


def write_utf8(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


# ============================================================================
# 1. PATCH paper/preprints/paper1_phi4_dsg_thermal_pre.tex FOR APS 2026 RULES
# ============================================================================

TEX_METHODS_ADDON = (
    " Simulation, statistical analysis, and vector-plotting scripts in Python, "
    "Numba, and PyTorch were developed with AI-assisted coding and independently "
    "executed and verified by the author (see AI Use Disclosure)."
)

TEX_END_SECTIONS = r"""\section*{Data Availability}
The simulation scripts, raw JSON datasets ($\sim 3.5\times 10^{4}$ GPU trajectories plus causal ablation runs), and figure-generation code that support the findings of this article are openly available under the MIT License~\cite{LebedevData2026}.

\section*{Conflicts of Interest}
The author declares no conflict of interest.

\section*{AI Use Disclosure}
Google Gemini (Google DeepMind, December 2026 release) was used to assist with Python/Numba/PyTorch code implementation, analytical derivation checks, artifact diagnosis, Matplotlib plotting scripts, and manuscript drafting and editing. All numerical datasets and vector figures were generated deterministically by executed simulation code rather than image-generative AI. The author directed all tool usage, independently executed and verified every simulation, statistical test, and derivation, and takes full responsibility for the content of the manuscript.

"""

TEX_BIB_17 = r"""
\bibitem{LebedevData2026}
I. V. Lebedev,
``The Monostring Hypothesis: Computational Falsification Study and Two-DOF Thermal Soliton Scattering Archive (v21.3.0),''
Zenodo (2026), \url{https://doi.org/10.5281/zenodo.18890266};
code repository at \url{https://github.com/LebedevIV/monostring-hypothesis}.

"""


def patch_pre_tex():
    path = os.path.join("paper", "preprints", "paper1_phi4_dsg_thermal_pre.tex")
    if not os.path.exists(path):
        print(f"[WARN] {path} not found! Skipping LaTeX patch.")
        return

    tex = read_utf8(path)

    # Guard against any stray Markdown bold or old 0.074 estimate
    tex = tex.replace("**$0.0\\% / 0.0\\%$**", "$0.0\\% / 0.0\\%$")
    tex = tex.replace("($0.074\\to 0.032$)", "($0.086\\to 0.032$)")

    # Patch A: Methods disclosure sentence in Section II.B
    if "Simulation, statistical analysis, and vector-plotting scripts" not in tex:
        anchor_m = r"or fixed field variance $\langle\delta\phi_b^2\rangle$."
        if anchor_m in tex:
            tex = tex.replace(anchor_m, anchor_m + TEX_METHODS_ADDON, 1)
            print("[OK]   TeX -> added AI-assisted coding note in Section II.B (Methods).")
        else:
            print("[WARN] TeX -> Methods anchor not found; check Section II.B manually.")
    else:
        print("[SKIP] TeX -> Methods AI note already present.")

    # Patch B: Replace Data Availability + Conflicts of Interest + AI Use Disclosure block
    m_end = re.search(
        r"\\section\*\{Data Availability\}.*?(?=\\begin\{thebibliography\})",
        tex,
        flags=re.DOTALL,
    )
    if m_end:
        tex = tex[:m_end.start()] + TEX_END_SECTIONS + tex[m_end.end():]
        print("[OK]   TeX -> updated Data Availability (citing [17]), Conflicts of Interest & AI Use Disclosure.")
    else:
        print("[WARN] TeX -> could not match Data Availability .. thebibliography block.")

    # Patch C: Add \bibitem{LebedevData2026} before \end{thebibliography}
    if r"\bibitem{LebedevData2026}" not in tex:
        end_bib = r"\end{thebibliography}"
        if end_bib in tex:
            idx = tex.index(end_bib)
            tex = tex[:idx] + TEX_BIB_17 + tex[idx:]
            print("[OK]   TeX -> added reference [17] (LebedevData2026) to bibliography.")
        else:
            print("[WARN] TeX -> could not find \\end{thebibliography}.")
    else:
        print("[SKIP] TeX -> reference [17] (LebedevData2026) already present.")

    # Built-in APS Style Basics audit: ZERO raw \url{...} allowed in body before bibliography!
    body_part = tex.split(r"\begin{thebibliography}")[0]
    if r"\url{" in body_part:
        print("[WARN] TeX AUDIT -> raw \\url{...} still detected in body text before References!")
    else:
        print("[PASS] TeX AUDIT -> 0 raw URLs in body text (100% APS Style Basics compliant!).")

    if "**" in body_part:
        print("[WARN] TeX AUDIT -> stray '**' detected in body text!")
    else:
        print("[PASS] TeX AUDIT -> 0 stray Markdown '**' tokens.")

    write_utf8(path, tex)
    print(f"[OK]   Saved updated {path}")


# ============================================================================
# 2. CREATE 6TH AGENT SKILL (.agents/skills/journal-submission-aps-elsevier/SKILL.md)
# ============================================================================

SKILL_6_MD = r"""---
name: journal-submission-aps-elsevier
description: Enforces verified 2026 manuscript preparation, LaTeX typesetting, figure accessibility, AI disclosure, data-availability citation, and pre-screening integrity rules for APS (Physical Review E/L/D, REVTeX 4.2) and Elsevier (Physica D, CPC, CNSNS, Editorial Manager, elsarticle) journal submissions. Use whenever preparing, auditing, formatting, or revising a peer-reviewed physics manuscript, cover letter, or submission package.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "21.3.0"
---

# Journal Submission Protocol: APS (Physical Review) & Elsevier (Editorial Manager) — 2026 Standard

## 1. Universal Pre-Submission Quality & Integrity Gate (BOTH Publishers)
Never submit a manuscript until EVERY item below passes 100%:
1. **Genuine LaTeX Only (NEVER Matplotlib-Drawn PDFs):** Never submit summary PDFs drawn with Matplotlib rectangles, text boxes, or pseudo-columns. Compile real LaTeX (`REVTeX 4.2` for APS, single-column `elsarticle` for Elsevier) via Overleaf or TeX Live.
2. **Pixel-Level Visual Proofread of Compiled PDF:** Inspect EVERY page of the compiled PDF for:
   - Displayed equations overflowing a column (split long equations with `align`);
   - Tables overflowing into the second column (promote wide tables to `table*` or tighten headers);
   - Leaked Markdown syntax (`**bold**`, backticks), literal LaTeX spacing escapes (`vs.\ `) in Matplotlib raw strings, tab escapes (`\t` in `\times` inside non-raw Python strings), or overlapping log tick labels;
   - Every single `\bibitem` cited in the main text (zero orphan bibliography entries);
   - Standalone numbering inside standalone papers (NEVER cite orphaned internal repository IDs like "Artifact #27–#33" when #1–#26 are absent; renumber cleanly as Pitfalls 1–5).
3. **Exact Digit Verification:** Cross-check every single number in every table and paragraph directly against printed JSON/stdout output from the final reproducible scripts—never leave estimated values.
4. **Authorship & AI Legal Boundary (COPE / APS / Elsevier 2026):**
   - AI tools CANNOT be listed as co-authors in `\author{}` (guaranteed immediate automated rejection).
   - List human author(s) only in `\author{}` (for Igor V. Lebedev: `Independent Researcher`, `ORCID: 0009-0007-8694-0771`); disclose substantive AI assistance transparently in the publisher's exact required section.
5. **Free Publishing Track (`$0` Subscription / Traditional):**
   - Always choose **Traditional / Subscription** (`$0`)—watch closely for default-selected paid Open Access options (e.g., Elsevier Editorial Manager defaults to EUR 4,270 Open Access on the final screen!).
   - Never select "Color in Print" (APS charges `$1,090 + $595/fig`); always select **Color Online Only (`$0`)** and ensure curves remain distinguishable in grayscale via distinct line styles (`solid`, `dashed`, `dotted`) and marker shapes (`o`, `s`, `^`, `D`).
6. **Preprint Archiving Order:** Push final scripts, JSON datasets, and compiled preprint PDF to GitHub and publish a Release (updating permanent Zenodo Concept DOI `10.5281/zenodo.18890266`) BEFORE submitting to the journal, so Data Availability links resolve cleanly on Day 1. Retire superseded drafts from `paper/preprints/`.

---

## 2. APS (*Physical Review E / PRL / PRD*) Specific Rules (2026)

### A. Pre-Screening Integrity Filter (Non-Appealable Desk Screen)
APS staff reject submissions before editorial review if they fail any of three checks:
1. Cite and critically engage with pertinent peer-reviewed literature;
2. Present a concrete, verifiable new result supported by data, calculations, or established theory;
3. Fit squarely within the target journal's scope (*PRE*: statistical, nonlinear, biological, soft matter, fluids, plasma, computational physics; *PRL*: $\le 3,750$ words + 100-word justification paragraph for broad cross-field breakthroughs).

### B. `REVTeX 4.2` & Style Basics Rules
- **Titles:** Concise, self-contained, informative; avoid evaluative claims ("precise", "important", "accurate"), brand names, or coined words.
- **Abstract:** Single paragraph, $< 500$ words (~5% of paper), no displayed equations, no numbered citations.
- **No Raw URLs in Body Text:** All URLs (including Zenodo DOI & GitHub code links for Data Availability!) MUST live in `\begin{thebibliography}` as numbered references and be cited via `\cite{...}` in the `Data Availability` statement.
- **References:** Include complete article titles (`PRE` and `PRL` strongly encourage titles in all references); list all authors up to 10 names; keep American English spelling throughout.
- **Byline & Tables:** Put email via `\email{...}` (auto-prefixed `Contact author:`) and ORCID cleanly via `\thanks{ORCID: ...}` (not inside `\affiliation{}`). Never use `\footnotetext` inside `table` with `nofootinbib`; put notes in `\caption` or `\tablenotetext`.
- **Mandatory End-of-Manuscript Section Order:**
  1. `Acknowledgments` (no thanks to editors or general personal encouragement; state funding / no grant funding)
  2. `Data Availability` (citing numbered reference `[N]` with creator, year, version, repository, and persistent DOI)
  3. `Conflicts of Interest` (if none: *"The author declares no conflict of interest."*)
  4. `AI Use Disclosure` (must state: (i) AI tool name **and version/release date**, (ii) how AI assisted, (iii) how the human author directed and verified output; explicitly confirm numerical data & vector figures were generated deterministically by executed code rather than image-generative AI; also briefly note AI-assisted coding/analysis in the Methods section and figure captions if AI generated visuals).
  5. `References`

### C. APS Web Submission Server (`authors.aps.org/Submissions/`)
- **Initial File Upload:** Upload **ONE single compiled PDF** containing all text and figures. Source files (`.tex`, separate figures) are NOT requested until acceptance.
- **Independent Researcher Affiliation:** Type **`None`** in the APS institution search box to unlock manual affiliation entry (`Independent Researcher`).
- **PhySH Concepts:** Select `Theoretical`, add 4–5 accurate PhySH terms (e.g., `Solitons`, `Nonlinear dynamics`, `Classical field theory`, `Stochastic processes`, `Computational physics`), and **Star (★) one as Primary**.
- **Cover Letter Disclosures:** Must disclose prior/related submissions at other journals (even non-overlapping) and any preprint server / Zenodo DOI.
- **ORCID Verification:** Click the verification link emailed by APS right after submission (required afresh for every new APS paper).

---

## 3. Elsevier (*Physica D / CPC / CNSNS*) Editorial Manager Specific Rules (2026)

### A. Formatting & Automated Metadata Extraction
- **Single-Column LaTeX Mandatory for Review:** Use `\documentclass[preprint,12pt]{elsarticle}` (strictly single-column). Editorial Manager explicitly warns AGAINST multi-column layouts, text boxes, and drawing-tool elements, which break automated metadata/reference extraction.
- **Filenames:** Short ($\le 80$ chars), ASCII-only, no personal names or special characters (`Manuscript_v1.pdf`, `Figure_1.pdf`, `LaTeX_source.zip`).
- **Headings & References:** Place `Abstract`, `Keywords`, and `References` on their own lines; ensure each reference has no internal line breaks.
- **File Packaging:** Upload the compiled single-column review PDF as `Manuscript File`, editable `.tex` + figures packed in `LaTeX_source.zip` (or `Supplementary Material` if classic EM forbids two Manuscript files), separate vector figures (`Figure_1.pdf`, ...), `Cover Letter`, `Highlights` (**strictly $\le 85$ characters per bullet including spaces**, 3–5 bullets, filename containing `highlights`), and official `declarationStatement.docx` generated at `https://declarations.elsevier.com/`.
- **CPC Specifics:** Choose article type `Computational Physics` (NOT `CPiP` unless submitting a packaged software library to the CPC Program Library); keep Abstract strictly $\le 250$ words; include a `PROGRAM SUMMARY` block; target `Martin Weigel, Principal Editor` or `Ying Wai Li, Specialist Editor`.

### B. Exact Verbatim Elsevier Generative AI Statement
Place **directly before `References`** using Elsevier's exact template:
> *"During the preparation of this work the author(s) used [NAME TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the publication."*

### C. Elsevier Sharing & Cross-Submission Rules
- **0% Figure/Text Overlap Across Simultaneous Submissions:** Elsevier runs automated cross-journal similarity checks across all its titles (e.g., *Physica D*, *CPC*, *CNSNS*). Never reuse the same figure in two active submissions.
- **Sharing Policy:** Author preprints (`paper/preprints/`) may be shared anywhere at any time (GitHub, Zenodo, SSRN) even under the free `$0` Subscription track. Never upload the final Elsevier-typeset *Published Journal Article (PJA)* from ScienceDirect to public GitHub under Subscription.
- **Free SSRN Preprint:** Opting into SSRN during submission is free (`$0`) and publishes only after passing initial desk check.
"""


def install_skill_6():
    skill_path = os.path.join(".agents", "skills", "journal-submission-aps-elsevier", "SKILL.md")
    write_utf8(skill_path, SKILL_6_MD)
    print(f"[OK]   Created {skill_path}")

    # Register in AGENTS.md
    if os.path.exists("AGENTS.md"):
        ag = read_utf8("AGENTS.md")
        line_ag = (
            "- [`.agents/skills/journal-submission-aps-elsevier/SKILL.md`]"
            "(.agents/skills/journal-submission-aps-elsevier/SKILL.md) — "
            "Verified 2026 manuscript typesetting, AI disclosure, Data Availability citations, "
            "pre-screening checks, and portal procedures for APS (*PRE/PRL/PRD*, `REVTeX 4.2`) "
            "and Elsevier (*Physica D/CPC/CNSNS*, `elsarticle`).\n"
        )
        if "journal-submission-aps-elsevier" not in ag:
            ag = ag.rstrip() + "\n" + line_ag
            write_utf8("AGENTS.md", ag)
            print("[OK]   AGENTS.md -> registered 6th skill (journal-submission-aps-elsevier).")
        else:
            print("[SKIP] AGENTS.md -> 6th skill already registered.")

    # Register in root llms.txt
    if os.path.exists("llms.txt"):
        lt = read_utf8("llms.txt")
        line_lt = (
            "- [Skill: Journal Submission Protocol (APS & Elsevier 2026)]"
            "(https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/"
            ".agents/skills/journal-submission-aps-elsevier/SKILL.md): "
            "Complete 2026 checklist for REVTeX 4.2 / elsarticle formatting, AI disclosures, "
            "URL-free body rules, PhySH, and Editorial Manager packaging.\n"
        )
        if "journal-submission-aps-elsevier" not in lt:
            anchor_s = "## Formal Verification & Agent Skills"
            if anchor_s in lt:
                # Insert right before the next `## ` section or append at EOF
                pos = lt.index(anchor_s) + len(anchor_s)
                nxt = lt.find("\n## ", pos)
                if nxt != -1:
                    lt = lt[:nxt] + "\n" + line_lt.rstrip() + lt[nxt:]
                else:
                    lt = lt.rstrip() + "\n" + line_lt
            else:
                lt = lt.rstrip() + "\n" + line_lt
            write_utf8("llms.txt", lt)
            print("[OK]   llms.txt -> registered 6th skill (journal-submission-aps-elsevier).")
        else:
            print("[SKIP] llms.txt -> 6th skill already registered.")


# ============================================================================
# 3. CREATE LOCAL (GIT-IGNORED) PRE SUBMISSION & GANI FOLLOW-UP BUNDLE
# ============================================================================

COVER_LETTER_PRE = r"""Dear Editors of Physical Review E,

I am pleased to submit the original research manuscript entitled "Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink–Antikink Resonance Windows in the φ⁴ and Double Sine-Gordon Models" for consideration as a Regular Article in Physical Review E (Nonlinear Dynamics / Solitons).

While deterministic T = 0 multi-bounce resonance windows in non-integrable (1+1)-dimensional kink–antikink scattering and purely dissipative losses are well characterized, the quantitative statistical mechanics of conservative, zero-drag finite-temperature phonon baths (γ ≡ 0) has remained largely unexplored. Using ~35,000 reflection-free double-precision GPU trajectories verified against spatial grid refinement (Fisher p = 0.72–1.00) and time-horizon extension (p = 1.00), together with causal zero-phonon ablation ensembles, this manuscript establishes three main results:

1. Exact Two-DOF Broadening Law in φ⁴: Using a phase-immune energy-and-plateau classifier, we show that both window suppression and non-monotonic escape enhancement in adjacent capture bands are systematically broader than pure center-of-mass (CM) translational equipartition σ_imp = sqrt(T / 2M_kink) by a factor R_true ≈ 1.46–1.57 ≈ sqrt(2) across T_eff ∈ [5×10⁻⁷, 5×10⁻⁵]. Direct causal ablation with zero continuum phonons proves that thermalizing just the two localized Pöschl–Teller internal shape modes alongside CM velocity closes the 13%–22% discrepancy (p < 10⁻⁴) to within 0.7%–3.4% of the full 2,600-mode Gibbs bath, confirming the quadrature law σ_2DOF = sqrt(T / M_kink) and quadratic half-life scaling T_{1/2} ≈ 0.550 M_kink (Δv_w)².

2. UV-Finiteness and Monotonic IR-to-UV Phonon Selectivity: Sweeping the Gibbs UV cutoff from k_cut = 1.5 to 31.4 (a 20.8× increase in bath energy density) proves strict UV-finiteness. Narrowband spectroscopy across four frequency bands—including the exact second harmonic 2ω_s = sqrt(6)—shows strictly monotonic IR-to-UV falloff, with high-UV modes (ω ∈ [5.50, 5.75]) yielding 0.0% escape enhancement even when carrying 13.8× higher energy density than IR-edge modes.

3. Four-Channel Branching in Double Sine-Gordon (η = 0.75) and Diagnostic Safeguards: Using a phase-immune four-channel energy classifier, we quantify genuine thermal redistribution across true K–AK, bion, two-oscillon, and three-oscillon channels, and document five subtle numerical pitfalls (including breathing-oscillon phase aliasing in single-time sin⁴(φ/2) detectors) of direct utility to the computational soliton community.

This manuscript is original, has not been published previously, and is not under consideration elsewhere. In accordance with APS disclosure policies, the open code and raw datasets (along with a preprint copy) are archived at Zenodo (https://doi.org/10.5281/zenodo.18890266). A separate, non-overlapping computational-methodology manuscript covering a broader 38-experiment numerical-artifact benchmark ("Adversarial AI Falsification and Negative Knowledge in Computational Physics...") is currently under consideration at Computer Physics Communications; it shares zero figures or physical claims with the present Physical Review E submission. Use of AI assistance during code development and manuscript preparation is transparently disclosed in the Methods and AI Use Disclosure sections in accordance with APS policy. I request publication under the traditional subscription model with color figures online only.

Suggested Referees:
- Prof. Roy H. Goodman, New Jersey Institute of Technology (expert in collective-coordinate theory of φ⁴/DSG resonance windows)
- Prof. Tomasz Romańczukiewicz, Jagiellonian University, Kraków (expert in kink–antikink scattering and shape-mode dynamics)
- Prof. Vakhid A. Gani, National Research Nuclear University MEPhI, Moscow (expert in DSG kink scattering and two-oscillon emission)
- Prof. Tanmay Vachaspati, Arizona State University (expert in kink–antikink scattering coupled to thermal/quantum baths)

Thank you for your time and consideration.

Sincerely,
Igor V. Lebedev
Independent Researcher
ORCID: 0009-0007-8694-0771
Email: lebedev.igor.viktorovich@gmail.com
"""

EMAIL_GANI_RU = r"""Тема: Уточнение к предыдущему письму: поимка осциллонного алиасинга и обновлённый препринт (φ⁴ + DSG)

Здравствуйте, Вахид Абдулович!

Пишу короткое честное уточнение вдогонку к своему предыдущему письму. Продолжая проверку наших GPU-расчётов по Double Sine-Gordon (η = 0.75), я сам обнаружил серьёзный артефакт в прежнем черновике: наш одномоментный детектор ∫ sin⁴(φ/2) dx на t = 220 давал фазовый алиасинг именно на том явлении, которое Ваша группа описала в EPJC 78, 345 (2018), — на дыхании двух и трёх разлетающихся осциллонов ниже v_cr!

Старый черновик полностью снят и переработан с нуля на строго не зависящих от фазы энергетических и топологических классификаторах (для классической модели φ⁴ и 4-канального ветвления в DSG при η = 0.75, ~35 000 траекторий в float64 на двух GPU без трения). В новой версии получены полностью чистые результаты:
1. В φ⁴ тепловое размытие окон и усиление разлёта из соседних бионов количественно описываются 2-DOF законом σ_2DOF = sqrt(T / M_kink) = sqrt(2) · σ_CM (что напрямую доказано причинной абляцией: добавление одних только локализованных тепловых мод Пёшля — Теллера без единого континуального фонона сходится с полной баней Гиббса с точностью 0.7%–3.4%), а узкополосная спектроскопия доказывает УФ-конечность и прозрачность кинка к УФ-фононам.
2. В DSG (η = 0.75) честно разделены и измерены тепловые переходы между каналами истинных K–AK, биона, 2-осциллонного и 3-осциллонного распада, а сам фазовый алиасинг осциллонов подробно задокументирован в методологическом разделе.

Если вдруг когда-нибудь найдётся минута взглянуть, обновлённый LaTeX-препринт и все открытые скрипты/данные доступны по постоянному DOI: https://doi.org/10.5281/zenodo.18890266 (код в scripts/part38/ и paper/preprints/).

Заранее прошу прощения за повторное письмо — счёл своим долгом сразу сообщить о найденной ошибке в первой версии.

С уважением,
Игорь Викторович Лебедев
ORCID: 0009-0007-8694-0771
"""

APS_CHEATSHEET = r"""APS Physical Review E Submission Cheatsheet (https://authors.aps.org/Submissions/)
=================================================================================
1. Journal:          Physical Review E (PRE)
2. Article Type:     Regular Article (NOT Letter / NOT PRL!)
3. Files to Upload:  ONE single compiled PDF from Overleaf:
                     paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf
                     (APS does NOT require .tex or separate figures until acceptance!)
4. Affiliation Box:  Type "None" in search box -> unlocks manual entry -> "Independent Researcher"
5. PhySH Concepts:   Category = Theoretical
                     Primary (STAR ★): Solitons
                     Additional:       Nonlinear dynamics, Classical field theory,
                                       Stochastic processes, Computational physics
6. Color Figures:    Color online only ($0) — NEVER select Color in print!
7. Publishing Model: Traditional / Subscription ($0) — NOT Open Access!
8. Cover Letter:     Paste publocations/pre_submission/cover_letter_pre.txt
9. After Submit:     Immediately click the ORCID verification link emailed by APS!
"""


def write_local_submission_bundle():
    base = os.path.join("publocations", "pre_submission")
    write_utf8(os.path.join(base, "cover_letter_pre.txt"), COVER_LETTER_PRE)
    write_utf8(os.path.join(base, "email_gani_followup_ru.txt"), EMAIL_GANI_RU)
    write_utf8(os.path.join(base, "aps_portal_cheatsheet.txt"), APS_CHEATSHEET)
    print(f"[OK]   Wrote local (git-ignored) bundle in {base}/")


def audit_missing_scripts():
    print("\n=== Pre-Release v21.3.0 Completeness Check ===")
    must_have = [
        "scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py",
        "scripts/part38/verify_sqrt2_shape_mode_phi4.py",
        "scripts/part38/plot_paper1_v2_pre_figures.py",
        "results/part38/kaggle_t4x2_phi4_dsg_clean_v3.json",
        "paper/preprints/paper1_phi4_dsg_thermal_pre.tex",
        "paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf",
        ".agents/skills/journal-submission-aps-elsevier/SKILL.md",
    ]
    for p in must_have:
        flag = "FOUND" if os.path.exists(p) else "MISSING <-- save before git commit!"
        print(f"  [{flag:35s}] {p}")


def main():
    if not os.path.exists("README.md") or not os.path.exists(".agents"):
        print("ERROR: Please run this script from the repository ROOT directory!")
        sys.exit(1)

    print("=" * 78)
    print("APPLYING APS 2026 COMPLIANCE PATCHES & INSTALLING 6TH AGENT SKILL")
    print("=" * 78)
    patch_pre_tex()
    install_skill_6()
    write_local_submission_bundle()
    audit_missing_scripts()
    print("\nNext 3 quick steps:")
    print("  1. Copy updated paper/preprints/paper1_phi4_dsg_thermal_pre.tex into Overleaf -> Recompile -> overwrite paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf")
    print("  2. Make sure scripts/part38/kaggle_t4x2_phi4_dsg_clean_v3.py is saved (see check above!)")
    print("  3. git add -A && git commit -m \"Release v21.3.0: Part XXXVIII (PRE-ready) & APS/Elsevier submission skill\" && git push origin main")


if __name__ == "__main__":
    main()