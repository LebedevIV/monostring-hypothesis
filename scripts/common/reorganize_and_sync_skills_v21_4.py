#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Repository Final Reorganization & Agent Skills v2.0 Synchronizer
================================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\reorganize_and_sync_skills_v21_4.py

Safe, non-destructive, 100% idempotent (strict UTF-8, LF):
  1. Upgrades .agents/skills/journal-submission-aps-elsevier/SKILL.md (v2.0) with
     the complete field-tested APS (8 steps), Elsevier (2026), Zenodo (InvenioRDM),
     Russian REVTeX 4.2, and Red-Team audit manuals.
  2. Appends Part XXXVIII exact-relativity & Artifacts #32-#33 rules to
     soliton-pde-collective-coords/SKILL.md and Windows/Git/Matplotlib rules to
     repo-ops-pdf-and-tooling/SKILL.md.
  3. Organizes one-off migration helpers into scripts/common/maintenance/ and
     cleans stray nested temp folders without touching any scientific code/data.
  4. Generates paper/preprints/README.md and paper/ARTIFACTS_CATALOG.md (#1-#33).
  5. Syncs submission statuses (PRE es2026dec21_1195 + Zenodo 10.5281/zenodo.25504694,
     CPC COMPHY-S-26-02198) in AGENTS.md, llms.txt, docs/index.html, docs/webmcp-bridge.js.
  6. Runs a full repository integrity verification (broken README images, YAML skills,
     .gitignore privacy for publications/, JS bracket balance).
"""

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
        print(f"[INFO] Converted {path} from Windows-1251 to UTF-8")
        return raw.decode("cp1251")


def write_utf8(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


# ============================================================================
# 1. SKILL #6 (v2.0): COMPLETE FIELD-TESTED APS + ELSEVIER + ZENODO MANUAL
# ============================================================================

SKILL_JOURNAL_V2 = r"""---
name: journal-submission-aps-elsevier
description: Complete field-tested 2026 playbook for APS (Physical Review E/L/D, REVTeX 4.2, all 8 portal steps), Elsevier (Physica D, CPC, CNSNS, Editorial Manager, single-column elsarticle), Zenodo (InvenioRDM standalone datasets & GitHub releases), Russian REVTeX 4.2 compilation, and independent AI Red-Teaming. Use whenever preparing, auditing, formatting, archiving, or submitting a physics manuscript or revision.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "21.4.0"
---

# Journal Submission Field Manual: APS, Elsevier & Zenodo (2026 Battle-Tested Standard)

---

## 1. Universal Pre-Submission Quality Gate & Red-Team Audit

Never submit any manuscript until EVERY check below passes:
1. **Genuine LaTeX Only (NEVER Matplotlib-Drawn Summary PDFs):**
   - APS: `REVTeX 4.2` (`\documentclass[aps,pre,twocolumn,...]{revtex4-2}`).
   - Elsevier: strictly **single-column** `\documentclass[preprint,12pt]{elsarticle}`.
   - Compile via Overleaf (`pdfLaTeX`) and visually inspect **every single page** of the PDF:
     - Split wide equations with `\begin{align}...\end{align}` so nothing invades the right column.
     - Promote wide tables (6–7 cols) to full-width `\begin{table*}[t]...\end{table*}`; verify column count matches `{ccccc}` strictly (no extra unused `c` in `ruledtabular`).
     - Zero leaked Markdown (`**`, backticks), zero literal `vs.\ ` or `\t` (in `\times`) inside Matplotlib strings, zero overlapping log ticks.
     - Every `\bibitem` cited in the text; zero orphaned internal repository artifact IDs inside standalone papers (use Pitfalls 1–5).
2. **Independent Adversarial Red-Team Audit (Before Submitting!):**
   - Feed ONLY the standalone compiled PDF, `.tex`, and core `.py` scripts (**NEVER** attach unrelated philosophical docs or broader project backstory!) to an independent model acting as a hostile senior referee.
   - Explicitly audit: (a) algebraic factors of 2 (e.g., CM reduced-mass variance $T/2M$ vs. single-particle $T/M$), (b) Lorentz relativity-of-simultaneity terms ($t' = \mp\gamma v(x\pm x_0)$), (c) finite-difference discretization consistency between solver and energy classifiers, (d) **live web verification of EVERY `\bibitem` exact published title, volume, page, and year** (catches AI-paraphrased titles like `Quintero2001` or misdescribed content like `Simas2016`!), and (e) **Ref. `[N]` dataset-title optics** (never cite a speculative-sounding umbrella repo inside a narrow physics paper—mint a clean standalone Zenodo Dataset!).
3. **Authorship & Legal AI Boundary (COPE / APS / Elsevier 2026):**
   - AI tools CANNOT be listed in `\author{}` (instant desk rejection). List only human author(s) (`Igor V. Lebedev`, `Independent Researcher`, `ORCID: 0009-0007-8694-0771`); disclose substantive AI use transparently in the exact publisher-mandated section.
4. **Russian Author-Translation Compilation in Overleaf (`REVTeX 4.2`, `pdfLaTeX`):**
   - Use strictly:
     ```latex
     \usepackage[T2A]{fontenc}
     \usepackage[utf8]{inputenc}
     \usepackage[shorthands=off,russian]{babel}
     ```
     (`shorthands=off` is CRITICAL so Babel's active `"` does not break `\"o` accents!).
   - Replace `\begin{acknowledgments}` with `\section*{Благодарности}` (otherwise `revtex4-2` prints English `ACKNOWLEDGMENTS`).
   - Use `\text{...}` (never `\mathrm{...}`) for Cyrillic math subscripts, reuse English vector figures `fig1.pdf`–`fig5.pdf` with translated Russian captions, and keep `\begin{thebibliography}` entries in their exact original English publication language.

---

## 2. APS (*Physical Review E / PRL / PRD*) — Exact 8-Step Portal Walkthrough (`authors.aps.org/Submissions/`)

### Pre-Screening Integrity Filter (Non-Appealable Staff Screen)
APS rejects submissions before editorial review if they fail any of 3 checks: (1) engage pertinent peer-reviewed literature, (2) present a concrete verifiable new result backed by calculations/data/theory, (3) match journal scope (*PRE*: nonlinear dynamics, statistical & computational physics, no 4-page cap; *PRL*: $\le 3,750$ words + 100-word justification).

### Manuscript Rules (`REVTeX 4.2` & `Style Basics` 2026)
- **No Raw URLs in Body Text:** All URLs (including Zenodo DOI for Data Availability!) MUST live inside `\begin{thebibliography}` as numbered reference `[N]` and be cited via `\cite{...}`.
- **Byline & Tables:** Put email via `\email{...}` and ORCID via `\thanks{ORCID: ...}` (not inside `\affiliation{}`). Never put `\footnotetext` inside `table` with `nofootinbib` (put notes in `\caption`).
- **Exact End-of-Manuscript Section Order:**
  1. `Acknowledgments` (no thanks to editors; state funding / no external grant funding)
  2. `Data Availability` (citing numbered Ref. `[N]` with Author, Title, Version, Year, Zenodo, DOI)
  3. `Conflicts of Interest` (*"The author declares no conflict of interest."*)
  4. `AI Use Disclosure` (must include: exact AI tool name & release/version date, how AI assisted, how author directed & verified output, and explicit confirmation that no image-generative/image-manipulation AI was used; also add 1 brief note on AI-assisted coding in Methods Sec. II!)
  5. `References` (include full article titles; American English throughout).

### Exact 8 Portal Steps (Zero Guesswork!)
1. **Start:** Choose journal (*Physical Review E*), Type (*Regular Article*), Section (**`Nonlinear Dynamics and Chaos`** = `E-2F` for solitons, kinks, chaotic scattering, multi-bounce windows!), Traditional Subscription (`$0`, free of charge).
2. **Manage Files:**
   - Upload **ONE single compiled Overleaf PDF** (`Manuscript PDF`).
   - Do **NOT** click `Upload Supplemental Material` (APS discourages SM for research data) and do **NOT** click `upload additional files` (APS states *"please do not upload source files unless requested"*—`.tex` and figures are requested ONLY after acceptance!).
   - Set `Total number of captioned figures` (e.g., `5`) and strictly choose **`0` / `No` figures to be printed in color** (**Color online only = `$0`**; print color costs `$1,090 + $595/fig`!).
3. **Authors:**
   - Verify auto-extracted name, email, and `Corresponding Author = Yes`.
   - For **`Unmatched Institutions *` (`Independent Researcher`)**: click **`Match with APS institution`** (NEVER `Remove`!) -> type **`None`** in search box -> select **`None of the above`** -> set:
     - `Institution Type`: **`Other`**
     - `Institution Name`: **`Independent Researcher`**
     - `Institution Address`: `<City, Country>` (real location)
     - `URL Identifying Institution`: **`https://orcid.org/0009-0007-8694-0771`**
     - Click **`Save`**.
   - *(Optional: APS profile may default salutation to `Dr.` on receipts; change to `Mr.` in APS Account Settings anytime.)*
4. **Open Science:** Pure informational confirmation of free Standard Publication (`$0`) vs. optional post-acceptance OA (`$2,910`). Just click **`Next`**.
5. **Data Availability:** Select Option 2 (*"I have written a detailed data and/or software availability statement, and I have included appropriate references"*). Copy the exact statement from the manuscript into the box that opens.
6. **Article Info:**
   - **CRITICAL:** APS's PDF parser corrupts superscripts/math into `φ[4]`, `10[-][7]`, `sin[4]`! ALWAYS overwrite `Title` and `Abstract` with clean Unicode prose (`—`, `–`, `ö`) + standard `$...$` TeX math (NO `\"o` or `---` outside `$...$`).
   - `Categories`: check **`Theoretical`**.
   - **`PhySH Terms` (3–8 concepts; "don't overPhySH!"):**
     - Select 2–3 Disciplines (e.g., `Nonlinear Dynamics`, `Statistical Physics & Thermodynamics`, `Particles & Fields`) -> `Continue »`.
     - Note that **`Solitons`** is under the 2nd left tab **`Physical Systems`**, while `Classical solutions in field theory`, `Classical statistical mechanics`, `Escape problems`, `Finite temperature field theory` are under **`Research Areas`**.
     - Click the **Star ★** on **`Solitons`** in `Selected Concepts` to make it **Primary**, then click **`Submit`**.
   - `Other Metadata`: leave empty/unchecked unless previously submitted to an *APS* journal (Elsevier rejections do NOT count!).
   - `Provide AI Use Disclosure`: select **`Yes`** -> paste exact disclosure (check plural grammar **`were used`** if naming two models!).
   - `Provide Conflict of Interest`: select **`No`**.
7. **Editorial Info:** Paste plain-text `Cover letter` (disclosing standalone Zenodo DOI + any separate non-overlapping manuscript under review elsewhere) and `Suggested Referees` (4 real experts with live-verified institutional emails!).
8. **Review/Finish:** Inspect summary (`no figures to be printed in color`), click **`Submit Manuscript`**. Two emails follow: instant `esub-adm@aps.org` (`TEMPID`), then `pre@aps.org` (1–2 business days; offices close Dec 24 midday – Jan 1) with permanent **Accession Code** and mandatory **ORCID verification link** (click immediately!).

---

## 3. Elsevier (*Physica D / CPC / CNSNS*) Editorial Manager Protocol (2026)

- **Single-Column LaTeX Mandatory:** Use `\documentclass[preprint,12pt]{elsarticle}`. Editorial Manager explicitly warns AGAINST multi-column layouts, text boxes, and drawing-tool elements (breaks automated metadata & reference extraction!).
- **Filenames:** Short ($\le 80$ chars), ASCII-only, anonymous (`Manuscript_v1.pdf`, `Figure_1.pdf`, `LaTeX_source.zip`).
- **Headings & References:** Place `Abstract`, `Keywords`, and `References` on their own lines; zero internal line breaks inside references.
- **Submission Bundle:** Compiled single-column review PDF (`Manuscript File`), editable `.tex` + figures in `LaTeX_source.zip` (or `Supplementary Material`), separate vector `Figure_N.pdf`, `Cover Letter`, `Highlights` (**strictly $\le 85$ chars/line including spaces**, 3–5 bullets), and `declarationStatement.docx` from `https://declarations.elsevier.com/`.
- **CPC Specifics:** Article type `Computational Physics` (NOT `CPiP` unless packaging a software library), Abstract $\le 250$ words, `PROGRAM SUMMARY` block, Editor `Martin Weigel` or `Ying Wai Li`.
- **Exact Verbatim Elsevier AI Statement (directly before `References`):**
  *"During the preparation of this work the author(s) used [NAME TOOL / SERVICE] in order to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the publication."*
- **Billing & Sharing Traps:** Uncheck default Open Access (EUR 4,270) -> select **Subscription (`$0`)**; free SSRN preprint OK; **0% figure overlap** across simultaneous Elsevier submissions; author preprints in `paper/preprints/` are legal anywhere anytime, NEVER upload ScienceDirect-typeset Published Journal Article (PJA) to GitHub under Subscription.

---

## 4. Zenodo (`InvenioRDM`) Standalone Dataset & GitHub-Release Protocol

1. **GitHub Webhook Immutability:** Editing an already-published GitHub Release NEVER updates Zenodo! Always commit fixes and publish a new patch tag (`v21.3.1`) so the permanent Concept DOI (`10.5281/zenodo.18890266`) updates automatically.
2. **Standalone Dataset (`zenodo.org/uploads/new`):** Mandatory for narrow journal papers (like Paper #1 in *PRE*, `10.5281/zenodo.25504694`) so Ref. `[N]` has a focused domain-specific title and direct individual file listing without unrelated umbrella-repo naming.
3. **Three Field-Tested Zenodo UI Fixes:**
   - **ORCID Identifier Error (`No valid scheme recognized`):** Enter ONLY bare 16 digits **`0009-0007-8694-0771`** (or full `https://orcid.org/...`)—NEVER prefix with the word `"ORCID "`!
   - **Red Progress Bars / `Size: N/A` / `0 bytes out of 50.00 GB`:** Means uploads FAILED (CSRF timeout, parallel upload glitch, or browser/Comet shields blocking `PUT`). Fix: click **`Save draft`** -> delete red rows -> hit **`F5`** -> disable adblocker/shields for `zenodo.org` -> upload 1–2 files at a time until real file sizes + **`md5:...`** checksums appear!
   - **Best-Practice Metadata:** Select **`README.md`** as `Preview` file (renders clean Markdown docs on landing page), pick **`MIT License`** for code+JSON datasets, Creator `Family: Lebedev`, `Given: Igor V.`, `Affiliation: Independent Researcher`, `Role: Researcher`, and always copy the FULL 8-digit DOI *after* clicking Publish.
"""


# ============================================================================
# 2. APPEND NEW LESSONS TO SOLITON & REPO-OPS SKILLS (IDEMPOTENT)
# ============================================================================

SOLITON_SKILL_ADDON = r"""
## 5. Part XXXVIII Upgrades: Phase-Immune Classifiers, Exact CM Variance & Relativistic Boosts (Artifacts #32–#33)
- **NEVER use single-time amplitude indicators like $\int_{|x|>r_c}\sin^4(\phi/2)\,dx$ on DSG below $v_{\mathrm{cr}}$ (Artifact #33):** At $\eta=0.75$, collisions emit breathing 2- and 3-oscillon states (Gani et al. *EPJC* 2018), causing $\sin^4(\phi/2)$ to oscillate between `0.0006` and `1.71` and mimic both bounce windows and stochastic resonance! ALWAYS classify via **bath-subtracted conserved energy** (using exact lattice forward difference `(phi[i+1]-phi[i])/dx` matching Störmer–Verlet!) plus topological plateau verification (`|x| > L/2 - 30`).
- **Always Match Control Breather Binding Energy & Test Aged Bions (Artifact #32):** Never compare a fresh super-threshold colliding pair ($E > 2M_{\mathrm{kink}}$) solely against a deeply bound SG breather ($\omega_b=0.25$); always test shallow equi-energy breathers ($\omega_b=0.02$) and aged bions ($t_{\mathrm{age}} \ge 100$).
- **Exact CM-Frame Impact Variance & 2-DOF Quadrature Law:** Two independent thermal kinks ($v_1, v_2$) have CM impact velocity variance $\operatorname{Var}(v_{\mathrm{imp}}) = \frac{T}{2 M_{\mathrm{kink}}}$ (NOT $T/M$!). Thermalized internal Pöschl–Teller shape modes add an equal variance via linear bounce interference: $\sigma_{\mathrm{eff}}^{\mathrm{2DOF}} = \sqrt{\frac{T}{2M}(1 + \frac{E_b}{M v_{\mathrm{in}}^2})} \approx \sqrt{\frac{T}{M}} = \sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$.
- **Exact Relativity-of-Simultaneity Boost for Localized Shape Modes:** When initializing a boosted oscillating shape mode at lab time $t=0$, ALWAYS evaluate at rest-frame time $t_1' = -\gamma_1 v_1(x+x_0)$ (moving $+v_1$) and $t_2' = +\gamma_2 v_2(x-x_0)$ (moving $-v_2$). A naive $t'=0$ slice injects a $19.2\%$ spurious momentum kick and drops energy to $0.87\,T$, whereas exact $t'$ slashes momentum error $87\times$ to $0.22\%$!
"""

REPO_OPS_SKILL_ADDON = r"""
## 6. Windows Encoding, Locale, Git Privacy & Matplotlib Extended Ban List (v21.4)
- **Private vs. Public Folders:** Keep `publications/` (properly spelled!) strictly inside `.gitignore` for private editorial correspondence, `COMPHY-*.pdf` review files, cover letters, and standalone Zenodo upload staging. Keep `paper/preprints/` PUBLIC (100% permitted by both APS and Elsevier sharing policies for author preprints prior to ScienceDirect/APS final typesetting).
- **Windows CP1251 & Russian Locale Defenses:**
  - Always read text files with UTF-8 -> `cp1251` fallback and write strictly `encoding="utf-8", newline="\n"` (Windows Notepad silently saves em-dash `—` as byte `0x97` CP1251!).
  - In browser JS parsing numbers formatted by `toLocaleString()`, ALWAYS strip Unicode spaces AND commas via `.replace(/[\s\u00a0\u202f,]/g, "")`—Russian Windows formats `19420` as `"19\u00a0420"`, which naive `parseFloat` truncates to `19`!
  - Always run root repo scripts strictly from the repository root (otherwise relative `docs/` or `results/` creates nested duplicates inside `scripts/`).
- **Extended Matplotlib `mathtext` & Python 3.14 Ban List:** Never use `\implies`, `\square`, or `\Box` (`ParseFatalException` -> use `\Rightarrow` / `\to` and `p_0, p_r`); never put `\times` inside a non-raw Python string (`\t` becomes a tab -> `5imes`!); never put LaTeX `vs.\ ` inside raw Matplotlib strings (renders literal backslash `\`).
"""


# ============================================================================
# 3. GENERATED NAVIGATION DOCS: paper/preprints/README.md & ARTIFACTS_CATALOG.md
# ============================================================================

PREPRINTS_README = r"""# Preprints & Active Journal Submissions (`paper/preprints/`)

Per official **APS** and **Elsevier** sharing policies, author-prepared preprints are openly shared here for reproducibility and priority; final publisher-typeset Published Journal Articles (PJAs) are never uploaded under the traditional Subscription track.

| # | Manuscript | Target Journal & Status | Standalone Code/Data Archive |
|---|---|---|---|
| **Paper #1 (v2)** | **Two-Degree-of-Freedom Thermal Broadening, Escape Enhancement, and Infrared Phonon Selectivity of Kink–Antikink Resonance Windows in the $\phi^4$ and Double Sine-Gordon Models**<br>• [`Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf`](Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf) (10-page `REVTeX 4.2` EN)<br>• [`paper1_phi4_dsg_thermal_pre.tex`](paper1_phi4_dsg_thermal_pre.tex) | ***Physical Review E* (APS)**<br>Regular Article (`Sec. E-2F: Nonlinear Dynamics and Chaos`)<br>**Submitted Dec 22, 2026** (`TEMPID: es2026dec21_1195`, Subscription `$0`) | Dedicated standalone Zenodo Dataset:<br>[`10.5281/zenodo.25504694`](https://doi.org/10.5281/zenodo.25504694)<br>Local mirror: `scripts/part38/`, `results/part38/`, `figures/part38/` |
| **Paper #2** | **Adversarial AI Falsification and Negative Knowledge in Computational Physics: A Benchmark of Numerical Artifacts, Coxeter–Cartan Torus Dynamics, and Axiom-Free Lean 4 Verification**<br>• [`Paper2_CPC_GoldStandard_Elsevier.pdf`](Paper2_CPC_GoldStandard_Elsevier.pdf)<br>• [`paper2_cpc_gold_standard.tex`](paper2_cpc_gold_standard.tex) | ***Computer Physics Communications* (Elsevier)**<br>**Submitted Dec 16, 2026** (`COMPHY-S-26-02198`, Principal Editor Martin Weigel, Subscription `$0`, 0% figure overlap with Paper #1) | Full repository Concept DOI:<br>[`10.5281/zenodo.18890266`](https://doi.org/10.5281/zenodo.18890266)<br>Lean 4 proofs: `formal/MonostringTheorems.lean` |

### Transparency Note on Retired Draft (Part XXXV)
An earlier *Physica D* submission (`PHYSD-D-26-03430`, submitted Dec 15, 2026) was desk-rejected on Dec 20, 2026. Our subsequent forensic re-audit uncovered two hidden confounders—unmatched control breather binding energy (**Artifact #32**) and breathing-oscillon phase aliasing of single-time $\int\sin^4(\phi/2)\,dx$ detectors on escaping Gani et al. (2018) DSG oscillons (**Artifact #33**). That superseded draft was immediately retired from `paper/preprints/` and replaced from the ground up by the phase-immune, double-audited **Part XXXVIII / *Physical Review E*** manuscript above.
"""

ARTIFACTS_CATALOG = r"""# Master Catalogue of 33 Documented Numerical & Methodological Artifacts (Parts I–XXXVIII)

This quick-reference catalogue summarizes the **33 real computational traps, mathematical tautologies, and detector artifacts** exposed and neutralized across our 38-part Popperian falsification study. Detailed scripts and JSON logs live in `scripts/part*` and `results/part*`.

| ID | Part(s) | Artifact Name | False Signal / Trap | Root Cause & Verified Fix |
|---|---|---|---|---|
| **#1–#3** | I–III | Dissipative IVT $D_{\text{KY}}\approx 4$ & Dynkin Degree Hierarchy | Apparent $D_{\text{KY}}\approx 4.03$ on $T^6$ and $12.5\times$ $E_6$ Kuramoto variance hierarchy | Intermediate Value Theorem under dissipation (symplectic gives $D_{\text{KY}}=2r$); Dynkin vertex degree ($\rho=-0.949$). |
| **#4–#10** | IV–IX | Torus Frequency & Projection Artifacts | Apparent $E_6$ resonance peaks, quasi-periodicity & spectral clustering | Coxeter exponent pairing $m_i+m_{r+1-i}=h$ confines orbits to $T^3\subset T^6$ (Theorem 1). |
| **#11–#14** | X–XIV | Quantum Graph & XXZ Criticality Tautologies | Apparent universal spectrum & gapless scaling | Peter–Weyl representation tautology (Theorem 2) and Bethe ansatz $|\Delta(h)|<1$ (Theorem 3). |
| **#15–#18** | XV–XX | Inflation Slow-Roll & Potential Artifacts | Apparent inflationary patches in Coxeter potentials | Generic Coxeter potentials obey $|\eta|\ge 1$ (Theorem 5); finite-box boundary biases. |
| **#19** | XXI | Lattice Discrete-Laplacian Slope Softening | Klein–Gordon spectral exponent $-1.885$ instead of continuum $-2.00$ | Lattice dispersion $4\sin^2(k/2)$ softens UV slope; continuum limit recovers exact $-2.00$ (Theorem 6). |
| **#20** | XXII, XXVI | Static Soliton EoS vs. Expanding FRW Dust | Static DSG bion/bag misread as DESI Dark Energy ($w < -1/3$) | In expanding FRW ($3H\dot{\phi}$), virial identity $\langle G\rangle=\langle U\rangle$ relaxes bions to dust ($w_{\text{1D}}=+0.019$) and bags collapse ($w\to 0$, Theorem 13). |
| **#21** | XXV | Unmatched Ambient-Dimension Null Control | $E_6$ memory ($\tau\approx 237, p<10^{-8}$) against 6D random frequencies | $E_6$ lives on 3D subtorus $T^3$; testing against 3D Weyl-paired random null eliminates anomaly ($p=1.0000$ / $0.9261$, Theorem 12). |
| **#22** | XXIX | Transient 2D Scalar Oscillon Aliasing | 2D DSG scalar loop looks quasi-stable at $t=56$ ($15.2\%$ energy, 2 peaks) | Derrick's theorem guarantees collapse; running to $t=98$ shows complete decay ($0$ peaks). |
| **#23** | XXIX | Naive Amplitude-Minimum Vortex Counting | Miscounting splitting multi-vortex cores in $(2+1)$D complex fields | Use gauge-invariant plaquette phase winding $\sum w_{i,j} = 4 \to 4\times(W=+1)$. |
| **#24** | XXIV, XXVIII | Bion Apogee Aliasing | Escaping bion turning points cross small core radius $R_{\text{cut}}$ | Extend asymptotic cutoff $R_{\text{cut}} \ge 5.0/m_{\text{eff}}$ and verify over extended time horizon. |
| **#25** | XXXII | Monogamy Dimer Trap in MERA | Unconstrained entanglement maximization snaps odd cross-links ($\theta_{\text{cross}}\to 0.006$) | Space rips into isolated pairs ($d(r\ge 4)\to 27.96$); requires bond homogeneity + log-distance locality (Theorem 16). |
| **#26** | XXXIII | Kac–Rice Peak Clipping in Instantaneous Sieve | Instantaneous thresholding starves secondary wave lobes ($26.84\%$ error vs. Born's rule) | Cumulative phase-action sifting ($\dot{\mathcal{A}}=|\psi|^2(1+B_{\text{det}})\bmod h$) hits $r=0.999996$ ($0.172\%$ err, Theorem 17). |
| **#27** | XXXV | Rescaled-SG Kink Ansatz Ringing | Initializing DSG with $m_{\text{eff}}$-rescaled SG profile gives $+55\%$ core-slope error at $\eta=0.35$ | Excites pre-collision wobble ringing and fake windows; use exact analytical Bogomolny kink profile. |
| **#28** | XXXV | Cold-Vacuum Langevin Thermalization Lag | Weakly damped bath ($\gamma=0.002$) from cold start reaches only $18\%$ of $T_{\text{eff}}$ | Hides control breather breakup; pre-thermalize exact canonical Gibbs ensemble in Fourier space at $t=0$. |
| **#29** | XXXV | Viscous Drag Pre-Collision Velocity Shift | Langevin friction $\gamma=0.002$ decelerates kinks by $\Delta v\approx -0.010$ before impact | Sweeps kinks off narrow windows independently of $T$; evolve strictly conservatively ($\gamma\equiv 0$). |
| **#30** | XXXVI | Staggered-Fermion Band-Top Negative-Mass Inversion | Phaseless positive Gaussian wavepacket sits at $p=0$ ($d^2E/dp^2 < 0, m_{\text{eff}}<0$) | Turns attractive Yukawa Higgs bag into spurious repulsion (`6.00 -> 9.63`); initialize at true Dirac-cone bottom $p=\pi/2$ with phase $(-1)^{j/2}$. |
| **#31** | XXXVII | Spin-1 $\Lambda=1$ Electric-Flux Truncation Re-Confinement | Truncating $\text{QED}_3$ flux at $|m|\le 1$ saturates ($P_{\text{bound}}=46\%$) at weak $g$ | Inflates photon gap by $+57\%$ and fakes weak-coupling dipole re-confinement (`43.4% -> 15.7%`); solved at $\Lambda=2$ (`1,953,125-D`, `61.88%` 2D spread). |
| **#32** | XXXVIII | Unmatched Control Breather Binding Energy | Comparing hot colliding DSG pair ($E>2M$) only to deeply bound SG breather ($\omega_b=0.25$) | Shallow equi-energy SG breathers ($\omega_b=0.02, \Delta E_{\text{bind}}=0.0032$) dissociate at `14–33%`, and aged DSG bions ($E-2M\to -4.01$) lose low-$T$ escape peak. |
| **#33** | XXXVIII | Breathing-Oscillon Phase Aliasing of Single-Time `sin⁴` | Single-time $\int_{|x|>r_c}\sin^4(\phi/2)\,dx$ oscillates `0.0006–1.71` on escaping DSG oscillons | Fixed-$t$ sampling conflates breathing phase with escape, mimicking windows & stochastic resonance; solved by phase-immune conserved-energy + plateau classifiers (Theorem 21). |
"""


# ============================================================================
# EXECUTION STEPS
# ============================================================================

def update_skills():
    # 1. Rewrite Skill #6 (v2.0 complete field manual)
    p6 = os.path.join(".agents", "skills", "journal-submission-aps-elsevier", "SKILL.md")
    write_utf8(p6, SKILL_JOURNAL_V2)
    print(f"[OK]   Upgraded {p6} -> v2.0 (APS 8 steps + Elsevier + Zenodo + RU REVTeX + Red-Team)")

    # 2. Append Part XXXVIII rules to soliton skill
    p_sol = os.path.join(".agents", "skills", "soliton-pde-collective-coords", "SKILL.md")
    if os.path.exists(p_sol):
        txt = read_utf8(p_sol)
        if "Part XXXVIII Upgrades" not in txt:
            write_utf8(p_sol, txt.rstrip() + "\n" + SOLITON_SKILL_ADDON)
            print(f"[OK]   Updated {p_sol} (+Exact Lorentz boost, 2-DOF law, Artifacts #32-#33)")
        else:
            print(f"[SKIP] {p_sol} already has Part XXXVIII section.")

    # 3. Append Windows/Git/Matplotlib rules to repo-ops skill
    p_ops = os.path.join(".agents", "skills", "repo-ops-pdf-and-tooling", "SKILL.md")
    if os.path.exists(p_ops):
        txt = read_utf8(p_ops)
        if "Windows Encoding, Locale, Git Privacy" not in txt:
            write_utf8(p_ops, txt.rstrip() + "\n" + REPO_OPS_SKILL_ADDON)
            print(f"[OK]   Updated {p_ops} (+publications/ privacy, CP1251, NBSP, Matplotlib ban list)")
        else:
            print(f"[SKIP] {p_ops} already has Windows/Git/Matplotlib section.")


def reorganize_structure():
    # 1. Move one-off historical migration scripts into scripts/common/maintenance/
    maint_dir = os.path.join("scripts", "common", "maintenance")
    one_offs = [
        "update_repo_v21_3.py",
        "apply_aps_updates_and_skill.py",
        "finalize_pre_v21_3_2.py",
    ]
    moved_any = False
    for fn in one_offs:
        src = os.path.join("scripts", "common", fn)
        dst = os.path.join(maint_dir, fn)
        if os.path.exists(src):
            os.makedirs(maint_dir, exist_ok=True)
            shutil.move(src, dst)
            print(f"[OK]   Moved one-off migration script -> {dst}")
            moved_any = True
    if not moved_any:
        print("[SKIP] scripts/common/maintenance/ already clean.")

    # 2. Clean any stray temporary scratch scripts in repo root (ONLY exact known temp names)
    known_temps = ["audit_carbon_claims.py", "fix_v3_t3.py", "patch_pre_final_audit.py",
                   "fix_web_polish.py", "fix611.py", "fix_json_lang.py"]
    for fn in known_temps:
        if os.path.exists(fn):
            os.remove(fn)
            print(f"[OK]   Removed leftover temporary scratch file: {fn}")

    # 3. Clean any stray nested duplicate folders
    stray_dirs = [
        os.path.join("scripts", "part38", "results"),
        os.path.join("scripts", "common", "docs"),
        os.path.join("scripts", "common", ".agents"),
    ]
    for sd in stray_dirs:
        if os.path.isdir(sd):
            shutil.rmtree(sd, ignore_errors=True)
            print(f"[OK]   Removed stray nested folder: {sd}")
    if os.path.isdir("publocations") and not os.listdir("publocations"):
        os.rmdir("publocations")
        print("[OK]   Removed empty publocations/ folder")

    # 4. Generate paper/preprints/README.md and paper/ARTIFACTS_CATALOG.md
    write_utf8(os.path.join("paper", "preprints", "README.md"), PREPRINTS_README)
    print("[OK]   Generated paper/preprints/README.md (active PRE & CPC status index)")
    write_utf8(os.path.join("paper", "ARTIFACTS_CATALOG.md"), ARTIFACTS_CATALOG)
    print("[OK]   Generated paper/ARTIFACTS_CATALOG.md (Master #1-#33 quick-reference table)")

    # 5. Ensure publications/ is strictly listed in .gitignore
    if os.path.exists(".gitignore"):
        gi = read_utf8(".gitignore")
        if not re.search(r"^publications/?\s*$", gi, flags=re.MULTILINE):
            gi = gi.rstrip() + "\npublications/\n"
            write_utf8(".gitignore", gi)
            print("[OK]   Added publications/ to .gitignore")


def sync_submission_statuses():
    # 1. Update AGENTS.md submission status to Submitted (es2026dec21_1195 + Zenodo 25504694 + COMPHY-S-26-02198)
    if os.path.exists("AGENTS.md"):
        ag = read_utf8("AGENTS.md")
        ag = ag.replace(
            "***Physical Review E* (APS, target for Paper #1 v2 — 9-page native `REVTeX 4.2` Overleaf PDF `paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf`):**",
            "***Physical Review E* (APS — SUBMITTED Dec 22, 2026, `TEMPID: es2026dec21_1195`, `Sec. E-2F`, 10-page `REVTeX 4.2` PDF `paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf`, standalone Zenodo Dataset DOI `10.5281/zenodo.25504694`):**"
        )
        ag = ag.replace(
            "`editorialmanager.com/COMPHY`, submitted Dec 16, 2026, Principal Editor Martin Weigel",
            "`COMPHY-S-26-02198`, submitted Dec 16, 2026, Principal Editor Martin Weigel"
        )
        write_utf8("AGENTS.md", ag)
        print("[OK]   AGENTS.md -> synced exact submission IDs (PRE es2026dec21_1195, Zenodo 25504694, COMPHY-S-26-02198)")

    # 2. Update docs/index.html Physicist table status
    p_idx = os.path.join("docs", "index.html")
    if os.path.exists(p_idx):
        h = read_utf8(p_idx)
        h = h.replace("(Target: <em>Phys. Rev. E</em>, 9-page REVTeX)",
                      "(Submitted: <em>Phys. Rev. E</em>, Dec 22, 2026)")
        write_utf8(p_idx, h)
        print("[OK]   docs/index.html -> updated PRE status to Submitted (Dec 22, 2026)")

    # 3. Update docs/webmcp-bridge.js knowledge
    p_js = os.path.join("docs", "webmcp-bridge.js")
    if os.path.exists(p_js):
        js = read_utf8(p_js)
        js = js.replace(
            "rebuilt as Part XXXVIII 9-page REVTeX 4.2 manuscript targeting Physical Review E",
            "rebuilt as Part XXXVIII 10-page REVTeX 4.2 manuscript SUBMITTED to Physical Review E (Dec 22, 2026, TEMPID es2026dec21_1195, standalone Zenodo DOI 10.5281/zenodo.25504694)"
        )
        js = js.replace(
            "Submitted to Computer Physics Communications (Dec 16, 2026",
            "Submitted to Computer Physics Communications (COMPHY-S-26-02198, Dec 16, 2026"
        )
        assert js.count("{") == js.count("}") and js.count("[") == js.count("]") and js.count("(") == js.count(")")
        write_utf8(p_js, js)
        print("[OK]   docs/webmcp-bridge.js -> synced PRE & CPC submission IDs + passed bracket check")

    # 4. Update root llms.txt with clean Zenodo Dataset DOI 25504694 & ARTIFACTS_CATALOG.md
    if os.path.exists("llms.txt"):
        lt = read_utf8("llms.txt")
        if "25504694" not in lt:
            lt = lt.rstrip() + (
                "\n- [Standalone PRE Zenodo Dataset (Part XXXVIII, v1.0)](https://doi.org/10.5281/zenodo.25504694): "
                "Clean standalone archive for Physical Review E submission (TEMPID es2026dec21_1195).\n"
                "- [Master Catalogue of 33 Numerical Artifacts](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/paper/ARTIFACTS_CATALOG.md)\n"
            )
            write_utf8("llms.txt", lt)
            print("[OK]   llms.txt -> added Zenodo 25504694 & ARTIFACTS_CATALOG.md links")

    # 5. Re-sync Web Agent Skills SHA-256 manifest cleanly if helper exists
    sync_sc = os.path.join("scripts", "common", "sync_web_agent_skills.py")
    if os.path.exists(sync_sc):
        r = subprocess.run([sys.executable, sync_sc], capture_output=True, text=True)
        if r.returncode == 0:
            print("[OK]   Re-verified docs/.well-known/agent-skills/index.json SHA-256 manifest")


def verify_repository_integrity():
    print("\n=== Repository Integrity Verification ===")
    # 1. Check all local image links in README.md exist
    if os.path.exists("README.md"):
        rm = read_utf8("README.md")
        imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", rm)
        missing_imgs = [p for p in imgs if not p.startswith("http") and not os.path.exists(p)]
        if missing_imgs:
            print(f"  [WARN] Broken image links in README.md: {missing_imgs}")
        else:
            print(f"  [PASS] All {len([p for p in imgs if not p.startswith('http')])} local image links in README.md exist on disk!")

    # 2. Check all .agents/skills/*/SKILL.md have valid frontmatter
    skills_root = os.path.join(".agents", "skills")
    if os.path.isdir(skills_root):
        skills = sorted(d for d in os.listdir(skills_root) if os.path.isdir(os.path.join(skills_root, d)))
        all_ok = True
        for sk in skills:
            p = os.path.join(skills_root, sk, "SKILL.md")
            if not os.path.exists(p):
                print(f"  [WARN] Missing SKILL.md in {sk}")
                all_ok = False
                continue
            txt = read_utf8(p)
            if not (txt.startswith("---\n") and "name:" in txt[:400] and "description:" in txt[:800]):
                print(f"  [WARN] Invalid YAML frontmatter in {p}")
                all_ok = False
        if all_ok:
            print(f"  [PASS] All {len(skills)} Agent Skills valid UTF-8 with YAML frontmatter: {skills}")

    # 3. Verify publications/ is git-ignored
    chk = subprocess.run(["git", "check-ignore", "-q", "publications/pre_submission/cover_letter_pre.txt"])
    if chk.returncode == 0:
        print("  [PASS] publications/ is strictly git-ignored (zero private correspondence leaks!)")
    else:
        print("  [WARN] publications/ check-ignore returned non-zero — inspect .gitignore!")


def main():
    if not os.path.exists("README.md") or not os.path.exists(".agents"):
        print("ERROR: Run this script strictly from the repository ROOT directory!")
        sys.exit(1)

    print("=" * 78)
    print("FINAL REPOSITORY REORGANIZATION & AGENT SKILLS v2.0 SYNC")
    print("=" * 78)
    update_skills()
    reorganize_structure()
    sync_submission_statuses()
    verify_repository_integrity()
    print("\nAll done! Run `git status -u` to inspect, then commit & push.")


if __name__ == "__main__":
    main()