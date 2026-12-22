---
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
