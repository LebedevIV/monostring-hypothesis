---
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
