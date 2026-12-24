---
name: elsevier-physica-d-submission
description: End-to-end preparation, LaTeX conversion (elsarticle.cls), August 2026 transparent Generative AI disclosure, and step-by-step submission guide for Elsevier's Reimagined Submission Portal & Editorial Manager (calibrated for Physica D: Nonlinear Phenomena and independent researchers).
---

# Elsevier & Physica D Submission Skill (2026 Protocol)

Use this skill whenever preparing, auditing, converting (e.g., from `revtex4-2`), or submitting a computational/theoretical physics manuscript to *Physica D: Nonlinear Phenomena* or related Elsevier nonlinear dynamics journals.

## 1. Pre-Submission LaTeX Checklist (`elsarticle.cls`)

1. **Document Class & Layout:**
   - Use `\documentclass[final,5p,times,twocolumn]{elsarticle}` with `\journal{Physica D: Nonlinear Phenomena}`.
   - Strip all `revtex4-2` macros so no prior-journal markers remain.
   - Affiliation syntax for independent researchers:
     ```latex
     \author[ind]{Igor V. Lebedev\(\corref{cor1}\)}
     \(\ead{lebedev.igor.viktorovich@gmail.com} \cortext\)[cor1]{Corresponding author. ORCID: 0009-0007-8694-0771}
     \affiliation[ind]{organization={Independent Researcher}, country={Russian Federation}}
     ```
2. **Strict Length & Metadata Limits:**
   - **Abstract:** Unstructured, strictly **< 250 words** (aim for 210--235 words).
   - **Keywords:** 1 to 7 keywords separated by `\sep` inside `\begin{keyword} ... \end{keyword}`.
   - **Highlights (`highlights.docx`):** Separate file, 3 to 5 bullet points, each **strictly <= 85 characters including spaces** (plain text, no backticks or raw LaTeX).
3. **Tone, Figures & Bibliography:**
   - Frame methodological debugging sections as **Numerical Validation and Control Protocols**.
   - Include **28--35 references**, citing foundational *Physica D* papers alongside recent (2020--2026) literature for automated reviewer matching.
   - Use flat filenames in `\includegraphics{fig1.pdf}` (no subdirectories; Editorial Manager flattens all uploaded files).

## 2. Transparent AI-Assisted Research Disclosure (Elsevier Aug 2026 & COPE Compliant)

Never list an LLM in the `\author{}` header, and never conceal substantive AI contributions documented in the linked repository. Use **dual transparent disclosure**:

1. **Methods Section Paragraph:**
   Document the exact model, developer, release date, scope of assistance (derivations, ablation design, GPU implementation, artifact diagnosis), and independent human verification against conservation laws and grid convergence.
2. **Mandatory Backmatter Section (Before References):**
   Use the exact August 2026 heading `\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}`, explicitly stating the deterministic hardware execution of archived code and full human verification/accountability.

## 3. Step-by-Step Navigation: Elsevier Reimagined Submission Portal (7 Steps)

Provide copy-paste payloads for each screen without requiring screenshots:

- **Step 1 (`Choose your article type`):** `Full Length Article`.
- **Step 2 (`Upload your submission files`):** `.tex` as `Manuscript`, flat `fig1.pdf`..`figN.pdf` as `Figure`, `cover_letter.docx` as `Cover letter` (4 conflict-free reviewers; exclude anyone contacted for arXiv endorsement), `highlights.docx` as `Highlights`. **Do NOT upload the locally compiled manuscript PDF.**
- **Step 3 (`Check or add your title and abstract`):** Supply clean Unicode plain-text Title and Abstract (`φ⁴`, `√2`, `≈`, `K–K̄`) because the portal does not parse `.tex` metadata.
- **Step 4 (`Check or add your author details`):** Manual institution entry `Independent Researcher`; select the exact 10 CRediT roles matching the `.tex` statement; click inner **`Save`** on the author card before **`Save and continue`**.
- **Step 5 (`Add your funder details`):** `No`.
- **Step 6 (`Provide additional information`):**
  - *Research data:* `Yes` -> full DOI URL -> Repository: `Other` -> `Zenodo` -> `Original data` -> Title `< 200 chars`.
  - *Free Preprint Service (SSRN):* `YES` (secures immediate preprint DOI after initial desk check).
  - *Subject area (Physica D single-select):* `Stochastic processes and nonlinear dynamics` (for statistical/thermal soliton ensembles) or `Computation and simulation: dynamical aspects`.
- **Step 7 (`Review and submit`):** Confirm all 5 declarations and submit. Subscription ($0 APC) is chosen *after acceptance*.

## 4. Post-Submission Notes

- **MaRS `\end{document}` Warning:** MaRS flags `\end{document}` as `Not Validated` when `\begin{thebibliography}` is inline inside `.tex`. Harmless; `pdflatex` renders all references properly in `View Submission`.
- **Repository Alignment:** Use `AI Research Partner & Collaborative Assistant` rather than formal `Co-Author` in public README headers to stay strictly aligned with COPE authorship definitions.
