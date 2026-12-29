---
name: preprints-org-submission
description: End-to-end preparation, LaTeX/PDF sanitization, and 4-step submission workflow for Preprints.org (MDPI's free multidisciplinary preprint server) calibrated for independent researchers with ORCID, Zenodo open data, and transparent GenAI disclosure.
---

# Preprints.org Submission Skill (2026 Protocol)

Use this skill whenever preparing, sanitizing, or submitting a preprint to **Preprints.org** (`preprints.org`), especially for an independent researcher (`Independent Researcher`) with a Gmail address, ORCID, and Zenodo dataset.

## 1. Strategic Pre-Check (Multi-Server DOI Hygiene)

- **Duplicate DOI Check:** Preprints.org issues a permanent **Crossref Preprint DOI** under an irrevocable **CC BY 4.0** license within 24–48 hours of screening. Before submitting, remind the user that if they already enabled *Elsevier SSRN Free Preprint Service* or are about to post on *arXiv*, adding Preprints.org creates an additional Crossref DOI that cannot be deleted later.
- **Eligibility:** Unlike French HAL, Preprints.org **explicitly allows** `Independent Researcher` status and `@gmail.com` addresses without endorsements, provided ORCID and open data (e.g., Zenodo) are linked.

## 2. Mandatory LaTeX & Archive Sanitization (`make_preprint_bundle`)

Preprints.org screening editors reject manuscripts containing third-party publisher/journal names or missing the exact `Conflicts of Interest` heading:

1. **Strip Journal & Publisher Footers (`elsarticle` / `revtex`):**
   - Replace `\journal{...}` with a neutral footer override so neither *Physica D* nor *"Preprint submitted to Elsevier"* appears on page 1:
     ```latex
     \makeatletter
     \def\ps@pprintTitle{%
       \let\@oddhead\@empty
       \let\@evenhead\@empty
       \def\@oddfoot{\footnotesize\itshape Preprint\hfill [Month Year]}%
       \let\@evenfoot\@oddfoot}
     \makeatother
     ```
2. **Mandatory Section Heading Before References:**
   - Replace `\section*{Declaration of competing interest}` with:
     ```latex
     \section*{Conflicts of Interest}
     The author declares no conflicts of interest.
     ```
3. **Prepare Both `.zip` Source and Pre-Compiled `.pdf`:**
   - Package a flat `.zip` archive (`main.tex` + `fig1.pdf`..`figN.pdf`, no subdirectories).
   - Compile `main.pdf` locally (`pdflatex` twice) so both the `.zip` and verified `.pdf` can be uploaded side-by-side.
   - Select one clean `.png` figure (e.g., `fig3.png`, never a screenshot of text) as the **Graphic Abstract**.

## 3. Step-by-Step Navigation: Preprints.org Portal (4 Steps)

Provide exact copy-paste blocks for every screen so the user never needs to send screenshots:

- **Entry Screen:** Check `* I confirm that my submission complies with the Instructions for Authors and relevant policies` -> click **`Start New Submission`** (left card; ignore `Follow-up Version`).

- **Step 1 (`Manuscript Information` + `Upload your files`):**
  - *Left Column (`Manuscript Information`):*
    - `Type*`: `Article`
    - `Title*` & `Abstract*`: Provide clean Unicode plain text (`φ⁴`, `√2`, `≈`, `K–K̄`, `×`, `10⁴`) with zero raw LaTeX macros.
    - `Keywords*`: Comma-separated list.
    - `Subjects*` (up to 5): Primary `Physical Sciences` -> `Theoretical Physics`; add `+ Add subject` for `Mathematical Physics` and `Particle and Field Physics`.
  - *Right Column (`Upload your files`):*
    - `Manuscript File*`: Upload the flat `.zip` source archive.
    - `PDF Version`: Upload the locally compiled neutral `main.pdf`.
    - `Graphic Abstract`: Upload the `.png` summary figure (`fig3.png`).
    - `Figures and Tables`: Leave empty (already inside `.zip`).
    - `Supplementary Files`: Paste full `https://doi.org` in `Add the link`. **CRITICAL:** `Add the caption` has a strict **30-character hard limit** — keep caption `<= 29 chars` (e.g., `Open GPU code & data (Zenodo)`).
  - Click **`Save`** -> **`Next`**.

- **Step 2 (`Author Information`):**
  - Verify `First Name*`, `Last Name*`, `E-Mail*`, and `ORCID` (`0009-0007-8694-0771`).
  - Check the **`Independent Researcher`** checkbox right below `Affiliation*`.
  - Select `Country/Region*` (`Russian Federation` / `Russia`).
  - **CRITICAL:** Switch `Corresponding Author*` from default `No` to **`Yes`**.
  - Click **`Save`** -> **`Next`**.

- **Step 3 (`Declarations`):**
  - `Did the research in your paper require ethical approval?*`: `No`
  - `Did the research in your paper require approval for participation/publication from participants?*`: `No`
  - `Did you use GenAI in manuscript preparation?*`: `Yes` -> paste the full COPE-compliant disclosure matching the manuscript's `Declaration of generative AI` section.
  - `Did you receive funding...`: `No`
  - `Please indicate how the data supporting this preprint can be accessed?*`: Select **`Data are available`** -> leave file dropzone empty -> paste full `https://doi.org` into **`External data link`**.
  - Click **`Save`** -> **`Next`**.

- **Step 4 (`Overview` & Final Confirmation):**
  - Review summary card -> check all 3 confirmation boxes (`I confirm*`, `Terms of Use`, `copyrights/permissions`) -> click **`Submit`** -> click **`Proceed`** in the confirmation modal.
  - On the *"All steps completed / What's Next?"* screen, record the `Preprints-XXXXXX` ID and **skip** paid upsells (`Author Services`, `MDPI Topics`, `Preprints Friendly Journals`).

## Empirical Screening Warning (Dec 29, 2026)
- **High desk-decline risk for independent Gmail + broad GenAI disclosure:** Preprints.org (MDPI) editorial screening declines manuscripts without an institutional/custom domain email when the AI disclosure describes broad/extensive AI collaboration (no physics rationale provided). Prefer institutional/custom-domain email + concise APS/Elsevier-standard AI disclosure, or focus directly on Zenodo DOI + peer-reviewed journal submission + arXiv.
