---
name: elsevier-nuclear-physics-b-submission
description: End-to-end submission and Elsevier Article Transfer workflow for Nuclear Physics B (editorialmanager.com/npb) in classic Aries Editorial Manager, including SCOAP3 $0 Open Access setup, ORCID linking, file-type reassignment after transfer, 200-char Data Availability rule, and Manuscript Data validation.
---

# Elsevier Nuclear Physics B Submission Skill (2026 Aries EM Protocol)

Use this skill whenever submitting a new manuscript or completing an **Elsevier Article Transfer** into ***Nuclear Physics B*** (`editorialmanager.com/npb`). Unlike Elsevier's newer Reimagined Portal, *Nuclear Physics B* uses the classic **Aries Editorial Manager** interface with specific validation quirks and **SCOAP3 $0 Open Access** + **Peer Review Guaranteed** options for transferred papers.

## 1. Pre-Submission & Transfer Preparation (`elsarticle.cls`)

1. **Journal Header & Cover Letter:**
   - Set `\journal{Nuclear Physics B}` in the `.tex` file.
   - Address the Cover Letter to Editor-in-Chief **Prof. Tommy Ohlsson**, framing the work under *Quantum Field Theory* or *Statistical Systems*.
2. **SCOAP3 & Peer Review Guaranteed:**
   - *Nuclear Physics B* is a SCOAP3 partner journal: all accepted regular research articles (`Full Length Article`) are published **Open Access at $0 APC** for authors.
   - Manuscripts transferred via Elsevier Transfer Service are handled by a *Scientific Handling Editor* under the **Peer Review Guaranteed** policy (external peer review is conducted before final suitability decisions).

## 2. Step-by-Step Navigation: Classic Editorial Manager (`editorialmanager.com/npb`)

Provide exact instructions for every tab so the user never needs to send screenshots:

- **Step 1 (`Article Type Selection`):**
  - **CRITICAL:** Change the default `Frontiers Article` (invited/special format) to **`Full Length Article`**.
  - Click **`Link to ORCID Record`** and authenticate `0009-0007-8694-0771` (mandatory red-flagged requirement for `Full Length Article` in NPB).
  - Click `Proceed`.

- **Step 2 (`Attach Files`):**
  - **Transfer Quirk:** When transferring from another Elsevier journal, Aries resets item types to `Choose` for figures, highlights, and declarations. Explicitly assign the exact item types in the dropdowns:
    - `.tex` -> **`Manuscript`**
    - `cover_letter_npb.pdf` -> **`Cover Letter`**
    - `Highlights.docx` -> **`Highlights (for review)`**
    - `fig1.pdf`..`figN.pdf` -> **`Figure`**
    - `Declaration of competing interests.docx` -> **`Declaration of Interest Statement`** (required item name in NPB; otherwise a red dot blocks progress).
  - **NOTE:** Do **NOT** click `Update File Order` unless changing numeric row order; dropdown type changes save automatically—just click **`Proceed`**.
  - Ignore general popups about *double-anonymized review* (NPB uses single-anonymized review; keep author names and Zenodo links intact) and optional paid *MethodsX / Data in Brief* co-submissions ($1,660).

- **Step 3 (`General Information`):**
  - Select **`Section/Category`**: `Quantum Field Theory and Statistical Systems (Olalla Amparo Castro-Alvaredo)` (or matching QFT/Statistical section).
  - **Browser Sandbox Quirk (`Select Submission Classifications`):** Modern browsers block legacy `about:blank` frame scripts in Aries' classification tree popup. Because `Classifications` has no `Required *` flag, simply click **`Cancel`** in the empty popup and click **`Proceed`**.

- **Step 4 (`Additional Information` Questionnaire):**
  - *Funding acknowledgement confirmation:* Select **`I confirm that I have mentioned all organizations that funded your research...`** (mandatory even with zero grants).
  - *Research data/code availability:* Select **`Other (please explain...)`** -> paste a statement **strictly <= 200 characters** (hard character limit; published verbatim):
    `All simulation scripts, raw GPU datasets (~3.5 x 10^4 trajectories), and figure-generation code are openly available on Zenodo at https://doi.org.` (168 chars).
  - *Uploaded to arXiv?:* `No` (unless already announced with an `arXiv:YYMM.NNNNN` ID).
  - *Collaboration paper (>20 authors)?:* `No`.

- **Step 5 (`Comments`):** Leave blank (all rationale is in the Cover Letter) -> click **`Proceed`**.

- **Step 6 (`Manuscript Data`) — Fixing Red Warning Triangles:**
  - Before clicking `Build PDF for Approval`, expand any accordion bar marked with a red `!` triangle:
    - **`+ Authors`:** Click `Edit` -> click **`Click here to select roles`** (wrench icon) -> select all 10 CRediT roles matching the manuscript -> click the **floppy disk icon** in the top-left of the modal to save (ignore the benign `Author Institution is Unverified` yellow badge for `Independent Researcher`).
    - **`+ Funding Information`:** Check **`Funding information is not available`**.
  - Click **`Build PDF for Approval`**.

- **Step 7 (`Submissions Waiting for Approval by Author`):**
  - Refresh (`F5`) until `Building PDF` changes to `Needs Approval`.
  - Click `Action +` -> **`View Submission`** (mandatory; system locks approval until the compiled PDF is opened).
  - Check **`I accept`** (Publishing Ethics & Copyright) -> click **`Approve Submission`** -> record the assigned `NPB-D-26-XXXXX` manuscript number.
