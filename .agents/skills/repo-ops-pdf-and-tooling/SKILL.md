---
name: repo-ops-pdf-and-tooling
description: Enforces operational lessons learned for live Zenodo/GitHub web fetching (bypassing stale search cache), CITATION.cff validation, Python 3.14 + Numba @njit typing rules, Matplotlib mathtext & A4 PDF monograph typesetting without overlaps, and Lean 4 kernel diagnostics. Use whenever fetching repository/Zenodo URLs, generating figures or PDFs, editing metadata, or running Python/Lean code.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "20.2.1"
---

# Repository Operations, Live Web Fetching, PDF Typesetting & Tooling Protocol

## 1. Live Web Fetching: Zenodo & GitHub (Bypassing Stale Search Cache)
- **Zenodo Direct Fetch Rule:** Never rely on search-engine snippets (`google:search`) to inspect recently published Zenodo records (`10.5281/zenodo.25109418` or `10.5281/zenodo.18890266`), as search indexes serve stale pre-webhook cache. Always perform a **direct live URL fetch (`google:browse`)** on `https://zenodo.org/records/25109418` and `https://zenodo.org/records/25109418/latest`.
- **GitHub Subfolder Discovery via `llms.txt`:** Fetching the root GitHub URL only returns `README.md` and top-level folder names (`paper/`, `scripts/`, `figures/`, `results/`). To access internal files without guessing subfolder paths (`scripts/part25_29/`, `figures/part30/`..`part34/`, `results/part25_30/`), **read `/llms.txt` first** (`https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/llms.txt`), which contains exact raw URLs for all manuscripts and scripts.
- **Image Paths in Markdown:** Figures for Parts XXV–XXXIV live inside dedicated subfolders (`figures/part25_29/`, `figures/part30/` … `figures/part34/`). Always include the subfolder in `README.md` (`figures/part30/part30_...png`) and in `paper/*.md` (`../figures/part30/part30_...png`).

## 2. GitHub Releases, Zenodo Webhook & `CITATION.cff` Rules
- **Pre-Release Commit Rule:** The Zenodo webhook ignores files manually uploaded to GitHub's *"Attach binaries"* box and archives only the `Source code (zip)` from the `main` branch at release creation. Always `git commit` and `git push` all files to `main` *before* clicking *"Publish release,"* and never check *"Set as a pre-release"* (Zenodo skips pre-releases).
- **`CITATION.cff` Validation (`ruby-cff`):**
  - Never leave dummy placeholder ORCIDs (`0000-0000-0000-0000`) in `CITATION.cff`; invalid checksums break GitHub's *"Cite this repository"* widget and Zenodo metadata import.
  - Always format AI and human co-authors using separate `family-names`, `given-names`, and `affiliation` fields rather than long `name:` strings with colons.

## 3. Python 3.14 & Numba `@njit` Hard Constraints
- **No `np.mean(list)` in Numba:** Calling `np.mean()` on a Python `list` inside an `@njit` function raises a `numba.core.errors.TypingError`. Always use scalar accumulators (`sum_val / count`) or pre-allocated NumPy arrays.
- **Python 3.14 Escape Sequences:** Strings containing LaTeX commands like `"\mathrm{MSE}"` or `"\tau"` trigger `SyntaxWarning: invalid escape sequence` in Python 3.14. Always use raw strings `r"..."` or double backslashes `"\\mathrm{...}"`.

## 4. Matplotlib `mathtext` & A4 PDF Monograph Typesetting (`PdfPages`)
- **Forbidden `mathtext` Symbols:** Matplotlib's built-in `mathtext` parser does NOT support `\implies` (`ParseFatalException`). Always use **`\Rightarrow`** or **`\to`**.
- **Matplotlib `mathtext`:** Never use `\implies`, `\square`, or `\Box` (`ParseFatalException` in built-in `mathtext`). Use `\Rightarrow` / `\to` for arrows and `p_0, p_r` for plaquette indices.
- **Prime Superscript Rendering:** In Matplotlib `mathtext`, `$q'\\bar{q}'$` renders prime symbols awkwardly over bars; always use `$q_{\\mathrm{vac}}\\bar{q}_{\\mathrm{vac}}$`.
- **ASCII-Only Monospace Blocks:** Windows monospace fonts in `PdfPages` lack glyphs for Unicode logic symbols (`∧`, `⟨`, `⟩`). Inside monospace code boxes (e.g., Lean 4 listings), always use pure ASCII syntax (`/\` and `And.intro rfl rfl`).
- **Zero-Overlap PDF Layout Rules (`build_zenodo_monograph_pdf.py`):**
  1. **Dynamic Figure Placement:** Never hardcode figure `rect` tops above text. Capture `y_c` returned by `draw_wrapped_paragraph()` and place figures strictly below `avail_top = y_c - 0.010`.
  2. **Table Cell Character Budgets:** `ax.table()` does not auto-wrap text inside cells. At `fontsize=5.85` on A4 portrait (`colWidths=[0.065, 0.245, 0.690]`), strictly cap Column 2 at $\le 28$ chars and Column 3 at $\le 74$ chars to prevent right-edge clipping.
  3. **Wrapped References & CRediT:** Always pass `CRediT` bullets and `References` through `textwrap.wrap(width=116)` rather than raw `ax.text()`.
  4. **Running Header Gap:** Keep the left running header concise ($\le 58$ chars, `fontsize=6.6`) so it never collides with the right-aligned DOI string.

## 5. Lean 4 Diagnostics (`#print axioms`)
- In Lean 4 (`formal/MonostringTheorems.lean`), the command `#print axioms <theorem_name>` produces a blue informational underline and outputs `'MonostringFormal.<theorem>' does not depend on any axioms`.
- Do NOT mistake this blue Info diagnostic for a syntax error: it is the Lean 4 kernel's highest certification that the proof is $100\%$ constructive and free of `Classical.choice` or `sorryAx`.

## 6. Windows Encoding, Locale, Git Privacy & Matplotlib Extended Ban List (v21.4)
- **Private vs. Public Folders:** Keep `publications/` (properly spelled!) strictly inside `.gitignore` for private editorial correspondence, `COMPHY-*.pdf` review files, cover letters, and standalone Zenodo upload staging. Keep `paper/preprints/` PUBLIC (100% permitted by both APS and Elsevier sharing policies for author preprints prior to ScienceDirect/APS final typesetting).
- **Windows CP1251 & Russian Locale Defenses:**
  - Always read text files with UTF-8 -> `cp1251` fallback and write strictly `encoding="utf-8", newline="\n"` (Windows Notepad silently saves em-dash `—` as byte `0x97` CP1251!).
  - In browser JS parsing numbers formatted by `toLocaleString()`, ALWAYS strip Unicode spaces AND commas via `.replace(/[\s\u00a0\u202f,]/g, "")`—Russian Windows formats `19420` as `"19\u00a0420"`, which naive `parseFloat` truncates to `19`!
  - Always run root repo scripts strictly from the repository root (otherwise relative `docs/` or `results/` creates nested duplicates inside `scripts/`).
- **Extended Matplotlib `mathtext` & Python 3.14 Ban List:** Never use `\implies`, `\square`, or `\Box` (`ParseFatalException` -> use `\Rightarrow` / `\to` and `p_0, p_r`); never put `\times` inside a non-raw Python string (`\t` becomes a tab -> `5imes`!); never put LaTeX `vs.\ ` inside raw Matplotlib strings (renders literal backslash `\`).

## 7. Reusable Hardened WebMCP & Browser-Agent Web Pattern (Dec 2026 Standard)
Whenever adding AI-agent interoperability to a static site, scientific web lab, or single-page web editor:
- **Single Validated Command Core -> 4 Thin Adapters:** Centralize JSON argument validation, error formatting (`{ ok: false, code, error }`—never throw raw JS exceptions across WebMCP!), and state notifications in one core module, then expose:
  1. **W3C WebMCP:** `document.modelContext.registerTool(spec, { signal: abortController.signal })` (NEVER use removed `provideContext()`/`clearContext()`); include 1-arg fallback and early `navigator.modelContext` fallback; call `abortController.abort()` on `pagehide` / Vite HMR `import.meta.hot.dispose()`. Always set `annotations: { readOnlyHint: true/false }`.
  2. **Direct JS Connector (`window.<AppAPI>`):** Expose `call(name, args)`, `getState()`, `listTools()`, `getSchema()`, `subscribe(cb)`, `dispose()` for Playwright, DevTools, and local scripts.
  3. **Hardened Same-Window `postMessage` JSON-RPC (for isolated-world browser extensions):** Strictly require **`event.source === window`** (defeats the opaque `origin === "null"` trap on `file://` standalone HTML!), enforce `event.origin === window.location.origin` on HTTPS, ignore `msg.type === "response"` to prevent self-echo loops, and NEVER allow `eval()` or wildcard `postMessage('*')` listeners.
  4. **Machine-Readable Discovery + Read-Only Sidebar Support:** Auto-generate `agent-tools.json` from the single source of truth (never hand-maintain duplicates!), link via `<link rel="describedby" type="text/markdown" href="llms.txt">`, `<link rel="agent-tools">`, and `<link rel="agent-skills">` (plus `docs/.nojekyll` on GitHub Pages so `.well-known/` is served!). For read-only AI sidebars (e.g., Perplexity Comet), provide either a live visible DOM telemetry strip or a 1-click localized `Copy State JSON` export.
- **Creative/Stateful Editor Safety (e.g., text/layout editors):** Keep UI human-first (zero noisy AI banners in editors), route every mutating agent action through **batched Undo/Redo transactions** (one `Ctrl+Z` reverts an entire agent session), forbid destructive cloud/auth actions (`deleteProject`, `signOut`, bypassing DB rules), and avoid broken external `<link>` tags inside single-file standalone HTML exports.
