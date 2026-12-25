#!/usr/bin/env python3
"""
Synchronizes CITATION.cff and README.md cleanly to v21.7.0 (Part XXXIX,
39 Experiments | 22 Theorems | 34 Artifacts), then runs verify_harness.py.
"""

import os
import subprocess
import sys


def safe_replace(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        print(f"  [SKIP] Already updated: {label}")
        return text
    if old not in text:
        print(f"  [WARN] Pattern not found for: {label}")
        return text
    print(f"  [OK]   Updated: {label}")
    return text.replace(old, new, 1)


def main():
    if not os.path.exists("README.md") or not os.path.exists("CITATION.cff"):
        print("ERROR: Run from repository root!")
        sys.exit(1)

    print("=" * 80)
    print("UPDATING CITATION.cff & README.md TO v21.7.0")
    print("=" * 80)

    # 1. Update CITATION.cff
    print("[1] Updating CITATION.cff...")
    with open("CITATION.cff", "r", encoding="utf-8") as f:
        cff = f.read()

    cff = cff.replace("(Parts I–XXXVIII)", "(Parts I–XXXIX)")
    cff = safe_replace(cff, 'version: "21.6.0"', 'version: "21.7.0"', "CITATION version")
    cff = safe_replace(cff, "date-released: 2026-12-24", "date-released: 2026-12-25", "CITATION date-released")
    cff = safe_replace(
        cff,
        "  - lattice QED3\n",
        "  - lattice QED3\n  - emergent space crystallization\n  - Kibble-Zurek topological defects\n",
        "CITATION keywords",
    )
    cff = safe_replace(
        cff,
        'affiliation: "AI Research Co-Author (v0 Prototype, Parts XXV–XXXVIII & Lean 4)"',
        'affiliation: "AI Research Co-Author (v0 Prototype, Parts XXV–XXXIX & Lean 4)"',
        "CITATION Gemini parts span",
    )
    with open("CITATION.cff", "w", encoding="utf-8", newline="\n") as f:
        f.write(cff)

    # 2. Update README.md
    print("[2] Updating README.md...")
    with open("README.md", "r", encoding="utf-8") as f:
        rm = f.read()

    rm = safe_replace(
        rm,
        "**AI-Agent Ready (v21.6.0):**",
        "**AI-Agent Ready (v21.7.0):**",
        "README AI-Agent Ready badge",
    )
    rm = safe_replace(
        rm,
        "[Master Catalogue of 33 Artifacts](paper/ARTIFACTS_CATALOG.md)",
        "[Master Catalogue of 34 Artifacts](paper/ARTIFACTS_CATALOG.md)",
        "README Artifacts Catalogue link",
    )
    rm = safe_replace(
        rm,
        "**38 computational experiments across 9 mathematical frameworks → 100% Falsification of Classical Torus Models, Discovery of Wobble-Assisted Stochastic Bion Fission in Double Sine-Gordon Systems, and Formulation of the Quantum Monism Epilogue (MERA / Page–Wootters / Resonance Sieve / QED₂ Quark Confinement & String Breaking)**",
        "**39 computational experiments across 9 mathematical frameworks → 100% Falsification of Classical Torus Models, Two-DOF Thermal Soliton Broadening in $\\phi^4$/DSG, Exact QFT Bridges (Dirac–Yukawa 1.64M-D & Lattice QED₃ 1.95M-D), and Self-Folding $U(1)$ Monostring 2D/3D Space Crystallization & Kibble–Zurek Casimir Law**",
        "README subtitle",
    )
    rm = safe_replace(
        rm,
        "Google Gemini (AI Research Partner: `v0` & `Parts XXV–XXXVIII`)",
        "Google Gemini (AI Research Partner: `v0` & `Parts XXV–XXXIX`)",
        "README Gemini parts span",
    )
    rm = safe_replace(
        rm,
        "an uncompromising **34-part Popperian falsification and synthesis campaign**:",
        "an uncompromising **39-part Popperian falsification and synthesis campaign** (**22 theorems**, **34 documented artifacts**):",
        "README Overview count",
    )
    rm = safe_replace(
        rm,
        "## Master Summary Table (Parts I–XXXIV)",
        "## Master Summary Table (Parts I–XXXIX)",
        "README Master Table title",
    )

    p39_row = (
        r"| **XXXIX** | **Self-Folding $U(1)$ Quantum Monostring: 2D/3D Space Crystallization & Kibble–Zurek Casimir Law (Core i5 + Kaggle Dual-T4 `69.4M` Moves)** | "
        r"Zero-hidden-coordinate emergent space campaign (`N=64, 100` in 2D; true bulk 3D `N=216=6^3, p_0=4` without 4-wraparounds; see [`paper/part39_self_folding_monostring_ru.md`](paper/part39_self_folding_monostring_ru.md)):<br>"
        r"1) **Exact Tension Balance (`H-001`):** Balanced MH verifies empty vacuum ($k=0, T_0>1$), ideal EPR dimer condensate ($k=1, \mathrm{CHSH}_{\mathrm{vac}}=2\sqrt{2}$ at $0.30<T_0<1$), and finite valence $k^*(T_0)\approx(0.45/T_0)^2$ without clique collapse.<br>"
        r"2) **Artifact #34 & $U(1)$ Glass Dissolution:** Naive cycle bonuses collapse/fragment via non-convexity ($0.082<0.099$), and blind dual monogamy jams in 5-cycle disclination glass (`err2=30–36, r_ent=0.32`). Imposing $U(1)$ bipartiteness (`A(+) <-> B(-)` from $1\to 2$ division) + flat faces ($p_e\to p_0$) reproducibly self-crystallizes 2D space (`8/8` seeds: `62–63/64` plaquettes, $D=8$, $d_s=2.43\text{--}2.45$ = `99.8%` torus, $c_{\mathrm{eff}}=2.81$, `ER=EPR` `$1.97\times 10^{15}\times$`, $1\to 2$ Bell `CHSH=2.770`), 2D $N=100$ (`91/100` plaquettes, $d_s=2.48$), and bulk 3D $N=216=6^3$ (`err2: 6622 -> 630`, `589/648` 3D faces, `41.2%` flat bonds `$69\times$`, $d_s=3.83$ vs `3.64`, `CHSH=2.565`).<br>"
        r"3) **Kibble–Zurek Topological Loops & Universal Casimir Law ($p\le 10^{-4}$):** Local 2/3-swaps inevitably freeze closed topological loops (`10`-node loop at `err2=10` in 2D) carrying `+13.4%–16.7%` deeper Casimir bond binding and `+28.5%–36.7%` excess mutual information across 2D ($N=64, 100$) and 3D ($N=216$, 6-step staircase $p_e=1..6$), while lifting Dirac zero modes (`14 -> 2..8`) and weakly scattering free waves ($P_\infty=0.94\times$) | "
        r"✅ Theorem 22 / Artifact #34 (Emergent 2D/3D Space & Casimir Law) |"
    )
    if "| **XXXIX** |" not in rm:
        row38_tail = "Standalone *Physica D* Manuscript) |"
        rm = safe_replace(rm, row38_tail, row38_tail + "\n" + p39_row, "README Part XXXIX table row")
    else:
        print("  [SKIP] Part XXXIX row already in README.md")

    rm = safe_replace(
        rm,
        "## Key Figures from Parts XXX–XXXVIII",
        "## Key Figures from Parts XXX–XXXIX",
        "README Key Figures title",
    )
    fig14_block = (
        "\n\n### 14. Self-Folding $U(1)$ Quantum Monostring: 2D ($N=64, 100$) & True Bulk 3D ($N=216=6^3$) Space Crystallization and Kibble–Zurek Casimir Law (Part XXXIX)\n"
        "![Part XXXIX U(1) Glass Dissolution](figures/part39/monostring_folding_v4_u1_summary.png)\n"
        "![Part XXXIX Kibble-Zurek Topological Loop Probe](figures/part39/monostring_defect_matter_probe.png)\n"
        "![Part XXXIX Kaggle Dual-T4 2D N=100 & Bulk 3D N=216](figures/part39/monostring_kaggle_2d_3d_summary.png)"
    )
    if "monostring_kaggle_2d_3d_summary.png" not in rm:
        fig13_tail = "![Part XXXVIII DSG 4-Channel Branching](figures/part38/fig5.png)"
        rm = safe_replace(rm, fig13_tail, fig13_tail + fig14_block, "README Part XXXIX figures")
    else:
        print("  [SKIP] Part XXXIX figures already in README.md")

    # Update Final Scorecard cleanly
    rm = safe_replace(rm, "## Final Scorecard (Parts I–XXXIV)", "## Final Scorecard (Parts I–XXXIX)", "Scorecard heading")
    rm = safe_replace(rm, "| **Total computational parts** | **38** |", "| **Total computational parts** | **39** |", "Scorecard parts 39")
    rm = safe_replace(
        rm,
        "| **Standalone nonlinear soliton physics results** | **3 parts** | Parts XXIV, XXVIII, XXX: Wobble-Assisted Stochastic Bion Fission & 2-DOF Collective-Coordinate Theory (+ Part XXIX 2D topological vortex fission) |",
        "| **Standalone nonlinear soliton physics results** | **5 parts** | Parts XXIV, XXVIII, XXX, XXXV, XXXVIII: Phase-Immune $\\phi^4$/DSG Two-DOF Thermal Broadening, Causal Shape-Mode Ablation & 4-Channel DSG Branching (*Physica D* `PHYSD-D-26-03547`) |",
        "Scorecard soliton row",
    )
    rm = safe_replace(
        rm,
        "| **Quantum Monism Epilogue & QFT synthesis** | **4 parts** | Parts XXXI–XXXIV: Isometric Hilbert-space doubling (MERA), Page–Wootters time, Three-Phase Self-Assembly, Deterministic Action Sieve ($\\to |\\psi|^2$), and $\\text{QED}_2$ Quark Confinement / String Breaking |",
        "| **Quantum Monism Epilogue, QFT & Emergent Space** | **7 parts** | Parts XXXI–XXXIV, XXXVI–XXXVII, XXXIX: MERA/Page–Wootters, Action Sieve ($\\to |\\psi|^2$), $\\text{QED}_2$/Dirac–Yukawa (`1.64M-D`)/$\text{QED}_3$ (`1.95M-D`), and Self-Folding $U(1)$ 2D/3D Space Crystallization & Kibble–Zurek Casimir Law |",
        "Scorecard Quantum Monism row",
    )
    rm = safe_replace(rm, "| **Rigorous theorems proven** | **21** |", "| **Rigorous theorems proven** | **22** |", "Scorecard theorems 22")
    rm = safe_replace(
        rm,
        "| **Methodological artifacts documented** | **26 (31 total)** | 26 main-catalogue artifacts (+ 4 Parts XXXI–XXXIV, XXXVIs): reproducible catalogue of pitfalls in computational theoretical physics |",
        "| **Methodological artifacts documented** | **34** | Complete [Master Catalogue of 34 Artifacts](paper/ARTIFACTS_CATALOG.md): reproducible catalogue of traps in computational physics (Parts I–XXXIX) |",
        "Scorecard artifacts 34",
    )

    # Update Repository Structure & Author Contributions tails
    rm = safe_replace(
        rm,
        "for Parts I–XXXIV.",
        "for Parts I–XXXIX.",
        "README scripts span",
    )
    rm = safe_replace(
        rm,
        "execution of all numerical simulations (Parts I–XXXIV);",
        "execution of all numerical simulations (Parts I–XXXIX);",
        "README Igor parts span",
    )
    rm = safe_replace(
        rm,
        "Quantum Monism, and QFT Schwinger suites (Parts XXV–XXXIV); Formulation of Theorems 12–18 and Artifacts #21–#26;",
        "Quantum Monism, QFT ($\text{QED}_2$/Dirac–Yukawa/$\text{QED}_3$), $\\phi^4$/DSG, and Self-Folding Space suites (Parts XXV–XXXIX); Formulation of Theorems 12–22 and Artifacts #21–#34;",
        "README Gemini CRediT span",
    )

    with open("README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(rm)

    # 3. Run verify_harness.py
    print("\n[3] Running verify_harness.py...")
    print("-" * 80)
    proc = subprocess.run([sys.executable, os.path.join("scripts", "common", "verify_harness.py")], check=False)
    print("-" * 80)
    print(f"[HARNESS EXIT CODE]: {proc.returncode}")


if __name__ == "__main__":
    main()