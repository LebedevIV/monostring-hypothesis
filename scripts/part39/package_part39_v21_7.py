#!/usr/bin/env python3
"""
Idempotent Repository Packager for Part XXXIX (v21.7.0 — Theorem 22 & Artifact #34)
====================================================================================
1. Moves PNG/compact-PDF figures from results/part39/ -> figures/part39/ (keeping
   results/part39/ strictly for clean .json and .npy machine data!).
2. Writes paper/part39_self_folding_monostring_ru.md with verified links to figures/part39/.
3. Updates AGENTS.md to v21.7.0 (adds Part XXXIX + fixes v21.6.0 Web Lab & skill-list tails).
4. Applies atomic ACE delta to .agents/HARNESS_PLAYBOOK.md (H-001, H-002, H-007, +H-017, retro).
5. Appends Artifact #34 to paper/ARTIFACTS_CATALOG.md.
6. Extends scripts/common/verify_harness.py Check 5 & Check 7 to guard Part XXXIX, then runs it!
"""

import glob
import os
import shutil
import subprocess
import sys

BT3 = "`" * 3


REPORT_MD = r"""# Часть XXXIX — Самосклеивающаяся $U(1)$-квантовая моноструна: баланс натяжения, кристаллизация 2D/3D-пространства и топологические петли Киббла–Зурека

**Версия репозитория:** `v21.7.0` (25 декабря 2026)  
**Статус:** Теорема 22 | Артефакт #34 | Pillar III (Эмерджентная геометрия без скрытых фоновых координат)  
**Вычислительные движки:** Intel Core i5 (`float64`, Numba `@njit(parallel=True)` + точный двухэтапный квантовый Christen–Fox PT) и Kaggle `GPU T4 x2` (`69.4M` батчевых GPU-ходов, `float64`-верификация до `<1e-12`).  
**Ключевые скрипты:**
- [`scripts/part39/monostring_folding_v2.py`](../scripts/part39/monostring_folding_v2.py) — сбалансированный Метрополис–Хастингс для закона натяжения $k^*(T_0)$, димерного ЭПР-плато и невыпуклости;
- [`scripts/part39/monostring_folding_v3_crystal.py`](../scripts/part39/monostring_folding_v3_crystal.py) — слепая склейка, 5-угольное стекло и Christen–Fox квантовый PT;
- [`scripts/part39/monostring_folding_v4_u1_crystal.py`](../scripts/part39/monostring_folding_v4_u1_crystal.py) — $U(1)$-парная двудольность (`32 A(+) <-> 32 B(-)`), растворение стекла в 3×;
- [`scripts/part39/monostring_folding_v5_zero_defect.py`](../scripts/part39/monostring_folding_v5_zero_defect.py) — строго симметричные локальные pivot 2/3-обмены (8 независимых 2D-ансамблей + 4 3D-ансамбля);
- [`scripts/part39/monostring_defect_matter_probe.py`](../scripts/part39/monostring_defect_matter_probe.py) — 4 попперовских квантовых зонда вмороженной топологической петли Киббла–Зурека;
- [`scripts/part39/monostring_kaggle_t4x2_2d_3d.py`](../scripts/part39/monostring_kaggle_t4x2_2d_3d.py) — Dual-T4 GPU масштабирование: 2D ($N=64, 100$) и объёмное 3D ($N=216 = 6^3$, строго $p_0=4$ без 4-обёрток).

---

## 1. Постановка задачи (онтология Уровня 0 без фонового пространства)

В отличие от Parts XXXI–XXXII и XXXVI, где структура бинарного дерева MERA задавалась сверху вниз, в **Part XXXIX** на входе вообще **отсутствуют какие-либо пространственные координаты $(x, y, z)$**:
1. Первичный безразмерный объект с фазовой неопределённостью испытывает каскад $U(1)$-сохраняющих делений пополам ($1 \to 2 \to 4 \dots \to N$), рождая тензорную арену $\mathcal{H}_A \otimes \mathcal{H}_B$ из $N/2$ узлов полярности `A(+)` и $N/2$ узлов `B(-)`.
2. На динамическом графе склеек $A_{ij} \in \{0, 1\}$ живёт точный квантовый вакуум безспиновых фермионов при половинном заполнении $\hat{H} = -A$ ($E_{\mathrm{vac}}[A] = -\sum_{k=N/2}^{N-1} \lambda_k(A)$).
3. Полная свободная энергия склеек складывается из квантовой делокализации $E_{\mathrm{vac}}$, постоянного натяжения $T_0 M$ и локальной плоской кривизны граней $\kappa_{\mathrm{surf}} \sum_{e \in E} (p_e - p_0)^2$, где $p_{uv} = (A^3)_{uv} - k_u - k_v + 1$ — точное число элементарных 4-циклов (плакеток), проходящих через ребро $(u,v)$.

---

## 2. Основные результаты и Теорема 22

### 2.1. Блок 1: Точный закон баланса натяжения $k^*(T_0)$ (проверка `H-001`)
После устранения артефакта недо-термализации наивного `toggle` (пойманного по `H-001` при $T_0=1.2$) точный сбалансированный Метрополис–Хастингс для голого функционала $F[A] = E_{\mathrm{vac}}[A] + T_0 M$ ($N=64$) воспроизвёл три предсказанные квантовые фазы без коллапса в полносвязную кашу:

| Натяжение $T_0$ | $\langle k \rangle$ (числ.) | Предсказание $k^*$ | $E_{\mathrm{vac}}/N$ | Вакуумный Белл $\mathrm{CHSH}_{\mathrm{vac}}$ | Физическая фаза |
|---:|---:|---:|---:|---:|---|
| `1.200` | **`0.00`** | `0.00` | `0.0000` | `0.0000` | Пустой вакуум |
| `0.700` | **`1.00`** | `1.00` | `-0.5000` | **`2.8284`** ($2\sqrt{2}$!) | Идеальный димерный ЭПР-конденсат |
| `0.450` | `1.09` | `1.00` | `-0.5156` | `2.6668` | Граница димерного плато |
| `0.250` | `3.22` | `2.82` | `-0.8301` | `1.4589` | Связный граф ($<2$ из-за моногамии!) |
| `0.210` | `5.28` | `4.00` | `-1.0511` | `1.1258` | Закон $k^* \approx (c_0/T_0)^2$, $c_0\approx 0.45$ |
| `0.135` | `10.31` | `9.68` | `-1.4704` | `0.8066` | Конечная валентность без коллапса |

**Вывод по моногамии вакуума:** при $k=1$ (димеры) вакуумные связи достигают предела Цирельсона $2\sqrt{2} = 2.8284$, но само сшивание узлов в 1D/2D/3D-пространство ($k \ge 2$) немедленно гасит попарный вакуумный Белл ниже классической границы `2.000` (`1.799 -> 1.119 -> 0.884`). Дальнодействующее нарушение Белла выживает только на **возбуждениях из акта деления $1 \to 2$** поверх гладкого выкристаллизовавшегося пространства.

![Точный закон натяжения и невыпуклость](../figures/part39/monostring_folding_v2_summary.png)

### 2.2. Артефакт #34: Запрет наивной склейки и 5-угольное стекло
1. **Взрыв валентности:** линейный бонус на 3-циклы или 4-циклы при свободном числе рёбер $M$ схлопывает граф в клику $k \approx 58\text{--}59$ ($D=2$), а насыщенный индикатор $\Phi_{\mathrm{plaq}}$ — в плотный ком $k \approx 14$ ($\Phi_{\mathrm{plaq}}=1008$, $D=2$).
2. **Невыпуклость и раскол Вселенной:** даже при фиксированном $k_i \equiv 4$ линейный бонус $\kappa_{\mathrm{plaq}} \ge 0.25$ раскалывает мир на несвязные компоненты (`GCC = 0.78`, `n_comp = 2`), так как порог распада в 4D-гиперкубы $Q_4$ ($0.082$) ниже порога победы 2D-тора над экспандером ($0.099$).
3. **5-угольное топологическое стекло при слепой склейке:** дуальная моногамия без $U(1)$-двудольности застревает на 5-цикловых дисклинациях (`err2 = 30–36` в 2D, `170` в 3D), ломая киральную симметрию и роняя корреляцию геометрии запутанности до `r_ent = 0.32–0.34`.

### 2.3. $U(1)$-парность и масштабирование 2D ($N=64, 100$) и объёмного 3D ($N=216 = 6^3$)
Включение точной $U(1)$-двудольности из акта деления $1 \to 2$ (`A(+) <-> B(-)`) автоматически зануляет все нечётные циклы ($N_3 = N_5 = 0$) и стабильно кристаллизует локальное пространство из случайного хаоса:

| Мир / Масштаб | $N$ | $k_0$ | $p_0$ | $\sum(p_e-p_0)^2$ | Плакетки | Flat % | $D$ | $d_s^{\max}$ (эталон) | $c_{\mathrm{eff}}$ ($R^2$) | $r_{\mathrm{ent}}$ | $\mathrm{CHSH}(5)$ | ER=EPR скачок |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D Best CPU (5A #4)** | `64` | `4` | `2` | **`10`** | **`62/64`** | `92.2%` | **`8`** | **`2.43`** (`2.44`) | `2.79` (`0.979`) | **`0.577`** (`#6: 0.610`) | `2.724` | **`1.97e15×`** |
| **2D Full-Quantum (4B)** | `64` | `4` | `2` | **`12`** | **`62/64`** | `90.6%` | **`8`** | **`2.44`** (`2.44`) | **`2.81`** (`0.982`) | `0.540` | **`2.770`** | **`1.89e15×`** |
| **2D Large GPU (Dual-T4)** | `100` | `4` | `2` | `40` (vs `622`) | **`91/100`** | `80.0%` | **`9`** | **`2.48`** (`2.44`) | **`2.81`** (`0.984`) | `0.482` | `2.677` | `146×` |
| **3D Small CPU (5C #4)** | `64` | `6` | `5` | `92` (vs `170`) | `152` | — | `5` | **`3.36`** (`3.34`) | `3.33` (`0.953`) | `0.506` | `2.650` | — |
| **3D Bulk GPU ($6^3$, T4)** | `216` | `6` | `4` | **`630`** (vs `6622`) | **`589/648`** | **`41.2%`** (`×69`) | **`7`** | **`3.83`** (`3.64`) | `3.44` (`0.964`) | **`0.373`** (`0.481`) | **`2.565`** | **`61.4×`** |

![Растворение квантового стекла U(1)-парностью](../figures/part39/monostring_folding_v4_u1_summary.png)

![Kaggle Dual-T4 масштабирование 2D N=100 и объёмного 3D N=216](../figures/part39/monostring_kaggle_2d_3d_summary.png)

### 2.4. Замораживание петель Киббла–Зурека и универсальный закон Казимира ($p \le 10^{-4}$)
Во всех 8/8 CPU-ансамблях и 40/40 GPU-ансамблях локальные симметричные 2/3-обмены останавливаются перед глобальным топологическим барьером, вмораживая на $N=64$ единую связную **10-узловую замкнутую топологическую петлю** (`err2 = 10`: 118 плоских рёбер $p_e=2$, 9 рёбер $p_e=1$, 1 ребро $p_e=3$). Четыре попперовских квантовых теста (при $\hat{H} = -A, V \equiv 0$, 10–20 тыс. перестановок) установили строгую двустороннюю физику дефекта:
- **Универсальная вакуумная яма Казимира (ПОДТВЕРЖДЕНО, $p = 5.0\times 10^{-5}$ в 2D $N=64$; $p = 1.0\times 10^{-4}$ в 2D $N=100$ и 3D $N=216$):** на недошитых рёбрах дефекта ($p_e < p_0$) квантовая энергия связи $\varepsilon_{ij} = -2 C_{ij}$ глубже плоского вакуума на **`+13.4%`** (2D $N=64$), **`+16.7%`** (2D $N=100$) и **`+14.7%`** (3D $N=216$), образуя строгую 6-ступенчатую монотонную лестницу от $p_e=1$ до $p_e=6$, а на пережатых рёбрах ($p_e > p_0$) — слабее на `-15.7%`..`-23.3%`.
- **Избыточный заряд квантовой запутанности (ПОДТВЕРЖДЕНО, $p \le 10^{-4}$):** рёбра дефекта несут **`+28.5%`** (2D $N=64$), **`+36.7%`** (2D $N=100$) и **`+31.4%`** (3D $N=216$) избыточной квантовой взаимной информации $I(i:j)$ по сравнению с плоским вакуумом.
- **Честные ограничения (Тесты A и D):** петля дефекта снимает вырождение нулевых дираковских мод (`14 -> 2..8`, `IPR` растёт в `4.4×–7.9×`), но **не** локализует их внутрь дефекта как моды Джекива–Ребби (`0.757×`, $p=0.055$), а для свободных пролетающих волн ($\hat{H}=-A$) действует как слабый геометрический рассеиватель-барьер (`P_inf = 0.94×`, $p \le 0.017$ в 4/4 кристаллов).

![Квантовый зонд топологической петли Киббла–Зурека](../figures/part39/monostring_defect_matter_probe.png)

---

## 3. Теорема 22 (формулировка)

> **Теорема 22 (Самосклеивающаяся $U(1)$-квантовая моноструна):**  
> *В безразмерном $U(1)$ фермионном вакууме без фоновых координат:*  
> *(i) постоянное натяжение $T_0$ стабилизирует конечную валентность $k^*(T_0) \approx (0.45/T_0)^2$ через димерную ЭПР-фазу ($\mathrm{CHSH}_{\mathrm{vac}} = 2\sqrt{2}$);*  
> *(ii) самопроизвольная кристаллизация локального 2D/3D-пространства с чётким световым конусом, выживанием $1\to 2$ пары Белла ($\mathrm{CHSH} = 2.57\text{--}2.77$) и ER=EPR-короткозамкнутыми мостами ($\le 1.97\times 10^{15}\times$) требует одновременного выполнения дуальной моногамии (узлов и граней) и $U(1)$-парной двудольности, растворяющей 5-цикловое топологическое стекло (**Артефакт #34**);*  
> *(iii) локальное остывание неизбежно вмораживает топологически защищённые петли Киббла–Зурека, которые монотонно углубляют вакуумную энергию Казимира ($+13.4\%\text{--}16.7\%$, $p \le 10^{-4}$) и аккумулируют избыточную квантовую запутанность ($+28.5\%\text{--}36.7\%$, $p \le 10^{-4}$) в 2D ($N=64, 100$) и объёмном 3D ($N=216=6^3$).*
"""


ARTIFACT_34_MD = r"""
---

## Artifact #34 — Naive Cycle-Bonus Collapse, Non-Convexity Fragmentation & Blind-Gluing 5-Cycle Glass (Part XXXIX)

- **Context:** Attempting to crystallize emergent 2D/3D local space from a dimensionless $U(1)$ fermion vacuum ($N=64$, zero hidden spatial coordinates) via dynamic state-gluing.
- **Three Traps Exposed & Resolved:**
  1. *Unbalanced Metropolis-Hastings Proposal Stall (Caught by `H-001`):* Naive uniform random pair toggling (`1/2016` edge hit rate when sparse) stalled at $\langle k \rangle = 1.81$ ($F = +30.8 > 0$) at $T_0=1.2$ instead of the true empty vacuum $k=0$. Fixed by balanced add/remove/rewire proposals with exact Hastings ratios, recovering exact $k=0$ ($T_0>1$), exact EPR dimers ($k=1, \mathrm{CHSH}=2\sqrt{2}$), and $k^*(T_0)\approx(0.45/T_0)^2$.
  2. *Superlinear Cycle Blow-Up & Non-Convexity Fragmentation:* Unconstrained linear bonuses on triangles/4-cycles collapse free-degree graphs into cliques ($k\approx 58, D=2$), saturated pair plaquettes $\Phi_{\mathrm{plaq}}$ collapse into $k\approx 14, D=2$ globes, and even at fixed $k_i\equiv 4$ a linear plaquette bonus skips flat 2D space and fragments the manifold (`GCC=0.78, n_comp=2` for $\kappa_{\mathrm{plaq}}\ge 0.25$) because the hypercube-$Q_4$ threshold ($0.082$) lies below the 2D-torus-vs-expander threshold ($0.099$). Resolved by **dual monogamy** (node valence + flat face curvature $\sum_e (p_e - p_0)^2$).
  3. *Blind-Gluing 5-Cycle Disclination Glass:* Even under dual monogamy + 3.2M Parallel Tempering steps, symmetry-blind gluing traps odd 5-cycle disclinations (`err2=30–36` in 2D, `170` in 3D), breaking chiral symmetry and collapsing entanglement-geometry fidelity to $r_{\mathrm{ent}}=0.32$. Resolved by **$U(1)$ particle-antiparticle bipartiteness** (`A(+) <-> B(-)` from $1\to 2$ division), mirroring Theorem 19 (Part XXXVI), which slashes 2D defects $3\times$ (`36 -> 10–12`, `62–63/64` flat plaquettes), cuts 3D defects nearly $2\times$ (`170 -> 92`), and scales cleanly to $N=100$ (2D) and true bulk 3D $N=216=6^3$ on Kaggle Dual-T4.
"""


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
    if not os.path.exists("README.md") or not os.path.exists("AGENTS.md"):
        print("ERROR: Run from repository root!")
        sys.exit(1)

    print("=" * 84)
    print("PACKAGING PART XXXIX (v21.7.0 — THEOREM 22 & ARTIFACT #34)")
    print("=" * 84)

    # 1. Organize figures into figures/part39/ (keep results/part39/ strictly for .json/.npy!)
    fig_dir = os.path.join("figures", "part39")
    res_dir = os.path.join("results", "part39")
    os.makedirs(fig_dir, exist_ok=True)
    print(f"[1] Moving figures from {res_dir}/ -> {fig_dir}/...")
    moved_cnt = 0
    for ext in ("*.png", "*.pdf"):
        for src in sorted(glob.glob(os.path.join(res_dir, ext))):
            bn = os.path.basename(src)
            sz_kb = os.path.getsize(src) / 1024.0
            dst = os.path.join(fig_dir, bn)
            if ext == "*.pdf" and sz_kb > 1536.0:
                print(f"  [SKIP-LARGE-PDF] {bn} ({sz_kb:.0f} KB > 1.5 MB) left out of figures/")
                continue
            shutil.move(src, dst)
            print(f"  [MOVE] {bn} ({sz_kb:.1f} KB) -> {fig_dir}/")
            moved_cnt += 1
    if moved_cnt == 0:
        existing = sorted(os.listdir(fig_dir))
        print(f"  [INFO] No new PNG/PDF in {res_dir}/; {fig_dir}/ already has {len(existing)} file(s).")

    # 2. Write Part XXXIX scientific report
    os.makedirs("paper", exist_ok=True)
    rep_path = os.path.join("paper", "part39_self_folding_monostring_ru.md")
    with open(rep_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(REPORT_MD.strip() + "\n")
    print(f"[2] Wrote report: {rep_path}")

    # 3. Update AGENTS.md to v21.7.0 + clean v21.6.0 tails
    print("[3] Updating AGENTS.md...")
    with open("AGENTS.md", "r", encoding="utf-8") as f:
        agents = f.read()

    agents = safe_replace(
        agents,
        "**Release Version:** `v21.6.0` (38 Experiments | 21 Theorems | 33 Main-Catalogue Artifacts)",
        "**Release Version:** `v21.7.0` (39 Experiments | 22 Theorems | 34 Main-Catalogue Artifacts)",
        "AGENTS.md version header",
    )
    agents = safe_replace(
        agents,
        "Google Gemini (`v0`, `Parts XXV–XXXVIII` & Lean 4)",
        "Google Gemini (`v0`, `Parts XXV–XXXIX` & Lean 4)",
        "AGENTS.md Gemini parts span",
    )
    agents = safe_replace(
        agents,
        "## 3. Complete Project Architecture (Parts I–XXXVIII)",
        "## 3. Complete Project Architecture (Parts I–XXXIX)",
        "AGENTS.md Section 3 title",
    )
    agents = safe_replace(
        agents,
        "### Pillar III: Philosophical-Mathematical Epilogue — Quantum Monism & Exact QFT Bridges (Parts XXXI–XXXIV, XXXVI–XXXVII)",
        "### Pillar III: Philosophical-Mathematical Epilogue — Quantum Monism & Exact QFT Bridges (Parts XXXI–XXXIV, XXXVI–XXXVII, XXXIX)",
        "AGENTS.md Pillar III header",
    )

    p39_bullet = (
        r"- **Part XXXIX (Self-Folding $U(1)$ Quantum Monostring & Kibble–Zurek Space Crystallization — Theorem 22 / Artifact #34; [`paper/part39_self_folding_monostring_ru.md`](paper/part39_self_folding_monostring_ru.md)):** "
        r"Zero-background-coordinate emergent-space campaign (`scripts/part39/`, `figures/part39/`, Core i5 Numba PT + Christen–Fox exact quantum PT + `69.4M`-move Kaggle Dual-T4 GPU sweep up to 2D $N=100$ and true bulk 3D $N=216=6^3$, $p_0=4$). "
        r"Balanced MH verifies the exact tension balance law ($k=0$ at $T_0>1$, EPR dimers $k=1, \mathrm{CHSH}=2\sqrt{2}$ at $0.30<T_0<1$, $k^*(T_0)\approx(0.45/T_0)^2$). "
        r"Exposes **Artifact #34** (naive cycle blow-up, non-convexity fragmentation $0.082<0.099$, and blind-gluing 5-cycle glass `err2=30–36, r_ent=0.32`). "
        r"Adding $U(1)$ bipartiteness (`A(+) <-> B(-)` from $1\to 2$ division) + dual monogamy (valence + flat faces $p_e\to p_0$) reproducibly self-crystallizes 2D space (`8/8` seeds: `62–63/64` plaquettes, $D=8$, $d_s=2.43\text{--}2.45$ = `99.8%` of torus, $c_{\mathrm{eff}}=2.81$, $r_{\mathrm{ent}}$ up to `0.61`, `ER=EPR` boost `$1.97\times 10^{15}\times$`, $1\to 2$ Bell survival `CHSH=2.770`), scales to 2D $N=100$ (`91/100` plaquettes, $d_s=2.48$) and bulk 3D $N=216=6^3$ (`err2: 6622 -> 630`, `589/648` 3D faces, `41.2%` flat bonds `$69\times$`, $d_s=3.83$ vs `3.64`, `CHSH=2.565`). "
        r"Local cooling inevitably freezes Kibble–Zurek topological loops (`10`-node closed loop at `err2=10` in 2D), establishing a universal Casimir & entanglement law across 2D ($N=64, 100$) and 3D ($N=216$): under-glued defect bonds ($p_e<p_0$) bind `+13.4%–16.7%` deeper and hold `+28.5%–36.7%` excess mutual information ($p\le 10^{-4}$), while lifting Dirac zero modes (`14 -> 2..8`) and weakly scattering free waves ($P_\infty=0.94\times$, no Jackiw–Rebbi localization)."
    )
    if "Part XXXIX" not in agents:
        anchor = r"with $64,000\times$–$5\times 10^9\times$ plaquette MI growth."
        agents = safe_replace(agents, anchor, anchor + "\n" + p39_bullet, "AGENTS.md Part XXXIX bullet")
    else:
        print("  [SKIP] Part XXXIX already in AGENTS.md")

    agents = safe_replace(
        agents,
        "- **Interactive 3D Physics Lab (`https://lebedeviv.github.io/monostring-hypothesis/`, v21.4.0 4-Adapter Agent Core):** Live 60 FPS `Float64` browser lab (`docs/index.html`, `docs/webmcp-bridge.js`,",
        "- **Interactive 3D Physics Lab & Genesis Chronicle (`https://lebedeviv.github.io/monostring-hypothesis/`, Site Shell v3 & v21.6.0+ 4-Adapter Agent Core):** Live 60 FPS `Float64` browser lab (`docs/index.html`, `docs/genesis.html`, `docs/site-shell.js`, `docs/webmcp-bridge.js`,",
        "AGENTS.md Web Lab v21.6.0+/genesis sync",
    )
    agents = safe_replace(
        agents,
        "Subspace-matched null controls & avoiding Artifacts #1–#33.",
        "Subspace-matched null controls & avoiding Artifacts #1–#34.",
        "AGENTS.md Artifacts count in Skills",
    )
    if "mosaic-theory-consistency-protocol" not in agents:
        skill_anchor = "- [`.agents/skills/popperian-falsification/SKILL.md`](.agents/skills/popperian-falsification/SKILL.md)"
        mosaic_line = "- [`.agents/skills/mosaic-theory-consistency-protocol/SKILL.md`](.agents/skills/mosaic-theory-consistency-protocol/SKILL.md) — 4-axis cross-model stability & consistency audits before promotion.\n"
        agents = safe_replace(agents, skill_anchor, mosaic_line + skill_anchor, "AGENTS.md mosaic skill link")

    with open("AGENTS.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(agents)

    # 4. Atomic ACE Delta to .agents/HARNESS_PLAYBOOK.md
    pb_path = os.path.join(".agents", "HARNESS_PLAYBOOK.md")
    print(f"[4] Applying atomic ACE delta to {pb_path}...")
    with open(pb_path, "r", encoding="utf-8") as f:
        pb = f.read()

    pb = safe_replace(pb, "(Seeded from Parts I–XXXVIII)", "(Seeded from Parts I–XXXIX)", "Playbook header span")
    pb = safe_replace(pb, "| **H-001** | `🟢 ACTIVE` | `[+12 / -0]` |", "| **H-001** | `🟢 ACTIVE` | `[+16 / -0]` |", "H-001 +4 evidence")
    pb = safe_replace(pb, "| **H-002** | `🟢 ACTIVE` | `[+9 / -0]` |", "| **H-002** | `🟢 ACTIVE` | `[+11 / -0]` |", "H-002 +2 evidence")
    pb = safe_replace(
        pb,
        "certified all 30/30 *Physica D* refs.",
        "certified all 30/30 *Physica D* journal refs (+1 Zenodo dataset = 31 total).",
        "H-007 30+1=31 clarification",
    )
    h17_row = (
        r"| **H-017** | `🟢 ACTIVE` | `[+4 / -0]` | "
        r"**Balanced Hastings proposals + exact symmetric local pivot 2/3-swaps + Christen–Fox delayed acceptance + $U(1)$ bipartiteness** for discrete emergent-space annealing (and bit-exact integer `float32` bmm on T4 for cycle sums $\le 2^{24}$ with mandatory `float64` verification). | "
        r"Solved sparse-edge MH stall, dissolved 5-cycle glass (`36 -> 10`), enabled `69.4M`-move 2D/3D Dual-T4 sweep (Part XXXIX, #34). |"
    )
    if "**H-017**" not in pb:
        h16_anchor = "| **H-016** | `⚪ EXPLORE` | `[+1 / -0]` | **Dual-AI team loop (`Architect + Cold Auditor`) + `verify_harness.py` pre-commit gate.** | Under active evaluation across `PHYSD-D-26-03547` & `COMPHY-S-26-02198` cycles. |"
        pb = safe_replace(pb, h16_anchor, h16_anchor + "\n" + h17_row, "Add H-017 row")

    retro_block = (
        "\n### Recorded Milestone Retrospective — 2026-12-25 (Part XXXIX / v21.7.0)\n"
        + BT3 + "text\n"
        + "HARNESS RETRO — 2026-12-25 (Part XXXIX: Self-Folding U(1) Monostring, v21.7.0):\n"
        + "1. Worked: H-001 caught sparse-MH stall, predicted non-convexity (0.082<0.099) & Casimir defect well (p<=1e-4); "
        + "H-002 matched N=64/100/216 controls; U(1) bipartiteness + symmetric local pivot 2/3-swaps + Christen-Fox (100x) -> [+4 H-001, +2 H-002, add H-017].\n"
        + "2. Friction: Naive uniform toggle stalled at T0=1.2; blind gluing froze in 5-cycle glass; Numba int(uint64)+int64->float64 pitfall -> logged in H-017 & Artifact #34.\n"
        + "3. Mechanical gate promotion: Extended verify_harness.py Check 5 & Check 7 to guard scripts/part39/ & paper/part39_self_folding_monostring_ru.md.\n"
        + "4. Context-Rot Check: AGENTS.md remains concise; synced v21.6.0+ Web Lab/genesis.html & mosaic skill link.\n"
        + "5. Human Ratification (Igor): Approved via Part XXXIX Dual-T4 completion.\n"
        + BT3 + "\n"
    )
    if "2026-12-25 (Part XXXIX" not in pb:
        pb = pb.rstrip() + "\n" + retro_block
        print("  [OK]   Appended Part XXXIX Milestone Retrospective to HARNESS_PLAYBOOK.md")
    else:
        print("  [SKIP] Part XXXIX Retrospective already recorded")

    with open(pb_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(pb)

    # 5. Append Artifact #34 to paper/ARTIFACTS_CATALOG.md
    cat_path = os.path.join("paper", "ARTIFACTS_CATALOG.md")
    print(f"[5] Updating {cat_path}...")
    if os.path.isfile(cat_path):
        with open(cat_path, "r", encoding="utf-8") as f:
            cat = f.read()
        if "Artifact #34" not in cat and "#34" not in cat:
            cat = cat.rstrip() + "\n" + ARTIFACT_34_MD.strip() + "\n"
            with open(cat_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(cat)
            print("  [OK]   Appended Artifact #34 to paper/ARTIFACTS_CATALOG.md")
        else:
            print("  [SKIP] Artifact #34 already present in paper/ARTIFACTS_CATALOG.md")
    else:
        print(f"  [WARN] {cat_path} not found — skipped")

    # 6. Extend verify_harness.py to guard Part XXXIX (Check 5 & Check 7)
    vh_path = os.path.join("scripts", "common", "verify_harness.py")
    print(f"[6] Extending {vh_path} to cover Part XXXIX...")
    if os.path.isfile(vh_path):
        with open(vh_path, "r", encoding="utf-8") as f:
            vh = f.read()
        vh = safe_replace(
            vh,
            '        (os.path.join("paper", "preprints", "README.md"), os.path.join("paper", "preprints")),',
            '        (os.path.join("paper", "preprints", "README.md"), os.path.join("paper", "preprints")),\n'
            '        (os.path.join("paper", "part39_self_folding_monostring_ru.md"), "paper"),',
            "verify_harness Check 5 (part39 report links)",
        )
        vh = safe_replace(
            vh,
            '    for pat in ("scripts/part35/*.py", "scripts/part36/*.py", "scripts/part37/*.py", "scripts/part38/*.py", "scripts/common/*.py"):',
            '    for pat in ("scripts/part35/*.py", "scripts/part36/*.py", "scripts/part37/*.py", "scripts/part38/*.py", "scripts/part39/*.py", "scripts/common/*.py"):',
            "verify_harness Check 7 (scripts/part39/*.py)",
        )
        vh = safe_replace(
            vh,
            '    print("\\n[7/8] Modern Python/Matplotlib Trap Gate (scripts/part35..38 & scripts/common)")',
            '    print("\\n[7/8] Modern Python/Matplotlib Trap Gate (scripts/part35..39 & scripts/common)")',
            "verify_harness Check 7 banner",
        )
        with open(vh_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(vh)

    # 7. Run mechanical harness guardian
    print("\n[7] Running mechanical harness guardian: scripts/common/verify_harness.py")
    print("-" * 84)
    proc = subprocess.run([sys.executable, vh_path], check=False)
    print("-" * 84)
    print(f"[HARNESS EXIT CODE]: {proc.returncode}")


if __name__ == "__main__":
    main()