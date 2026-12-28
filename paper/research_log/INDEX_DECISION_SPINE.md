# Master Index — Scientific Decision & Provenance Spine (`paper/research_log/`)

> **Architecture (Two-Layer Open Lab Notebook / ADR Pattern):**
> - **Layer 0 (Private, git-ignored):** Raw chat exports live strictly outside Git in `publications/chat_archives/`.
> - **Layer 1 (This File):** Compact 2-minute executive index across all research sessions of the Monostring Hypothesis project.
> - **Layer 2 (`log_*.md` files in this folder):** Unabridged, strictly sanitized deep provenance records capturing human intuitions, by-hand `H-001` bounds, rejected alternatives (*Negative Provenance*), caught artifacts, and verified numerical/formal results.
>
> **How to add a new session log:** Use the standardized prompt in [`.agents/skills/scientific-decision-log/PROMPT_TEMPLATE.md`](../../.agents/skills/scientific-decision-log/PROMPT_TEMPLATE.md) (governed by [`.agents/skills/scientific-decision-log/SKILL.md`](../../.agents/skills/scientific-decision-log/SKILL.md)).

---

## Session Spine Table

| Период | Parts / Версии | Главная тема | Ключевые теоремы и артефакты | Главный научный итог | Подробный лог |
|---|---|---|---|---|---|
| *Backlog* | `v0` / `Parts I–XXIV` | Классические торы, $E_6/E_8$, космология, первичные солитоны | Теоремы 1–11; Артефакты #1–#20 | 100% фальсификация классических торов; Вейлевская инволюция; выделение DSG-солитонов | *Ожидает снятия протокола* |
| **Дек. 2026 (Сессия 1)** | **Parts XXV–XXXV** (`v19.0.0 → v21.0.0`) | Закрытие $E_6$/FRW/CRT, 2D-вихри, MERA/Page–Wootters, Сито Борна, $\text{QED}_2$, Lean 4 и 55k GPU-аудит DSG | **Теоремы 12–18; Артефакты #21–#29; Lean 4 (4 секции)** | 100% закрытие классических торов и космологии ($p=1.00, w\to 0$); самосборка $\text{AdS}_2$ ($r_{\text{RT}}=0.9956$); Борн без RNG ($r=0.999996$); разрыв струны $\text{QED}_2$; поимка #27–#29 на 55k GPU | [`log_part25_35_closure_solitons_mera_qed2.md`](log_part25_35_closure_solitons_mera_qed2.md) |
| **18–24 дек. 2026 (Сессия 2)** | **Parts XXXVI–XXXVIII** (`v21.1.0 → v21.6.0`) | Дирак–Юкава (`1.64M-D`), $(2+1)$D $\text{QED}_3$ (`1.95M-D`), 2-DOF закон $\phi^4$/DSG, 3D WebMCP/Genesis и 5-слойный ACE-харнес | **Теоремы 19–21; Артефакты #30–#33; `H-001`–`H-016`** | $U(1)$-MERA `99.984%`; 2D-линии Фарадея `61.88%` & фотоны `390k-D`; поимка #32–#33; 2-DOF закон $\sqrt{2}$ (`8/8` релятив. абляция); WebMCP v3 + `verify_harness` `8/8` | [`log_part36_38_qft_phi4_webmcp_harness.md`](log_part36_38_qft_phi4_webmcp_harness.md) |
| **24–25 дек. 2026** | **Parts XXXIX–XL** (`v21.7.0 → v21.8.0`) | Самосклеивающаяся $U(1)$-моноструна, квантование размерности (Lean 4), Ван-Ховский выбор $d=3$ и скейлинг Киббла–Зурека | **Теоремы 22–23; Артефакты #34–#35; Lean 4 (5-я секция)** | Баланс $k^*(T_0)$; $U(1)$-кристаллизация 2D ($N=36..144$) и объёмного 3D ($N=216=6^3$); 0-параметрический Казимир (`+0.0541`); КЗ-скейлинг ($R^2=0.997$ 2D, $0.995$ 3D); точные `E=0` скрученные торы (`CHSH=2.8284`) | [`log_part39_40_self_folding_space.md`](log_part39_40_self_folding_space.md) |
| **26–27 дек. 2026 (Сессия 3)** | **Part XLI** (`v21.9.0`) | *Experimentum Crucis* $\phi^4$ vs $\phi^6$: нижняя коллективная мода полости $\omega_1$, УФ-прозрачность и сила $F=\frac{1}{2}(m_1-m_0)T$ | **Теорема 24; Артефакт #36; `H-019`** | Одна нижняя мода $\omega_1$ даёт `81%` падения полной бани (`71.9%->49.0%` vs `43.8%`), верхние 5 мод полости прозрачны (`p=0.405`), плато по $x_0=8\to 12$; $a=2T$ подтверждено до `99.2%` (`55 σ`) vs `0` в $\phi^4$ | [`log_part41_phi6_cavity_and_entropic_force.md`](log_part41_phi6_cavity_and_entropic_force.md) |
| **28 дек. 2026 (Сессия 3)** | **Part XLII** (`v21.10.0`) | $\pi$-потоковые дираковские фермионы Либа на самосклеивающемся пространстве ($\mathbb{Z}_2$-фазы склеек) | **Теорема 25; `H-020`** | $\pi$-поток открывает полную лестницу `1D->2D->3D->4D` (`+18–22%` Либ); голое $E_{\mathrm{vac}}[J]$ (`ks=0`!) само собирает `64` $\pi$-плакетки (`D=8, ds=2.40, r_ent=0.804`); переворот Казимира (`+16.7% -> -12.2%`, $p=10^{-4}$) даёт $\Delta E_1 > 0$ и `3.5×` притяжение | [`log_part42_pi_flux_dirac_space.md`](log_part42_pi_flux_dirac_space.md) |
