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
| *Backlog* | `Parts XXV–XXXVIII` (`v20–v21.6`) | Закрытие $E_6$/FRW, MERA/Page–Wootters, Сито, $\text{QED}_2$/Дирак–Юкава/$\text{QED}_3$, $\phi^4$/DSG 2-DOF | Теоремы 12–21; Артефакты #21–#33 | 2-DOF закон уширения $\phi^4$; $1.64\text{M}$-D КТП и $1.95\text{M}$-D $\text{QED}_3$; 5-слойный харнес | *Ожидает снятия протокола* |
| **24–25 дек. 2026** | **Parts XXXIX–XL** (`v21.7.0 → v21.8.0`) | Самосклеивающаяся $U(1)$-моноструна, квантование размерности (Lean 4), Ван-Ховский выбор $d=3$ и скейлинг Киббла–Зурека | **Теоремы 22–23; Артефакты #34–#35; Lean 4 (5-я секция)** | Баланс $k^*(T_0)$; $U(1)$-кристаллизация 2D ($N=36..144$) и объёмного 3D ($N=216=6^3$); 0-параметрический Казимир (`+0.0541`); КЗ-скейлинг ($R^2=0.997$ 2D, $0.995$ 3D); точные `E=0` скрученные торы (`CHSH=2.8284`) | [`log_part39_40_self_folding_space.md`](log_part39_40_self_folding_space.md) |
