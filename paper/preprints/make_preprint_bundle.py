import zipfile
from pathlib import Path

SRC_TEX = Path("paper1_phi4_dsg_physicad_clean.tex")
OUT_TEX = Path("main.tex")
ZIP_NAME = Path("Lebedev_2026_Phi4_DSG_Preprint_Source.zip")

tex = SRC_TEX.read_text(encoding="utf-8")

# 1. Убираем упоминание Physica D и дефолтную подпись "Preprint submitted to Elsevier"
neutral_footer = (
    r"\makeatletter" "\n"
    r"\def\ps@pprintTitle{%" "\n"
    r"  \let\@oddhead\@empty" "\n"
    r"  \let\@evenhead\@empty" "\n"
    r"  \def\@oddfoot{\footnotesize\itshape Preprint\hfill December 2026}%" "\n"
    r"  \let\@evenfoot\@oddfoot}" "\n"
    r"\makeatother"
)
tex = tex.replace(r"\journal{Physica D: Nonlinear Phenomena}", neutral_footer)

# 2. Приводим заголовок Conflicts of Interest к формату Preprints.org (подходит и для arXiv)
tex = tex.replace(
    "\\section*{Declaration of competing interest}\n"
    "The author declares that he has no known competing financial interests or personal "
    "relationships that could have appeared to influence the work reported in this paper.",
    "\\section*{Conflicts of Interest}\nThe author declares no conflicts of interest.",
)

OUT_TEX.write_text(tex, encoding="utf-8")
print(f"[OK] Создан нейтральный исходник без имён журналов/издательств: {OUT_TEX}")

# 3. Упаковываем main.tex + fig1.pdf..fig5.pdf в единый ZIP для Preprints.org и arXiv.org
missing_figs = []
with zipfile.ZipFile(ZIP_NAME, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(OUT_TEX, arcname="main.tex")
    for i in range(1, 6):
        fig = Path(f"fig{i}.pdf")
        if fig.exists():
            zf.write(fig, arcname=fig.name)
        else:
            missing_figs.append(fig.name)

if missing_figs:
    print(f"[!] ВНИМАНИЕ: в текущей папке не найдены рисунки: {missing_figs}")
else:
    print(f"[DONE] Готов архив для Preprints.org и arXiv.org: {ZIP_NAME}")
