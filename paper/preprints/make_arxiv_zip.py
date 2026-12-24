import zipfile
from pathlib import Path

SRC_TEX = Path("paper1_phi4_dsg_physicad_clean.tex")
OUT_TEX = Path("main.tex")
ZIP_NAME = Path("arxiv_submission_phi4_dsg.zip")

tex = SRC_TEX.read_text(encoding="utf-8")

# 1. Ставим флаг \pdfoutput=1 в первой строке (требование AutoTeX arXiv для PDF-графиков)
if r"\pdfoutput=1" not in tex:
    tex = "\\pdfoutput=1\n" + tex

# 2. Заменяем журнальный колонтитул Physica D на чистый колонтитул препринта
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

OUT_TEX.write_text(tex, encoding="utf-8")

with zipfile.ZipFile(ZIP_NAME, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(OUT_TEX, arcname="main.tex")
    for i in range(1, 6):
        zf.write(Path(f"fig{i}.pdf"), arcname=f"fig{i}.pdf")

print(f"[DONE] Архив для arXiv готов: {ZIP_NAME}")
