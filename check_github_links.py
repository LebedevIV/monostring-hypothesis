# Сохрани как check_github_links.py в корень, запусти `py check_github_links.py && del check_github_links.py`
import os, re, subprocess

git_files = set(subprocess.check_output(["git", "ls-files"], text=True).splitlines())

print("=== 1. Exact Git index names in paper/preprints/ & figures/part35/ ===")
for p in sorted(git_files):
    if p.startswith(("paper/preprints/", "figures/part35/")):
        print("  ", p)

print("\n=== 2. Case-sensitive GitHub link check (README.md & paper/preprints/README.md) ===")
def check_md(md_path, base_dir=""):
    txt = open(md_path, "r", encoding="utf-8").read()
    links = re.findall(r"!?\[[^\]]*\]\(([^)#]+)", txt)
    broken = []
    for lk in links:
        if lk.startswith(("http://", "https://", "mailto:")):
            continue
        rel = os.path.normpath(os.path.join(base_dir, lk)).replace("\\", "/")
        if rel not in git_files and not any(f.startswith(rel.rstrip("/") + "/") for f in git_files):
            broken.append((lk, rel))
    if broken:
        print(f"  [BROKEN on GitHub] {md_path}:")
        for lk, rel in broken:
            print(f"     link='{lk}' -> '{rel}' NOT in git ls-files (exact case)!")
    else:
        print(f"  [PASS] {md_path}: all {len([l for l in links if not l.startswith('http')])} local links match GitHub exact case!")

check_md("README.md", "")
check_md("paper/preprints/README.md", "paper/preprints")