#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Deterministic Mechanical Harness Verifier (scripts/common/verify_harness.py)
============================================================================
"Don't make the LLM do the linter's job."
Runs 8 fast, deterministic, zero-dependency checks (~1 second) from repo ROOT:
  1. Privacy Gate: publications/ is strictly git-ignored.
  2. Agent Skills Gate: All .agents/skills/*/SKILL.md are UTF-8 LF with valid YAML.
  3. Web Agent Manifest Gate: docs/agent-tools.json + exact byte-for-byte SHA-256
     in docs/.well-known/agent-skills/index.json vs. monostring-web-lab/SKILL.md.
  4. JS Syntax Gate: node --check (or bracket balance) on docs/webmcp-bridge.js & docs/site-shell.js.
  5. Case-Sensitive Link & DOI Gate: Scans README.md, paper/preprints/README.md,
     AGENTS.md for truncated ](https://doi.org) and exact Linux/GitHub file case.
  6. LaTeX Preprint Gate: Scans paper/preprints/*.tex for leaked ** and uncited \bibitem.
  7. Modern Python/Matplotlib Trap Gate: Scans scripts/part35..38 for \implies, \square, \Box.
  8. Core Harness Files Gate: Verifies .agents/HARNESS_PLAYBOOK.md, docs/HARNESS_ARCHITECTURE.md,
     paper/ARTIFACTS_CATALOG.md, and formal/MonostringTheorems.lean.

Usage (from repository root):
    py scripts\common\verify_harness.py
"""

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

FAILS = []
WARNS = []


def ok(msg):
    print(f"  [PASS] {msg}")


def warn(msg):
    WARNS.append(msg)
    print(f"  [WARN] {msg}")


def fail(msg):
    FAILS.append(msg)
    print(f"  [FAIL] {msg}")


def read_utf8_strict(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8"), raw
    except UnicodeDecodeError as exc:
        fail(f"Non-UTF-8 encoding in {path}: {exc}")
        return raw.decode("cp1251", errors="replace"), raw


def exact_case_exists(rel_path):
    """Linux-exact case-sensitive path check on Windows (works even before git add!)."""
    norm = os.path.normpath(rel_path).replace("\\", "/")
    if norm.startswith("..") or os.path.isabs(norm):
        return False
    cur = "."
    for part in norm.split("/"):
        if part in ("", "."):
            continue
        if not os.path.isdir(cur):
            return False
        if part not in os.listdir(cur):
            return False
        cur = os.path.join(cur, part)
    return os.path.exists(cur)


def check_1_privacy():
    print("\n[1/8] Privacy Gate (.gitignore for publications/)")
    r = subprocess.run(["git", "check-ignore", "-q", "publications/pre_submission/cover_letter_pre.txt"])
    if r.returncode == 0:
        ok("publications/ is strictly git-ignored (zero private correspondence leaks).")
    else:
        fail("publications/ is NOT git-ignored! Check .gitignore immediately.")


def check_2_skills():
    print("\n[2/8] Agent Skills Gate (.agents/skills/*/SKILL.md)")
    sroot = os.path.join(".agents", "skills")
    if not os.path.isdir(sroot):
        fail(".agents/skills/ directory missing!")
        return
    names = sorted(d for d in os.listdir(sroot) if os.path.isdir(os.path.join(sroot, d)))
    if not names:
        fail("No skills found in .agents/skills/!")
        return
    bad = 0
    for sk in names:
        p = os.path.join(sroot, sk, "SKILL.md")
        if not os.path.exists(p):
            fail(f"Missing SKILL.md inside {sk}")
            bad += 1
            continue
        txt, raw = read_utf8_strict(p)
        if b"\r\n" in raw:
            warn(f"CRLF line endings in {p} (prefer LF).")
        if not (txt.lstrip("\ufeff").replace("\r\n", "\n").startswith("---\n") and "name:" in txt[:400] and "description:" in txt[:900]):
            fail(f"Invalid YAML frontmatter in {p}")
            bad += 1
    if bad == 0:
        ok(f"All {len(names)} Agent Skills valid UTF-8 with YAML frontmatter: {names}")


def check_3_web_manifests():
    print("\n[3/8] WebMCP & agentskills.io Cryptographic SHA-256 Gate")
    at_p = os.path.join("docs", "agent-tools.json")
    mf_p = os.path.join("docs", ".well-known", "agent-skills", "index.json")
    sk_docs = os.path.join("docs", ".well-known", "agent-skills", "monostring-web-lab", "SKILL.md")
    sk_repo = os.path.join(".agents", "skills", "monostring-web-lab", "SKILL.md")
    nj_p = os.path.join("docs", ".nojekyll")

    if not os.path.exists(nj_p):
        fail("docs/.nojekyll missing (GitHub Pages will drop .well-known/ without it!)")
    else:
        ok("docs/.nojekyll present.")

    try:
        at = json.loads(read_utf8_strict(at_p)[0])
        ok(f"docs/agent-tools.json valid JSON ({len(at.get('tools', []))} tools, v{at.get('version')}).")
    except Exception as exc:
        fail(f"docs/agent-tools.json invalid: {exc}")

    try:
        mf = json.loads(read_utf8_strict(mf_p)[0])
        b_docs = open(sk_docs, "rb").read()
        b_repo = open(sk_repo, "rb").read()
        if b_docs != b_repo:
            fail("docs/.well-known/.../SKILL.md and .agents/skills/monostring-web-lab/SKILL.md diverged! Run sync_web_agent_skills.py.")
        actual = "sha256:" + hashlib.sha256(b_docs).hexdigest()
        expected = mf["skills"][0]["digest"]
        if actual != expected:
            fail(f"SHA-256 mismatch in index.json! Expected {expected}, actual {actual}")
        else:
            ok(f"agentskills.io SHA-256 verified byte-for-byte ({actual[:24]}...).")
    except Exception as exc:
        fail(f"agentskills.io manifest check error: {exc}")


def check_4_js_syntax():
    print("\n[4/8] JavaScript Syntax Gate (docs/webmcp-bridge.js & docs/site-shell.js)")
    has_node = bool(shutil.which("node"))
    for fjs in ("docs/webmcp-bridge.js", "docs/site-shell.js"):
        if not os.path.exists(fjs):
            fail(f"Missing JS file: {fjs}")
            continue
        txt, _ = read_utf8_strict(fjs)
        if not (txt.count("{") == txt.count("}") and txt.count("[") == txt.count("]") and txt.count("(") == txt.count(")")):
            fail(f"Unbalanced brackets in {fjs}")
            continue
        if has_node:
            r = subprocess.run(["node", "--check", fjs], capture_output=True, text=True)
            if r.returncode != 0:
                fail(f"node --check failed for {fjs}: {r.stderr.strip()}")
            else:
                ok(f"node --check {fjs} -> 0 syntax errors.")
        else:
            ok(f"{fjs} bracket balance passed (node not installed).")


def check_5_links_and_dois():
    print("\n[5/8] Case-Sensitive GitHub Link & Complete-DOI Gate")
    try:
        git_files = set(subprocess.check_output(["git", "ls-files"], text=True).splitlines())
    except Exception:
        git_files = set()

    targets = [
        ("README.md", ""),
        ("AGENTS.md", ""),
        (os.path.join("paper", "preprints", "README.md"), os.path.join("paper", "preprints")),
        (os.path.join("paper", "part39_self_folding_monostring_ru.md"), "paper"),
        (os.path.join("paper", "part40_quantized_dimensions_kz_casimir_ru.md"), "paper"),
        (os.path.join("paper", "part41_phi6_cavity_modes_and_entropic_force_ru.md"), "paper"),
        (os.path.join("paper", "part42_pi_flux_dirac_emergent_space_ru.md"), "paper"),
        (os.path.join("paper", "part43_u1_gauge_induced_qed3_ru.md"), "paper"),
        (os.path.join("paper", "part44_nonabelian_su2_yang_mills_and_spectral_nogo_ru.md"), "paper"),
        (os.path.join("paper", "research_log", "INDEX_DECISION_SPINE.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part25_35_closure_solitons_mera_qed2.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part36_38_qft_phi4_webmcp_harness.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part39_40_self_folding_space.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part41_phi6_cavity_and_entropic_force.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part42_pi_flux_dirac_space.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part43_u1_induced_qed3.md"), os.path.join("paper", "research_log")),
        (os.path.join("paper", "research_log", "log_part44_su2_yang_mills_and_nogo.md"), os.path.join("paper", "research_log")),
    ]
    for md_path, base_dir in targets:
        if not os.path.exists(md_path):
            warn(f"Skipping missing {md_path}")
            continue
        txt, _ = read_utf8_strict(md_path)
        trunc_doi = ("](" + "https://doi.org)" in txt) or ("](" + "http://doi.org)" in txt)
        if trunc_doi:
            fail(f"Truncated DOI URL ](https://doi.org) found in {md_path}!")
        links = re.findall(r"!?\[[^\]]*\]\(([^)#\s]+)", txt)
        local_checked = 0
        local_broken = 0
        for lk in links:
            if lk.startswith(("http://", "https://", "mailto:")):
                continue
            rel = os.path.normpath(os.path.join(base_dir, lk)).replace("\\", "/")
            local_checked += 1
            in_git = (rel in git_files) or any(f.startswith(rel.rstrip("/") + "/") for f in git_files)
            if not (in_git or exact_case_exists(rel)):
                fail(f"Broken or wrong-case link in {md_path}: '{lk}' -> '{rel}'")
                local_broken += 1
        if local_broken == 0 and not trunc_doi:
            ok(f"{md_path}: all {local_checked} local links valid (exact case) & 0 truncated DOIs.")


def check_6_latex_preprints():
    print("\n[6/8] LaTeX Preprint Hygiene Gate (paper/preprints/*.tex)")
    tex_files = sorted(glob.glob(os.path.join("paper", "preprints", "*.tex")))
    if not tex_files:
        warn("No .tex files found in paper/preprints/")
        return
    for tp in tex_files:
        txt, _ = read_utf8_strict(tp)
        no_comm = re.sub(r"(?<!\\)%.*", "", txt)
        body = no_comm.split(r"\begin{thebibliography}")[0]
        if "**" in body:
            fail(f"Leaked Markdown '**' in LaTeX body of {tp}!")
        bibkeys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", no_comm)
        cited_raw = re.findall(r"\\cite[a-zA-Z]*(?:\[[^\]]*\])*\{([^}]+)\}", body)
        cited = set()
        for grp in cited_raw:
            for k in grp.split(","):
                cited.add(k.strip())
        uncited = [k for k in bibkeys if k not in cited]
        if uncited:
            if "paper2_cpc" in os.path.basename(tp).lower():
                warn(f"Historical CPC draft {os.path.basename(tp)} has uncited \\bibitem (fix on revision): {uncited}")
            else:
                fail(f"Uncited \\bibitem in {tp}: {uncited}")
        else:
            ok(f"{os.path.basename(tp)}: {len(bibkeys)}/{len(bibkeys)} \\bibitem cited, 0 leaked '**'.")


def check_7_python_traps():
    print("\n[7/8] Modern Python/Matplotlib Trap Gate (scripts/part35..44 & scripts/common)")
    banned = ["\\" + "implies", "\\" + "square", "\\" + "Box"]
    scan_paths = []
    for pat in ("scripts/part35/*.py", "scripts/part36/*.py", "scripts/part37/*.py", "scripts/part38/*.py", "scripts/part39/*.py", "scripts/part40/*.py", "scripts/part41/*.py", "scripts/part42/*.py", "scripts/part43/*.py", "scripts/part44/*.py", "scripts/common/*.py"):
        scan_paths.extend(glob.glob(pat))
    issues = 0
    for sp in sorted(scan_paths):
        bn = os.path.basename(sp)
        if bn in ("verify_harness.py", "install_harness_v21_6.py"):
            continue
        txt, _ = read_utf8_strict(sp)
        for lineno, line in enumerate(txt.splitlines(), 1):
            code_part = line.split("#", 1)[0]
            for tok in banned:
                if tok in code_part and ("set_title" in code_part or "set_xlabel" in code_part or "set_ylabel" in code_part or "label=" in code_part or "suptitle" in code_part):
                    warn(f"Banned Matplotlib mathtext '{tok}' in {sp}:{lineno}")
                    issues += 1
    if issues == 0:
        ok(f"Scanned {len(scan_paths)} modern Python scripts -> 0 banned Matplotlib mathtext tokens.")


def check_8_core_harness_files():
    print("\n[8/8] Core Harness & Formal Verification Files Gate")
    required = [
        "AGENTS.md",
        ".agents/HARNESS_PLAYBOOK.md",
        "docs/HARNESS_ARCHITECTURE.md",
        "paper/ARTIFACTS_CATALOG.md",
        "formal/MonostringTheorems.lean",
    ]
    missing = [p for p in required if not exact_case_exists(p)]
    if missing:
        fail(f"Missing core harness files: {missing}")
    else:
        ok(f"All {len(required)} core harness & formal verification files present (exact case).")


def main():
    if not os.path.exists("README.md") or not os.path.exists("docs"):
        print("ERROR: Run `py scripts\\common\\verify_harness.py` strictly from the REPOSITORY ROOT!")
        sys.exit(1)

    print("=" * 78)
    print("MONOSTRING RESEARCH HARNESS — DETERMINISTIC MECHANICAL GATE (8 CHECKS)")
    print("=" * 78)
    check_1_privacy()
    check_2_skills()
    check_3_web_manifests()
    check_4_js_syntax()
    check_5_links_and_dois()
    check_6_latex_preprints()
    check_7_python_traps()
    check_8_core_harness_files()

    print("\n" + "=" * 78)
    if FAILS:
        print(f"HARNESS VERIFICATION FAILED: {len(FAILS)} error(s), {len(WARNS)} warning(s).")
        sys.exit(1)
    print(f"ALL 8 HARNESS CHECKS PASSED! (0 errors, {len(WARNS)} advisory warning(s))")
    print("=" * 78)


if __name__ == "__main__":
    main()
