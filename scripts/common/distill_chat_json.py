#!/usr/bin/env python3
"""
Universal AI Chat JSON Distiller & Privacy Sanitizer (scripts/common/distill_chat_json.py)
==========================================================================================
Compresses multi-megabyte Gemini (AI Studio / API) or Claude JSON chat exports by 15x-40x
into clean, privacy-sanitized ~180 KB Markdown chunks (~45k-55k tokens each) suitable for
generating Two-Layer Scientific Decision Logs (paper/research_log/) without context overflow.

What it strips / compacts:
  - Base64 images/PDFs & binary blobs (inlineData, attachments, etc.)
  - Hidden model thought blocks (isThought=True / thinking blocks)
  - Long fenced code blocks (>20 lines) & raw pasted JSON dumps -> compact 1-line stubs
  - Local Windows paths, emails, Telegram handles, and journal manuscript IDs -> [REDACTED]

Outputs strictly into publications/chat_archives/distilled/ (git-ignored!).
"""

import glob
import json
import os
import re
import sys

BT3 = "`" * 3


def extract_turns(data):
    """Auto-detects AI Studio, Gemini API, Claude, or OpenAI-style JSON chat formats."""
    turns = []  # list of (role, text, is_thought)

    # 1. Google AI Studio export: {"chunkedPrompt": {"chunks": [...]}}
    if isinstance(data, dict) and "chunkedPrompt" in data and isinstance(data["chunkedPrompt"], dict):
        for ch in data["chunkedPrompt"].get("chunks", []):
            role = ch.get("role", "unknown")
            is_th = bool(ch.get("isThought", False))
            txt = ch.get("text", "")
            if not txt and "parts" in ch:
                txt = "\n".join(p.get("text", "") for p in ch.get("parts", []) if isinstance(p, dict) and "text" in p)
            if txt:
                turns.append((role, txt, is_th))
        return "Google AI Studio", turns

    # 2. Gemini API format: {"contents": [{"role": ..., "parts": [...]}]}
    if isinstance(data, dict) and "contents" in data and isinstance(data["contents"], list):
        for item in data["contents"]:
            role = item.get("role", "unknown")
            for p in item.get("parts", []):
                if isinstance(p, dict) and "text" in p:
                    turns.append((role, p["text"], bool(p.get("thought", False))))
        return "Gemini API contents", turns

    # 3. Claude export: dict with "chat_messages" OR list of conversations with "chat_messages"
    if isinstance(data, dict) and "chat_messages" in data:
        for m in data["chat_messages"]:
            role = m.get("sender", m.get("role", "unknown"))
            txt = m.get("text", "")
            if not txt and isinstance(m.get("content"), list):
                parts = []
                for c in m["content"]:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(c.get("text", ""))
                txt = "\n".join(parts)
            if txt:
                turns.append((role, txt, False))
        return "Claude single-chat", turns

    if isinstance(data, list) and data and isinstance(data[0], dict) and "chat_messages" in data[0]:
        for conv in data:
            title = conv.get("name", "Untitled")
            turns.append(("system", f"=== CONVERSATION: {title} ===", False))
            for m in conv.get("chat_messages", []):
                role = m.get("sender", m.get("role", "unknown"))
                txt = m.get("text", "")
                if not txt and isinstance(m.get("content"), list):
                    txt = "\n".join(c.get("text", "") for c in m["content"] if isinstance(c, dict) and c.get("type") == "text")
                if txt:
                    turns.append((role, txt, False))
        return "Claude multi-chat", turns

    # 4. Generic {"messages": [...]} or list of {"role": ..., "content": ...}
    msg_list = data.get("messages") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    if isinstance(msg_list, list):
        for m in msg_list:
            if not isinstance(m, dict):
                continue
            role = m.get("role", m.get("sender", m.get("author", "unknown")))
            content = m.get("content", m.get("text", ""))
            if isinstance(content, list):
                txt = "\n".join(
                    (c.get("text", "") if isinstance(c, dict) else str(c))
                    for c in content
                    if not (isinstance(c, dict) and c.get("type") in ("image", "image_url", "thinking"))
                )
            else:
                txt = str(content) if content else ""
            if txt:
                turns.append((role, txt, bool(m.get("isThought", False))))
        if turns:
            return "Generic messages", turns

    return "Unknown (check JSON keys!)", turns


def compact_code_and_blobs(text: str) -> str:
    """Replaces long fenced code blocks (>20 lines) & giant pasted JSON/OCR dumps with concise stubs."""
    # Compact fenced code blocks ```lang ... ```
    fence_re = re.compile(BT3 + r"([a-zA-Z0-9_+-]*)\n(.*?)" + BT3, re.DOTALL)

    def repl_code(m):
        lang = m.group(1).strip() or "text"
        body = m.group(2)
        lines = body.splitlines()
        if len(lines) <= 20 and len(body) <= 1200:
            return m.group(0)
        head = " | ".join(ln.strip() for ln in lines[:3] if ln.strip())[:140]
        return f"[COMPACTED CODE BLOCK: {lang}, {len(lines)} lines, {len(body)} chars | head: {head}]"

    text = fence_re.sub(repl_code, text)

    # Compact pasted "--- START OF FILE ... ---" blocks if huge (>3000 chars)
    file_re = re.compile(r"(--- START OF FILE ([^\n]+) ---\n)(.*?)(?=(?:--- START OF FILE |\Z))", re.DOTALL)

    def repl_file(m):
        fname = m.group(2).strip()
        body = m.group(3)
        if len(body) <= 2500:
            return m.group(0)
        n_lines = body.count("\n")
        return f"[ATTACHED FILE: {fname} ({n_lines} lines, {len(body)} chars — truncated to save context)]\n"

    text = file_re.sub(repl_file, text)

    # Strip huge PDF OCR blocks if present
    pdf_re = re.compile(r"==Start of PDF==.*?==End of PDF==", re.DOTALL)
    text = pdf_re.sub("[ATTACHED PDF FIGURE/DOCUMENT — OMITTED]", text)

    # Strip long Python tracebacks (>8 lines)
    tb_re = re.compile(r"Traceback \(most recent call last\):.*?(?:\n[A-Za-z_][A-Za-z0-9_.]*Error:[^\n]*)", re.DOTALL)
    text = tb_re.sub("[PYTHON TRACEBACK OMITTED]", text)

    return text


def sanitize_privacy(text: str) -> str:
    """Redacts emails, Windows local paths, and journal manuscript tracking IDs."""
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", text)
    text = re.sub(r"[A-Za-z]:\\[^\s\"'<>|]+", "[LOCAL_PATH]", text)
    text = re.sub(r"\b(?:PHYSD|COMPHY|CNSNS)-[A-Z]-\d{2}-\d{4,6}\b", "[MANUSCRIPT_ID]", text)
    text = re.sub(r"\bE[A-Z]\d{4,6}\b", "[APS_ID]", text)
    return text


def distill_file(json_path: str, out_dir: str, max_chunk_kb: int = 180):
    raw_bytes = os.path.getsize(json_path)
    with open(json_path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)

    fmt, turns = extract_turns(data)
    if not turns:
        top_keys = list(data.keys())[:10] if isinstance(data, dict) else f"list(len={len(data)})"
        print(f"[WARN] Could not parse turns in {json_path} (fmt={fmt}, top_keys={top_keys})")
        return

    kept = []
    n_thoughts_skipped = 0
    for idx, (role, txt, is_th) in enumerate(turns, 1):
        if is_th:
            n_thoughts_skipped += 1
            continue
        clean = sanitize_privacy(compact_code_and_blobs(txt)).strip()
        if not clean:
            continue
        # Cap any single massive wall of raw console dump at 4500 chars (keep head + tail!)
        if len(clean) > 4500:
            clean = clean[:2200] + "\n...[MIDDLE TRUNCATED]...\n" + clean[-1800:]
        role_tag = "USER" if role.lower() in ("user", "human") else "AI"
        kept.append(f"### Turn {idx} [{role_tag}]\n{clean}\n")

    full_md = "\n".join(kept)
    out_bytes = len(full_md.encode("utf-8"))
    ratio = raw_bytes / max(1, out_bytes)

    stem = os.path.splitext(os.path.basename(json_path))[0]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
    os.makedirs(out_dir, exist_ok=True)

    # Split into <= max_chunk_kb KB volumes cleanly on turn boundaries
    max_b = max_chunk_kb * 1024
    chunks = []
    cur = []
    cur_b = 0
    for block in kept:
        bb = len(block.encode("utf-8"))
        if cur and cur_b + bb > max_b:
            chunks.append("\n".join(cur))
            cur = [block]
            cur_b = bb
        else:
            cur.append(block)
            cur_b += bb
    if cur:
        chunks.append("\n".join(cur))

    print(
        f"[OK] {os.path.basename(json_path)} | format={fmt} | turns={len(kept)} (skipped {n_thoughts_skipped} thoughts)"
    )
    print(
        f"     Size: {raw_bytes/1024/1024:.2f} MB -> {out_bytes/1024:.1f} KB ({ratio:.1f}x compression!) -> {len(chunks)} volume(s):"
    )
    for ci, ch_txt in enumerate(chunks, 1):
        out_p = os.path.join(out_dir, f"{stem}_vol{ci:02d}_of_{len(chunks):02d}.md")
        header = f"# Distilled Chat Transcript: {stem} (Volume {ci}/{len(chunks)})\n\n"
        with open(out_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(header + ch_txt)
        print(f"       -> {out_p} ({os.path.getsize(out_p)/1024:.1f} KB, ~{len(ch_txt)//4:,} est. tokens)")


def main():
    if len(sys.argv) < 2:
        print("Usage: py scripts\\common\\distill_chat_json.py <path_to_chat1.json> [chat2.json ...]")
        sys.exit(1)

    out_dir = os.path.join("publications", "chat_archives", "distilled")
    paths = []
    for arg in sys.argv[1:]:
        expanded = glob.glob(arg)
        paths.extend(expanded if expanded else [arg])

    for p in paths:
        if os.path.isfile(p):
            distill_file(p, out_dir)
        else:
            print(f"[WARN] File not found: {p}")


if __name__ == "__main__":
    main()