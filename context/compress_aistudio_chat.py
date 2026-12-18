#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deep AI Studio JSON Compressor v2 (strips thoughtSignature, grounding, HTML & giant code dumps)."""
import os, re, json

INPUT_FILE = "Научный анализ монострунной гипотезы.json"  # <-- ВПИШИ ИМЯ ТВОЕГО 6.5-МБ ФАЙЛА

DROP_KEYS = {
    "thoughtSignature", "thought_signature", "grounding", "groundingMetadata",
    "groundingChunks", "groundingSupports", "urlContextMetadata",
    "inlineData", "driveDocument", "driveImage", "fileData", "searchEntryPoint"
}

def strip_heavy_keys(obj):
    if isinstance(obj, dict):
        return {k: strip_heavy_keys(v) for k, v in obj.items() if k not in DROP_KEYS}
    elif isinstance(obj, list):
        return [strip_heavy_keys(x) for x in obj]
    return obj

def shrink_text(txt):
    if not isinstance(txt, str):
        return txt
    # Вырезаем гигантские HTML-простыни, сырые PDF-дампы и длинные вставки файлов
    if len(txt) > 2000 and any(tag in txt for tag in ("<div", "<table", "<style", "<main", "==Start of PDF==")):
        head = txt[:220].split("<")[0].strip()
        return f"{head}\n[Stripped large HTML/PDF attachment ({len(txt)} chars)]"
    # Сворачиваем длинные блоки кода > 1800 символов (код уже сохранён в GitHub!)
    def _fold_code(m):
        body = m.group(0)
        return body if len(body) < 1800 else f"{body[:220]}\n... [Code/JSON block folded ({len(body)} chars) — full file in GitHub repo] ...\n```"
    txt = re.sub(r"```[\s\S]*?```", _fold_code, txt)
    if len(txt) > 5000 and "--- START OF FILE" in txt:
        return txt[:600] + f"\n... [Pasted file truncated ({len(txt)} chars) — stored in GitHub repo] ...\n" + txt[-400:]
    return txt

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    orig_mb = os.path.getsize(INPUT_FILE) / (1024 * 1024)

    # 1. Рекурсивно удаляем thoughtSignature, grounding и base64
    data = strip_heavy_keys(data)
    chunks = data.get("chunkedPrompt", {}).get("chunks", [])
    clean_chunks = []
    md_out = ["# Full Compressed Dialogue Archive (Igor & Gemini, 84 Turns)\n\n"]

    for ch in chunks:
        if ch.get("isThought", False):
            continue
        if "text" in ch:
            ch["text"] = shrink_text(ch["text"])
        if "parts" in ch and isinstance(ch["parts"], list):
            new_p = []
            for p in ch["parts"]:
                if isinstance(p, dict) and not p.get("thought", False):
                    if "text" in p:
                        p["text"] = shrink_text(p["text"])
                    new_p.append(p)
            ch["parts"] = new_p
        txt = ch.get("text", "") or "\n".join(p.get("text", "") for p in ch.get("parts", []) if isinstance(p, dict))
        if txt.strip():
            clean_chunks.append(ch)
            speaker = "IGOR" if ch.get("role") == "user" else "GEMINI"
            md_out.append(f"## {speaker}\n\n{txt.strip()}\n\n---\n\n")

    data["chunkedPrompt"]["chunks"] = clean_chunks
    with open("compressed_chat_v2.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    with open("compressed_dialogue_v2.md", "w", encoding="utf-8") as f:
        f.writelines(md_out)

    new_mb = os.path.getsize("compressed_chat_v2.json") / (1024 * 1024)
    print(f"Compressed: {orig_mb:.2f} MB -> {new_mb:.2f} MB ({orig_mb/max(1e-6,new_mb):.1f}x reduction!) | Chunks: {len(chunks)} -> {len(clean_chunks)}")

if __name__ == "__main__":
    main()