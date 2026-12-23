#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Unified Sticky Chrome + Docked Resizable Right Panel Installer (Site Shell v2)
==============================================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\upgrade_site_shell_v2.py

Implements all 4 UX refinements cleanly across docs/index.html & docs/genesis.html:
  1. Left-aligned `☰` toggle button + fixed-width `[🧪 Lab | 🎬 Genesis]` switcher
     with active page subtitle placed to the RIGHT of the buttons (zero horizontal jump!).
  2. Both top header (~46px) AND page control bar (`nav.tabs` on index.html /
     `nav.genesis-subbar` on genesis.html, ~40px) wrapped in ONE unified sticky
     `<div class="site-sticky-chrome">` with ResizeObserver-driven `--sticky-h`.
  3. Docked, collapsible, mouse-resizable right navigation panel (210-460px, persists
     open state & custom width across page switches; pushes content on desktop >=1080px,
     no forced modal backdrop/close-X workflow — toggles cleanly via `☰`!).
  4. Floating `⬆ / ⬇` scroll pill smoothly shifts left when docked panel is open.
"""

import os
import re
import shutil
import subprocess
import sys


def read_utf8(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1251")


def write_utf8(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("\r\n", "\n"))


# ============================================================================
# 1. docs/site-shell.css (v2 — Sticky Chrome + Docked Resizable Panel)
# ============================================================================

SITE_SHELL_CSS_V2 = r"""/* ==========================================================================
   Monostring Site Shell v2 — Unified Sticky Chrome, Docked Resizable Sidebar
   ========================================================================== */
:root {
  --sticky-h: 88px;
  --drawer-w: 290px;
}

body {
  transition: background 0.2s ease, color 0.2s ease, padding-right 0.22s cubic-bezier(0.22, 1, 0.36, 1);
}
body.sd-resizing { transition: none !important; user-select: none; }

@media (min-width: 1080px) {
  body.sd-open { padding-right: var(--drawer-w); }
}

/* Unified 2-row sticky top chrome (zero overlap at any viewport width!) */
.site-sticky-chrome {
  position: sticky;
  top: 0;
  z-index: 65;
  box-shadow: 0 3px 16px rgba(0, 0, 0, 0.16);
}

header.site-header {
  position: static !important;
  min-height: 46px;
  padding: 6px 16px !important;
  background: var(--header-bg) !important;
  border-bottom: 1px solid var(--border) !important;
  display: flex !important;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 6px 10px;
  box-shadow: none !important;
}

.sh-left {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
  min-width: 0;
}

.sh-brand {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  text-decoration: none;
  color: var(--heading);
  font-weight: 700;
  font-size: 0.94rem;
  letter-spacing: 0.15px;
  white-space: nowrap;
}
.sh-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--gold, var(--orange)));
  box-shadow: 0 0 8px var(--accent);
  flex-shrink: 0;
}

.sh-page-switch {
  display: inline-flex;
  background: var(--pill-bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 2px;
  gap: 2px;
}
.sh-pg-link {
  text-decoration: none;
  color: var(--muted);
  font-size: 0.75rem;
  font-weight: 700;
  padding: 3px 10px;
  border-radius: 6px;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-pg-link:hover { color: var(--text); }
.sh-pg-link.active {
  background: linear-gradient(135deg, #0284c7, #2563eb);
  color: #ffffff !important;
  box-shadow: 0 1px 8px rgba(2, 132, 199, 0.28);
}

/* Subtitle placed strictly to the RIGHT of the switcher pills -> ZERO jump! */
.sh-context-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--accent);
  white-space: nowrap;
}
.sh-sep { color: var(--muted); font-weight: 400; }

.sh-right {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.sh-level-pill {
  display: inline-flex;
  background: var(--pill-bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 2px;
  gap: 2px;
}
.sh-level-pill .lvl-btn {
  background: transparent;
  color: var(--muted);
  border: none;
  border-radius: 6px;
  padding: 3px 9px;
  font-size: 0.73rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-level-pill .lvl-btn:hover { color: var(--text); }
.sh-level-pill .lvl-btn.active { background: linear-gradient(135deg, #0284c7, #2563eb); color: #fff; }
.sh-level-pill .lvl-btn.active[data-lvl="basic"] { background: linear-gradient(135deg, #16a34a, #059669); }
.sh-level-pill .lvl-btn.active[data-lvl="pro"] { background: linear-gradient(135deg, #7c3aed, #4f46e5); }

.sh-icon-btn {
  background: var(--panel);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 0.73rem;
  font-weight: 700;
  cursor: pointer;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-icon-btn:hover { border-color: var(--accent); color: var(--accent); }
.sh-menu-btn {
  border-color: var(--accent);
  background: rgba(2, 132, 199, 0.12);
  padding: 4px 10px;
}
.sh-menu-btn:hover, .sh-menu-btn.is-open {
  background: linear-gradient(135deg, #0284c7, #2563eb);
  color: #ffffff !important;
  border-color: #38bdf8;
}

/* Sticky Row 2: Compact Lab Tabs (index.html) & Genesis Subbar (genesis.html) */
.site-sticky-chrome nav.tabs {
  padding: 6px 16px !important;
  gap: 6px !important;
  background: var(--nav-bg, var(--panel2)) !important;
  border-bottom: 1px solid var(--border) !important;
}
.site-sticky-chrome nav.tabs .tab-btn {
  padding: 5px 11px !important;
  font-size: 0.77rem !important;
  border-radius: 7px !important;
}

.genesis-subbar {
  background: var(--panel2);
  border-bottom: 1px solid var(--border);
  padding: 6px 16px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.genesis-subbar-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.genesis-subbar-note { font-size: 0.76rem; color: var(--muted); }

.page-intro-strip {
  background: var(--panel2);
  border-bottom: 1px solid var(--border);
  padding: 6px 18px;
  font-size: 0.78rem;
  color: var(--muted);
}

/* Genesis sticky 3D cinema column tracks exact sticky chrome height automatically! */
.cinema-col { top: calc(var(--sticky-h) + 12px) !important; }
body[data-layout="article"] .cinema-col { top: calc(var(--sticky-h) + 6px) !important; }

@media (max-width: 900px) {
  header.site-header { padding: 6px 10px !important; }
  .sh-context-label { display: none; }
}

/* ==================== DOCKED RESIZABLE RIGHT SIDEBAR PANEL ==================== */
.sd-backdrop {
  position: fixed;
  inset: 0;
  top: var(--sticky-h);
  background: rgba(2, 6, 23, 0.45);
  z-index: 54;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.2s ease;
}
@media (max-width: 1079px) {
  body.sd-open .sd-backdrop { opacity: 1; pointer-events: auto; }
}

.sd-drawer {
  position: fixed;
  top: var(--sticky-h);
  right: 0;
  height: calc(100vh - var(--sticky-h));
  width: var(--drawer-w);
  max-width: 90vw;
  background: var(--panel);
  border-left: 1px solid var(--border);
  box-shadow: -4px 0 22px rgba(0, 0, 0, 0.20);
  z-index: 58;
  transform: translateX(100%);
  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
body.sd-open .sd-drawer { transform: translateX(0); }
body.sd-resizing .sd-drawer { transition: none !important; }

/* Draggable left resize grip */
.sd-resizer {
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 6px;
  cursor: ew-resize;
  z-index: 5;
  transition: background 0.15s;
}
.sd-resizer:hover, body.sd-resizing .sd-resizer {
  background: rgba(56, 189, 248, 0.45);
}

.sd-head {
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
  background: var(--panel2);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.sd-head-title { font-size: 0.85rem; font-weight: 700; color: var(--heading); }
.sd-collapse {
  background: transparent;
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 2px 7px;
  font-size: 0.78rem;
  font-weight: 700;
  cursor: pointer;
}
.sd-collapse:hover { color: var(--accent); border-color: var(--accent); }

.sd-body {
  padding: 11px 13px 24px 16px;
  overflow-y: auto;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 13px;
}
.sd-sec-title {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  color: var(--muted);
  margin-bottom: 5px;
}
.sd-list { display: flex; flex-direction: column; gap: 3px; }
.sd-link {
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 6px 9px;
  border-radius: 7px;
  text-decoration: none;
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--body-text);
  background: transparent;
  border: 1px solid transparent;
  cursor: pointer;
  text-align: left;
  width: 100%;
  transition: all 0.13s;
}
.sd-link:hover {
  background: var(--panel2);
  border-color: var(--border);
  color: var(--accent);
}
.sd-row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.sd-row-2 .sd-link { justify-content: center; background: var(--panel2); border-color: var(--border); font-weight: 600; }

/* ==================== SMART FLOATING TOP / BOTTOM PILL ==================== */
.scroll-fab {
  position: fixed;
  right: 16px;
  bottom: 18px;
  z-index: 52;
  display: flex;
  flex-direction: column;
  gap: 5px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 4px;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
  opacity: 0.90;
  transition: opacity 0.16s, right 0.22s cubic-bezier(0.22, 1, 0.36, 1);
}
@media (min-width: 1080px) {
  body.sd-open .scroll-fab { right: calc(var(--drawer-w) + 14px); }
}
body.sd-resizing .scroll-fab { transition: none !important; }
.scroll-fab:hover { opacity: 1.0; }

.sfab-btn {
  width: 34px;
  height: 31px;
  border-radius: 7px;
  border: none;
  background: var(--panel2);
  color: var(--text);
  font-size: 0.90rem;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: all 0.14s;
}
.sfab-btn:hover { background: var(--accent); color: #ffffff; }
.sfab-btn.dimmed { opacity: 0.25; pointer-events: none; }
"""


# ============================================================================
# 2. docs/site-shell.js (v2 — Docked Resizable Right Panel + ResizeObserver)
# ============================================================================

SITE_SHELL_JS_V2 = r"""/**
 * Monostring Unified Site Shell v2 (v21.4.0)
 * ==========================================
 * - Tracks exact sticky top-chrome height via ResizeObserver -> CSS --sticky-h
 * - Renders docked, collapsible, drag-resizable Right Navigation Panel
 *   (toggled by far-left `☰` button; persists open state & custom width across pages!)
 * - Renders smart floating Top/Bottom scroll pill
 * - Auto-syncs RU/EN via MutationObserver on <html lang>
 */
(function initMonostringSiteShellV2() {
  "use strict";

  const isGenesis = window.location.pathname.toLowerCase().includes("genesis")
    || Boolean(document.getElementById("storyCol"));

  function curLang() { return document.documentElement.lang === "ru" ? "ru" : "en"; }
  function curLevel() { return document.body.getAttribute("data-level") || "advanced"; }
  function buildPageHref(pageFile, extraQuery) {
    const params = new URLSearchParams();
    params.set("lang", curLang());
    params.set("level", curLevel());
    if (extraQuery) {
      for (const [k, v] of Object.entries(extraQuery)) params.set(k, String(v));
    }
    return pageFile + "?" + params.toString();
  }

  // --- 1. Live Sticky-Chrome Height Sync (--sticky-h) ---
  const stickyEl = document.querySelector(".site-sticky-chrome");
  function syncStickyHeight() {
    if (!stickyEl) return;
    document.documentElement.style.setProperty("--sticky-h", stickyEl.offsetHeight + "px");
  }
  syncStickyHeight();
  if (stickyEl && typeof ResizeObserver !== "undefined") {
    new ResizeObserver(syncStickyHeight).observe(stickyEl);
  }
  window.addEventListener("resize", syncStickyHeight, { passive: true });

  // --- 2. Build Docked Resizable Right Panel + Mobile Backdrop ---
  const backdrop = document.createElement("div");
  backdrop.className = "sd-backdrop";
  backdrop.id = "siteDrawerBackdrop";

  const drawer = document.createElement("aside");
  drawer.className = "sd-drawer";
  drawer.id = "siteDrawer";
  drawer.setAttribute("aria-label", "Site Navigation");
  drawer.innerHTML = `
    <div class="sd-resizer" id="siteDrawerResizer" title="Drag to resize panel"></div>
    <div class="sd-head">
      <span class="sd-head-title" data-en="🧭 Navigation Panel" data-ru="🧭 Панель навигации">🧭 Navigation Panel</span>
      <button class="sd-collapse" id="siteDrawerCollapse" type="button" title="Collapse panel">»</button>
    </div>
    <div class="sd-body">
      <div>
        <div class="sd-sec-title" data-en="Quick Scroll (Current Page)" data-ru="По текущей странице">Quick Scroll (Current Page)</div>
        <div class="sd-row-2">
          <button class="sd-link" id="sdScrollTop" type="button" data-en="⬆ Top" data-ru="⬆ В начало">⬆ Top</button>
          <button class="sd-link" id="sdScrollBot" type="button" data-en="⬇ Bottom" data-ru="⬇ В конец">⬇ Bottom</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="🧪 Interactive Physics Lab (5 Tabs)" data-ru="🧪 Лаборатория (5 вкладок)">🧪 Interactive Physics Lab (5 Tabs)</div>
        <div class="sd-list">
          <button class="sd-link" type="button" data-nav-lab="dsg" data-en="1. Solitons & Stochastic Resonance" data-ru="1. Солитоны и Стох. Резонанс">1. Solitons & Stochastic Resonance</button>
          <button class="sd-link" type="button" data-nav-lab="sieve" data-en="2. Resonance Sieve → Born Rule" data-ru="2. Решето с крупой → Правило Борна">2. Resonance Sieve → Born Rule</button>
          <button class="sd-link" type="button" data-nav-lab="mera" data-en="3. Emergent Spacetime (MERA)" data-ru="3. Ткань пространства (MERA)">3. Emergent Spacetime (MERA)</button>
          <button class="sd-link" type="button" data-nav-lab="qft" data-en="4. Real Electrons ↔ Boson Field" data-ru="4. Электроны Дирака ↔ Бозонное поле">4. Real Electrons ↔ Boson Field</button>
          <button class="sd-link" type="button" data-nav-lab="3d" data-en="5. 🧊 3D Interactive Showcase" data-ru="5. 🧊 3D-витрина (вращение 360°)">5. 🧊 3D Interactive Showcase</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="🎬 Genesis Storyboard (8 Acts)" data-ru="🎬 Хроника Генезиса (8 Актов)">🎬 Genesis Storyboard (8 Acts)</div>
        <div class="sd-list">
          <button class="sd-link" type="button" data-nav-act="0" data-en="🟣 Act 0 · Primordial Oscillation" data-ru="🟣 Акт 0 · Первичный осциллятор">🟣 Act 0 · Primordial Oscillation</button>
          <button class="sd-link" type="button" data-nav-act="1" data-en="🔴 Act 1 · Classical Torus T⁶ Falsified" data-ru="🔴 Акт 1 · Крах классического тора T⁶">🔴 Act 1 · Classical Torus T⁶ Falsified</button>
          <button class="sd-link" type="button" data-nav-act="2" data-en="🟡 Act 2 · Quantum MERA → AdS₂ Space" data-ru="🟡 Акт 2 · MERA → Пространство AdS₂">🟡 Act 2 · Quantum MERA → AdS₂ Space</button>
          <button class="sd-link" type="button" data-nav-act="3" data-en="🟡 Act 3 · Resonance Sieve & Bell Limit" data-ru="🟡 Акт 3 · Решето и граница Белла">🟡 Act 3 · Resonance Sieve & Bell Limit</button>
          <button class="sd-link" type="button" data-nav-act="4" data-en="🟢 Act 4 · Electrons, Higgs & 1.64M-D QFT" data-ru="🟢 Акт 4 · Электроны и 1.64M-D КТП">🟢 Act 4 · Electrons, Higgs & 1.64M-D QFT</button>
          <button class="sd-link" type="button" data-nav-act="5" data-en="🟢 Act 5 · 2D Light & 1.95M-D QED₃" data-ru="🟢 Акт 5 · Свет в 2D и 1.95M-D QED₃">🟢 Act 5 · 2D Light & 1.95M-D QED₃</button>
          <button class="sd-link" type="button" data-nav-act="6" data-en="🟢 Act 6 · Solitons & PRE 2-DOF √2 Law" data-ru="🟢 Акт 6 · Солитоны и закон √2 (PRE)">🟢 Act 6 · Solitons & PRE 2-DOF √2 Law</button>
          <button class="sd-link" type="button" data-nav-act="7" data-en="⚖️ Act 7 · Honest Knowledge Boundaries" data-ru="⚖️ Акт 7 · Границы знания">⚖️ Act 7 · Honest Knowledge Boundaries</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="📚 Papers, Data & AI Specs (v21.4.0)" data-ru="📚 Статьи, данные и ИИ-спеки (v21.4.0)">📚 Papers, Data & AI Specs (v21.4.0)</div>
        <div class="sd-list">
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis" target="_blank" data-en="💻 GitHub Repository (v21.4.0)" data-ru="💻 Репозиторий GitHub (v21.4.0)">💻 GitHub Repository (v21.4.0)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening.pdf" target="_blank" data-en="📄 Physical Review E Preprint (EN PDF)" data-ru="📄 Препринт Physical Review E (EN PDF)">📄 Physical Review E Preprint (EN PDF)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening_ru.pdf" target="_blank" data-en="📄 PRE Manuscript Russian Translation (PDF)" data-ru="📄 Перевод статьи для PRE на русский (PDF)">📄 PRE Manuscript Russian Translation (PDF)</a>
          <a class="sd-link" href="https://doi.org/10.5281/zenodo.25504694" target="_blank" data-en="📦 Standalone PRE Dataset (Zenodo 25504694)" data-ru="📦 Отдельный датасет PRE (Zenodo 25504694)">📦 Standalone PRE Dataset (Zenodo 25504694)</a>
          <a class="sd-link" href="https://doi.org/10.5281/zenodo.18890266" target="_blank" data-en="🏛️ Full Archive Concept DOI (18890266)" data-ru="🏛️ Вечный Concept DOI архива (18890266)">🏛️ Full Archive Concept DOI (18890266)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/ARTIFACTS_CATALOG.md" target="_blank" data-en="📋 Master Catalogue of 33 Artifacts" data-ru="📋 Сводный каталог 33 артефактов">📋 Master Catalogue of 33 Artifacts</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean" target="_blank" data-en="🛡️ Axiom-Free Lean 4 Proofs" data-ru="🛡️ Доказательства Lean 4 без аксиом">🛡️ Axiom-Free Lean 4 Proofs</a>
          <a class="sd-link" href="https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json" target="_blank" data-en="🤖 WebMCP Tools Schema (agent-tools.json)" data-ru="🤖 Схема инструментов ИИ (agent-tools.json)">🤖 WebMCP Tools Schema (agent-tools.json)</a>
          <a class="sd-link" href="https://lebedeviv.github.io/monostring-hypothesis/llms.txt" target="_blank" data-en="🤖 Lab Context Index (llms.txt)" data-ru="🤖 Карта сайта для ИИ (llms.txt)">🤖 Lab Context Index (llms.txt)</a>
        </div>
      </div>
    </div>
  `;

  // --- 3. Floating Top/Bottom Scroll Pill ---
  const fab = document.createElement("div");
  fab.className = "scroll-fab";
  fab.id = "siteScrollFab";
  fab.innerHTML = `
    <button class="sfab-btn dimmed" id="sfabTop" type="button" title="Back to top" aria-label="Back to top">⬆</button>
    <button class="sfab-btn" id="sfabBot" type="button" title="Jump to bottom" aria-label="Jump to bottom">⬇</button>
  `;

  document.body.appendChild(backdrop);
  document.body.appendChild(drawer);
  document.body.appendChild(fab);

  // --- 4. Docked Toggle & Drag-Resizable Width (Persisted in localStorage!) ---
  const toggleBtn = document.getElementById("siteDrawerToggle");
  const collapseBtn = document.getElementById("siteDrawerCollapse");
  const resizer = document.getElementById("siteDrawerResizer");

  let drawerW = 290;
  let drawerOpen = false;
  try {
    const sw = parseInt(localStorage.getItem("monostring_drawer_w"), 10);
    if (Number.isFinite(sw) && sw >= 210 && sw <= 480) drawerW = sw;
    if (window.innerWidth >= 1080) {
      drawerOpen = localStorage.getItem("monostring_drawer_open") === "1";
    }
  } catch (_) {}

  function applyDrawerWidth(w) {
    drawerW = Math.max(210, Math.min(480, Math.round(w)));
    document.documentElement.style.setProperty("--drawer-w", drawerW + "px");
    try { localStorage.setItem("monostring_drawer_w", String(drawerW)); } catch (_) {}
  }

  function setDrawerOpen(open, persist) {
    drawerOpen = Boolean(open);
    document.body.classList.toggle("sd-open", drawerOpen);
    if (toggleBtn) {
      toggleBtn.classList.toggle("is-open", drawerOpen);
      toggleBtn.setAttribute("aria-expanded", drawerOpen ? "true" : "false");
    }
    if (persist) {
      try { localStorage.setItem("monostring_drawer_open", drawerOpen ? "1" : "0"); } catch (_) {}
    }
    setTimeout(syncStickyHeight, 230);
  }

  applyDrawerWidth(drawerW);
  setDrawerOpen(drawerOpen, false);

  if (toggleBtn) toggleBtn.addEventListener("click", () => setDrawerOpen(!drawerOpen, true));
  if (collapseBtn) collapseBtn.addEventListener("click", () => setDrawerOpen(false, true));
  backdrop.addEventListener("click", () => setDrawerOpen(false, true));
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && window.innerWidth < 1080 && drawerOpen) setDrawerOpen(false, false);
  });

  // Mouse/Touch Drag Resizing on Left Edge of Docked Panel
  let resizing = false;
  resizer.addEventListener("pointerdown", e => {
    resizing = true;
    document.body.classList.add("sd-resizing");
    resizer.setPointerCapture(e.pointerId);
  });
  resizer.addEventListener("pointermove", e => {
    if (!resizing) return;
    applyDrawerWidth(window.innerWidth - e.clientX);
  });
  function stopResize() {
    if (!resizing) return;
    resizing = false;
    document.body.classList.remove("sd-resizing");
    syncStickyHeight();
  }
  resizer.addEventListener("pointerup", stopResize);
  resizer.addEventListener("pointercancel", stopResize);

  // --- 5. Smooth Scroll Buttons ---
  function scrollToTop() { window.scrollTo({ top: 0, behavior: "smooth" }); }
  function scrollToBottom() {
    window.scrollTo({ top: Math.max(document.body.scrollHeight, document.documentElement.scrollHeight), behavior: "smooth" });
  }
  document.getElementById("sdScrollTop").addEventListener("click", scrollToTop);
  document.getElementById("sdScrollBot").addEventListener("click", scrollToBottom);
  const sfabTop = document.getElementById("sfabTop");
  const sfabBot = document.getElementById("sfabBot");
  sfabTop.addEventListener("click", scrollToTop);
  sfabBot.addEventListener("click", scrollToBottom);

  function updateFabVisibility() {
    const sy = window.scrollY || document.documentElement.scrollTop || 0;
    const maxS = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    sfabTop.classList.toggle("dimmed", sy < 140);
    sfabBot.classList.toggle("dimmed", maxS - sy < 120);
  }
  window.addEventListener("scroll", updateFabVisibility, { passive: true });
  window.addEventListener("resize", updateFabVisibility, { passive: true });
  updateFabVisibility();

  // --- 6. Smart Navigation Links (Preserve ?lang=&level=!) ---
  drawer.querySelectorAll("[data-nav-lab]").forEach(btn => {
    btn.addEventListener("click", () => {
      const tab = btn.getAttribute("data-nav-lab");
      if (window.innerWidth < 1080) setDrawerOpen(false, false);
      if (!isGenesis && typeof window.activateTab === "function") {
        window.activateTab("tab-" + tab);
        scrollToTop();
      } else {
        window.location.href = buildPageHref("index.html", { tab });
      }
    });
  });

  drawer.querySelectorAll("[data-nav-act]").forEach(btn => {
    btn.addEventListener("click", () => {
      const act = parseInt(btn.getAttribute("data-nav-act"), 10);
      if (window.innerWidth < 1080) setDrawerOpen(false, false);
      if (isGenesis && window.MonostringGenesisAPI && typeof window.MonostringGenesisAPI.goToAct === "function") {
        window.MonostringGenesisAPI.goToAct(act);
      } else {
        window.location.href = buildPageHref("genesis.html", { act });
      }
    });
  });

  document.querySelectorAll(".sh-pg-link").forEach(a => {
    a.addEventListener("click", e => {
      const pg = a.getAttribute("data-page");
      if ((pg === "lab" && !isGenesis) || (pg === "genesis" && isGenesis)) {
        e.preventDefault();
        scrollToTop();
        return;
      }
      e.preventDefault();
      window.location.href = buildPageHref(pg === "genesis" ? "genesis.html" : "index.html");
    });
  });

  // --- 7. Automatic RU/EN Translation Sync ---
  function syncShellLang() {
    const lg = curLang();
    drawer.querySelectorAll("[data-en]").forEach(el => {
      const t = el.getAttribute("data-" + lg);
      if (t !== null) el.textContent = t;
    });
    sfabTop.title = lg === "ru" ? "В начало страницы" : "Back to top";
    sfabBot.title = lg === "ru" ? "В конец страницы" : "Jump to bottom";
    resizer.title = lg === "ru" ? "Тяни влево/вправо, чтобы изменить ширину панели" : "Drag left/right to resize panel";
    collapseBtn.title = lg === "ru" ? "Свернуть панель" : "Collapse panel";
    if (toggleBtn) {
      const t = toggleBtn.getAttribute("data-" + lg);
      if (t !== null) toggleBtn.textContent = t;
    }
    syncStickyHeight();
  }
  syncShellLang();

  if (typeof MutationObserver !== "undefined") {
    new MutationObserver(syncShellLang).observe(document.documentElement, {
      attributes: true, attributeFilter: ["lang"]
    });
  }
})();
"""


# ============================================================================
# 3. BUILD IDENTICAL FIXED-COORDINATE HEADER + WRAP BOTH ROWS IN STICKY CHROME
# ============================================================================

def make_header_v2(page_kind):
    is_gen = (page_kind == "genesis")
    page_en = "Genesis Storyboard" if is_gen else "Interactive Physics Lab"
    page_ru = "Хроника Генезиса" if is_gen else "Интерактивная лаборатория"
    lab_cls = "sh-pg-link" + ("" if is_gen else " active")
    gen_cls = "sh-pg-link" + (" active" if is_gen else "")
    return f"""<header class="site-header">
  <div class="sh-left">
    <button class="sh-icon-btn sh-menu-btn" id="siteDrawerToggle" aria-expanded="false" aria-controls="siteDrawer"
            data-en="☰ Menu" data-ru="☰ Меню">☰ Menu</button>
    <a class="sh-brand" href="index.html">
      <span class="sh-dot"></span>
      <span class="sh-brand-title" data-en="Monostring" data-ru="Моноструна">Monostring</span>
    </a>
    <nav class="sh-page-switch" aria-label="Primary Sections">
      <a class="{lab_cls}" href="index.html" data-page="lab" data-en="🧪 Lab" data-ru="🧪 Лаборатория">🧪 Lab</a>
      <a class="{gen_cls}" href="genesis.html" data-page="genesis" data-en="🎬 Genesis" data-ru="🎬 Генезис">🎬 Genesis</a>
    </nav>
    <span class="sh-context-label">
      <span class="sh-sep">·</span>
      <span data-en="{page_en}" data-ru="{page_ru}">{page_en}</span>
    </span>
  </div>
  <div class="sh-right">
    <div class="sh-level-pill" role="group" aria-label="Audience Level">
      <button class="lvl-btn" id="lvlBasic" data-lvl="basic" data-en="🌱 Explorer" data-ru="🌱 Популярный">🌱 Explorer</button>
      <button class="lvl-btn active" id="lvlAdv" data-lvl="advanced" data-en="🔭 Enthusiast" data-ru="🔭 Продвинутый">🔭 Enthusiast</button>
      <button class="lvl-btn" id="lvlPro" data-lvl="pro" data-en="⚛️ Physicist" data-ru="⚛️ Профессионал">⚛️ Physicist</button>
    </div>
    <button class="sh-icon-btn" id="themeToggle" title="Switch Theme">💻 System</button>
    <button class="sh-icon-btn" id="langToggle" title="Switch Language">🌐 Русский</button>
  </div>
</header>"""


def patch_index_html():
    path = os.path.join("docs", "index.html")
    html = read_utf8(path)

    # Unwrap previous site-sticky-chrome if re-running
    html = re.sub(r'<div class="site-sticky-chrome">\s*', "", html)
    # Extract existing <nav class="tabs">...</nav> and <div class="page-intro-strip">...</div>
    m_tabs = re.search(r"<nav class=\"tabs\">.*?</nav>", html, flags=re.DOTALL)
    assert m_tabs, "Could not find <nav class='tabs'> in docs/index.html!"
    tabs_html = m_tabs.group(0)

    m_intro = re.search(r'<div class="page-intro-strip">.*?</div>', html, flags=re.DOTALL)
    intro_html = m_intro.group(0) if m_intro else ""

    # Replace everything from <header ...> through end of <nav class="tabs"> (including any closing </div> from previous chrome)
    m_span = re.search(r'<header\b[^>]*>.*?</header>.*?<nav class="tabs">.*?</nav>', html, flags=re.DOTALL)
    assert m_span, "Could not match header..tabs block in docs/index.html!"

    new_top = (
        '<div class="site-sticky-chrome">\n'
        + make_header_v2("lab") + "\n"
        + tabs_html + "\n"
        + "</div>\n\n"
        + intro_html
    )
    html = html[:m_span.start()] + new_top + html[m_span.end():]

    for req_id in ("lvlBasic", "lvlAdv", "lvlPro", "themeToggle", "langToggle", "siteDrawerToggle"):
        assert len(re.findall(rf'id="{req_id}"', html)) == 1, f"index.html bad count for {req_id}"

    write_utf8(path, html)
    print("[OK]   docs/index.html -> sticky 2-row chrome (Header + 5 Lab Tabs) + left ☰ + non-jumping labels!")


def patch_genesis_html():
    path = os.path.join("docs", "genesis.html")
    html = read_utf8(path)

    # Unwrap previous site-sticky-chrome if re-running
    html = re.sub(r'<div class="site-sticky-chrome">\s*', "", html)
    m_sub = re.search(r'<nav class="genesis-subbar"[^>]*>.*?</nav>', html, flags=re.DOTALL)
    assert m_sub, "Could not find <nav class='genesis-subbar'> in docs/genesis.html!"
    sub_html = m_sub.group(0)

    m_span = re.search(r'<header\b[^>]*>.*?</header>.*?<nav class="genesis-subbar"[^>]*>.*?</nav>', html, flags=re.DOTALL)
    assert m_span, "Could not match header..subbar block in docs/genesis.html!"

    new_top = (
        '<div class="site-sticky-chrome">\n'
        + make_header_v2("genesis") + "\n"
        + sub_html + "\n"
        + "</div>"
    )
    html = html[:m_span.start()] + new_top + html[m_span.end():]

    for req_id in ("lvlBasic", "lvlAdv", "lvlPro", "themeToggle", "langToggle", "siteDrawerToggle", "cutFull", "cutCrystal"):
        assert len(re.findall(rf'id="{req_id}"', html)) == 1, f"genesis.html bad count for {req_id}"

    write_utf8(path, html)
    print("[OK]   docs/genesis.html -> sticky 2-row chrome (Header + Full/Crystal Subbar) + left ☰ + non-jumping labels!")


def main():
    if not os.path.exists("docs") or not os.path.exists("README.md"):
        print("ERROR: Run strictly from repository ROOT!")
        sys.exit(1)

    print("=" * 78)
    print("UPGRADING SITE SHELL TO v2 (LEFT MENU, STICKY CONTROL BARS & RESIZABLE PANEL)")
    print("=" * 78)
    write_utf8(os.path.join("docs", "site-shell.css"), SITE_SHELL_CSS_V2)
    print("[OK]   Wrote docs/site-shell.css (v2)")
    write_utf8(os.path.join("docs", "site-shell.js"), SITE_SHELL_JS_V2)
    print("[OK]   Wrote docs/site-shell.js (v2)")
    patch_index_html()
    patch_genesis_html()

    if shutil.which("node"):
        for fjs in (os.path.join("docs", "site-shell.js"), os.path.join("docs", "webmcp-bridge.js")):
            r = subprocess.run(["node", "--check", fjs], capture_output=True, text=True)
            assert r.returncode == 0, f"JS syntax error in {fjs}: {r.stderr}"
            print(f"[PASS] `node --check {fjs}` -> 0 syntax errors!")

    print("\nSite Shell v2 complete! Ready to commit & push.")


if __name__ == "__main__":
    main()