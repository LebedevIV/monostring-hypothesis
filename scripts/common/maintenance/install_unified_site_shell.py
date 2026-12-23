#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Unified Sticky Site Shell Installer (docs/site-shell.css + docs/site-shell.js)
==============================================================================
Run strictly from the REPOSITORY ROOT:
    cd "d:\Документы\Проекты\Гипоеза моноструны"
    py scripts\common\install_unified_site_shell.py

Installs a pixel-identical compact (~54px) sticky top bar, a click-triggered
slide-out right navigation drawer (with full Lab Tabs + 8 Genesis Acts + archive
links), and smart floating Top/Bottom scroll buttons across BOTH:
  - docs/index.html  (Physics Lab)
  - docs/genesis.html (Genesis Storyboard Film)
while preserving 100% backward compatibility with docs/webmcp-bridge.js!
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
# 1. SHARED CSS: docs/site-shell.css (LOADED LAST IN <head> FOR EXACT PARITY)
# ============================================================================

SITE_SHELL_CSS = r"""/* ==========================================================================
   Monostring Site Shell — Unified 54px Sticky Header, Right Drawer & Scroll FAB
   ========================================================================== */
header.site-header {
  position: sticky !important;
  top: 0 !important;
  z-index: 60 !important;
  min-height: 54px;
  padding: 8px 18px !important;
  background: var(--header-bg) !important;
  border-bottom: 1px solid var(--border) !important;
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  display: flex !important;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px 12px;
  box-shadow: 0 2px 14px rgba(0, 0, 0, 0.14);
}

.sh-left {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  min-width: 0;
}

.sh-brand {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  text-decoration: none;
  color: var(--heading);
  font-weight: 700;
  font-size: 0.96rem;
  letter-spacing: 0.15px;
  white-space: nowrap;
}
.sh-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--gold, var(--orange)));
  box-shadow: 0 0 8px var(--accent);
  flex-shrink: 0;
}
.sh-sep { color: var(--muted); font-weight: 400; }
.sh-page-name { color: var(--accent); font-weight: 600; font-size: 0.88rem; }

.sh-page-switch {
  display: inline-flex;
  background: var(--pill-bg);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 2px;
  gap: 2px;
}
.sh-pg-link {
  text-decoration: none;
  color: var(--muted);
  font-size: 0.76rem;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 7px;
  transition: all 0.15s;
  white-space: nowrap;
}
.sh-pg-link:hover { color: var(--text); }
.sh-pg-link.active {
  background: linear-gradient(135deg, #0284c7, #2563eb);
  color: #ffffff !important;
  box-shadow: 0 1px 8px rgba(2, 132, 199, 0.28);
}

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
  border-radius: 9px;
  padding: 2px;
  gap: 2px;
}
.sh-level-pill .lvl-btn {
  background: transparent;
  color: var(--muted);
  border: none;
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 0.74rem;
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
  border-radius: 8px;
  padding: 4px 9px;
  font-size: 0.74rem;
  font-weight: 700;
  cursor: pointer;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-icon-btn:hover { border-color: var(--accent); color: var(--accent); }
.sh-menu-btn {
  border-color: var(--accent);
  background: rgba(2, 132, 199, 0.12);
}
.sh-menu-btn:hover { background: var(--accent); color: #ffffff !important; }

/* Non-sticky compact page intro / sub-bar directly under sticky header */
.page-intro-strip {
  background: var(--panel2);
  border-bottom: 1px solid var(--border);
  padding: 6px 20px;
  font-size: 0.79rem;
  color: var(--muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.genesis-subbar {
  background: var(--panel2);
  border-bottom: 1px solid var(--border);
  padding: 8px 20px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
.genesis-subbar-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.genesis-subbar-note { font-size: 0.78rem; color: var(--muted); }

/* Keep genesis sticky cinema column nicely tucked right under the 54px sticky header */
.cinema-col { top: 68px !important; }
body[data-layout="article"] .cinema-col { top: 62px !important; }

@media (max-width: 820px) {
  header.site-header { padding: 7px 12px !important; }
  .sh-sep, .sh-page-name { display: none; }
}

/* ==================== SLIDE-OUT RIGHT NAVIGATION DRAWER ==================== */
.sd-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, 0.56);
  backdrop-filter: blur(2px);
  z-index: 90;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.22s ease;
}
.sd-backdrop.open { opacity: 1; pointer-events: auto; }

.sd-drawer {
  position: fixed;
  top: 0;
  right: 0;
  height: 100vh;
  width: min(325px, 88vw);
  background: var(--panel);
  border-left: 1px solid var(--border);
  box-shadow: -8px 0 32px rgba(0, 0, 0, 0.32);
  z-index: 100;
  transform: translateX(100%);
  transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.sd-drawer.open { transform: translateX(0); }

.sd-head {
  padding: 13px 16px;
  border-bottom: 1px solid var(--border);
  background: var(--panel2);
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.sd-head-title { font-size: 0.92rem; font-weight: 700; color: var(--heading); }
.sd-close {
  background: transparent;
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 7px;
  width: 28px;
  height: 28px;
  font-size: 0.95rem;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.sd-close:hover { color: var(--text); border-color: var(--accent); }

.sd-body {
  padding: 12px 14px 24px;
  overflow-y: auto;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.sd-sec-title {
  font-size: 0.69rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.65px;
  color: var(--muted);
  margin-bottom: 6px;
}
.sd-list { display: flex; flex-direction: column; gap: 4px; }
.sd-link {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 8px;
  text-decoration: none;
  font-size: 0.80rem;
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
  z-index: 50;
  display: flex;
  flex-direction: column;
  gap: 5px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 4px;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
  opacity: 0.90;
  transition: opacity 0.16s;
}
.scroll-fab:hover { opacity: 1.0; }
.sfab-btn {
  width: 34px;
  height: 32px;
  border-radius: 7px;
  border: none;
  background: var(--panel2);
  color: var(--text);
  font-size: 0.92rem;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: all 0.14s;
}
.sfab-btn:hover { background: var(--accent); color: #ffffff; }
.sfab-btn.dimmed { opacity: 0.28; pointer-events: none; }
"""


# ============================================================================
# 2. SHARED JS: docs/site-shell.js (RIGHT DRAWER + SMART SCROLL FAB + SYNC)
# ============================================================================

SITE_SHELL_JS = r"""/**
 * Monostring Unified Site Shell (v21.4.0)
 * =======================================
 * Injects the shared click-triggered Slide-Out Right Navigation Drawer, smart
 * floating Top/Bottom buttons, automatic RU/EN sync via MutationObserver on
 * <html lang>, and seamless cross-page parameter preservation (?lang=&level=).
 */
(function initMonostringSiteShell() {
  "use strict";

  const isGenesis = window.location.pathname.toLowerCase().includes("genesis")
    || Boolean(document.getElementById("storyCol"));

  function curLang() {
    return document.documentElement.lang === "ru" ? "ru" : "en";
  }
  function curLevel() {
    return document.body.getAttribute("data-level") || "advanced";
  }
  function buildPageHref(pageFile, extraQuery) {
    const params = new URLSearchParams();
    params.set("lang", curLang());
    params.set("level", curLevel());
    if (extraQuery) {
      for (const [k, v] of Object.entries(extraQuery)) params.set(k, String(v));
    }
    return pageFile + "?" + params.toString();
  }

  // --- 1. Build Slide-Out Right Navigation Drawer + Backdrop ---
  const backdrop = document.createElement("div");
  backdrop.className = "sd-backdrop";
  backdrop.id = "siteDrawerBackdrop";

  const drawer = document.createElement("aside");
  drawer.className = "sd-drawer";
  drawer.id = "siteDrawer";
  drawer.setAttribute("aria-label", "Site Navigation");
  drawer.innerHTML = `
    <div class="sd-head">
      <span class="sd-head-title" data-en="🧭 Site Navigation" data-ru="🧭 Навигация по сайту">🧭 Site Navigation</span>
      <button class="sd-close" id="siteDrawerClose" aria-label="Close">✕</button>
    </div>
    <div class="sd-body">
      <div>
        <div class="sd-sec-title" data-en="Quick Scroll (Current Page)" data-ru="Навигация по странице">Quick Scroll (Current Page)</div>
        <div class="sd-row-2">
          <button class="sd-link" id="sdScrollTop" type="button" data-en="⬆ Top" data-ru="⬆ В начало">⬆ Top</button>
          <button class="sd-link" id="sdScrollBot" type="button" data-en="⬇ Bottom" data-ru="⬇ В конец">⬇ Bottom</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="🧪 Interactive Physics Lab (5 Tabs)" data-ru="🧪 Интерактивная Лаборатория (5 вкладок)">🧪 Interactive Physics Lab (5 Tabs)</div>
        <div class="sd-list">
          <button class="sd-link" type="button" data-nav-lab="dsg" data-en="1. Solitons & Stochastic Resonance" data-ru="1. Солитоны и Стох. Резонанс">1. Solitons & Stochastic Resonance</button>
          <button class="sd-link" type="button" data-nav-lab="sieve" data-en="2. Resonance Sieve → Born Rule" data-ru="2. Решето с крупой → Правило Борна">2. Resonance Sieve → Born Rule</button>
          <button class="sd-link" type="button" data-nav-lab="mera" data-en="3. Emergent Spacetime (MERA)" data-ru="3. Ткань пространства (MERA)">3. Emergent Spacetime (MERA)</button>
          <button class="sd-link" type="button" data-nav-lab="qft" data-en="4. Real Electrons ↔ Boson Field" data-ru="4. Электроны Дирака ↔ Бозонное поле">4. Real Electrons ↔ Boson Field</button>
          <button class="sd-link" type="button" data-nav-lab="3d" data-en="5. 🧊 3D Interactive Showcase" data-ru="5. 🧊 3D-витрина (вращение 360°)">5. 🧊 3D Interactive Showcase</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="🎬 Genesis Storyboard Film (8 Acts)" data-ru="🎬 Хроника Генезиса (8 Актов)">🎬 Genesis Storyboard Film (8 Acts)</div>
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

  // --- 2. Build Smart Floating Top / Bottom Pill ---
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

  // --- 3. Drawer Open / Close Mechanics (Strict Click Only — Never Hover!) ---
  const toggleBtn = document.getElementById("siteDrawerToggle");
  const closeBtn = document.getElementById("siteDrawerClose");

  function setDrawerOpen(open) {
    drawer.classList.toggle("open", open);
    backdrop.classList.toggle("open", open);
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }
  if (toggleBtn) toggleBtn.addEventListener("click", () => setDrawerOpen(!drawer.classList.contains("open")));
  if (closeBtn) closeBtn.addEventListener("click", () => setDrawerOpen(false));
  backdrop.addEventListener("click", () => setDrawerOpen(false));
  document.addEventListener("keydown", e => { if (e.key === "Escape") setDrawerOpen(false); });

  // --- 4. Smooth Scroll Buttons (Drawer + Floating FAB) ---
  function scrollToTop() { window.scrollTo({ top: 0, behavior: "smooth" }); }
  function scrollToBottom() {
    window.scrollTo({ top: Math.max(document.body.scrollHeight, document.documentElement.scrollHeight), behavior: "smooth" });
  }
  document.getElementById("sdScrollTop").addEventListener("click", () => { setDrawerOpen(false); scrollToTop(); });
  document.getElementById("sdScrollBot").addEventListener("click", () => { setDrawerOpen(false); scrollToBottom(); });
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

  // --- 5. Smart In-Page & Cross-Page Jump Handlers (Preserve ?lang=&level=!) ---
  drawer.querySelectorAll("[data-nav-lab]").forEach(btn => {
    btn.addEventListener("click", () => {
      const tab = btn.getAttribute("data-nav-lab");
      setDrawerOpen(false);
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
      setDrawerOpen(false);
      if (isGenesis && window.MonostringGenesisAPI && typeof window.MonostringGenesisAPI.goToAct === "function") {
        window.MonostringGenesisAPI.goToAct(act);
      } else {
        window.location.href = buildPageHref("genesis.html", { act });
      }
    });
  });

  // Preserve current ?lang=&level= when clicking the top page switcher links!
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

  // --- 6. Automatic Language Sync via MutationObserver on <html lang="..."> ---
  function syncShellLang() {
    const lg = curLang();
    drawer.querySelectorAll("[data-en]").forEach(el => {
      const t = el.getAttribute("data-" + lg);
      if (t !== null) el.textContent = t;
    });
    sfabTop.title = lg === "ru" ? "В начало страницы" : "Back to top";
    sfabBot.title = lg === "ru" ? "В конец страницы" : "Jump to bottom";
    if (toggleBtn) {
      const t = toggleBtn.getAttribute("data-" + lg);
      if (t !== null) toggleBtn.textContent = t;
    }
  }
  syncShellLang();

  if (typeof MutationObserver !== "undefined") {
    const mo = new MutationObserver(syncShellLang);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
  }
})();
"""


# ============================================================================
# 3. UNIFIED HEADER BUILDER FOR BOTH index.html AND genesis.html
# ============================================================================

def make_unified_header(page_kind):
    is_gen = (page_kind == "genesis")
    page_en = "Genesis Film" if is_gen else "Physics Lab"
    page_ru = "Хроника Генезиса" if is_gen else "Лаборатория"
    lab_cls = "sh-pg-link" + ("" if is_gen else " active")
    gen_cls = "sh-pg-link" + (" active" if is_gen else "")
    return f"""<header class="site-header">
  <div class="sh-left">
    <a class="sh-brand" href="index.html">
      <span class="sh-dot"></span>
      <span class="sh-brand-title" data-en="Monostring" data-ru="Моноструна">Monostring</span>
      <span class="sh-sep">·</span>
      <span class="sh-page-name" data-en="{page_en}" data-ru="{page_ru}">{page_en}</span>
    </a>
    <nav class="sh-page-switch" aria-label="Primary Sections">
      <a class="{lab_cls}" href="index.html" data-page="lab" data-en="🧪 Lab" data-ru="🧪 Лаборатория">🧪 Lab</a>
      <a class="{gen_cls}" href="genesis.html" data-page="genesis" data-en="🎬 Genesis" data-ru="🎬 Генезис">🎬 Genesis</a>
    </nav>
  </div>
  <div class="sh-right">
    <div class="sh-level-pill" role="group" aria-label="Audience Level">
      <button class="lvl-btn" id="lvlBasic" data-lvl="basic" data-en="🌱 Explorer" data-ru="🌱 Популярный">🌱 Explorer</button>
      <button class="lvl-btn active" id="lvlAdv" data-lvl="advanced" data-en="🔭 Enthusiast" data-ru="🔭 Продвинутый">🔭 Enthusiast</button>
      <button class="lvl-btn" id="lvlPro" data-lvl="pro" data-en="⚛️ Physicist" data-ru="⚛️ Профессионал">⚛️ Physicist</button>
    </div>
    <button class="sh-icon-btn" id="themeToggle" title="Switch Theme">💻 System</button>
    <button class="sh-icon-btn" id="langToggle" title="Switch Language">🌐 Русский</button>
    <button class="sh-icon-btn sh-menu-btn" id="siteDrawerToggle" aria-expanded="false" aria-controls="siteDrawer"
            data-en="☰ Menu" data-ru="☰ Меню">☰ Menu</button>
  </div>
</header>"""


INDEX_INTRO_STRIP = r"""<div class="page-intro-strip">
  <span class="only-basic"
        data-en="Explore 2D &amp; rotatable 3D waves, quanta, emergent space, and particles live in your browser — no formulas required!"
        data-ru="Исследуй 2D и вращаемые 3D волны, кванты, рождение пространства и частицы прямо в браузере — без формул!">
        Explore 2D &amp; rotatable 3D waves, quanta, emergent space, and particles live in your browser — no formulas required!
  </span>
  <span class="only-adv"
        data-en="Real-time Float64 numerical solvers &amp; 3D showcase at 60 FPS | 38 Experiments · 21 Theorems · 33 Artifacts · Lean 4"
        data-ru="Настоящие решатели Float64 и 3D-витрина на 60 FPS | 38 экспериментов · 21 теорема · 33 артефакта · Lean 4">
        Real-time Float64 numerical solvers &amp; 3D showcase at 60 FPS | 38 Experiments · 21 Theorems · 33 Artifacts · Lean 4
  </span>
  <span class="only-pro"
        data-en="Live FP64 PDE / Unitary / Jacobi / 3D Solvers | Companion to Physical Review E (es2026dec21_1195) &amp; CPC (COMPHY-S-26-02198)"
        data-ru="Живые FP64-решатели (PDE / Sträng–Trotter / Якоби / 3D) | Приложение к подачам в Physical Review E и CPC (v21.4.0)">
        Live FP64 PDE / Unitary / Jacobi / 3D Solvers | Companion to Physical Review E (es2026dec21_1195) &amp; CPC (COMPHY-S-26-02198)
  </span>
</div>"""

GENESIS_SUBBAR = r"""<nav class="genesis-subbar" aria-label="Genesis Storyboard Controls">
  <div class="genesis-subbar-left">
    <div class="pill-group" role="group" aria-label="Story Cut Filter">
      <button class="pill-btn active" data-cut="full" id="cutFull"
              data-en="🔍 Full Journey" data-ru="🔍 Полный путь">🔍 Full Journey</button>
      <button class="pill-btn" data-cut="crystal" id="cutCrystal"
              data-en="💎 Crystal Cut" data-ru="💎 Кристалл">💎 Crystal Cut</button>
    </div>
    <div class="pill-group" role="group" aria-label="Layout">
      <button class="pill-btn active" data-lay="cinema" id="layCinema"
              data-en="🎬 Stage" data-ru="🎬 Сцена">🎬 Stage</button>
      <button class="pill-btn" data-lay="article" id="layArticle"
              data-en="📄 Stream" data-ru="📄 Лента">📄 Stream</button>
    </div>
  </div>
  <span class="genesis-subbar-note"
        data-en="8-Act Documentary Blueprint · Scroll or click ▶ Play Film · Drag 3D scenes to orbit"
        data-ru="8-актная раскадровка научного фильма · Листай или жми ▶ Режим фильма · Вращай 3D мышью">
        8-Act Documentary Blueprint · Scroll or click ▶ Play Film · Drag 3D scenes to orbit
  </span>
</nav>"""


def patch_html_page(path, page_kind, subbar_html):
    if not os.path.exists(path):
        print(f"[WARN] {path} not found — skipping.")
        return
    html = read_utf8(path)

    # 1. Link site-shell.css right before </head> (wins over local <style> header padding!)
    css_tag = '<link rel="stylesheet" href="site-shell.css">'
    if "site-shell.css" not in html:
        html = html.replace("</head>", css_tag + "\n</head>", 1)

    # 2. Replace <header>...</header> (and any old .page-intro-strip / .genesis-subbar if re-running)
    html = re.sub(r'<div class="page-intro-strip">.*?</div>\s*', "", html, flags=re.DOTALL)
    html = re.sub(r'<nav class="genesis-subbar"[^>]*>.*?</nav>\s*', "", html, flags=re.DOTALL)

    m_hdr = re.search(r"<header\b[^>]*>.*?</header>", html, flags=re.DOTALL)
    assert m_hdr, f"Could not find <header> in {path}!"
    replacement = make_unified_header(page_kind) + "\n\n" + subbar_html
    html = html[:m_hdr.start()] + replacement + html[m_hdr.end():]

    # 3. Link site-shell.js right before </body>
    js_tag = '<script src="site-shell.js"></script>'
    if "site-shell.js" not in html:
        html = html.replace("</body>", js_tag + "\n</body>", 1)

    # 4. Sanity check required IDs exist cleanly
    for req_id in ("lvlBasic", "lvlAdv", "lvlPro", "themeToggle", "langToggle", "siteDrawerToggle"):
        cnt = len(re.findall(rf'id="{req_id}"', html))
        assert cnt == 1, f"{path}: expected 1x id='{req_id}', found {cnt}!"

    write_utf8(path, html)
    print(f"[OK]   Updated {path} -> unified 54px sticky header + subbar + site-shell.css/js")


def main():
    if not os.path.exists("docs") or not os.path.exists("README.md"):
        print("ERROR: Run strictly from repository ROOT!")
        sys.exit(1)

    print("=" * 78)
    print("INSTALLING UNIFIED 54px STICKY HEADER, RIGHT DRAWER & SCROLL FAB")
    print("=" * 78)

    css_path = os.path.join("docs", "site-shell.css")
    js_path = os.path.join("docs", "site-shell.js")
    write_utf8(css_path, SITE_SHELL_CSS)
    print(f"[OK]   Wrote {css_path}")
    write_utf8(js_path, SITE_SHELL_JS)
    print(f"[OK]   Wrote {js_path}")

    patch_html_page(os.path.join("docs", "index.html"), "lab", INDEX_INTRO_STRIP)
    patch_html_page(os.path.join("docs", "genesis.html"), "genesis", GENESIS_SUBBAR)

    # Syntax-check both JS files if Node is available
    if shutil.which("node"):
        for fjs in (js_path, os.path.join("docs", "webmcp-bridge.js")):
            r = subprocess.run(["node", "--check", fjs], capture_output=True, text=True)
            assert r.returncode == 0, f"JS syntax error in {fjs}: {r.stderr}"
            print(f"[PASS] `node --check {fjs}` -> 0 syntax errors!")

    print("\nUnified site shell installed cleanly across index.html & genesis.html!")


if __name__ == "__main__":
    main()