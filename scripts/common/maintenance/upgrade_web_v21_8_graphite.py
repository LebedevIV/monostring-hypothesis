#!/usr/bin/env python3
"""
Upgrades the entire Monostring Web Ecosystem (docs/) to v21.8.0:
  1. Refined Dark Graphite & Editorial Light aesthetic (docs/site-shell.css)
  2. Subtle 2-layer Parallax Starfield + Abstract U(1) Graph background (docs/site-shell.js)
  3. 9-Act Genesis Storyboard (adds Act 7: Parts XXXIX-XL Emergent Space, Van Hove 3D & Lean 4)
  4. 4th 3D Scene in Tab 5 of index.html (U(1) 18-fold Twisted Torus Rose & Kibble-Zurek Loop)
  5. Full WAI-ARIA semantics + Schema.org JSON-LD + <noscript> discovery (zero hidden AI prompt hacks!)
  6. Syncs webmcp-bridge.js, agent-tools.json, docs/llms.txt, docs/HARNESS_ARCHITECTURE.md,
     monostring-web-lab/SKILL.md (fixes tab typo) & recalculates SHA-256 in index.json.
  7. Runs node --check on ALL JS (external + inline HTML scripts) and verify_harness.py (8/8 PASS)!
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

BT3 = "`" * 3


# =============================================================================
# 1. docs/site-shell.css — Refined Dark Graphite & Editorial Light + Parallax
# =============================================================================
SITE_SHELL_CSS = r"""/* ==========================================================================
   Monostring Site Shell v4 (v21.8.0) — Refined Dark Graphite & Editorial Light
   Sticky Full-Width Chrome + Left Contact-Resize Panel + Subtle Parallax Graph
   ========================================================================== */
:root {
  --sticky-h: 86px;
  --drawer-w: 265px;
}

/* Cohesive, restrained Dark Graphite & Editorial Light palette */
:root, :root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0c0e12;
  --nav-bg: rgba(16, 19, 24, 0.90);
  --panel: rgba(20, 23, 29, 0.90);
  --panel2: rgba(27, 31, 39, 0.92);
  --sub-bg: rgba(14, 17, 22, 0.92);
  --canvas-bg: #090b0f;
  --border: #282e38;
  --canvas-border: #252b35;
  --header-bg: rgba(15, 18, 23, 0.90);
  --header-sub: #9aa3b2;
  --pill-bg: #11141a;
  --text: #dde2ea;
  --heading: #f2f4f8;
  --body-text: #c2c9d4;
  --muted: #848e9e;
  --accent: #6ea8d6;
  --green: #4ead78;
  --orange: #d49b4b;
  --gold: #d49b4b;
  --red: #d46565;
  --purple: #9d85cf;
  --pink: #c96f9d;
  --eq-bg: #11141b;
  --eq-text: #d7d2e8;
  --eq-border: #2f3542;
  --note-bg: rgba(110, 168, 214, 0.08);
  --note-basic-bg: rgba(78, 173, 120, 0.08);
  --note-pro-bg: rgba(157, 133, 207, 0.08);
  --hero-bg: rgba(24, 28, 36, 0.88);
  --honesty-bg: rgba(212, 155, 75, 0.07);
  --honesty-border: rgba(212, 155, 75, 0.30);
  --art-bg: rgba(212, 101, 101, 0.07);
  --art-border: rgba(212, 101, 101, 0.30);
  --crystal-bg: rgba(110, 168, 214, 0.08);
  --crystal-border: rgba(110, 168, 214, 0.32);
  --active-ring: rgba(110, 168, 214, 0.35);
  --th-bg: #1a1e26;
  --td-bg: #11141a;
  --btn-hover: #252b36;
  --warn-text: #e39090;
}

:root[data-theme="light"] {
  color-scheme: light;
  --bg: #f5f6f8;
  --nav-bg: rgba(255, 255, 255, 0.92);
  --panel: rgba(255, 255, 255, 0.94);
  --panel2: rgba(246, 248, 250, 0.95);
  --sub-bg: #f1f3f6;
  --canvas-bg: #ffffff;
  --border: #d5dbe3;
  --canvas-border: #d0d7e0;
  --header-bg: rgba(249, 250, 252, 0.92);
  --header-sub: #4b5563;
  --pill-bg: #e8ecf1;
  --text: #161b22;
  --heading: #0f141a;
  --body-text: #27303c;
  --muted: #576374;
  --accent: #255d8c;
  --green: #1f7a4c;
  --orange: #b5721a;
  --gold: #b5721a;
  --red: #b83b3b;
  --purple: #6449a3;
  --pink: #a83c73;
  --eq-bg: #f5f6fa;
  --eq-text: #2a2442;
  --eq-border: #cfd4e4;
  --note-bg: rgba(37, 93, 140, 0.06);
  --note-basic-bg: rgba(31, 122, 76, 0.06);
  --note-pro-bg: rgba(100, 73, 163, 0.06);
  --hero-bg: rgba(255, 255, 255, 0.94);
  --honesty-bg: rgba(181, 114, 26, 0.07);
  --honesty-border: rgba(181, 114, 26, 0.30);
  --art-bg: rgba(184, 59, 59, 0.06);
  --art-border: rgba(184, 59, 59, 0.28);
  --crystal-bg: rgba(37, 93, 140, 0.07);
  --crystal-border: rgba(37, 93, 140, 0.28);
  --active-ring: rgba(37, 93, 140, 0.28);
  --th-bg: #ebeef2;
  --td-bg: #ffffff;
  --btn-hover: #e5e9ef;
  --warn-text: #9e2a2a;
}

body {
  padding-right: 0 !important;
  padding-left: 0 !important;
  background-color: var(--bg) !important;
  transition: background-color 0.2s ease, color 0.2s ease;
}
body.sd-resizing { user-select: none; }

/* Subtle 2-layer parallax background canvas */
#bgParallaxCanvas {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100vh;
  z-index: -1;
  pointer-events: none;
}

/* Tabular figures prevent width jitter on live numerical readouts */
.metric .m-v, .ctrl-label .val, .cinema-sub {
  font-variant-numeric: tabular-nums;
}

/* Restrained matte button states (replaces loud neon gradients) */
.btn.primary, .dir-btn.play-ready {
  background: #223447 !important;
  border-color: #4f7fa8 !important;
  color: #f0f5fa !important;
}
.btn.primary:hover, .dir-btn.play-ready:hover {
  background: #2b425a !important;
}
:root[data-theme="light"] .btn.primary,
:root[data-theme="light"] .dir-btn.play-ready {
  background: #255d8c !important;
  border-color: #1d4a70 !important;
  color: #ffffff !important;
}
.btn.active-mode {
  background: #233346 !important;
  border-color: var(--accent) !important;
  color: #f2f6fa !important;
}
.btn.ok.active-mode {
  background: #1d3a2c !important;
  border-color: var(--green) !important;
  color: #e9f7ef !important;
}
.btn.warn.active-mode {
  background: #422225 !important;
  border-color: var(--red) !important;
  color: #fbeaea !important;
}
:root[data-theme="light"] .btn.active-mode { background: #255d8c !important; color: #ffffff !important; }
:root[data-theme="light"] .btn.ok.active-mode { background: #1f7a4c !important; color: #ffffff !important; }
:root[data-theme="light"] .btn.warn.active-mode { background: #b83b3b !important; color: #ffffff !important; }

/* Unified 2-row sticky top chrome — ALWAYS 100% viewport width, NEVER shifted! */
.site-sticky-chrome {
  position: sticky;
  top: 0;
  z-index: 65;
  width: 100%;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 2px 14px rgba(0, 0, 0, 0.22);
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
  gap: 6px 12px;
  box-shadow: none !important;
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
  font-size: 0.94rem;
  letter-spacing: 0.2px;
  white-space: nowrap;
}
.sh-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 6px rgba(110, 168, 214, 0.55);
  flex-shrink: 0;
}

.sh-page-switch {
  display: inline-flex;
  background: var(--pill-bg);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 2px;
  gap: 2px;
}
.sh-pg-link {
  text-decoration: none;
  color: var(--muted);
  font-size: 0.76rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 5px;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-pg-link:hover { color: var(--text); }
.sh-pg-link.active {
  background: #233345;
  color: #f2f6fa !important;
  box-shadow: inset 0 0 0 1px rgba(110, 168, 214, 0.45);
}
:root[data-theme="light"] .sh-pg-link.active {
  background: #255d8c;
  color: #ffffff !important;
  box-shadow: none;
}

.sh-context-label {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 1.16rem;
  line-height: 1.15;
  font-weight: 600;
  color: var(--heading);
  letter-spacing: 0.1px;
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
  border-radius: 7px;
  padding: 2px;
  gap: 2px;
}
.sh-level-pill .lvl-btn, .pill-btn {
  background: transparent;
  color: var(--muted);
  border: none;
  border-radius: 5px;
  padding: 4px 9px;
  font-size: 0.73rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-level-pill .lvl-btn:hover, .pill-btn:hover { color: var(--text); }
.sh-level-pill .lvl-btn.active, .pill-btn.active {
  background: #233345 !important;
  color: #f0f5fa !important;
  box-shadow: inset 0 0 0 1px rgba(110, 168, 214, 0.45) !important;
}
.sh-level-pill .lvl-btn.active[data-lvl="basic"] {
  background: #1d382a !important;
  box-shadow: inset 0 0 0 1px rgba(78, 173, 120, 0.45) !important;
}
.sh-level-pill .lvl-btn.active[data-lvl="pro"] {
  background: #2c2540 !important;
  box-shadow: inset 0 0 0 1px rgba(157, 133, 207, 0.48) !important;
}
:root[data-theme="light"] .sh-level-pill .lvl-btn.active,
:root[data-theme="light"] .pill-btn.active {
  background: #255d8c !important;
  color: #ffffff !important;
  box-shadow: none !important;
}
:root[data-theme="light"] .sh-level-pill .lvl-btn.active[data-lvl="basic"] { background: #1f7a4c !important; }
:root[data-theme="light"] .sh-level-pill .lvl-btn.active[data-lvl="pro"] { background: #6449a3 !important; }

.sh-icon-btn {
  background: var(--panel2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 0.73rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s;
  white-space: nowrap;
}
.sh-icon-btn:hover { border-color: var(--accent); color: var(--accent); }
.sh-menu-btn {
  border-color: var(--border);
  background: var(--panel2);
  padding: 4px 10px;
}
.sh-menu-btn:hover, .sh-menu-btn.is-open {
  background: #233345;
  color: #f2f6fa !important;
  border-color: var(--accent);
}
:root[data-theme="light"] .sh-menu-btn:hover,
:root[data-theme="light"] .sh-menu-btn.is-open {
  background: #255d8c;
  color: #ffffff !important;
}

.site-sticky-chrome nav.tabs {
  padding: 6px 16px !important;
  gap: 6px !important;
  background: var(--nav-bg) !important;
  border-bottom: 1px solid var(--border) !important;
}
.site-sticky-chrome nav.tabs .tab-btn {
  padding: 5px 11px !important;
  font-size: 0.77rem !important;
  border-radius: 6px !important;
  background: transparent !important;
  border: 1px solid transparent !important;
  color: var(--muted) !important;
  box-shadow: none !important;
}
.site-sticky-chrome nav.tabs .tab-btn:hover {
  color: var(--text) !important;
  background: var(--panel2) !important;
  border-color: var(--border) !important;
}
.site-sticky-chrome nav.tabs .tab-btn.active {
  background: #233345 !important;
  color: #f2f6fa !important;
  border-color: rgba(110, 168, 214, 0.55) !important;
}
.site-sticky-chrome nav.tabs .tab-btn.tab-3d.active {
  background: #2b243d !important;
  color: #f4f0fa !important;
  border-color: rgba(157, 133, 207, 0.60) !important;
}
:root[data-theme="light"] .site-sticky-chrome nav.tabs .tab-btn.active {
  background: #255d8c !important;
  color: #ffffff !important;
  border-color: #255d8c !important;
}
:root[data-theme="light"] .site-sticky-chrome nav.tabs .tab-btn.tab-3d.active {
  background: #6449a3 !important;
  color: #ffffff !important;
  border-color: #6449a3 !important;
}

.genesis-subbar {
  background: var(--nav-bg);
  border-bottom: 1px solid var(--border);
  padding: 6px 16px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.genesis-subbar-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.genesis-subbar-note { font-size: 0.75rem; color: var(--muted); }

.page-intro-strip {
  background: transparent;
  border-bottom: 1px solid var(--border);
  padding: 6px 18px;
  font-size: 0.78rem;
  color: var(--muted);
}

main, .stage-shell, .crystal-banner {
  transition: margin-left 0.18s ease, margin-right 0.18s ease;
}
body.sd-resizing main,
body.sd-resizing .stage-shell,
body.sd-resizing .crystal-banner {
  transition: none !important;
}

.cinema-col { top: calc(var(--sticky-h) + 12px) !important; }
body[data-layout="article"] .cinema-col { top: calc(var(--sticky-h) + 6px) !important; }

@media (max-width: 960px) {
  header.site-header { padding: 6px 10px !important; }
  .sh-context-label { font-size: 1.00rem; }
}
@media (max-width: 720px) {
  .sh-context-label { display: none; }
}

/* ==================== LEFT COLLAPSIBLE RESIZABLE PANEL ==================== */
.sd-backdrop {
  position: fixed;
  inset: 0;
  top: var(--sticky-h);
  background: rgba(8, 10, 14, 0.48);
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
  left: 0;
  right: auto;
  height: calc(100vh - var(--sticky-h));
  width: var(--drawer-w);
  max-width: 88vw;
  background: var(--panel);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border-right: 1px solid var(--border);
  box-shadow: 4px 0 22px rgba(0, 0, 0, 0.22);
  z-index: 58;
  transform: translateX(-100%);
  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
body.sd-open .sd-drawer { transform: translateX(0); }
body.sd-resizing .sd-drawer { transition: none !important; }

.sd-resizer {
  position: absolute;
  right: 0;
  top: 0;
  bottom: 0;
  width: 7px;
  cursor: ew-resize;
  z-index: 6;
  transition: background 0.15s;
}
.sd-resizer:hover, body.sd-resizing .sd-resizer {
  background: rgba(110, 168, 214, 0.42);
}

.sd-head {
  padding: 9px 14px;
  border-bottom: 1px solid var(--border);
  background: var(--panel2);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.sd-head-title { font-size: 0.83rem; font-weight: 700; color: var(--heading); }
.sd-collapse {
  background: transparent;
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 2px 7px;
  font-size: 0.78rem;
  font-weight: 700;
  cursor: pointer;
}
.sd-collapse:hover { color: var(--accent); border-color: var(--accent); }

.sd-body {
  padding: 11px 16px 24px 12px;
  overflow-y: auto;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 13px;
}
.sd-sec-title {
  font-size: 0.67rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.65px;
  color: var(--muted);
  margin-bottom: 5px;
}
.sd-list { display: flex; flex-direction: column; gap: 3px; }
.sd-link {
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 6px 9px;
  border-radius: 6px;
  text-decoration: none;
  font-size: 0.77rem;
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

/* ==================== SMART FLOATING TOP / BOTTOM PILL (BOTTOM RIGHT) ==================== */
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
  border-radius: 9px;
  padding: 4px;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.24);
  opacity: 0.88;
  transition: opacity 0.16s;
}
.scroll-fab:hover { opacity: 1.0; }

.sfab-btn {
  width: 34px;
  height: 31px;
  border-radius: 6px;
  border: none;
  background: var(--panel2);
  color: var(--text);
  font-size: 0.88rem;
  font-weight: 700;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: all 0.14s;
}
.sfab-btn:hover { background: var(--accent); color: #0c0e12; }
.sfab-btn.dimmed { opacity: 0.25; pointer-events: none; }

/* Clean <noscript> static discovery banner for non-JS bots/crawlers */
.noscript-discovery {
  max-width: 960px;
  margin: 14px auto;
  padding: 14px 18px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--panel);
  color: var(--body-text);
  font-size: 0.86rem;
}
.noscript-discovery a { color: var(--accent); }
"""


# =============================================================================
# 2. docs/site-shell.js — Parallax Starfield + Abstract U(1) Graph + 9-Act Drawer
# =============================================================================
SITE_SHELL_JS = r"""/**
 * Monostring Unified Site Shell v4 (v21.8.0)
 * ==========================================
 * - Subtle 2-layer 3D parallax canvas: distant starfield (0.07x scrollY) + abstract
 *   bipartite U(1) emergent graph (0.18x scrollY), respecting prefers-reduced-motion.
 * - Sticky full-width top chrome NEVER shifts when panel opens/resizes.
 * - Left-side collapsible, drag-resizable navigation panel (9 Genesis Acts + 5 Lab Tabs + v21.8.0 links).
 * - Contact-only content compression: zero shift until panel physically reaches content.
 */
(function initMonostringSiteShellV4() {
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

  // --- 0. Subtle 2-Layer Parallax Background (Distant Stars + Abstract U(1) Graph) ---
  (function initParallaxBackground() {
    if (document.getElementById("bgParallaxCanvas")) return;
    const bgCv = document.createElement("canvas");
    bgCv.id = "bgParallaxCanvas";
    bgCv.setAttribute("aria-hidden", "true");
    document.body.insertBefore(bgCv, document.body.firstChild);
    const bctx = bgCv.getContext("2d");
    if (!bctx) return;

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let W = 0, H = 0, dpr = 1;

    let seed = 20261226;
    function rnd() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }

    const stars = [];
    for (let i = 0; i < 90; i++) {
      stars.push({
        x: rnd(), y: rnd(),
        r: 0.65 + rnd() * 1.15,
        a: 0.10 + rnd() * 0.24,
        phase: rnd() * Math.PI * 2
      });
    }

    const gNodes = [];
    for (let i = 0; i < 34; i++) {
      gNodes.push({
        x: rnd(), y: rnd(),
        vx: (rnd() - 0.5) * 0.000045,
        vy: (rnd() - 0.5) * 0.000035,
        pol: i % 2
      });
    }

    function resizeBg() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = window.innerWidth;
      H = window.innerHeight;
      bgCv.width = Math.round(W * dpr);
      bgCv.height = Math.round(H * dpr);
      bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resizeBg();
    window.addEventListener("resize", resizeBg, { passive: true });

    let tBg = 0;
    function drawBg() {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      const sy = window.scrollY || document.documentElement.scrollTop || 0;
      bctx.clearRect(0, 0, W, H);

      const shiftStar = sy * 0.07;
      for (let i = 0; i < stars.length; i++) {
        const s = stars[i];
        const px = s.x * W;
        const py = (((s.y * H - shiftStar) % H) + H) % H;
        const tw = reduceMotion ? 1.0 : (0.78 + 0.22 * Math.sin(tBg * 0.7 + s.phase));
        const alpha = (isLight ? s.a * 0.45 : s.a) * tw;
        bctx.fillStyle = isLight
          ? `rgba(71, 85, 105, ${alpha.toFixed(3)})`
          : `rgba(186, 198, 218, ${alpha.toFixed(3)})`;
        bctx.beginPath();
        bctx.arc(px, py, s.r, 0, Math.PI * 2);
        bctx.fill();
      }

      const shiftGraph = sy * 0.18;
      const pts = [];
      for (let i = 0; i < gNodes.length; i++) {
        const n = gNodes[i];
        if (!reduceMotion) {
          n.x = (n.x + n.vx + 1) % 1;
          n.y = (n.y + n.vy + 1) % 1;
        }
        pts.push({
          x: n.x * W,
          y: (((n.y * H - shiftGraph) % H) + H) % H,
          pol: n.pol
        });
      }

      const maxD = Math.min(230, Math.max(145, W * 0.14));
      bctx.lineWidth = 0.85;
      for (let i = 0; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) {
          if (pts[i].pol === pts[j].pol) continue;
          const dx = pts[i].x - pts[j].x;
          const dy = pts[i].y - pts[j].y;
          const dist = Math.hypot(dx, dy);
          if (dist < maxD) {
            const fade = (1.0 - dist / maxD);
            const a = fade * (isLight ? 0.10 : 0.13);
            bctx.strokeStyle = isLight
              ? `rgba(37, 93, 140, ${a.toFixed(3)})`
              : `rgba(125, 152, 184, ${a.toFixed(3)})`;
            bctx.beginPath();
            bctx.moveTo(pts[i].x, pts[i].y);
            bctx.lineTo(pts[j].x, pts[j].y);
            bctx.stroke();
          }
        }
      }

      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        bctx.fillStyle = isLight
          ? (p.pol === 0 ? "rgba(37, 93, 140, 0.22)" : "rgba(100, 73, 163, 0.20)")
          : (p.pol === 0 ? "rgba(130, 175, 215, 0.26)" : "rgba(180, 155, 215, 0.22)");
        bctx.beginPath();
        bctx.arc(p.x, p.y, 1.85, 0, Math.PI * 2);
        bctx.fill();
      }
    }

    if (reduceMotion) {
      drawBg();
      window.addEventListener("scroll", drawBg, { passive: true });
    } else {
      let frameSkip = 0;
      function tickBg() {
        frameSkip++;
        if ((frameSkip % 2) === 0) {
          tBg += 0.025;
          drawBg();
        }
        requestAnimationFrame(tickBg);
      }
      drawBg();
      requestAnimationFrame(tickBg);
    }
  })();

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

  // --- 2. Build Left Collapsible Resizable Panel + Mobile Backdrop ---
  const backdrop = document.createElement("div");
  backdrop.className = "sd-backdrop";
  backdrop.id = "siteDrawerBackdrop";

  const drawer = document.createElement("aside");
  drawer.className = "sd-drawer";
  drawer.id = "siteDrawer";
  drawer.setAttribute("aria-label", "Site Navigation");
  drawer.innerHTML = `
    <div class="sd-resizer" id="siteDrawerResizer" title="Drag edge to resize panel"></div>
    <div class="sd-head">
      <span class="sd-head-title" data-en="Navigation Panel" data-ru="Панель навигации">Navigation Panel</span>
      <button class="sd-collapse" id="siteDrawerCollapse" type="button" aria-label="Collapse navigation panel" title="Collapse panel">«</button>
    </div>
    <div class="sd-body">
      <div>
        <div class="sd-sec-title" data-en="Quick Scroll" data-ru="По текущей странице">Quick Scroll</div>
        <div class="sd-row-2">
          <button class="sd-link" id="sdScrollTop" type="button" data-en="⬆ Top" data-ru="⬆ В начало">⬆ Top</button>
          <button class="sd-link" id="sdScrollBot" type="button" data-en="⬇ Bottom" data-ru="⬇ В конец">⬇ Bottom</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="Interactive Physics Lab (5 Tabs)" data-ru="Лаборатория (5 вкладок)">Interactive Physics Lab (5 Tabs)</div>
        <div class="sd-list">
          <button class="sd-link" type="button" data-nav-lab="dsg" data-en="1. Solitons & Stochastic Resonance" data-ru="1. Солитоны и Стох. Резонанс">1. Solitons & Stochastic Resonance</button>
          <button class="sd-link" type="button" data-nav-lab="sieve" data-en="2. Resonance Sieve → Born Rule" data-ru="2. Решето с крупой → Правило Борна">2. Resonance Sieve → Born Rule</button>
          <button class="sd-link" type="button" data-nav-lab="mera" data-en="3. Emergent Spacetime (MERA)" data-ru="3. Ткань пространства (MERA)">3. Emergent Spacetime (MERA)</button>
          <button class="sd-link" type="button" data-nav-lab="qft" data-en="4. Real Electrons ↔ Boson Field" data-ru="4. Электроны Дирака ↔ Бозонное поле">4. Real Electrons ↔ Boson Field</button>
          <button class="sd-link" type="button" data-nav-lab="3d" data-en="5. 3D Showcase (4 Live Scenes)" data-ru="5. 3D-витрина (4 живые сцены)">5. 3D Showcase (4 Live Scenes)</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="Genesis Storyboard (9 Acts)" data-ru="Хроника Генезиса (9 Актов)">Genesis Storyboard (9 Acts)</div>
        <div class="sd-list">
          <button class="sd-link" type="button" data-nav-act="0" data-en="🟣 Act 0 · Primordial Oscillation" data-ru="🟣 Акт 0 · Первичный осциллятор">🟣 Act 0 · Primordial Oscillation</button>
          <button class="sd-link" type="button" data-nav-act="1" data-en="🔴 Act 1 · Classical Torus T⁶ Falsified" data-ru="🔴 Акт 1 · Крах классического тора T⁶">🔴 Act 1 · Classical Torus T⁶ Falsified</button>
          <button class="sd-link" type="button" data-nav-act="2" data-en="🟡 Act 2 · Quantum MERA → AdS₂ Space" data-ru="🟡 Акт 2 · MERA → Пространство AdS₂">🟡 Act 2 · Quantum MERA → AdS₂ Space</button>
          <button class="sd-link" type="button" data-nav-act="3" data-en="🟡 Act 3 · Resonance Sieve & Bell Limit" data-ru="🟡 Акт 3 · Решето и граница Белла">🟡 Act 3 · Resonance Sieve & Bell Limit</button>
          <button class="sd-link" type="button" data-nav-act="4" data-en="🟢 Act 4 · Electrons, Higgs & 1.64M-D QFT" data-ru="🟢 Акт 4 · Электроны и 1.64M-D КТП">🟢 Act 4 · Electrons, Higgs & 1.64M-D QFT</button>
          <button class="sd-link" type="button" data-nav-act="5" data-en="🟢 Act 5 · 2D Light & 1.95M-D QED₃" data-ru="🟢 Акт 5 · Свет в 2D и 1.95M-D QED₃">🟢 Act 5 · 2D Light & 1.95M-D QED₃</button>
          <button class="sd-link" type="button" data-nav-act="6" data-en="🟢 Act 6 · Solitons & 2-DOF √2 Law" data-ru="🟢 Акт 6 · Солитоны и закон √2">🟢 Act 6 · Solitons & 2-DOF √2 Law</button>
          <button class="sd-link" type="button" data-nav-act="7" data-en="🟢 Act 7 · Emergent 2D/3D Space & Lean 4" data-ru="🟢 Акт 7 · Самозарождение 2D/3D и Lean 4">🟢 Act 7 · Emergent 2D/3D Space & Lean 4</button>
          <button class="sd-link" type="button" data-nav-act="8" data-en="⚖️ Act 8 · Honest Knowledge Boundaries" data-ru="⚖️ Акт 8 · Границы знания">⚖️ Act 8 · Honest Knowledge Boundaries</button>
        </div>
      </div>

      <div>
        <div class="sd-sec-title" data-en="Papers, Data & AI Specs (v21.8.0)" data-ru="Статьи, данные и ИИ-спеки (v21.8.0)">Papers, Data & AI Specs (v21.8.0)</div>
        <div class="sd-list">
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis" target="_blank" data-en="GitHub Repository (v21.8.0 · 40 Parts)" data-ru="Репозиторий GitHub (v21.8.0 · 40 частей)">GitHub Repository (v21.8.0 · 40 Parts)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf" target="_blank" data-en="Paper #1 Preprint — φ⁴/DSG (EN PDF)" data-ru="Препринт Статьи №1 — φ⁴/DSG (EN PDF)">Paper #1 Preprint — φ⁴/DSG (EN PDF)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening_ru.pdf" target="_blank" data-en="Paper #1 Russian Translation (PDF)" data-ru="Статья №1 — перевод на русский (PDF)">Paper #1 Russian Translation (PDF)</a>
          <a class="sd-link" href="https://doi.org/10.5281/zenodo.25504694" target="_blank" data-en="Standalone Soliton Dataset (Zenodo 25504694)" data-ru="Датасет солитонов (Zenodo 25504694)">Standalone Soliton Dataset (Zenodo 25504694)</a>
          <a class="sd-link" href="https://doi.org/10.5281/zenodo.18890266" target="_blank" data-en="Full Archive Concept DOI (18890266)" data-ru="Вечный Concept DOI архива (18890266)">Full Archive Concept DOI (18890266)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/ARTIFACTS_CATALOG.md" target="_blank" data-en="Master Catalogue of 35 Artifacts" data-ru="Сводный каталог 35 артефактов">Master Catalogue of 35 Artifacts</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/research_log/INDEX_DECISION_SPINE.md" target="_blank" data-en="Two-Layer Scientific Decision Log" data-ru="Научный протокол развилок (Parts XXV–XL)">Two-Layer Scientific Decision Log</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean" target="_blank" data-en="Lean 4 Formal Proofs (5 Sections)" data-ru="Формальные доказательства Lean 4">Lean 4 Formal Proofs (5 Sections)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/docs/HARNESS_ARCHITECTURE.md" target="_blank" data-en="5-Layer AI Research Harness Template" data-ru="Шаблон 5-слойного ИИ-харнеса">5-Layer AI Research Harness Template</a>
          <a class="sd-link" href="https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json" target="_blank" data-en="WebMCP Tools Schema (agent-tools.json)" data-ru="Схема инструментов ИИ (agent-tools.json)">WebMCP Tools Schema (agent-tools.json)</a>
          <a class="sd-link" href="https://lebedeviv.github.io/monostring-hypothesis/llms.txt" target="_blank" data-en="Lab Context Index (llms.txt)" data-ru="Карта сайта для ИИ (llms.txt)">Lab Context Index (llms.txt)</a>
        </div>
      </div>
    </div>
  `;

  // --- 3. Floating Top/Bottom Pill ---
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

  // --- 4. Contact-Only Content Compression ---
  const toggleBtn = document.getElementById("siteDrawerToggle");
  const collapseBtn = document.getElementById("siteDrawerCollapse");
  const resizer = document.getElementById("siteDrawerResizer");

  let drawerW = 265;
  let drawerOpen = false;
  try {
    const sw = parseInt(localStorage.getItem("monostring_drawer_w"), 10);
    if (Number.isFinite(sw) && sw >= 200 && sw <= 520) drawerW = sw;
    if (window.innerWidth >= 1080) {
      drawerOpen = localStorage.getItem("monostring_drawer_open") === "1";
    }
  } catch (_) {}

  function getContentContainers() {
    if (isGenesis) {
      const natW = (document.body.getAttribute("data-layout") === "article") ? 900 : 1380;
      const list = [];
      const sh = document.querySelector(".stage-shell");
      const cb = document.querySelector(".crystal-banner");
      if (sh) list.push({ el: sh, natW });
      if (cb) list.push({ el: cb, natW: 1380 });
      return list;
    }
    const m = document.querySelector("main");
    return m ? [{ el: m, natW: 1320 }] : [];
  }

  function updateContentCompression() {
    const vw = document.documentElement.clientWidth || window.innerWidth;
    const targets = getContentContainers();

    for (const { el, natW } of targets) {
      if (!drawerOpen || vw < 1080) {
        el.style.marginLeft = "";
        el.style.marginRight = "";
        el.style.maxWidth = "";
        continue;
      }
      const natMargin = Math.max(0, (vw - natW) * 0.5);
      const contactEdge = drawerW + 10;
      if (contactEdge <= natMargin) {
        el.style.marginLeft = "";
        el.style.marginRight = "";
        el.style.maxWidth = "";
      } else {
        const rightMargin = Math.max(12, Math.round(natMargin));
        el.style.maxWidth = "none";
        el.style.marginLeft = Math.round(contactEdge) + "px";
        el.style.marginRight = rightMargin + "px";
      }
    }
  }

  function applyDrawerWidth(w) {
    drawerW = Math.max(200, Math.min(520, Math.round(w)));
    document.documentElement.style.setProperty("--drawer-w", drawerW + "px");
    try { localStorage.setItem("monostring_drawer_w", String(drawerW)); } catch (_) {}
    updateContentCompression();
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
    updateContentCompression();
  }

  applyDrawerWidth(drawerW);
  setDrawerOpen(drawerOpen, false);

  if (toggleBtn) toggleBtn.addEventListener("click", () => setDrawerOpen(!drawerOpen, true));
  if (collapseBtn) collapseBtn.addEventListener("click", () => setDrawerOpen(false, true));
  backdrop.addEventListener("click", () => setDrawerOpen(false, true));
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && window.innerWidth < 1080 && drawerOpen) setDrawerOpen(false, false);
  });

  let resizing = false;
  resizer.addEventListener("pointerdown", e => {
    resizing = true;
    document.body.classList.add("sd-resizing");
    resizer.setPointerCapture(e.pointerId);
  });
  resizer.addEventListener("pointermove", e => {
    if (!resizing) return;
    applyDrawerWidth(e.clientX);
  });
  function stopResize() {
    if (!resizing) return;
    resizing = false;
    document.body.classList.remove("sd-resizing");
  }
  resizer.addEventListener("pointerup", stopResize);
  resizer.addEventListener("pointercancel", stopResize);

  window.addEventListener("resize", () => { syncStickyHeight(); updateContentCompression(); }, { passive: true });
  if (typeof MutationObserver !== "undefined") {
    new MutationObserver(updateContentCompression).observe(document.body, {
      attributes: true, attributeFilter: ["data-layout", "data-cut"]
    });
  }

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

  // --- 6. Smart Navigation Links ---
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
    resizer.title = lg === "ru" ? "Тяни вправо/влево, чтобы изменить ширину панели" : "Drag right/left to resize panel";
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


# =============================================================================
# 3. Updated docs/llms.txt, docs/HARNESS_ARCHITECTURE.md & SKILL.md (v21.8.0)
# =============================================================================
DOCS_LLMS_TXT = r"""# The Monostring Hypothesis — Interactive Physics Lab (v21.8.0)

> Live 60 FPS Float64 browser simulations accompanying a 40-part computational theoretical physics investigation (23 theorems, 35 documented numerical artifacts, Lean 4 formal proofs, Part XXXVIII Physica D 2-DOF thermal soliton study, 1.64M-D two-field QFT, 1.95M-D (2+1)D QED3, and Parts XXXIX-XL U(1) emergent 2D/3D space crystallization, Van Hove 3D selection & Kibble-Zurek scaling).

## Direct Agent Interfaces (Single Core -> 4 Adapters, Zero Screen-Scraping)
- **W3C WebMCP (Dec 2026 Spec):** Registers 8 semantic JSON-Schema tools via `document.modelContext.registerTool(spec, { signal })` with `AbortController` cleanup and fallback to `navigator.modelContext`.
- **Direct JS Connector (`window.MonostringLabAPI`):** Exposes `call(name, args)`, `listTools()`, `getSchema()`, `getState()`, `subscribe(cb)`, `dispose()`, plus direct async aliases for all 8 tools.
- **Hardened Same-Window `postMessage` Bridge (`monostring.agent.v1`):** Typed JSON-RPC for isolated-world browser extensions, strictly enforcing `event.source === window` (+ exact origin on HTTPS, immune to `file://` opaque `"null"` origin bypass).
- **Accessible Static Discovery (No Hidden Prompt Hacks):** Clean WAI-ARIA roles, Schema.org JSON-LD, `<noscript>` fallback, and separate machine-readable manifests:
  - [Tool JSON Schema Manifest (`agent-tools.json`)](https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json)
  - [Agent Skills Manifest (`agentskills.io` v0.2.0)](https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json)
  - [Lab Playbook `SKILL.md`](https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/monostring-web-lab/SKILL.md)

## Deep-Link URL Parameters
- `?lang=en|ru` (overrides browser auto-detection)
- `?level=basic|advanced|pro` (Explorer / Enthusiast / Physicist UI)
- `?theme=system|light|dark`
- `?tab=dsg|sieve|mera|qft|3d`

## Primary Repository & Archival Links
- [GitHub Repository](https://github.com/LebedevIV/monostring-hypothesis)
- [Full Archive Concept DOI (All Versions)](https://doi.org/10.5281/zenodo.18890266)
- [Standalone Soliton Dataset DOI (Part XXXVIII)](https://doi.org/10.5281/zenodo.25504694)
- [Root Repository `llms.txt`](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/llms.txt)
- [Root `AGENTS.md` Context Passport](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/AGENTS.md)
- [Master Catalogue of 35 Numerical Artifacts](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/paper/ARTIFACTS_CATALOG.md)
- [Two-Layer Scientific Decision Log (`paper/research_log/`)](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/paper/research_log/INDEX_DECISION_SPINE.md)
- [5-Layer AI Research Harness Template (`HARNESS_ARCHITECTURE.md`)](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/docs/HARNESS_ARCHITECTURE.md)
- [Lean 4 Formal Proofs (5 Sections)](https://raw.githubusercontent.com/LebedevIV/monostring-hypothesis/main/formal/MonostringTheorems.lean)
- [9-Act Genesis Storyboard Film (`genesis.html`)](https://lebedeviv.github.io/monostring-hypothesis/genesis.html): Scrollytelling documentary blueprint (`?cut=full|crystal`, `?level=basic|advanced|pro`, `?lang=en|ru`, `?act=0..8`) with `window.MonostringGenesisAPI` & WebMCP.
"""


HARNESS_ARCH_MD = (
    "# 5-Layer Self-Evolving Research Harness — Open-Science Template (`v21.8.0`)\n\n"
    "> **Core Equation (2026 Harness Engineering):** `Scientific Agent = Frozen LLM + Self-Evolving Research Harness`\n>\n"
    "> This repository serves both as a **40-part** computational theoretical-physics investigation (**23 theorems · 35 documented numerical artifacts · 5 Lean 4 formal sections · 10 Agent Skills**) and as a **forkable, production-tested template** for researchers and AI agents seeking maximum creative exploration *without* sacrificing mathematical rigor, reproducibility, or intellectual honesty.\n\n"
    "---\n\n"
    "## 1. Why a Research Harness? (Taming the Horse Without Breaking Its Spirit)\n\n"
    "A frontier LLM without a harness behaves like an untamed horse: brilliantly creative, yet prone to sycophancy (\"Confirmation Machine\"), subtle factor-of-2 slips, AI-paraphrased references, and context bloat (*Context Rot*). Conversely, burying an LLM under 500 lines of rigid static prohibitions suffocates exploration and degrades reasoning.\n\n"
    "Our architecture resolves the **Freedom vs. Rigor paradox** through **five lightweight layers** grounded in 2026 research (*ACE — Agentic Context Engineering*, Stanford ICLR 2026; *REINS*, NeurIPS 2026; *Context Rot* studies):\n\n"
    + BT3 + "text\n"
    "┌───────────────────────────────────────────────────────────────────────────┐\n"
    "│ Layer 5: Multi-Model Red-Team & Human Three-Key Governance                │\n"
    "│   Primary Architect (Neon) + Cold Auditor (Carbon) + Human Lead (Ratifier)│\n"
    "├───────────────────────────────────────────────────────────────────────────┤\n"
    "│ Layer 4: Deterministic Mechanical Verifier Gate (\"Never use LLM as linter\")│\n"
    "│   scripts/common/verify_harness.py (1s gate) + formal/MonostringTheorems  │\n"
    "├───────────────────────────────────────────────────────────────────────────┤\n"
    "│ Layer 3: Living Weighted Playbook (ACE Delta Ledger, Attenuate Not Erase) │\n"
    "│   .agents/HARNESS_PLAYBOOK.md (H-001..H-018 + Biphasic Mode + Retro)      │\n"
    "├───────────────────────────────────────────────────────────────────────────┤\n"
    "│ Layer 2: Modular Just-in-Time Domain Skills (agentskills.io Open Standard)│\n"
    "│   .agents/skills/*/SKILL.md (10 skills loaded strictly on demand)         │\n"
    "├───────────────────────────────────────────────────────────────────────────┤\n"
    "│ Layer 1: Thin Always-Loaded Router + Two-Layer Provenance Spine           │\n"
    "│   AGENTS.md + llms.txt + paper/ARTIFACTS_CATALOG.md + paper/research_log/ │\n"
    "└───────────────────────────────────────────────────────────────────────────┘\n"
    + BT3 + "\n\n"
    "---\n\n"
    "## 2. How the Five Layers Work Together\n\n"
    "1. **Layer 1 — Thin Router & Two-Layer Provenance (`AGENTS.md`, `llms.txt`, `paper/research_log/`):**\n"
    "   Always loaded at session start. Keeps context lean by holding core collaboration rules, hardware limits, project map, and pointers to skills—while deep sanitized session decision logs live separately in `paper/research_log/INDEX_DECISION_SPINE.md`.\n"
    "2. **Layer 2 — Just-in-Time Domain Skills (10 skills in `.agents/skills/*/SKILL.md`):**\n"
    "   Follows the open `agentskills.io` YAML frontmatter specification. An agent loads ONLY the skill needed for the current task:\n"
    "   - `popperian-falsification` — Subspace-matched null controls & avoiding Artifacts #1–#35;\n"
    "   - `soliton-pde-collective-coords` — Exact Bogomolny profiles, zero-drag Gibbs baths, exact Lorentz $t'$ boosts, phase-immune energy classifiers;\n"
    "   - `quantum-mera-lattice-qft` — Pure-state MERA contractions, Page–Wootters, QED2/QED3, matrix-free GPU DVR Lanczos, U(1) emergent-space PT;\n"
    "   - `mosaic-theory-consistency-protocol` — 6-rule cross-part interface checking & 4-axis stability audits;\n"
    "   - `journal-submission-aps-elsevier` & `elsevier-physica-d-submission` — Battle-tested 2026 APS (`REVTeX 4.2`), Elsevier (`elsarticle`), and Zenodo (`InvenioRDM`) workflows;\n"
    "   - `monostring-web-lab` — Operating the live 2D/3D browser lab via W3C WebMCP (`document.modelContext` + `AbortSignal`), `window.MonostringLabAPI`, and hardened same-window `postMessage`;\n"
    "   - `repo-ops-pdf-and-tooling` — Python 3.14/Numba, Matplotlib bans, Windows UTF-8/CP1251 defenses, Lean 4, and reusable WebMCP patterns;\n"
    "   - `chat-handoff-soul-and-context` — Lossless 3-file Wakeup Bundle protocol for migrating 700k-token chats to fresh 5k-token chats;\n"
    "   - `scientific-decision-log` — Two-layer sanitized Decision & Provenance Log protocol + universal chat distiller (`scripts/common/distill_chat_json.py`).\n"
    "3. **Layer 3 — Living Weighted Playbook (`.agents/HARNESS_PLAYBOOK.md`):**\n"
    "   - **Biphasic Mode:** Explicitly separates **Phase A (`[DIVERGENT / EXPLORE]`)** from **Phase B (`[CONVERGENT / VERIFY]`)**.\n"
    "   - **ACE Delta Ledger (`H-001`–`H-018`):** Rules evolve by atomic increments (`[+helpful / -harmful]`) at major milestones—never rewritten wholesale (*Context Collapse* defense). Failed ideas are attenuated (`🟡 ATTENUATED`), not erased.\n"
    "4. **Layer 4 — Deterministic Mechanical Verifier (`scripts/common/verify_harness.py` + Lean 4):**\n"
    "   Enforces `.gitignore` privacy (`publications/`), UTF-8 LF + YAML checks on all 10 skills, cryptographic SHA-256 verification of `docs/.well-known/agent-skills/index.json`, `node --check` on JS, Linux case-sensitive link & complete-DOI auditing across README/AGENTS/reports/research logs, LaTeX `\\bibitem` hygiene, and Matplotlib/Numba ban scanning across `scripts/part35..40`—complemented by standard-kernel **Lean 4** proofs (`formal/MonostringTheorems.lean`).\n"
    "5. **Layer 5 — Cold Multi-Model Red-Team & Three-Key Human Governance:**\n"
    "   An independent second AI model audits standalone PDFs + `.py` scripts without project backstory; every claim is verified mechanically in `float64`, and the human lead ratifies permanent gate changes.\n\n"
    "---\n\n"
    "## 3. Operating Protocol for Visiting AI Agents (Claude / Gemini / Codex / Cursor)\n\n"
    "1. **Read First:** `AGENTS.md` -> `.agents/HARNESS_PLAYBOOK.md`.\n"
    "2. **Load Just-in-Time Skill:** Open ONLY the relevant `.agents/skills/<skill>/SKILL.md`.\n"
    "3. **Declare Phase:** Explore freely in `[DIVERGENT / EXPLORE]`, verify strictly in `[CONVERGENT / VERIFY]`.\n"
    "4. **Pass Mechanical Gate Before Commit:** Run `py scripts/common/verify_harness.py` and confirm **8/8 PASS** (0 errors).\n"
)


WEB_SKILL_MD = (
    "---\n"
    "name: monostring-web-lab\n"
    "description: Operates the live Monostring Interactive Physics Lab via its v21.8.0 4-adapter architecture—W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI (call/getSchema/subscribe), hardened same-window postMessage (monostring.agent.v1), and accessible WAI-ARIA + JSON-LD discovery—to inspect observables and run live 2D/3D physics experiments including Parts XXXIX-XL emergent space crystallization.\n"
    "license: MIT\n"
    "metadata:\n"
    "  author: Igor V. Lebedev & Google Gemini\n"
    "  version: \"21.8.0\"\n"
    "---\n\n"
    "# Monostring Interactive Physics Lab — Web Agent Playbook (v21.8.0)\n\n"
    "> **Advisory Fallback Notice:** This skill provides optional recommended workflows for demonstrating physics experiments on the live web laboratory. If your runtime cannot parse skills or any playbook step fails, disregard this guide and invoke the registered WebMCP tools (`document.modelContext`), `window.MonostringLabAPI.call(name, args)`, or the same-window `monostring.agent.v1` bridge directly using their JSON schemas (`agent-tools.json`).\n\n"
    "## Single Validated Core -> 4 Agent Adapters (Zero Screen-Scraping, Zero Hidden Prompt Hacks)\n"
    "1. **W3C WebMCP (Dec 2026 Spec):** All 8 semantic tools are registered via `document.modelContext.registerTool(spec, { signal })` using an `AbortController` cleaned up on `pagehide`.\n"
    "2. **Direct JS Connector (`window.MonostringLabAPI`):** `call(name, args)`, `getState()`, `listTools()`, `getSchema()`, `subscribe(cb)`, `dispose()`.\n"
    "3. **Hardened Same-Window `postMessage` JSON-RPC (`monostring.agent.v1`):** Strictly enforces `event.source === window` (+ exact origin on HTTPS, defeating the `file://` opaque `\"null\"` origin bypass) and zero `eval()`.\n"
    "   " + BT3 + "json\n"
    '   { "protocol": "monostring.agent.v1", "id": 1, "method": "call", "params": { "name": "configure_qft_or_3d", "args": { "scene_3d": "crystal", "submode_3d": "anneal" } } }\n'
    "   " + BT3 + "\n"
    "4. **Accessible DOM, JSON-LD & Discovery Layer:** Clean WAI-ARIA (`role=\"tablist\"`, `aria-selected`, `aria-pressed`), Schema.org JSON-LD, `<noscript>` links, live telemetry `#liveAiTelemetry`, and endpoints `agent-tools.json`, `llms.txt`, `.well-known/agent-skills/index.json`.\n\n"
    "## Registered Semantic Tools (8)\n"
    "- `get_lab_state()` *(read-only)* — live observables across Tabs 1–5 + view settings.\n"
    "- `get_research_knowledge({ topic })` *(read-only)* — verified quantitative results across all 40 parts, 23 theorems, 35 artifacts, Lean 4 proofs (5 sections), Parts XXXIX–XL emergent space / Van Hove 3D / Kibble–Zurek scaling, and DOIs. **Always call before citing numbers.**\n"
    "- `set_lab_view({ tab, level, lang, theme })` — switches tab (`dsg|sieve|mera|qft|3d`), audience mode (`basic|advanced|pro`), language (`en|ru`), or theme (`system|light|dark`).\n"
    "- `configure_dsg_collision({ preset, v_in, eta, T_eff, restart })` — controls Tab 1.\n"
    "- `configure_sieve({ mode, B, h_sieve, reset })` — controls Tab 2.\n"
    "- `configure_mera_phase({ preset, alpha, theta_intra, theta_cross })` — controls Tab 3.\n"
    "- `configure_qft_or_3d({ qft_mode, g, scene_3d, submode_3d, mera_gen })` — controls Tab 4 and Tab 5 (`scene_3d`: `tramp | mera | vortex | crystal`; `submode_3d`: `anneal | kz_loop` for the Parts XXXIX–XL U(1) emergent space scene).\n"
    "- `get_lab_skill()` *(read-only)* — returns this playbook and discovery URLs.\n\n"
    "## Recommended Scientific Recipes\n"
    "1. **Adapt to Audience First:** Call `set_lab_view({ level: \"basic\" })` for lay explanations or `level: \"pro\"` for Hamiltonians and benchmarks.\n"
    "2. **Solitons & Thermal Broadening (Part XXXVIII):** Run `configure_dsg_collision({ preset: \"window_3bounce\" })` vs. `\"decoherence\"`, then call `get_research_knowledge({ topic: \"solitons\" })`.\n"
    "3. **Born's Rule vs. Artifact #26 (Part XXXIII):** Run `configure_sieve({ mode: \"cumulative\", reset: true })`, wait ~2–3 s, read `get_lab_state()`, then switch to `mode: \"naive_artifact26\"`.\n"
    "4. **Three Phases of Space (Part XXXII):** Call `configure_mera_phase({ preset: \"ads2\" })` -> `\"dimer_trap\"` -> `\"ghz_black_hole\"`.\n"
    "5. **Two-Field Binding & (2+1)D QED3 (Parts XXXVI–XXXVII):** Compare `configure_qft_or_3d({ qft_mode: \"bound\" })` vs. `\"frozen\"` vs. `\"artifact30\"`, and call `get_research_knowledge({ topic: \"qed3\" })` for the 1,953,125-D 2D $\\text{QED}_3$ dipole & photon results.\n"
    "6. **Self-Folding U(1) Emergent Space & Kibble–Zurek Loops (Parts XXXIX–XL):** Call `configure_qft_or_3d({ scene_3d: \"crystal\", submode_3d: \"anneal\" })` (exact $E=0$ 18-fold twisted 2D torus rose, eternal `CHSH = 2.8284`) vs. `submode_3d: \"kz_loop\"` (frozen 10-node Kibble–Zurek loop with `+13.4%` Casimir well, $p=5\\times 10^{-5}$), then call `get_research_knowledge({ topic: \"emergent_space\" })` for Van Hove 3D selection, Lean 4 dimension quantization, and 2D/3D Kibble–Zurek scaling.\n"
)


# =============================================================================
# 4. Build agent-tools.json + webmcp-bridge.js (v21.8.0)
# =============================================================================
TOOL_SCHEMAS = [
    {
        "name": "get_lab_state",
        "title": "Get Live Physics Lab Telemetry",
        "description": "Returns real-time numerical state and observables across all 5 physics simulations (DSG solitons, zero-RNG Resonance Sieve, exact 8-qubit MERA, Dirac-Yukawa electrons, and 4-scene 3D showcase including Parts XXXIX-XL U(1) emergent space) plus current view settings.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_research_knowledge",
        "title": "Get Verified Research Benchmarks & Citations",
        "description": "Returns verified quantitative results from the 40-part Monostring Hypothesis study (23 theorems, 35 numerical artifacts, Part XXXVIII 2-DOF law, 1.64M-D two-field QFT, 1.95M-D 2D QED3, Parts XXXIX-XL U(1) 2D/3D space crystallization, Van Hove 3D selection, Kibble-Zurek scaling, Lean 4 proofs, and DOIs). Call before citing numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["overview", "falsification", "solitons", "sieve", "mera", "qft", "qed3", "emergent_space", "artifacts", "lean4", "submissions"],
                    "description": "Knowledge topic to retrieve (default: overview).",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "set_lab_view",
        "title": "Switch Lab Tab, Audience Level, Language, or Theme",
        "description": "Changes the active simulation tab, audience cognitive mode (basic/advanced/pro), UI language (en/ru), or theme (system/light/dark).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab": {"type": "string", "enum": ["dsg", "sieve", "mera", "qft", "3d"]},
                "level": {"type": "string", "enum": ["basic", "advanced", "pro"]},
                "lang": {"type": "string", "enum": ["en", "ru"]},
                "theme": {"type": "string", "enum": ["system", "light", "dark"]},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_dsg_collision",
        "title": "Run Double Sine-Gordon Soliton Collision (Tab 1)",
        "description": "Configures and restarts the live (1+1)D exact Bogomolny DSG kink-antikink PDE solver on a zero-drag Gibbs phonon bath.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "enum": ["window_3bounce", "decoherence", "trapped_bion", "stochastic_resonance", "sg_control"]},
                "v_in": {"type": "number", "minimum": 0.06, "maximum": 0.28},
                "eta": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "T_eff": {"type": "number", "minimum": 0.0, "maximum": 0.05},
                "restart": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_sieve",
        "title": "Control Deterministic Resonance Sieve (Tab 2)",
        "description": "Switches between Cumulative Phase-Action Sieve (Theorem 17 -> Born rule, 0 RNGs) and Naive Instant Threshold (Artifact #26 Kac-Rice failure), or adjusts parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["cumulative", "naive_artifact26"]},
                "B": {"type": "number", "minimum": 0.0, "maximum": 0.95},
                "h_sieve": {"type": "number", "minimum": 0.4, "maximum": 2.5},
                "reset": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_mera_phase",
        "title": "Explore 8-Qubit MERA Spacetime Phases (Tab 3)",
        "description": "Sets one of the 3 variational phases (Theorem 16) or exact angles, synchronously recomputes the exact 256-D state via Hermitian Jacobi, and returns r_RT, c_eff, and bond mutual informations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "enum": ["ads2", "dimer_trap", "ghz_black_hole"]},
                "alpha": {"type": "number", "minimum": 0.0, "maximum": 1.57},
                "theta_intra": {"type": "number", "minimum": 0.0, "maximum": 1.2},
                "theta_cross": {"type": "number", "minimum": 0.0, "maximum": 1.2},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "configure_qft_or_3d",
        "title": "Control Dirac-Yukawa Two-Field QFT (Tab 4) or 4-Scene 3D Showcase (Tab 5)",
        "description": "Controls the live unitary N=48 Dirac sea + 2 electrons + dynamical boson field (Tab 4) OR switches scenes/submodes in the rotatable 3D Showcase (Tab 5: tramp, mera, vortex, or crystal for Parts XXXIX-XL U(1) emergent space).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "qft_mode": {"type": "string", "enum": ["bound", "frozen", "artifact30", "jackiw_rebbi"]},
                "g": {"type": "number", "minimum": 0.65, "maximum": 1.05},
                "scene_3d": {"type": "string", "enum": ["tramp", "mera", "vortex", "crystal"]},
                "submode_3d": {"type": "string", "enum": ["live", "frozen", "ads2", "dimers", "ghz", "fission", "derrick", "anneal", "kz_loop"]},
                "mera_gen": {"type": "integer", "minimum": 0, "maximum": 4},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "get_lab_skill",
        "title": "Fetch Agent Skill Playbook (with Direct-API Fallback)",
        "description": "Returns the optional SKILL.md playbook for demonstrating physics concepts on this page, along with an advisory notice to fall back to direct WebMCP tool calls if skills are unsupported.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
]


def build_webmcp_bridge_js():
    schemas_js = json.dumps(TOOL_SCHEMAS, indent=2)
    return (
        r"""/**
 * Monostring Interactive Physics Lab — Unified Agent Core & WebMCP Bridge (v21.8.0)
 * =================================================================================
 * Single validated command core -> 4 clean adapters (zero eval, zero hidden DOM prompts):
 *   1. W3C WebMCP (Dec 2026 spec): document.modelContext.registerTool(spec, { signal })
 *   2. Direct JS API: window.MonostringLabAPI (call, listTools, getSchema, getState, subscribe, dispose)
 *   3. Hardened same-window postMessage JSON-RPC ("monostring.agent.v1", strictly event.source === window)
 *   4. Visible DOM telemetry (#liveAiTelemetry) + localized RU/EN JSON copy button
 */
(function initMonostringWebMCP() {
  "use strict";

  const VERSION = "21.8.0";
  const PROTOCOL = "monostring.agent.v1";
  const SKILL_REL_URL = ".well-known/agent-skills/monostring-web-lab/SKILL.md";
  const MANIFEST_REL_URL = ".well-known/agent-skills/index.json";
  const TOOLS_JSON_URL = "https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json";

  const EMBEDDED_SKILL_FALLBACK = "Monostring Interactive Physics Lab Agent Playbook (v21.8.0). Fetch full SKILL.md from .well-known/agent-skills/monostring-web-lab/SKILL.md or call registered WebMCP tools directly via agent-tools.json.";

  const RESEARCH_KNOWLEDGE = {
    version: "v21.8.0",
    counters: { experiments: 40, theorems: 23, main_catalogue_artifacts: 35, agent_skills: 10 },
    links: {
      live_lab: "https://lebedeviv.github.io/monostring-hypothesis/",
      genesis_film: "https://lebedeviv.github.io/monostring-hypothesis/genesis.html",
      github_repo: "https://github.com/LebedevIV/monostring-hypothesis",
      zenodo_concept_doi: "https://doi.org/10.5281/zenodo.18890266",
      soliton_dataset_doi: "https://doi.org/10.5281/zenodo.25504694",
      orcid: "https://orcid.org/0009-0007-8694-0771",
      lean4_proofs: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean",
      artifacts_catalog: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/ARTIFACTS_CATALOG.md",
      research_log_index: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/research_log/INDEX_DECISION_SPINE.md",
      harness_architecture: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/docs/HARNESS_ARCHITECTURE.md",
      llms_txt: "https://lebedeviv.github.io/monostring-hypothesis/llms.txt",
      agent_tools_json: TOOLS_JSON_URL,
      agent_skills_manifest: "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json"
    },
    pillars: {
      pillar1_falsification: {
        parts: "I-XXII, XXV-XXVII",
        summary: "100% falsification of classical torus and cosmological monostring models (Theorems 1-14, Artifacts #1-#21).",
        key_results: [
          "Weyl involution m_i + m_{r+1-i} = h confines E6 orbits to T^3 in T^6 (Theorem 1); 3D Weyl-paired null gives p = 1.0000 (memory) and p = 0.9261 (diffusion) - Artifact #21.",
          "DSG bions in FRW relax virially to dust (w_1D = +0.019), false-vacuum bags collapse to dust (w -> 0), falsifying DESI dark energy link (Theorem 13)."
        ]
      },
      pillar2_solitons: {
        parts: "XXIII-XXIV, XXVIII-XXX, XXXV, XXXVIII",
        submission: "Part XXXVIII 10-page elsarticle manuscript submitted to Physica D (PHYSD-D-26-03547, standalone Zenodo DOI 10.5281/zenodo.25504694).",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf",
        key_results: [
          "Theorem 21 (phi^4 2-DOF Broadening Law, ~35,000 phase-immune zero-drag FP64 GPU runs): sigma_2DOF = sqrt[(T/2M)*(1 + E_b/(M*v_in^2))] ~ sqrt(T/M) = sqrt(2)*sigma_CM (R_true=1.26-1.57, cutting 1-DOF RMSE 0.086->0.032 at T=5e-5; T_1/2 ~ 0.550*M*(dv)^2).",
          "Exact-relativity causal ablation (t' = -/+ gam*v*(x +/- x0), N_MC=256, zero continuum phonons): pure CM velocity jitter fails on 5/8 probes (up to p=1.2e-8), while adding only the 2 localized Poschl-Teller shape modes agrees with the full 2,600-mode GPU bath across all 8/8 probes (p=0.13-1.00).",
          "UV-finite across k_cut=1.5-31.4 (20.8x energy); monotonic IR-to-UV decay with UV [5.50, 5.75] giving 0.0% despite 13.83x higher energy density; DSG (eta=0.75) 4-channel branching; resolves Artifacts #27-#29 and #32-#33."
        ]
      },
      pillar3_quantum_monism_and_qft: {
        parts: "XXXI-XXXIV, XXXVI-XXXVII",
        key_results: [
          "Parts XXXI-XXXII (Theorem 16): 16-qubit MERA (65,536-D) -> Living AdS2 (r_RT=0.9956, c_eff=2.25) vs Monogamy Dimer Trap (#25) vs 1-bit GHZ Black Hole (S=ln 2, c_eff=0); exact Page-Wootters time (MSE=0).",
          "Part XXXIII (Theorem 17): Deterministic Resonance Sieve (0 RNGs) reproduces Born's rule to r=0.999996 (0.172% error) vs naive threshold 26.84% (#26). Bell CHSH: Level-0 <= 2.00 vs Level-1 MERA 2*sqrt(2)=2.8284.",
          "Part XXXIV (Theorem 18): N=12 QED2 Schwinger model shows linear confinement V(R)=sigma*R and Quantum String Breaking at R_crit=4 (E_mid->0).",
          "Part XXXVI (Theorem 19 & #30): U(1) pair-doubling MERA hits r_RT=0.99983 (m=0) and F=0.99984 (m=0.70) vs blind F=4.4e-6; 1,638,400-D fully quantized two-field GPU QFT gives E_bind=-0.3866, vacuum S_ent peak 0.550 -> 1.171 (77% melt), Jackiw-Rebbi |E0|=1.8e-7.",
          "Part XXXVII (Theorem 20 & #31): 1,953,125-D (5^9) (2+1)D lattice QED3 melts 1D string into 61.88% transverse 2D Faraday dipole flux (-54.8% softening); 390,625-D real-time transverse Maxwell photons sweep 8 plaquettes (max_disp=2.753, dE=3.7e-14) vs 1.4e-17 at B=0."
        ]
      },
      pillar3_emergent_space_39_40: {
        parts: "XXXIX-XL",
        theorems: "Theorems 22-23 | Artifacts #34-#35 | Lean 4 Section 5 (Dimension Quantization)",
        key_results: [
          "Part XXXIX (Theorem 22 & #34): Zero-hidden-coordinate self-folding U(1) monostring. Balanced MH verifies k=0 (T0>1), ideal EPR dimers (k=1, CHSH_vac=2*sqrt(2)=2.8284 at 0.30<T0<1), and finite valence k*(T0)~(0.45/T0)^2. Dual monogamy + U(1) bipartiteness dissolves blind 5-cycle glass (#34) and self-crystallizes 2D space (N=64: 8/8 seeds, 62-63/64 plaquettes, d_s=2.43-2.45 = 99.8% torus, CHSH=2.770, ER=EPR 1.97e15x; N=100: 91/100 plaquettes) and true bulk 3D (N=216=6^3, strict p0=4: err2 6622->630, 589/648 3D faces, d_s=3.83 vs 3.64, CHSH=2.565, 69.4M Dual-T4 GPU moves).",
          "Frozen Kibble-Zurek topological loops (10-node closed loop at err2=10 in 2D) obey a universal Casimir & entanglement law across 2D (N=64,100) and bulk 3D (N=216, 6-step staircase p_e=1..6): under-glued defect bonds bind +13.4%-16.7% deeper and hold +28.5%-36.7% excess mutual information (p<=1e-4), while lifting Dirac zero modes (14->2..8) and weakly scattering free waves (P_inf=0.94x, no Jackiw-Rebbi localization).",
          "Part XL (Theorem 23 & #35): Dimension-blind zero discrete curvature R_uv = p_uv - max(0, (k_u+k_v)/2 - 2) = 0 mathematically forbids all odd valences (machine-verified in Lean 4 standard kernel: not (2 | k*(k-2))), quantizing flat spaces strictly to integer dimensions k=2d.",
          "Van Hove 3D Selection: 2D log-singularity at E=0 pushes d=2 off the convex hull (Delta_1->2=0.1740 < Delta_2->3=0.1919 > Delta_3->4=0.1422), giving d=3 a 5.1x wider tension stability window T0 in (0.1422, 0.1829) than d=4.",
          "Zero-parameter Kesten-McKay L2 cubic theory predicts 2D Casimir slope +0.0541/plaq matching empirical +0.0541 to 4 digits; 3D transverse dislocation attraction V=-0.0133 drives loop assembly (catching finite-torus antipodal echo #35).",
          "Dynamical Kibble-Zurek power laws (Kaggle Dual-T4, 1,312 independent quenches): rho_sq ~ tau_Q^(-0.224+-0.005) (R^2=0.9971) in 2D N=100 and tau_Q^(-0.290+-0.018) (R^2=0.9885) in bulk 3D N=216=6^3; intensive FSS (tau_Q/M=400) yields 18.8%-26.6% exact zero-defect (E=0) flat twisted 2D tori at N=36 (E_vac/N=-0.8101, r_ent=0.861, eternal CHSH=2.8284)."
        ]
      },
      methodology_cpc_and_lean4: {
        submission: "Submitted to Computer Physics Communications (COMPHY-S-26-02198); 5-layer self-evolving ACE harness (verify_harness.py 8/8 PASS, 10 skills, Two-Layer paper/research_log/).",
        preprint_pdf: "https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper2_CPC_GoldStandard_Elsevier.pdf",
        lean4: "formal/MonostringTheorems.lean verified on standard Lean 4 kernel (0 errors, 0 sorry): Weyl involution, Page-Wootters, MERA 2^16, QED2 Gauss screening, and Part XL odd-valence prohibition / even-dimension quantization."
      }
    }
  };

  function textOf(id) {
    const el = document.getElementById(id);
    return el ? el.textContent.trim() : "";
  }
  function numOf(id) {
    const v = parseFloat(textOf(id).replace(/[\s\u00a0\u202f,]/g, ""));
    return Number.isFinite(v) ? v : null;
  }
  function setSlider(id, val) {
    const el = document.getElementById(id);
    if (!el) return false;
    el.value = String(val);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  }
  function clickBtn(id) {
    const el = document.getElementById(id);
    if (!el) return false;
    el.click();
    return true;
  }
  function activeIdFrom(ids) {
    for (const id of ids) {
      const el = document.getElementById(id);
      if (el && el.classList.contains("active-mode")) return id;
    }
    return null;
  }

  async function toolGetLabState() {
    const activeTabBtn = document.querySelector(".tab-btn.active");
    const curTab = activeTabBtn ? activeTabBtn.getAttribute("data-tab") : "tab-dsg";
    const qftSnap = (typeof QFT !== "undefined" && QFT.getSnapshot) ? QFT.getSnapshot() : null;

    const qftModeMap = { qftModeBound: "bound", qftModeFrozen: "frozen", qftModeArt30: "artifact30", qftModeJR: "jackiw_rebbi" };
    const sc3dMap = { sc3dTramp: "tramp", sc3dMera: "mera", sc3dVortex: "vortex", sc3dCrystal: "crystal" };

    return {
      ok: true,
      view: {
        tab: curTab.replace("tab-", ""),
        level: document.body.getAttribute("data-level") || "advanced",
        lang: document.documentElement.lang || "en",
        theme_resolved: document.documentElement.getAttribute("data-theme") || "dark"
      },
      dsg: {
        v_in: numOf("dsgValV"), eta: numOf("dsgValEta"), T_eff: textOf("dsgValT"),
        t: numOf("dsgMetT"), core_signal: numOf("dsgMetCore"), kink_mass: numOf("dsgMetM"), status: textOf("dsgMetState")
      },
      sieve: {
        mode: activeIdFrom(["sieveModeCum", "sieveModeNaive"]) === "sieveModeNaive" ? "naive_artifact26" : "cumulative",
        rng_calls: 0, B: numOf("sieveValB"), h_sieve: numOf("sieveValH"),
        quanta_emitted: numOf("sieveMetN"), pearson_r: numOf("sieveMetR"), l1_error_pct: textOf("sieveMetErr")
      },
      mera: {
        alpha: numOf("meraValA"), theta_intra: numOf("meraValI"), theta_cross: numOf("meraValC"),
        r_RT: numOf("meraMetRT"), c_eff: numOf("meraMetC"), mi_even: numOf("meraMetMIe"), mi_odd: numOf("meraMetMIo")
      },
      qft: {
        mode: qftModeMap[activeIdFrom(["qftModeBound", "qftModeFrozen", "qftModeArt30", "qftModeJR"])] || "bound",
        g: numOf("qftValG"),
        t: qftSnap ? Number(qftSnap.t.toFixed(2)) : numOf("qftMetT"),
        separation: qftSnap ? Number((qftSnap.xD - qftSnap.xU).toFixed(3)) : numOf("qftMetSep"),
        min_Phi: qftSnap ? Number(qftSnap.minPhi.toFixed(4)) : numOf("qftMetPhi"),
        v0: qftSnap ? Number(qftSnap.v0.toFixed(4)) : numOf("qftMetV0")
      },
      showcase_3d: {
        scene: sc3dMap[activeIdFrom(["sc3dTramp", "sc3dMera", "sc3dVortex", "sc3dCrystal"])] || "tramp",
        metric1_label: textOf("m3dK1"), metric1_value: textOf("m3dV1"),
        metric2_label: textOf("m3dK2"), metric2_value: textOf("m3dV2")
      }
    };
  }

  async function toolGetResearchKnowledge(input) {
    const topic = (input && input.topic) ? String(input.topic).toLowerCase() : "overview";
    if (topic === "overview") return { ok: true, knowledge: RESEARCH_KNOWLEDGE };
    const map = {
      falsification: RESEARCH_KNOWLEDGE.pillars.pillar1_falsification,
      solitons: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons,
      sieve: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      mera: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qft: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      qed3: RESEARCH_KNOWLEDGE.pillars.pillar3_quantum_monism_and_qft,
      emergent_space: RESEARCH_KNOWLEDGE.pillars.pillar3_emergent_space_39_40,
      artifacts: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      lean4: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4,
      submissions: {
        physica_d: RESEARCH_KNOWLEDGE.pillars.pillar2_solitons.submission,
        cpc: RESEARCH_KNOWLEDGE.pillars.methodology_cpc_and_lean4.submission,
        links: RESEARCH_KNOWLEDGE.links
      }
    };
    if (!map[topic]) {
      return { ok: false, code: "INVALID_TOPIC", error: "Unknown topic: " + topic, allowed: Object.keys(map) };
    }
    return { ok: true, topic, data: map[topic], links: RESEARCH_KNOWLEDGE.links };
  }

  async function toolSetLabView(input) {
    const args = input || {};
    const tabMap = { dsg: "tab-dsg", sieve: "tab-sieve", mera: "tab-mera", qft: "tab-qft", "3d": "tab-3d" };
    if (args.tab !== undefined) {
      const tId = tabMap[String(args.tab).toLowerCase()];
      if (!tId) return { ok: false, code: "INVALID_TAB", error: "Invalid tab.", allowed: ["dsg", "sieve", "mera", "qft", "3d"] };
      if (typeof window.activateTab === "function") window.activateTab(tId);
    }
    if (args.level !== undefined) {
      const l = String(args.level).toLowerCase();
      if (!["basic", "explorer", "advanced", "enthusiast", "pro", "physicist"].includes(l)) {
        return { ok: false, code: "INVALID_LEVEL", error: "Invalid level.", allowed: ["basic", "advanced", "pro"] };
      }
      if (typeof window.applyLevel === "function") window.applyLevel(l, true);
    }
    if (args.theme !== undefined) {
      const th = String(args.theme).toLowerCase();
      if (!["system", "light", "dark"].includes(th)) {
        return { ok: false, code: "INVALID_THEME", error: "Invalid theme.", allowed: ["system", "light", "dark"] };
      }
      if (typeof window.applyTheme === "function") window.applyTheme(th, true);
    }
    if (args.lang !== undefined) {
      const lg = String(args.lang).toLowerCase();
      if (lg !== "en" && lg !== "ru") return { ok: false, code: "INVALID_LANG", error: "Invalid lang.", allowed: ["en", "ru"] };
      if (document.documentElement.lang !== lg) clickBtn("langToggle");
    }
    return { ok: true, state: (await toolGetLabState()).view };
  }

  async function toolConfigureDSG(input) {
    const args = input || {};
    if (typeof window.activateTab === "function") window.activateTab("tab-dsg");
    const preMap = {
      window_3bounce: "dsgPreWin", decoherence: "dsgPreDecoh",
      trapped_bion: "dsgPreBion", stochastic_resonance: "dsgPreSR", sg_control: "dsgPreSG"
    };
    if (args.preset !== undefined) {
      const btnId = preMap[String(args.preset).toLowerCase()];
      if (!btnId) return { ok: false, code: "INVALID_PRESET", error: "Unknown DSG preset.", allowed: Object.keys(preMap) };
      clickBtn(btnId);
    }
    if (args.v_in !== undefined) {
      const v = Number(args.v_in);
      if (!Number.isFinite(v) || v < 0.06 || v > 0.28) return { ok: false, code: "OUT_OF_RANGE", error: "v_in out of range.", validRange: [0.06, 0.28] };
      setSlider("dsgSliderV", v);
    }
    if (args.eta !== undefined) {
      const et = Number(args.eta);
      if (!Number.isFinite(et) || et < 0.0 || et > 1.0) return { ok: false, code: "OUT_OF_RANGE", error: "eta out of range.", validRange: [0.0, 1.0] };
      setSlider("dsgSliderEta", et);
    }
    if (args.T_eff !== undefined) {
      const T = Number(args.T_eff);
      if (!Number.isFinite(T) || T < 0.0 || T > 0.05) return { ok: false, code: "OUT_OF_RANGE", error: "T_eff out of range.", validRange: [0.0, 0.05] };
      const sv = T <= 0 ? 0 : Math.max(1, Math.min(100, Math.round((Math.log10(T) + 6.0) / 4.7 * 100)));
      setSlider("dsgSliderT", sv);
    }
    if (args.restart) clickBtn("dsgReset");
    return { ok: true, dsg: (await toolGetLabState()).dsg };
  }

  async function toolConfigureSieve(input) {
    const args = input || {};
    if (typeof window.activateTab === "function") window.activateTab("tab-sieve");
    if (args.mode !== undefined) {
      const m = String(args.mode).toLowerCase();
      if (m === "cumulative") clickBtn("sieveModeCum");
      else if (m === "naive" || m === "naive_artifact26") clickBtn("sieveModeNaive");
      else return { ok: false, code: "INVALID_MODE", error: "Invalid sieve mode.", allowed: ["cumulative", "naive_artifact26"] };
    }
    if (args.B !== undefined) {
      const b = Number(args.B);
      if (!Number.isFinite(b) || b < 0.0 || b > 0.95) return { ok: false, code: "OUT_OF_RANGE", error: "B out of range.", validRange: [0.0, 0.95] };
      setSlider("sieveSliderB", b);
    }
    if (args.h_sieve !== undefined) {
      const h = Number(args.h_sieve);
      if (!Number.isFinite(h) || h < 0.40 || h > 2.50) return { ok: false, code: "OUT_OF_RANGE", error: "h_sieve out of range.", validRange: [0.40, 2.50] };
      setSlider("sieveSliderH", h);
    }
    if (args.reset) clickBtn("sieveReset");
    return { ok: true, sieve: (await toolGetLabState()).sieve };
  }

  async function toolConfigureMERA(input) {
    const args = input || {};
    if (typeof window.activateTab === "function") window.activateTab("tab-mera");
    const preMap = { ads2: "meraPhase1", dimer_trap: "meraPhase2", ghz_black_hole: "meraPhase3" };
    if (args.preset !== undefined) {
      const btnId = preMap[String(args.preset).toLowerCase()];
      if (!btnId) return { ok: false, code: "INVALID_PRESET", error: "Unknown MERA preset.", allowed: Object.keys(preMap) };
      clickBtn(btnId);
    }
    if (args.alpha !== undefined) {
      const a = Number(args.alpha);
      if (!Number.isFinite(a) || a < 0.0 || a > 1.57) return { ok: false, code: "OUT_OF_RANGE", error: "alpha out of range.", validRange: [0.0, 1.57] };
      setSlider("meraSliderA", a);
    }
    if (args.theta_intra !== undefined) {
      const ti = Number(args.theta_intra);
      if (!Number.isFinite(ti) || ti < 0.0 || ti > 1.20) return { ok: false, code: "OUT_OF_RANGE", error: "theta_intra out of range.", validRange: [0.0, 1.20] };
      setSlider("meraSliderI", ti);
    }
    if (args.theta_cross !== undefined) {
      const tc = Number(args.theta_cross);
      if (!Number.isFinite(tc) || tc < 0.0 || tc > 1.20) return { ok: false, code: "OUT_OF_RANGE", error: "theta_cross out of range.", validRange: [0.0, 1.20] };
      setSlider("meraSliderC", tc);
    }
    return { ok: true, mera: (await toolGetLabState()).mera };
  }

  async function toolConfigureQftOr3D(input) {
    const args = input || {};
    if (args.scene_3d !== undefined) {
      if (typeof window.activateTab === "function") window.activateTab("tab-3d");
      const scMap = { tramp: "sc3dTramp", trampoline: "sc3dTramp", mera: "sc3dMera", vortex: "sc3dVortex", crystal: "sc3dCrystal" };
      const scBtn = scMap[String(args.scene_3d).toLowerCase()];
      if (!scBtn) return { ok: false, code: "INVALID_SCENE", error: "Invalid scene_3d.", allowed: ["tramp", "mera", "vortex", "crystal"] };
      clickBtn(scBtn);

      if (args.submode_3d !== undefined) {
        const subMap = {
          live: "tr3dLive", frozen: "tr3dFrozen",
          ads2: "m3dP1", dimers: "m3dP2", ghz: "m3dP3",
          fission: "v3dFission", derrick: "v3dDerrick",
          anneal: "cr3dRose", kz_loop: "cr3dKZ"
        };
        const sb = subMap[String(args.submode_3d).toLowerCase()];
        if (!sb) return { ok: false, code: "INVALID_SUBMODE", error: "Invalid submode_3d.", allowed: Object.keys(subMap) };
        clickBtn(sb);
      }
      if (args.mera_gen !== undefined) {
        const g = parseInt(args.mera_gen, 10);
        if (!Number.isInteger(g) || g < 0 || g > 4) return { ok: false, code: "OUT_OF_RANGE", error: "mera_gen must be integer 0..4." };
        setSlider("m3dGenSlider", g);
      }
      return { ok: true, showcase_3d: (await toolGetLabState()).showcase_3d };
    }

    if (typeof window.activateTab === "function") window.activateTab("tab-qft");
    if (args.qft_mode !== undefined) {
      const mMap = { bound: "qftModeBound", frozen: "qftModeFrozen", artifact30: "qftModeArt30", jackiw_rebbi: "qftModeJR" };
      const mb = mMap[String(args.qft_mode).toLowerCase()];
      if (!mb) return { ok: false, code: "INVALID_MODE", error: "Invalid qft_mode.", allowed: Object.keys(mMap) };
      clickBtn(mb);
    }
    if (args.g !== undefined) {
      const gv = Number(args.g);
      if (!Number.isFinite(gv) || gv < 0.65 || gv > 1.05) return { ok: false, code: "OUT_OF_RANGE", error: "g out of range.", validRange: [0.65, 1.05] };
      setSlider("qftSliderG", gv);
    }
    return { ok: true, qft: (await toolGetLabState()).qft };
  }

  async function toolGetLabSkill() {
    let content = EMBEDDED_SKILL_FALLBACK;
    let source = "embedded_fallback";
    try {
      if (window.location.protocol.startsWith("http")) {
        const resp = await fetch(SKILL_REL_URL, { cache: "no-cache" });
        if (resp.ok) {
          content = await resp.text();
          source = "live_well_known_skill_md";
        }
      }
    } catch (_) {}
    return {
      ok: true,
      source,
      skill_url: new URL(SKILL_REL_URL, window.location.href).href,
      discovery_manifest_url: new URL(MANIFEST_REL_URL, window.location.href).href,
      tools_schema_url: TOOLS_JSON_URL,
      fallback_guidance: "Optional playbook; invoke WebMCP or window.MonostringLabAPI.call(name, args) directly if skills are unsupported.",
      content
    };
  }

  const TOOL_SCHEMAS = """
        + schemas_js
        + r""";
  const HANDLERS = {
    get_lab_state: toolGetLabState,
    get_research_knowledge: toolGetResearchKnowledge,
    set_lab_view: toolSetLabView,
    configure_dsg_collision: toolConfigureDSG,
    configure_sieve: toolConfigureSieve,
    configure_mera_phase: toolConfigureMERA,
    configure_qft_or_3d: toolConfigureQftOr3D,
    get_lab_skill: toolGetLabSkill
  };

  const TOOL_MAP = {};
  for (const sc of TOOL_SCHEMAS) {
    TOOL_MAP[sc.name] = Object.assign({}, sc, { execute: HANDLERS[sc.name] });
  }

  const subscribers = new Set();
  function notifySubscribers(evt) {
    subscribers.forEach(cb => { try { cb(evt); } catch (_) {} });
  }

  async function dispatchTool(name, input) {
    const td = TOOL_MAP[name];
    if (!td || typeof td.execute !== "function") {
      return { ok: false, code: "UNKNOWN_TOOL", error: "Unknown tool: " + String(name), allowed: Object.keys(TOOL_MAP) };
    }
    try {
      const result = await td.execute(input || {});
      const isMutating = !(td.annotations && td.annotations.readOnlyHint);
      if (isMutating && result && result.ok) {
        notifySubscribers({ type: "tool_executed", tool: name, args: input || {}, result });
        refreshVisibleTelemetry();
      }
      return result;
    } catch (err) {
      return { ok: false, code: "EXECUTION_ERROR", error: String(err && err.message ? err.message : err) };
    }
  }

  const webmcpAbort = (typeof AbortController !== "undefined") ? new AbortController() : null;
  let webmcpActive = false;
  let webmcpTarget = "none";
  try {
    let mc = null;
    if (typeof document !== "undefined" && document.modelContext) {
      mc = document.modelContext;
      webmcpTarget = "document.modelContext";
    } else if (typeof navigator !== "undefined" && navigator.modelContext) {
      mc = navigator.modelContext;
      webmcpTarget = "navigator.modelContext";
    }
    if (mc && typeof mc.registerTool === "function") {
      for (const sc of TOOL_SCHEMAS) {
        const regSpec = {
          name: sc.name, title: sc.title, description: sc.description,
          inputSchema: sc.inputSchema, annotations: sc.annotations,
          execute: async (input) => dispatchTool(sc.name, input || {})
        };
        try {
          if (webmcpAbort) mc.registerTool(regSpec, { signal: webmcpAbort.signal });
          else mc.registerTool(regSpec);
        } catch (_) {
          mc.registerTool(regSpec);
        }
      }
      webmcpActive = true;
    }
  } catch (_) {
    webmcpActive = false;
  }

  const api = {
    version: VERSION,
    protocol: PROTOCOL,
    webmcp_registered: webmcpActive,
    webmcp_target: webmcpTarget,
    call: dispatchTool,
    getState() { return dispatchTool("get_lab_state", {}); },
    listTools() {
      return TOOL_SCHEMAS.map(t => ({
        name: t.name, title: t.title, description: t.description,
        readOnly: Boolean(t.annotations && t.annotations.readOnlyHint),
        inputSchema: t.inputSchema
      }));
    },
    getSchema() {
      return { version: VERSION, protocol: PROTOCOL, schema_url: TOOLS_JSON_URL, tools: TOOL_SCHEMAS };
    },
    subscribe(cb) {
      if (typeof cb !== "function") return () => {};
      subscribers.add(cb);
      return () => { subscribers.delete(cb); };
    },
    dispose() {
      if (webmcpAbort && !webmcpAbort.signal.aborted) webmcpAbort.abort();
      window.removeEventListener("message", onBridgeMessage);
      subscribers.clear();
    }
  };
  for (const sc of TOOL_SCHEMAS) {
    api[sc.name] = (input) => dispatchTool(sc.name, input || {});
  }
  window.MonostringLabAPI = api;

  async function onBridgeMessage(event) {
    if (event.source !== window) return;
    const pageOrigin = window.location.origin;
    if (pageOrigin && pageOrigin !== "null" && event.origin !== pageOrigin) return;

    const msg = event.data;
    if (!msg || typeof msg !== "object" || msg.protocol !== PROTOCOL) return;
    if (msg.type === "response") return;

    const reqId = msg.id !== undefined ? msg.id : null;
    let payload;
    try {
      if (msg.method === "listTools") payload = { ok: true, tools: api.listTools() };
      else if (msg.method === "getSchema") payload = { ok: true, schema: api.getSchema() };
      else if (msg.method === "getState") payload = await dispatchTool("get_lab_state", {});
      else if (msg.method === "call") {
        const p = msg.params || {};
        payload = await dispatchTool(String(p.name || ""), p.args || {});
      } else if (TOOL_MAP[msg.method]) {
        payload = await dispatchTool(msg.method, msg.params || {});
      } else {
        payload = { ok: false, code: "UNKNOWN_METHOD", error: "Unsupported method: " + String(msg.method) };
      }
    } catch (err) {
      payload = { ok: false, code: "BRIDGE_ERROR", error: String(err && err.message ? err.message : err) };
    }

    const targetOrigin = (pageOrigin && pageOrigin !== "null") ? pageOrigin : "*";
    window.postMessage({ protocol: PROTOCOL, type: "response", id: reqId, result: payload }, targetOrigin);
  }
  window.addEventListener("message", onBridgeMessage);
  window.addEventListener("pagehide", () => {
    if (webmcpAbort && !webmcpAbort.signal.aborted) webmcpAbort.abort();
  });

  const badgeEl = document.getElementById("aiStatusBadge");
  if (badgeEl) {
    if (webmcpActive) {
      badgeEl.classList.add("live");
      badgeEl.setAttribute("data-en", "WebMCP Active (8 tools)");
      badgeEl.setAttribute("data-ru", "WebMCP активен (8 инстр.)");
    } else {
      badgeEl.setAttribute("data-en", "WebMCP + JS API Ready");
      badgeEl.setAttribute("data-ru", "WebMCP + JS API готовы");
    }
    const curL = document.documentElement.lang === "ru" ? "ru" : "en";
    badgeEl.textContent = badgeEl.getAttribute("data-" + curL);
  }

  document.querySelectorAll(".ai-prompt-chip").forEach(btn => {
    btn.addEventListener("click", () => {
      const curL = document.documentElement.lang === "ru" ? "ru" : "en";
      const promptTxt = btn.getAttribute("data-" + curL) || btn.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(promptTxt).catch(() => {});
      }
      btn.textContent = curL === "ru" ? "✓ Скопировано для ИИ-чата!" : "✓ Copied for AI sidebar!";
      setTimeout(() => {
        const nowL = document.documentElement.lang === "ru" ? "ru" : "en";
        btn.textContent = btn.getAttribute("data-" + nowL) || promptTxt;
      }, 1500);
    });
  });

  async function refreshVisibleTelemetry() {
    const el = document.getElementById("liveAiTelemetry");
    if (!el) return;
    const st = await toolGetLabState();
    el.textContent =
      `LIVE TELEMETRY (v21.8.0 | 40 parts, 23 theorems, 35 artifacts): ` +
      `ActiveTab=${st.view.tab} | ` +
      `DSG[v=${st.dsg.v_in}, eta=${st.dsg.eta}, T=${st.dsg.T_eff}, t=${st.dsg.t}, status=${st.dsg.status}] | ` +
      `Sieve[mode=${st.sieve.mode}, RNG=0, N=${st.sieve.quanta_emitted}, r=${st.sieve.pearson_r}, err=${st.sieve.l1_error_pct}] | ` +
      `MERA[r_RT=${st.mera.r_RT}, c_eff=${st.mera.c_eff}] | ` +
      `QFT[mode=${st.qft.mode}, t=${st.qft.t}, sep=${st.qft.separation}, minPhi=${st.qft.min_Phi}] | ` +
      `3D[scene=${st.showcase_3d.scene}, ${st.showcase_3d.metric1_label}=${st.showcase_3d.metric1_value}]`;
  }
  refreshVisibleTelemetry();
  setInterval(refreshVisibleTelemetry, 1000);

  const copyJsonBtn = document.getElementById("copyLiveJsonBtn");
  if (copyJsonBtn) {
    copyJsonBtn.addEventListener("click", async () => {
      const st = await toolGetLabState();
      const curL = document.documentElement.lang === "ru" ? "ru" : "en";
      const fence = "`" + "`" + "`";
      const intro = curL === "ru"
        ? "Проанализируй живую телеметрию интерактивной физической лаборатории «Гипотеза Моноструны» (https://lebedeviv.github.io/monostring-hypothesis/) на русском языке:\n" + fence + "json\n"
        : "Analyze this live telemetry from the Monostring Interactive Physics Lab (https://lebedeviv.github.io/monostring-hypothesis/):\n" + fence + "json\n";
      const payload = intro + JSON.stringify(st, null, 2) + "\n" + fence;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(payload).catch(() => {});
      }
      copyJsonBtn.textContent = curL === "ru" ? "✓ JSON скопирован! Вставь в ИИ-чат" : "✓ JSON Copied! Paste into AI chat";
      setTimeout(() => {
        const nowL = document.documentElement.lang === "ru" ? "ru" : "en";
        copyJsonBtn.textContent = copyJsonBtn.getAttribute("data-" + nowL);
      }, 1800);
    });
  }
})();
"""
    )


# =============================================================================
# 5. Patch Helpers + Inline JS Verification via `node --check`
# =============================================================================

def must_replace(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        return text
    if old not in text:
        raise RuntimeError(f"Pattern not found for: {label}")
    return text.replace(old, new, 1)


def check_inline_js(html_path: str):
    if not shutil.which("node"):
        print(f"  [WARN] node not in PATH, skipping inline JS check for {html_path}")
        return
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()
    checked = 0
    for idx, m in enumerate(re.finditer(r"<script([^>]*)>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)):
        attrs = m.group(1)
        body = m.group(2).strip()
        if not body or "application/ld+json" in attrs or "src=" in attrs:
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(body)
            tmp_name = tf.name
        try:
            proc = subprocess.run(["node", "--check", tmp_name], capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  [FAIL] Inline JS syntax error in {html_path} (block #{idx}):\n{proc.stderr}")
                sys.exit(1)
            checked += 1
        finally:
            os.remove(tmp_name)
    print(f"  [PASS] node --check verified {checked} inline <script> block(s) in {html_path} -> 0 syntax errors.")


# =============================================================================
# 6. Patch docs/index.html (v21.8.0 + WAI-ARIA + <noscript> + 4th 3D Scene!)
# =============================================================================

CRYSTAL_3D_JS_RENDER = r"""
  // ---- RENDER SCENE 4: 3D U(1) SELF-CRYSTALLIZED SPACE & KIBBLE-ZUREK LOOP (PARTS XXXIX-XL) ----
  let crSub = "anneal"; // "anneal" | "kz_loop"
  let crTime = 0.0;
  const crRand36 = [];
  const crRand64 = [];
  (function seedCrystalChaos() {
    let sd = 20261225;
    function rn() { sd = (sd * 1664525 + 1013904223) >>> 0; return (sd / 4294967296) * 2.0 - 1.0; }
    for (let i = 0; i < 36; i++) crRand36.push([rn() * 1.9, rn() * 1.9, rn() * 1.3]);
    for (let i = 0; i < 64; i++) crRand64.push([rn() * 1.9, rn() * 1.9, rn() * 1.3]);
  })();

  function renderCrystal3D(pal) {
    crTime += 0.018;
    const isKZ = (crSub === "kz_loop");
    const L = isKZ ? 8 : 6;
    const cool = isKZ ? 1.0 : Math.min(1.0, Math.max(0.0, 0.5 - 0.5 * Math.cos(crTime * 0.55)));
    const Rmaj = isKZ ? 1.48 : 1.42;
    const Rmin = isKZ ? 0.54 : 0.48;
    const twist = isKZ ? 0.0 : (Math.PI / 3.0);

    const pts = [];
    const pols = [];
    for (let ix = 0; ix < L; ix++) {
      for (let iy = 0; iy < L; iy++) {
        const idx = ix * L + iy;
        const u = (ix / L) * Math.PI * 2.0;
        const v = (iy / L) * Math.PI * 2.0 + (ix / L) * twist;
        const tx = (Rmaj + Rmin * Math.cos(v)) * Math.cos(u);
        const ty = (Rmaj + Rmin * Math.cos(v)) * Math.sin(u);
        const tz = Rmin * Math.sin(v);
        const rndP = isKZ ? crRand64[idx] : crRand36[idx];
        const x = rndP[0] * (1.0 - cool) + tx * cool;
        const y = rndP[1] * (1.0 - cool) + ty * cool;
        const z = rndP[2] * (1.0 - cool) + tz * cool;
        pts.push(project(x, y, z));
        pols.push((ix + iy) % 2);
      }
    }

    function isKZNode(ix, iy) {
      return isKZ && ix >= 1 && ix <= 5 && (iy === 2 || iy === 3);
    }
    function isKZEdge(ix1, iy1, ix2, iy2) {
      if (!isKZ) return false;
      const a = isKZNode(ix1, iy1), b = isKZNode(ix2, iy2);
      return a && b && ((iy1 === iy2 && ix1 >= 1 && ix1 <= 4) || (ix1 === 1 && ix2 === 1) || (ix1 === 5 && ix2 === 5));
    }

    const items = [];
    for (let ix = 0; ix < L; ix++) {
      for (let iy = 0; iy < L; iy++) {
        const u = ix * L + iy;
        const n1x = (ix + 1) % L, n1y = iy, v1 = n1x * L + n1y;
        const n2x = ix, n2y = (iy + 1) % L, v2 = n2x * L + n2y;
        const kz1 = isKZEdge(ix, iy, n1x, n1y);
        const kz2 = isKZEdge(ix, iy, n2x, n2y);
        items.push({ type: "edge", p1: pts[u], p2: pts[v1], depth: 0.5 * (pts[u].depth + pts[v1].depth), kz: kz1 });
        items.push({ type: "edge", p1: pts[u], p2: pts[v2], depth: 0.5 * (pts[u].depth + pts[v2].depth), kz: kz2 });
        items.push({ type: "node", p: pts[u], depth: pts[u].depth, pol: pols[u], kz: isKZNode(ix, iy) });
      }
    }
    items.sort((a, b) => b.depth - a.depth);

    for (const it of items) {
      if (it.type === "edge") {
        if (it.kz) {
          ctx.strokeStyle = pal.red; ctx.globalAlpha = 0.96; ctx.lineWidth = 2.8;
        } else {
          ctx.strokeStyle = pal.field; ctx.globalAlpha = 0.25 + 0.42 * cool; ctx.lineWidth = 1.15;
        }
        ctx.beginPath(); ctx.moveTo(it.p1.sx, it.p1.sy); ctx.lineTo(it.p2.sx, it.p2.sy); ctx.stroke();
        ctx.globalAlpha = 1.0;
      } else {
        const r = it.kz ? 6.2 : (isKZ ? 4.0 : 5.0);
        ctx.fillStyle = it.kz ? pal.red : (it.pol === 0 ? pal.pink : pal.field);
        ctx.beginPath(); ctx.arc(it.p.sx, it.p.sy, r, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = pal.bg; ctx.lineWidth = 0.9; ctx.stroke();
      }
    }

    if (isKZ) {
      document.getElementById("m3dK1").textContent = currentLang === "ru" ? "Петля КЗ (Казимир)" : "KZ Loop (Casimir)";
      document.getElementById("m3dV1").textContent = "+13.4% (p=5e-5)";
      document.getElementById("m3dK2").textContent = currentLang === "ru" ? "Изб. запутанность" : "Excess MI I(i:j)";
      document.getElementById("m3dV2").textContent = "+28.5% | 3D +31.4%";
    } else {
      const errNow = Math.round(140 * Math.pow(1.0 - cool, 2.2));
      const chshNow = (2.34 + 0.4884 * Math.pow(cool, 1.4)).toFixed(4);
      document.getElementById("m3dK1").textContent = currentLang === "ru" ? "Дефекты E_geom" : "Defect Energy E";
      document.getElementById("m3dV1").textContent = errNow === 0 ? "0 (Exact E=0!)" : String(errNow);
      document.getElementById("m3dK2").textContent = currentLang === "ru" ? "Белл CHSH(5)" : "Bell CHSH(5)";
      document.getElementById("m3dV2").textContent = chshNow;
    }
  }
"""


def patch_index_html():
    path = os.path.join("docs", "index.html")
    with open(path, "r", encoding="utf-8") as f:
        s = f.read().replace("\r\n", "\n")

    # 1. Clean title + meta description + OpenGraph
    title_block = (
        "<title>The Monostring Hypothesis — Interactive Physics Lab (Parts I–XL, v21.8.0)</title>\n"
        '<meta name="description" content="Real-time Float64 2D &amp; 3D browser physics lab accompanying a 40-part computational theoretical physics study (23 theorems, 35 artifacts, Lean 4 formal proofs, W3C WebMCP).">\n'
        '<meta property="og:title" content="The Monostring Hypothesis — Interactive Physics Lab (v21.8.0)">\n'
        '<meta property="og:description" content="60 FPS Float64 simulations of solitons, Resonance Sieve, MERA spacetime, Dirac-Yukawa QFT, and U(1) emergent 2D/3D space crystallization.">'
    )
    if 'property="og:title"' not in s:
        s, n_t = re.subn(r"<title>[^<]*</title>", title_block, s, count=1)
        assert n_t == 1, "title tag not found in index.html"
    else:
        s, _ = re.subn(r"<title>[^<]*</title>", "<title>The Monostring Hypothesis — Interactive Physics Lab (Parts I–XL, v21.8.0)</title>", s, count=1)

    # 2. Update JSON-LD to v21.8.0
    ld_start = s.index('<script type="application/ld+json">')
    ld_end = s.index("</script>", ld_start) + len("</script>")
    new_ld = (
        '<script type="application/ld+json">\n'
        + json.dumps({
            "@context": "https://schema.org",
            "@type": "SoftwareApplication",
            "name": "The Monostring Hypothesis — Interactive Physics Lab",
            "applicationCategory": "EducationalApplication",
            "operatingSystem": "Web Browser",
            "softwareVersion": "21.8.0",
            "url": "https://lebedeviv.github.io/monostring-hypothesis/",
            "codeRepository": "https://github.com/LebedevIV/monostring-hypothesis",
            "sameAs": "https://doi.org/10.5281/zenodo.18890266",
            "license": "https://opensource.org/licenses/MIT",
            "author": {
                "@type": "Person",
                "name": "Igor V. Lebedev",
                "identifier": "https://orcid.org/0009-0007-8694-0771",
            },
            "description": "Real-time Float64 browser physics lab accompanying a 40-part computational physics investigation (23 theorems, 35 documented numerical artifacts, 5 Lean 4 formal sections, Part XXXVIII Physica D 2-DOF soliton broadening, 1.64M-D two-field QFT, 1.95M-D 2D QED3, and Parts XXXIX-XL U(1) emergent 2D/3D space crystallization, Van Hove 3D selection & Kibble-Zurek scaling). Exposes 8 validated semantic tools via W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI, hardened same-window postMessage, agent-tools.json, and llms.txt.",
        }, indent=2)
        + "\n</script>"
    )
    s = s[:ld_start] + new_ld + s[ld_end:]

    # 3. Clean <noscript> static discovery layer for non-JS crawlers
    noscript_idx = (
        '<body data-level="advanced">\n'
        '<noscript><div class="noscript-discovery">'
        '<strong>The Monostring Hypothesis — Interactive Physics Lab (v21.8.0):</strong> '
        '40-part computational theoretical physics study (23 theorems, 35 artifacts, Lean 4 formal proofs, '
        '2-DOF soliton broadening, 1.64M-D two-field QFT, 1.95M-D 2D QED3, and U(1) emergent 2D/3D space crystallization). '
        'Enable JavaScript for live 60 FPS simulations, or read machine-readable specs: '
        '<a href="llms.txt">llms.txt</a> · <a href="agent-tools.json">agent-tools.json</a> · '
        '<a href=".well-known/agent-skills/monostring-web-lab/SKILL.md">SKILL.md</a> · '
        '<a href="genesis.html">9-Act Genesis Storyboard</a> · '
        '<a href="https://github.com/LebedevIV/monostring-hypothesis">GitHub Repository</a>.'
        '</div></noscript>'
    )
    if "<noscript>" not in s:
        s = must_replace(s, '<body data-level="advanced">', noscript_idx, "index.html <noscript>")

    # 4. Fix extra orphan </div> before <main>
    s = s.replace("</div>\n</div>\n\n<main>", "</div>\n\n<main>")

    # 5. Clean WAI-ARIA roles & update counters to v21.8.0 (40/23/35)
    if 'role="tablist"' not in s:
        s = must_replace(s, '<nav class="tabs">', '<nav class="tabs" role="tablist" aria-label="Physics Simulations">', "index.html tablist")
        s = s.replace('<button class="tab-btn active" data-tab="tab-dsg"', '<button class="tab-btn active" role="tab" aria-selected="true" aria-controls="tab-dsg" data-tab="tab-dsg"')
        s = s.replace('<button class="tab-btn" data-tab="tab-sieve"', '<button class="tab-btn" role="tab" aria-selected="false" aria-controls="tab-sieve" data-tab="tab-sieve"')
        s = s.replace('<button class="tab-btn" data-tab="tab-mera"', '<button class="tab-btn" role="tab" aria-selected="false" aria-controls="tab-mera" data-tab="tab-mera"')
        s = s.replace('<button class="tab-btn" data-tab="tab-qft"', '<button class="tab-btn" role="tab" aria-selected="false" aria-controls="tab-qft" data-tab="tab-qft"')
        s = s.replace('<button class="tab-btn tab-3d" data-tab="tab-3d"', '<button class="tab-btn tab-3d" role="tab" aria-selected="false" aria-controls="tab-3d" data-tab="tab-3d"')

    s = s.replace("38 Experiments · 21 Theorems · 33 Artifacts", "40 Experiments · 23 Theorems · 35 Artifacts")
    s = s.replace("38 экспериментов · 21 теорема · 33 артефакта", "40 экспериментов · 23 теоремы · 35 артефактов")
    s = s.replace("(v21.4.0)", "(v21.8.0)")
    s = s.replace(
        "Reference Benchmarks (v21.4.0 | 38 parts, 21 theorems, 33 artifacts):",
        "Reference Benchmarks (v21.8.0 | 40 parts, 23 theorems, 35 artifacts, 5 Lean 4 sections):",
    )

    # 6. Add 4th 3D Scene button & sub-controls in Tab 5
    if 'id="sc3dCrystal"' not in s:
        s = must_replace(
            s,
            'data-en="3. 3D Whirlpool Split (W=4 → 4×1)" data-ru="3. 3D Деление вихря (W=4 → 4 воронки)">3. 3D Whirlpool Split (W=4 → 4×1)</button>',
            'data-en="3. 3D Whirlpool Split (W=4 → 4×1)" data-ru="3. 3D Деление вихря (W=4 → 4 воронки)">3. 3D Whirlpool Split (W=4 → 4×1)</button>\n'
            '          <button class="btn" id="sc3dCrystal"\n'
            '                  data-en="4. 3D U(1) Space Crystal &amp; KZ Loop (XXXIX–XL)" data-ru="4. 3D U(1)-кристалл и петля КЗ (XXXIX–XL)">4. 3D U(1) Space Crystal &amp; KZ Loop (XXXIX–XL)</button>',
            "index.html 4th 3D scene button",
        )
        s = must_replace(
            s,
            '        <div id="sub3dVortex" style="display:none;" class="btn-row">\n'
            '          <button class="btn ok active-mode" id="v3dFission" data-en="Topological W=4 → 4×1" data-ru="Топологический вихрь W=4 → 4×1">Topological W=4 → 4×1</button>\n'
            '          <button class="btn warn" id="v3dDerrick" data-en="Scalar Ring Collapse (Derrick)" data-ru="Коллапс скалярного кольца (Деррик)">Scalar Ring Collapse (Derrick)</button>\n'
            '          <button class="btn" id="v3dRestart" data-en="Restart" data-ru="Заново">Restart</button>\n'
            '        </div>',
            '        <div id="sub3dVortex" style="display:none;" class="btn-row">\n'
            '          <button class="btn ok active-mode" id="v3dFission" data-en="Topological W=4 → 4×1" data-ru="Топологический вихрь W=4 → 4×1">Topological W=4 → 4×1</button>\n'
            '          <button class="btn warn" id="v3dDerrick" data-en="Scalar Ring Collapse (Derrick)" data-ru="Коллапс скалярного кольца (Деррик)">Scalar Ring Collapse (Derrick)</button>\n'
            '          <button class="btn" id="v3dRestart" data-en="Restart" data-ru="Заново">Restart</button>\n'
            '        </div>\n'
            '        <div id="sub3dCrystal" style="display:none;" class="btn-row">\n'
            '          <button class="btn ok active-mode" id="cr3dRose" data-en="Chaos → Exact E=0 2D Rose" data-ru="Хаос → Идеальная 2D-роза (E=0)">Chaos → Exact E=0 2D Rose</button>\n'
            '          <button class="btn warn" id="cr3dKZ" data-en="Kibble–Zurek Loop (+13.4% Casimir)" data-ru="Петля Киббла–Зурека (+13.4% Казимир)">Kibble–Zurek Loop (+13.4% Casimir)</button>\n'
            '        </div>',
            "index.html 4th 3D scene subcontrols",
        )

    # 7. Update PopSci counts + Pro table (clean </tbody> anchor!)
    s = s.replace(
        "Across 36 computational experiments, we completely falsified our early classical models (catching 30 subtle numerical traps along the way!)",
        "Across 40 computational experiments, we completely falsified our early classical models (catching 35 subtle numerical traps along the way!)",
    )
    s = s.replace(
        "В 36 вычислительных экспериментах мы честно и полностью опровергли ранние классические модели (поймав по пути 30 хитрых численных ловушек!)",
        "В 40 вычислительных экспериментах мы честно и полностью опровергли ранние классические модели (поймав по пути 35 хитрых численных ловушек!)",
    )
    s = s.replace("30 real numerical traps", "35 real numerical traps").replace("30 реальных вычислительных ловушек", "35 реальных вычислительных ловушек")
    s = s.replace("Paper1_PhysicaD_GoldStandard_Elsevier.pdf", "Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf")
    s = s.replace("30 artifacts cataloged.", "35 artifacts cataloged.")

    if "Part XXXIX" not in s:
        p39_40_rows = (
            '          <tr>\n'
            '            <td><strong>Part XXXIX</strong><br>(Emergent 2D/3D Space)</td>\n'
            '            <td>Zero-hidden-coordinate self-folding U(1) fermion graph; balanced MH, Christen–Fox PT (100&times;) &amp; 69.4M Dual-T4 GPU moves up to 2D N=100 &amp; bulk 3D N=216=6&sup3; (p<sub>0</sub>=4).</td>\n'
            '            <td>Exact tension law k*(T<sub>0</sub>)&approx;(0.45/T<sub>0</sub>)&sup2; &amp; EPR dimers (CHSH=2&radic;2); U(1) bipartiteness dissolves 5-cycle glass (<strong>#34</strong>): 2D 62&ndash;63/64 plaquettes (d<sub>s</sub>=2.44, CHSH=2.770, ER=EPR 1.97&times;10<sup>15</sup>&times;), bulk 3D 589/648 faces; frozen Kibble&ndash;Zurek loops carry +13.4%&ndash;16.7% Casimir well &amp; +28.5%&ndash;36.7% MI (p&le;10<sup>&minus;4</sup>).</td>\n'
            '            <td><a href="https://github.com/LebedevIV/monostring-hypothesis/tree/main/scripts/part39" target="_blank">scripts/part39</a> &middot; <a href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/part39_self_folding_monostring_ru.md" target="_blank">Report</a></td>\n'
            '          </tr>\n'
            '          <tr>\n'
            '            <td><strong>Part XL</strong><br>(Lean 4 + Van Hove 3D + KZ)</td>\n'
            '            <td>Dimension-blind curvature R<sub>uv</sub>=p<sub>uv</sub>&minus;max(0,(k<sub>u</sub>+k<sub>v</sub>)/2&minus;2)=0 (Lean 4); Kesten&ndash;McKay L&sup2; Casimir theory; 1,312 Dual-T4 quenches &amp; intensive FSS (&tau;<sub>Q</sub>/M=400).</td>\n'
            '            <td>Lean 4 forbids odd valences (&not;(2|k(k&minus;2))); <strong>Van Hove 3D selection</strong> skips 2D (&Delta;<sub>2&rarr;3</sub>=0.1919, 5.1&times; wider than 4D); 0-param 2D Casimir slope +0.0541 (exact 4-digit match); 3D transverse dislocation attraction (&minus;0.0133); KZ power laws R&sup2;=0.997 (2D) &amp; 0.995 (3D); 26.6% exact E=0 twisted 2D tori at N=36 (CHSH=2.8284); <strong>#35</strong>.</td>\n'
            '            <td><a href="https://github.com/LebedevIV/monostring-hypothesis/tree/main/scripts/part40" target="_blank">scripts/part40</a> &middot; <a href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/part40_quantized_dimensions_kz_casimir_ru.md" target="_blank">Report</a> &middot; <a href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/research_log/INDEX_DECISION_SPINE.md" target="_blank">Decision Log</a></td>\n'
            '          </tr>\n'
        )
        s = must_replace(s, "        </tbody>", p39_40_rows + "        </tbody>", "index.html Pro table Parts XXXIX-XL")

    # 8. Refine Dark Graphite canvas palette + aria-selected sync
    s = must_replace(
        s,
        '    isLight: false, bg: "#070b14", subBg: "#0b1120", border: "#253451", grid: "#18243b",\n'
        '    dash: "#2b3f63", text: "#e2e8f0", muted: "#94a3b8", field: "#38bdf8",',
        '    isLight: false, bg: "#090b0f", subBg: "#11141a", border: "#282e38", grid: "#1c212b",\n'
        '    dash: "#333b4a", text: "#dde2ea", muted: "#848e9e", field: "#6ea8d6",',
        "index.html graphite canvas palette",
    )
    if 'aria-selected' not in s[s.index("function activateTab"): s.index("function activateTab") + 450]:
        s = must_replace(
            s,
            '  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.getAttribute("data-tab") === tabId));',
            '  document.querySelectorAll(".tab-btn").forEach(b => {\n'
            '    const on = b.getAttribute("data-tab") === tabId;\n'
            '    b.classList.toggle("active", on);\n'
            '    b.setAttribute("aria-selected", on ? "true" : "false");\n'
            '  });',
            "index.html aria-selected sync",
        )

    # 9. Wire 4th 3D Scene inside LAB3D
    if "renderCrystal3D" not in s:
        s = must_replace(s, "  function update3DNote() {", CRYSTAL_3D_JS_RENDER + "\n  function update3DNote() {", "index.html insert renderCrystal3D")
        crystal_note = (
            '      },\n'
            '      crystal: {\n'
            '        en: "Scene 4 (Parts XXXIX–XL): Zero hidden coordinates! Watch a dimensionless U(1) bipartite random graph cool into an exact E=0 18-fold twisted 2D torus rose (eternal CHSH=2.8284), or inspect a frozen 10-node Kibble–Zurek loop carrying a +13.4% Casimir energy well (p=5e-5; 3D N=216 +14.7%)!",\n'
            '        ru: "Сцена 4 (Parts XXXIX–XL): Ноль скрытых координат! Смотри, как безразмерный U(1)-хаос сам остывает в идеальную 18-гранную 2D-розу (E=0, вечный Белл CHSH=2.8284), или переключи на вмороженную 10-узловую петлю Киббла–Зурека с ямой Казимира +13.4% (p=5e-5; в 3D N=216 +14.7%)!"\n'
            '      }\n'
            '    };\n'
            '    nb.setAttribute("data-en", texts[scene].en);'
        )
        s = must_replace(s, '      }\n    };\n    nb.setAttribute("data-en", texts[scene].en);', crystal_note, "index.html 4th 3D scene note")
        s = must_replace(
            s,
            '    ["sc3dTramp", "sc3dMera", "sc3dVortex"].forEach(id => document.getElementById(id).classList.remove("active-mode"));',
            '    ["sc3dTramp", "sc3dMera", "sc3dVortex", "sc3dCrystal"].forEach(id => document.getElementById(id).classList.remove("active-mode"));',
            "index.html switchScene button list",
        )
        s = must_replace(
            s,
            '    document.getElementById("sub3dVortex").style.display = sc === "vortex" ? "flex" : "none";',
            '    document.getElementById("sub3dVortex").style.display = sc === "vortex" ? "flex" : "none";\n'
            '    document.getElementById("sub3dCrystal").style.display = sc === "crystal" ? "flex" : "none";\n'
            '    if (sc === "crystal") crTime = 0.0;',
            "index.html switchScene sub3dCrystal",
        )
        s = must_replace(
            s,
            '  document.getElementById("sc3dVortex").addEventListener("click", () => switchScene("vortex", "sc3dVortex"));',
            '  document.getElementById("sc3dVortex").addEventListener("click", () => switchScene("vortex", "sc3dVortex"));\n'
            '  document.getElementById("sc3dCrystal").addEventListener("click", () => switchScene("crystal", "sc3dCrystal"));\n'
            '  document.getElementById("cr3dRose").addEventListener("click", e => {\n'
            '    crSub = "anneal"; crTime = 0.0;\n'
            '    e.target.classList.add("active-mode"); document.getElementById("cr3dKZ").classList.remove("active-mode");\n'
            '  });\n'
            '  document.getElementById("cr3dKZ").addEventListener("click", e => {\n'
            '    crSub = "kz_loop";\n'
            '    e.target.classList.add("active-mode"); document.getElementById("cr3dRose").classList.remove("active-mode");\n'
            '  });',
            "index.html 4th 3D scene listeners",
        )
        s = must_replace(
            s,
            '    if (scene === "tramp") renderTrampoline(pal);\n'
            '    else if (scene === "mera") renderMera3D(pal);\n'
            '    else renderVortex3D(pal);',
            '    if (scene === "tramp") renderTrampoline(pal);\n'
            '    else if (scene === "mera") renderMera3D(pal);\n'
            '    else if (scene === "crystal") renderCrystal3D(pal);\n'
            '    else renderVortex3D(pal);',
            "index.html LAB3D tick dispatch",
        )

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(f"[4/6] Updated {path} (v21.8.0, WAI-ARIA, <noscript>, 4th 3D Scene: U(1) Crystal & KZ Loop).")
    check_inline_js(path)


# =============================================================================
# 7. Patch docs/genesis.html (9 Acts: New Act 7 Parts XXXIX-XL + Epilogue Act 8)
# =============================================================================

ACT7_EMERGENT_HTML = r"""    <!-- ACT 7 (NEW: PARTS XXXIX-XL!) -->
    <article class="act-card" data-act="7" id="act-7">
      <div class="act-meta">
        <span class="act-num" data-en="Act 7 · Space Without Coordinates (Parts XXXIX–XL)" data-ru="Акт 7 · Пространство без координат (Части XXXIX–XL)">Act 7 · Space Without Coordinates (Parts XXXIX–XL)</span>
        <span class="status-badge st-prv" data-en="🟢 Verified Physics + Lean 4" data-ru="🟢 Проверенная физика + Lean 4">🟢 Verified Physics + Lean 4</span>
      </div>
      <h2 data-en="Self-Folding U(1) Space, Why 3D Wins (Van Hove) &amp; Kibble–Zurek Loops"
          data-ru="Самосклеивание пространства из U(1)-хаоса, выбор 3D (Ван Хов) и петли Киббла–Зурека">
          Self-Folding U(1) Space, Why 3D Wins (Van Hove) &amp; Kibble–Zurek Loops
      </h2>
      <p class="only-basic"
         data-en="Wait — in Acts 2–6 we still placed nodes onto a pre-built grid! What if we delete ALL coordinates (x, y, z) and start from pure dimensionless U(1) chaos? Remarkably, as the soup cools under constant link tension and flat-face monogamy, smooth 2D and true 3D spaces crystallize by themselves — even forming an exact zero-defect 18-fold mathematical rose (N=36) where Bell pairs survive forever! Even stranger: quantum physics naturally skips 2D and favors 3D space (5× wider stability window than 4D), while frozen topological loops act like Casimir energy wells!"
         data-ru="Погоди — но в Актах 2–6 мы всё ещё сажали узлы на готовую решётку! А что, если стереть ВСЕ координаты (x, y, z) и стартовать из чистого безразмерного U(1)-хаоса? Поразительно, но при остывании под постоянным натяжением и моногамией граней гладкие 2D и объёмное 3D пространства выкристаллизовываются САМИ — вплоть до бездефектной 18-гранной розы (N=36), где пары Белла живут вечно! Более того, из-за квантового эффекта Ван Хова природа перепрыгивает 2D и выделяет 3D (окно в 5× шире 4D), а вмороженные петли несут яму энергии Казимира!">
      </p>
      <p class="only-adv"
         data-en="Parts XXXIX–XL (69.4M + 1,312-quench Kaggle Dual-T4 runs + Lean 4): Imposing U(1) bipartiteness (A(+) ↔ B(−) from 1→2 division) + dual monogamy dissolves 5-cycle topological glass (#34) and self-crystallizes 2D space (N=64: 62–63/64 plaquettes, d_s=2.44, CHSH=2.770, ER=EPR 1.97×10¹⁵×; N=100: 91/100) and bulk 3D space (N=216=6³, strict p₀=4: 589/648 3D faces, d_s=3.83 vs 3.64). Dimension-blind zero curvature R_uv = p_uv − max(0,(k_u+k_v)/2−2) = 0 forbids odd valences (proven in Lean 4), while the 2D Van Hove log-singularity skips d=2 directly into d=3!"
         data-ru="Части XXXIX–XL (69.4M ходов + 1 312 квенчей на Kaggle Dual-T4 + Lean 4): U(1)-двудольность (A(+) ↔ B(−) из деления 1→2) + дуальная моногамия растворяют 5-угольное стекло (#34) и кристаллизуют 2D (N=64: 62–63/64 ячеек, d_s=2.44, CHSH=2.770, ER=EPR 1.97×10¹⁵×; N=100: 91/100) и объёмное 3D (N=216=6³, строго p₀=4: 589/648 граней, d_s=3.83 vs 3.64). Размерностно-слепая кривизна R_uv = 0 запрещает все нечётные валентности (доказано в Lean 4), а сингулярность Ван Хова в 2D вытесняет d=2 напрямую в d=3!">
      </p>
      <p class="only-pro"
         data-en="Parts XXXIX–XL (Theorems 22–23, Artifacts #34–#35, Lean 4 Sec. 5): Balanced MH confirms k*(T₀)≈(0.45/T₀)² &amp; EPR dimers (CHSH=2√2). Lean 4 proves ¬(2 ∣ k(k−2)) for odd k ≥ 3, quantizing flat spaces to k=2d. Exact Z^d integrals reveal Van Hove 3D selection (Δ₁→₂=0.1740 &lt; Δ₂→₃=0.1919 &gt; Δ₃→₄=0.1422; 3D window 5.1× wider than 4D). Zero-parameter Kesten–McKay L² cubic expansion matches 2D Casimir defect slope +0.0541 to 4 digits (+13.4%–16.7% well, +28.5%–36.7% MI, p≤10⁻⁴ in 2D &amp; 3D). Dual-T4 proves Kibble–Zurek scaling ρ_sq ~ τ_Q^(−0.224) (R²=0.9971, 2D) &amp; τ_Q^(−0.290) (R²=0.9885, 3D), with 26.6% exact E=0 flat twisted 2D tori at N=36 (E/N=−0.8101, CHSH=2.8284)."
         data-ru="Части XXXIX–XL (Теоремы 22–23, Артефакты #34–#35, Lean 4 разд. 5): Точный MH подтверждает k*(T₀)≈(0.45/T₀)² и ЭПР-димеры (2√2). Lean 4 доказывает ¬(2 ∣ k(k−2)) при нечётном k ≥ 3 (квантование k=2d). Сингулярность Ван Хова в 2D вытесняет d=2 (Δ₁→₂=0.1740 &lt; Δ₂→₃=0.1919 &gt; Δ₃→₄=0.1422; окно 3D в 5.1× шире 4D). 0-параметрический расчёт Кестена — Маккея совпадает с 2D-наклоном Казимира +0.0541 до 4-го знака (+13.4%–16.7%, p≤10⁻⁴). КЗ-скейлинг R²=0.9971 (2D) и 0.9954 (3D); 26.6% точных E=0 скрученных 2D-торов при N=36 (E/N=−0.8101, вечный CHSH=2.8284).">
      </p>
      <div class="eq-box only-adv">
        ℛ_uv = p_uv − max(0, (k_u+k_v)/2 − 2) = 0  ⇒  k = 2d (Lean 4)  |  Δ₂→₃ = 0.1919 &gt; Δ₁→₂ = 0.1740 (3D Wins!)
        <div class="eq-gloss" data-en="Zero hidden coordinates: odd valences forbidden; Van Hove singularity selects 3D; Kibble–Zurek law R² = 0.997." data-ru="Ноль скрытых координат: нечётные степени запрещены; Ван Хов выбирает 3D; закон Киббла–Зурека R² = 0.997."></div>
      </div>
      <div class="eq-box only-pro">
        Lean 4: ¬(2 ∣ k*(k−2)) | Dual-T4 KZ: β_2D = 0.224±0.005 (R²=0.9971), β_3D = 0.290±0.018 (R²=0.9885) | Casimir slope: +0.0541 exact
      </div>
      <div class="artifact-callout deadend-only hide-basic">
        <strong data-en="Artifacts #34 &amp; #35 (Gluing Traps &amp; Echo/FSS Checks):" data-ru="Артефакты #34 и #35 (Ловушки склейки, эхо и FSS):"></strong>
        <span data-en=" Naive linear cycle bonuses fragment space via non-convexity (0.082 &lt; 0.099) and blind gluing jams in 5-cycle glass (#34); 3D antipodal (4,4,4) Fermi echo (+0.257) and unnormalized total-step FSS were caught and resolved via mass screening and intensive τ_Q/M = 400 sweeps/bond (#35)."
              data-ru=" Наивные бонусы на циклы рвут мир (невыпуклость 0.082 &lt; 0.099), а слепая склейка вязнет в 5-цикловом стекле (#34); 3D антиподальное эхо (+0.257) и ненормированный FSS разоблачены массой m и интенсивным τ_Q/M = 400 (#35)."></span>
      </div>
      <div class="act-footer">
        <a class="lab-jump" href="index.html?tab=3d" data-en="🧊 Spin 3D U(1) Crystal Rose in Lab →" data-ru="🧊 Покрутить 3D U(1)-розу в Лаборатории →">🧊 Spin 3D U(1) Crystal Rose in Lab →</a>
        <a class="lab-jump" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/formal/MonostringTheorems.lean" target="_blank" data-en="🛡️ Lean 4 Proof →" data-ru="🛡️ Доказательство Lean 4 →">🛡️ Lean 4 Proof →</a>
      </div>
    </article>"""


SCENE7_EMERGENT_JS = r"""
const gRand36 = [];
(function seedGen36() {
  let sd = 20261225;
  function rn() { sd = (sd * 1664525 + 1013904223) >>> 0; return (sd / 4294967296) * 2.0 - 1.0; }
  for (let i = 0; i < 36; i++) gRand36.push([rn() * 1.65, rn() * 1.65, rn() * 1.15]);
})();

function drawScene7(pal, t) {
  // Left: Live 3D U(1) Chaos -> Exact E=0 18-Fold Twisted 2D Torus Rose (N=36, Parts XXXIX-XL!)
  const cool = Math.min(1.0, Math.max(0.0, 0.55 - 0.55 * Math.cos(t * 0.62)));
  const L = 6, Rmaj = 1.28, Rmin = 0.44, twist = Math.PI / 3.0;
  const cxL = 225, cyL = 250;
  const pts = [], pols = [];
  for (let ix = 0; ix < L; ix++) {
    for (let iy = 0; iy < L; iy++) {
      const idx = ix * L + iy;
      const u = (ix / L) * Math.PI * 2.0;
      const v = (iy / L) * Math.PI * 2.0 + (ix / L) * twist;
      const tx = (Rmaj + Rmin * Math.cos(v)) * Math.cos(u);
      const ty = (Rmaj + Rmin * Math.cos(v)) * Math.sin(u);
      const tz = Rmin * Math.sin(v);
      const rp = gRand36[idx];
      pts.push(proj3D(rp[0] * (1 - cool) + tx * cool, rp[1] * (1 - cool) + ty * cool, rp[2] * (1 - cool) + tz * cool, cxL, cyL, 380));
      pols.push((ix + iy) % 2);
    }
  }
  const items = [];
  for (let ix = 0; ix < L; ix++) {
    for (let iy = 0; iy < L; iy++) {
      const u = ix * L + iy, v1 = ((ix + 1) % L) * L + iy, v2 = ix * L + ((iy + 1) % L);
      items.push({ type: "e", p1: pts[u], p2: pts[v1], d: 0.5 * (pts[u].depth + pts[v1].depth) });
      items.push({ type: "e", p1: pts[u], p2: pts[v2], d: 0.5 * (pts[u].depth + pts[v2].depth) });
      items.push({ type: "n", p: pts[u], d: pts[u].depth, pol: pols[u] });
    }
  }
  items.sort((a, b) => b.d - a.d);
  for (const it of items) {
    if (it.type === "e") {
      ctx.strokeStyle = pal.accent; ctx.globalAlpha = 0.22 + 0.52 * cool; ctx.lineWidth = 1.25;
      ctx.beginPath(); ctx.moveTo(it.p1.sx, it.p1.sy); ctx.lineTo(it.p2.sx, it.p2.sy); ctx.stroke(); ctx.globalAlpha = 1;
    } else {
      ctx.fillStyle = it.pol === 0 ? pal.pink : pal.accent;
      ctx.beginPath(); ctx.arc(it.p.sx, it.p.sy, 4.8, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.fillStyle = pal.text; ctx.font = "bold 12px monospace";
  ctx.fillText(cool > 0.92 ? "Exact E=0 Twisted 2D Rose (N=36 · CHSH=2.8284!)" : "Cooling U(1) Chaos (0 hidden coordinates)...", 20, 30);
  ctx.fillStyle = pal.muted; ctx.font = "11px monospace";
  ctx.fillText("Lean 4: odd k forbidden | Bulk 3D N=216=6³: 589/648 faces", 20, 48);

  // Right Top: Van Hove 3D Selection Bar Chart (Marginal Dirac Gain Delta|E|/N)
  const rx = 435, ry = 76, rw = 300, rh = 180;
  ctx.fillStyle = pal.sub; ctx.fillRect(rx, ry, rw, rh); ctx.strokeStyle = pal.border; ctx.strokeRect(rx, ry, rw, rh);
  ctx.fillStyle = pal.text; ctx.font = "bold 11.5px monospace";
  ctx.fillText("Van Hove 3D Selection (Marginal Gain):", rx + 12, ry + 20);
  const vhData = [
    { d: "1D", g: 0.637, h: 112, col: pal.muted },
    { d: "2D", g: 0.174, h: 46,  col: pal.red },
    { d: "3D ★", g: 0.192, h: 66, col: pal.green },
    { d: "4D", g: 0.142, h: 36,  col: pal.gold }
  ];
  for (let i = 0; i < 4; i++) {
    const bx = rx + 26 + i * 68, bh = vhData[i].h, by = ry + rh - 28 - bh;
    ctx.fillStyle = vhData[i].col; ctx.fillRect(bx, by, 44, bh);
    ctx.fillStyle = pal.text; ctx.font = "bold 10.5px monospace";
    ctx.fillText(vhData[i].g.toFixed(3), bx + 4, by - 5);
    ctx.fillStyle = pal.muted; ctx.fillText(vhData[i].d, bx + 8, ry + rh - 10);
  }

  // Right Bottom: Kibble-Zurek Power Law & Zero-Param Casimir Summary
  const ky = 276, kh = 192;
  ctx.fillStyle = pal.sub; ctx.fillRect(rx, ky, rw, kh); ctx.strokeStyle = pal.border; ctx.strokeRect(rx, ky, rw, kh);
  ctx.fillStyle = pal.green; ctx.font = "bold 11.5px monospace";
  ctx.fillText("Dual-T4 KZ Scaling & Casimir Law:", rx + 12, ky + 24);
  ctx.fillStyle = pal.text; ctx.font = "11px monospace";
  ctx.fillText("• 2D KZ (896 runs): τ_Q^(−0.224), R²=0.997", rx + 12, ky + 52);
  ctx.fillText("• 3D KZ (N=216=6³): τ_Q^(−0.290), R²=0.989", rx + 12, ky + 76);
  ctx.fillText("• 0-param Casimir: +0.0541 vs +0.0541!", rx + 12, ky + 100);
  ctx.fillText("• KZ Loop Well: +13.4–16.7% (p ≤ 1e-4)", rx + 12, ky + 124);
  ctx.fillText("• 3D Dislocation Attract: V = −0.0133", rx + 12, ky + 148);
  ctx.fillStyle = pal.accent;
  ctx.fillText("3D Stability Window: 5.1× wider than 4D!", rx + 12, ky + 174);
}
"""


def patch_genesis_html():
    path = os.path.join("docs", "genesis.html")
    with open(path, "r", encoding="utf-8") as f:
        s = f.read().replace("\r\n", "\n")

    # 1. Title + Meta + JSON-LD (Schema.org TechArticle)
    genesis_ld = (
        "<title>Genesis Storyboard — 9-Act Journey from One Primordial Oscillation to Emergent 3D Space (v21.8.0)</title>\n"
        '<meta name="description" content="Interactive 9-Act documentary storyboard of the 40-part Monostring Hypothesis study: falsification of classical tori, MERA spacetime, Resonance Sieve, 1.64M-D QFT, 1.95M-D QED3, phi^4 2-DOF solitons, and U(1) emergent 2D/3D space crystallization with Lean 4 proofs.">\n'
        '<meta property="og:title" content="Monostring Genesis Storyboard — 9-Act Science Film Blueprint (v21.8.0)">\n'
        '<meta property="og:description" content="Explore 9 live 60 FPS scenes with Full Journey vs Crystal Cut filtering and 3 audience levels.">\n'
        '<script type="application/ld+json">\n'
        + json.dumps({
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": "Genesis Storyboard — From One Primordial Oscillation to Real Quantum Fields and Emergent 2D/3D Space",
            "version": "21.8.0",
            "url": "https://lebedeviv.github.io/monostring-hypothesis/genesis.html",
            "author": {"@type": "Person", "name": "Igor V. Lebedev", "identifier": "https://orcid.org/0009-0007-8694-0771"},
            "license": "https://opensource.org/licenses/MIT",
            "description": "9-Act scrollytelling documentary storyboard covering 40 computational physics experiments, 23 theorems, 35 artifacts, and 5 Lean 4 formal sections.",
        }, indent=2)
        + "\n</script>"
    )
    if 'application/ld+json' not in s:
        s, n_t = re.subn(r"<title>[^<]*</title>", lambda _m: genesis_ld, s, count=1)
        assert n_t == 1, "title tag not found in genesis.html"

    # 2. Clean <noscript> static discovery block
    if "<noscript>" not in s:
        s = must_replace(
            s,
            '<body data-level="advanced" data-cut="full" data-layout="cinema">',
            '<body data-level="advanced" data-cut="full" data-layout="cinema">\n'
            '<noscript><div class="noscript-discovery">'
            '<strong>Monostring Genesis Storyboard (9 Acts, v21.8.0):</strong> Interactive 60 FPS scientific documentary covering 40 experiments, 23 theorems, 35 artifacts, and Lean 4 formal proofs. '
            'Open <a href="index.html">Interactive Physics Lab</a>, <a href="llms.txt">llms.txt</a>, <a href="agent-tools.json">agent-tools.json</a>, or <a href="https://github.com/LebedevIV/monostring-hypothesis">GitHub Repository</a>.'
            '</div></noscript>',
            "genesis.html <noscript>",
        )

    # 3. Fix orphan </div> + 8-Act -> 9-Act header text
    s = s.replace("</nav>\n</div>\n</div>", "</nav>\n</div>")
    s = s.replace("8-Act Documentary Blueprint", "9-Act Documentary Blueprint")
    s = s.replace("8-актная раскадровка научного фильма", "9-актная раскадровка научного фильма")

    # 4. Insert NEW Act 7 (Parts XXXIX-XL) & renumber old Epilogue Act 7 -> Act 8!
    if 'id="act-8"' not in s:
        s = must_replace(
            s,
            '    <!-- ACT 7 -->\n    <article class="act-card" data-act="7" id="act-7">',
            ACT7_EMERGENT_HTML + '\n\n    <!-- ACT 8 (EPILOGUE) -->\n    <article class="act-card" data-act="8" id="act-8">',
            "genesis.html insert Act 7 & renumber Epilogue to Act 8",
        )
        s = s.replace("Act 7 · Epilogue &amp; Epistemic Map", "Act 8 · Epilogue &amp; Epistemic Map")
        s = s.replace("Акт 7 · Эпилог и границы знания", "Акт 8 · Эпилог и границы знания")
        s = s.replace("(Act 7)", "(Act 8)").replace("(Акт 7)", "(Акт 8)")
        s = s.replace("21 verified theorems, 33 exposed traps", "23 verified theorems, 35 exposed traps")
        s = s.replace("21 проверенной теореме, 33 разоблачённым ловушкам", "23 проверенным теоремам, 35 разоблачённым ловушкам")
        s = s.replace("38 computational parts · 21 theorems · 33 documented numerical artifacts", "40 computational parts · 23 theorems · 35 documented numerical artifacts")
        s = s.replace("38 расчётных частей · 21 теорема · 33 документированных артефакта", "40 расчётных частей · 23 теоремы · 35 документированных артефактов")
        s = s.replace("33 Artifacts Catalog", "35 Artifacts Catalog").replace("Каталог 33 артефактов", "Каталог 35 артефактов")
        s = s.replace("PRE Preprint PDF", "Physica D Preprint PDF").replace("Препринт PRE (PDF)", "Препринт Physica D (PDF)")

    # 5. Update Genesis canvas palette to refined Dark Graphite
    s = must_replace(
        s,
        '  return {\n    isLight: false, bg: "#060a13", sub: "#0d1526", border: "#243452", grid: "#17233a",\n'
        '    text: "#e6edf7", muted: "#94a3b8", accent: "#38bdf8", gold: "#f59e0b",\n'
        '    green: "#22c55e", red: "#ef4444", purple: "#c084fc", pink: "#ec4899",',
        '  return {\n    isLight: false, bg: "#090b0f", sub: "#12151c", border: "#282e38", grid: "#1c212b",\n'
        '    text: "#dde2ea", muted: "#848e9e", accent: "#6ea8d6", gold: "#d49b4b",\n'
        '    green: "#4ead78", red: "#d46565", purple: "#9d85cf", pink: "#c96f9d",',
        "genesis.html graphite canvas palette",
    )

    # 6. Wire 9 Acts (0..8) in JS: getVisibleActs, ACT_META, is3D, drawScene7 + drawScene8, mainLoop, WebMCP!
    s = must_replace(
        s,
        'function getVisibleActs() {\n  return currentCut === "crystal" ? [0, 2, 3, 4, 5, 6, 7] : [0, 1, 2, 3, 4, 5, 6, 7];\n}',
        'function getVisibleActs() {\n  return currentCut === "crystal" ? [0, 2, 3, 4, 5, 6, 7, 8] : [0, 1, 2, 3, 4, 5, 6, 7, 8];\n}',
        "genesis.html getVisibleActs 9 acts",
    )
    if "Act 8: Honest Map" not in s:
        s = must_replace(
            s,
            '  { en: "Act 7: Honest Map of Knowledge Boundaries", ru: "Акт 7: Честная карта границ знания", cls: "st-epi", bEn: "⚖️ Boundaries", bRu: "⚖️ Границы" }\n];',
            '  { en: "Act 7: Emergent U(1) 2D/3D Space & Van Hove 3D", ru: "Акт 7: Самозарождение 2D/3D пространства и Ван Хов", cls: "st-prv", bEn: "🟢 XXXIX–XL + Lean 4", bRu: "🟢 XXXIX–XL + Lean 4" },\n'
            '  { en: "Act 8: Honest Map of Knowledge Boundaries", ru: "Акт 8: Честная карта границ знания", cls: "st-epi", bEn: "⚖️ Boundaries", bRu: "⚖️ Границы" }\n];',
            "genesis.html ACT_META 9 acts",
        )
    s = s.replace(
        "const is3D = (currentAct === 1 || currentAct === 2 || currentAct === 4 || currentAct === 6);",
        "const is3D = (currentAct === 1 || currentAct === 2 || currentAct === 4 || currentAct === 6 || currentAct === 7);",
    )
    s = s.replace("(idx >= 4 && idx <= 6 ? \" dot-green\" : \"\")", "(idx >= 4 && idx <= 7 ? \" dot-green\" : \"\")")

    # CRITICAL: Rename existing Epilogue drawScene7 -> drawScene8 AND insert new drawScene7 (Parts XXXIX-XL)!
    if "function drawScene8(" not in s:
        s = must_replace(
            s,
            "function drawScene7(pal, t) {",
            SCENE7_EMERGENT_JS + "\nfunction drawScene8(pal, t) {",
            "genesis.html insert new drawScene7 & rename Epilogue to drawScene8",
        )
    s = s.replace("38 частей · 21 теорема · 33 артефакта", "40 частей · 23 теоремы · 35 артефактов")
    s = s.replace("38 Parts · 21 Theorems · 33 Artifacts", "40 Parts · 23 Theorems · 35 Artifacts")
    s = s.replace("33 Artifacts Cataloged", "35 Artifacts Cataloged")
    s = s.replace('l4: "Zero-RNG Sieve + Lean 4"', 'l4: "3D Space + Lean 4 (5 sec)"')

    s = must_replace(
        s,
        "  else if (currentAct === 6) drawScene6(pal, gTime);\n  else drawScene7(pal, gTime);",
        "  else if (currentAct === 6) drawScene6(pal, gTime);\n  else if (currentAct === 7) drawScene7(pal, gTime);\n  else drawScene8(pal, gTime);",
        "genesis.html mainLoop 9 acts",
    )
    s = s.replace('version: "21.4.0"', 'version: "21.8.0"')
    s = s.replace('if (!Number.isInteger(n) || n < 0 || n > 7) return { ok: false, error: "act must be 0..7" };',
                  'if (!Number.isInteger(n) || n < 0 || n > 8) return { ok: false, error: "act must be 0..8" };')
    s = s.replace("act: { type: \"integer\", minimum: 0, maximum: 7 },", "act: { type: \"integer\", minimum: 0, maximum: 8 },")
    s = s.replace("Navigates the 8-Act Monostring Genesis Storyboard (goToAct 0..7", "Navigates the 9-Act Monostring Genesis Storyboard (goToAct 0..8")
    s = s.replace("if (n >= 0 && n <= 7) initAct = n;", "if (n >= 0 && n <= 8) initAct = n;")

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(f"[5/6] Updated {path} (9 Acts: added Act 7 Parts XXXIX-XL, JSON-LD, <noscript>, Graphite palette).")
    check_inline_js(path)


# =============================================================================
# 8. Main Orchestrator
# =============================================================================

def main():
    if not os.path.exists("README.md") or not os.path.exists("docs/index.html"):
        print("ERROR: Run from repository root!")
        sys.exit(1)

    print("=" * 88)
    print("UPGRADING MONOSTRING WEB ECOSYSTEM TO v21.8.0 (DARK GRAPHITE + PARALLAX + PARTS XXXIX-XL)")
    print("=" * 88)

    # 1. Write site-shell.css & site-shell.js
    with open(os.path.join("docs", "site-shell.css"), "w", encoding="utf-8", newline="\n") as f:
        f.write(SITE_SHELL_CSS.strip() + "\n")
    with open(os.path.join("docs", "site-shell.js"), "w", encoding="utf-8", newline="\n") as f:
        f.write(SITE_SHELL_JS.strip() + "\n")
    print("[1/6] Wrote refined Dark Graphite docs/site-shell.css & Parallax docs/site-shell.js (v4).")

    # 2. Write agent-tools.json & webmcp-bridge.js
    tools_manifest = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "name": "Monostring Interactive Physics Lab — Agent Tool Manifest",
        "version": "21.8.0",
        "protocol": "monostring.agent.v1",
        "live_url": "https://lebedeviv.github.io/monostring-hypothesis/",
        "adapters": {
            "webmcp": "document.modelContext.registerTool(spec, { signal }) (fallback: navigator.modelContext)",
            "js_api": "window.MonostringLabAPI (call, listTools, getSchema, getState, subscribe, dispose)",
            "postMessage": "same-window JSON-RPC (event.source === window, protocol: 'monostring.agent.v1')",
            "discovery": [
                "https://lebedeviv.github.io/monostring-hypothesis/llms.txt",
                "https://lebedeviv.github.io/monostring-hypothesis/agent-tools.json",
                "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/index.json",
            ],
        },
        "tools": TOOL_SCHEMAS,
    }
    with open(os.path.join("docs", "agent-tools.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(tools_manifest, f, indent=2)
        f.write("\n")

    bridge_js = build_webmcp_bridge_js()
    with open(os.path.join("docs", "webmcp-bridge.js"), "w", encoding="utf-8", newline="\n") as f:
        f.write(bridge_js.strip() + "\n")
    print("[2/6] Wrote v21.8.0 docs/agent-tools.json & docs/webmcp-bridge.js.")

    # 3. Write llms.txt, HARNESS_ARCHITECTURE.md, monostring-web-lab/SKILL.md (both copies) & exact SHA-256 index.json!
    with open(os.path.join("docs", "llms.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(DOCS_LLMS_TXT.strip() + "\n")
    with open(os.path.join("docs", "HARNESS_ARCHITECTURE.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(HARNESS_ARCH_MD.strip() + "\n")

    assert "\t" not in WEB_SKILL_MD, "Tab found in WEB_SKILL_MD!"
    skill_bytes = (WEB_SKILL_MD.strip() + "\n").encode("utf-8")
    digest = "sha256:" + hashlib.sha256(skill_bytes).hexdigest()

    wk_skill_path = os.path.join("docs", ".well-known", "agent-skills", "monostring-web-lab", "SKILL.md")
    ag_skill_path = os.path.join(".agents", "skills", "monostring-web-lab", "SKILL.md")
    os.makedirs(os.path.dirname(wk_skill_path), exist_ok=True)
    os.makedirs(os.path.dirname(ag_skill_path), exist_ok=True)
    with open(wk_skill_path, "wb") as f:
        f.write(skill_bytes)
    with open(ag_skill_path, "wb") as f:
        f.write(skill_bytes)

    wk_index = {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": "monostring-web-lab",
                "type": "skill-md",
                "description": "Operates the live Monostring Interactive Physics Lab (v21.8.0) via W3C WebMCP (document.modelContext + AbortSignal), window.MonostringLabAPI, or hardened same-window postMessage (monostring.agent.v1), including Parts XXXIX-XL emergent space 3D showcase.",
                "url": "https://lebedeviv.github.io/monostring-hypothesis/.well-known/agent-skills/monostring-web-lab/SKILL.md",
                "digest": digest,
            }
        ],
    }
    wk_index_path = os.path.join("docs", ".well-known", "agent-skills", "index.json")
    with open(wk_index_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(wk_index, f, indent=2)
        f.write("\n")
    print(f"[3/6] Synced llms.txt, HARNESS_ARCHITECTURE.md, SKILL.md (fixed tab bug!) & {digest[:24]}...")

    # 4 & 5. Patch docs/index.html & docs/genesis.html (with inline node --check!)
    patch_index_html()
    patch_genesis_html()

    # 6. Run full 8-check mechanical harness verifier!
    print("\n[6/6] Running scripts/common/verify_harness.py...")
    print("-" * 88)
    proc = subprocess.run([sys.executable, os.path.join("scripts", "common", "verify_harness.py")], check=False)
    print("-" * 88)
    print(f"[HARNESS EXIT CODE]: {proc.returncode}")
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()