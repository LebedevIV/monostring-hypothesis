/**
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
