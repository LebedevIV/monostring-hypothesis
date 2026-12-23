/**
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
