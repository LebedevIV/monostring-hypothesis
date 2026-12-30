/**
 * Monostring Unified Site Shell v4 (v21.12.0)
 * ==========================================
 * - Subtle 2-layer 3D parallax canvas: distant starfield (0.07x scrollY) + abstract
 *   bipartite U(1) emergent graph (0.18x scrollY), respecting prefers-reduced-motion.
 * - Sticky full-width top chrome NEVER shifts when panel opens/resizes.
 * - Left-side collapsible, drag-resizable navigation panel (9 Genesis Acts + 5 Lab Tabs + v21.12.0 links).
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
        <div class="sd-sec-title" data-en="Papers, Data & AI Specs (v21.12.0)" data-ru="Статьи, данные и ИИ-спеки (v21.12.0)">Papers, Data & AI Specs (v21.12.0)</div>
        <div class="sd-list">
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis" target="_blank" data-en="GitHub Repository (v21.12.0 · 40 Parts)" data-ru="Репозиторий GitHub (v21.12.0 · 40 частей)">GitHub Repository (v21.12.0 · 40 Parts)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PhysicaD_Phi4_DSG_Thermal_Broadening.pdf" target="_blank" data-en="Paper #1 Preprint — φ⁴/DSG (EN PDF)" data-ru="Препринт Статьи №1 — φ⁴/DSG (EN PDF)">Paper #1 Preprint — φ⁴/DSG (EN PDF)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/preprints/Paper1_PRE_Phi4_DSG_Thermal_Broadening_ru.pdf" target="_blank" data-en="Paper #1 Russian Translation (PDF)" data-ru="Статья №1 — перевод на русский (PDF)">Paper #1 Russian Translation (PDF)</a>
          <a class="sd-link" href="https://doi.org/10.5281/zenodo.25504694" target="_blank" data-en="Standalone Soliton Dataset (Zenodo 25504694)" data-ru="Датасет солитонов (Zenodo 25504694)">Standalone Soliton Dataset (Zenodo 25504694)</a>
          <a class="sd-link" href="https://doi.org/10.5281/zenodo.18890266" target="_blank" data-en="Full Archive Concept DOI (18890266)" data-ru="Вечный Concept DOI архива (18890266)">Full Archive Concept DOI (18890266)</a>
          <a class="sd-link" href="https://github.com/LebedevIV/monostring-hypothesis/blob/main/paper/ARTIFACTS_CATALOG.md" target="_blank" data-en="Master Catalogue of 38 Artifacts" data-ru="Сводный каталог 38 артефактов">Master Catalogue of 38 Artifacts</a>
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
