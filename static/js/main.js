/* GiR project page */
(function () {
  "use strict";

  const ASSET_VER_BASE = "20261231c";
  const ASSET_VER_V4 = "20261231e";
  const ASSET_VER_LIVE = "20261231x";
  const ASSET_VER_GAL = "20261231h";
  const HF_MODEL_BASE = "https://huggingface.co/kamwoh/gir-web/resolve/main";
  const NOISE_CH = 4;
  const MODEL_TIERS = {
    base: {
      label: "GiR-B (2.31 FID)",
      badge: "Model: <b>GiR-B INT8</b> (2.31 FID)",
      sizeHint: "~269 MB · 34.3 dB vs. fp32",
      priorUrl: `${HF_MODEL_BASE}/gir_prior_ditb_q8.bin`,
      renUrl: `${HF_MODEL_BASE}/gir_renderer_ditb_mg80_q8.bin`,
      priorFile: "gir_prior_ditb_q8.bin",
      renFile: "gir_renderer_ditb_mg80_q8.bin",
      expectedMB: 268.9,
      defaultSteps: 16,
      stateDim: 384,
    },
  };

  // =========================================================================
  // 0. Lazy Video Loading & Viewport Playback
  // =========================================================================
  const lazy = document.querySelectorAll("video[data-src]");
  const load = (v) => {
    if (v.dataset.loaded) return;
    v.src = v.dataset.src;
    v.dataset.loaded = "1";
    v.load();
    if (v.dataset.rate) v.playbackRate = parseFloat(v.dataset.rate);
  };
  const tryPlay = (v) => {
    const p = v.play();
    if (p && p.catch) p.catch(() => {});
  };

  if ("IntersectionObserver" in window) {
    const near = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          load(e.target);
          near.unobserve(e.target);
        }
      });
    }, { rootMargin: "600px 0px" });
    const visible = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        const v = e.target;
        if (e.isIntersecting) {
          load(v);
          if (!v.dataset.paused) tryPlay(v);
        } else if (!v.paused) {
          v.pause();
        }
      });
    }, { threshold: 0.05 });
    lazy.forEach((v) => {
      near.observe(v);
      visible.observe(v);
    });
  } else {
    lazy.forEach((v) => {
      load(v);
      tryPlay(v);
    });
  }

  // Copy BibTeX
  document.querySelectorAll("button[data-copy]").forEach((btn) => {
    const src = document.getElementById(btn.dataset.copy);
    if (!src) return;
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(src.textContent.trim());
        const was = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = was; }, 1400);
      } catch (e) {}
    });
  });

  // Top bar scroll-spy
  const navLinks = Array.from(document.querySelectorAll(".nav-links a"));
  const targets = navLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  const topbar = document.querySelector(".topbar");
  if (targets.length && topbar) {
    let pending = false;
    const mark = () => {
      pending = false;
      const height = topbar.getBoundingClientRect().height;
      document.documentElement.style.setProperty("--topbar-offset", `${height}px`);
      const current = targets.filter((t) => t.getBoundingClientRect().top <= height + 48).pop();
      navLinks.forEach((a) => {
        a.classList.toggle("active", !!current && a.getAttribute("href") === "#" + current.id);
      });
    };
    const scheduleMark = () => {
      if (!pending) {
        pending = true;
        requestAnimationFrame(mark);
      }
    };
    window.addEventListener("scroll", scheduleMark, { passive: true });
    window.addEventListener("resize", scheduleMark);
    window.addEventListener("load", scheduleMark);
    mark();
  }

  // Collapsible abstract
  document.querySelectorAll("button[data-more]").forEach((btn) => {
    const box = document.getElementById(btn.dataset.more);
    if (!box) return;
    const label = btn.dataset.label || btn.textContent;
    btn.addEventListener("click", () => {
      const open = box.hasAttribute("hidden");
      box.toggleAttribute("hidden", !open);
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      btn.textContent = open ? (btn.dataset.openLabel || "Hide") : label;
    });
  });

  // =========================================================================
  // 1. Live In-Browser GiR Studio (WebGPU + SIMD Worker)
  // =========================================================================
  const girCanvas = document.getElementById("gir-canvas");
  if (girCanvas) {
    const ctx = girCanvas.getContext("2d");
    const stageEl = document.getElementById("studio-stage");
    const hwBadge = document.getElementById("live-hw-badge");
    const weightBadge = document.getElementById("live-weight-badge");
    const tierSizeHint = document.getElementById("live-tier-size");
    const tierBtns = Array.from(document.querySelectorAll("[data-live-tier]"));
    const statusTxt = document.getElementById("studio-status-text");
    const statusDot = document.getElementById("studio-dot");
    const timerEl = document.getElementById("studio-timer");
    const barFill = document.getElementById("studio-bar-fill");
    const busyLbl = document.getElementById("studio-busy-lbl");
    const cornerTag = document.getElementById("studio-corner-tag");

    const clsSearch = document.getElementById("live-class-search");
    const clsSelect = document.getElementById("live-class-select");
    const clsIdLbl = document.getElementById("live-cls-id-lbl");
    const seedSInput = document.getElementById("live-seed-s");
    const seedWInput = document.getElementById("live-seed-w");
    const btnRandS = document.getElementById("btn-rand-s");
    const btnRandW = document.getElementById("btn-rand-w");
    const stepBtns = Array.from(document.querySelectorAll("[data-live-steps]"));
    const stepsValEl = document.getElementById("live-steps-val");
    const cfgInput = document.getElementById("live-cfg");
    const cfgValEl = document.getElementById("live-cfg-val");
    const tauInput = document.getElementById("live-tau");
    const tauValEl = document.getElementById("live-tau-val");

    const btnGen = document.getElementById("btn-live-gen");
    const btnReroll = document.getElementById("btn-live-reroll");

    const statBackend = document.getElementById("stat-backend");
    const statPrior = document.getElementById("stat-prior");
    const statRender = document.getElementById("stat-render");

    const hasWebGPU = typeof navigator !== "undefined" && "gpu" in navigator;
    if (hwBadge) {
      hwBadge.innerHTML = hasWebGPU
        ? "Accelerator: <b>WebGPU ready</b>"
        : "Accelerator: <b>WASM SIMD128 CPU</b>";
    }

    const starterImg = new Image();
    starterImg.onload = () => {
      if (!currentState) ctx.drawImage(starterImg, 0, 0, 256, 256);
    };
    starterImg.src = `static/figures/gallery_base/daisy.webp?v=${ASSET_VER_GAL}`;

    let allClasses = [];
    fetch(`static/models/imagenet_classes.json?v=${ASSET_VER_BASE}`)
      .then((r) => r.json())
      .then((arr) => {
        allClasses = arr.map((name, id) => ({ id, name }));
        populateClassDropdown("");
        setClassId(985);
      })
      .catch(() => {});

    function populateClassDropdown(query) {
      if (!clsSelect || !allClasses.length) return;
      const q = query.trim().toLowerCase();
      const prev = parseInt(clsSelect.value || "985", 10);
      const filtered = q
        ? allClasses.filter((c) => c.name.toLowerCase().includes(q) || String(c.id) === q)
        : allClasses;
      const list = filtered.length ? filtered : allClasses;
      clsSelect.innerHTML = list.map((c) => `<option value="${c.id}">${c.id} · ${c.name}</option>`).join("");
      if (list.some((c) => c.id === prev)) clsSelect.value = String(prev);
      syncClassUI();
    }

    function setClassId(id) {
      if (!clsSelect) return;
      if (!Array.from(clsSelect.options).some((o) => parseInt(o.value, 10) === id)) {
        if (clsSearch) clsSearch.value = "";
        populateClassDropdown("");
      }
      clsSelect.value = String(id);
      syncClassUI();
    }

    function syncClassUI() {
      const id = parseInt(clsSelect.value || "985", 10);
      if (clsIdLbl) clsIdLbl.textContent = `Class #${id}`;
    }

    if (clsSearch) clsSearch.addEventListener("input", () => populateClassDropdown(clsSearch.value));
    if (clsSelect) clsSelect.addEventListener("change", syncClassUI);

    let selectedTier = "base";
    let loadedTier = null;
    const loadedTiers = new Set();
    let liveSteps = hasWebGPU ? MODEL_TIERS.base.defaultSteps : 8;

    function syncStepUI(steps) {
      liveSteps = steps;
      stepBtns.forEach((x) => x.classList.toggle("active", parseInt(x.dataset.liveSteps, 10) === steps));
      if (stepsValEl) stepsValEl.textContent = String(steps);
    }
    syncStepUI(liveSteps);

    tierBtns.forEach((b) => {
      b.addEventListener("click", () => {
        const tier = b.dataset.liveTier;
        if (!MODEL_TIERS[tier] || tier === selectedTier) return;
        selectedTier = tier;
        const spec = MODEL_TIERS[tier];
        tierBtns.forEach((x) => x.classList.toggle("active", x === b));
        if (weightBadge) weightBadge.innerHTML = spec.badge;
        if (tierSizeHint) tierSizeHint.textContent = spec.sizeHint;
        syncStepUI(hasWebGPU ? spec.defaultSteps : 8);
        if (statusTxt && !isBusy) {
          statusTxt.textContent = loadedTiers.has(tier)
            ? `Switched to ${spec.label} (cached in memory)`
            : `Ready — click Generate to load ${spec.label}`;
        }
      });
    });

    stepBtns.forEach((b) => {
      b.addEventListener("click", () => {
        syncStepUI(parseInt(b.dataset.liveSteps, 10));
      });
    });
    if (cfgInput && cfgValEl) {
      cfgInput.addEventListener("input", () => { cfgValEl.textContent = parseFloat(cfgInput.value).toFixed(2); });
    }
    if (tauInput && tauValEl) {
      tauInput.addEventListener("input", () => { tauValEl.textContent = parseFloat(tauInput.value).toFixed(2); });
      tauInput.addEventListener("change", () => { if (currentState && !isBusy) runRenderWithCurrentTau(); });
    }

    function mulberry32(seed) {
      let a = seed >>> 0;
      a = Math.imul(a ^ (a >>> 16), 0x45d9f3b) >>> 0;
      a = Math.imul(a ^ (a >>> 16), 0x45d9f3b) >>> 0;
      a = (a ^ (a >>> 16)) >>> 0;
      return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    function randnSeeded(len, seed) {
      const rng = mulberry32(seed);
      const out = new Float32Array(len);
      for (let i = 0; i < len; i += 2) {
        const u1 = Math.max(1e-7, rng());
        const u2 = rng();
        const r = Math.sqrt(-2.0 * Math.log(u1));
        const th = 2.0 * Math.PI * u2;
        out[i] = r * Math.cos(th);
        if (i + 1 < len) out[i + 1] = r * Math.sin(th);
      }
      return out;
    }

    function readSeedInput(el, fallback) {
      if (!el) return fallback;
      const raw = parseInt(el.value, 10);
      const val = Number.isFinite(raw) ? Math.min(999999999, Math.max(0, raw)) : fallback;
      el.value = String(val);
      return val;
    }

    function randomSeedInt() {
      return Math.floor(Math.random() * 900000) + 100000;
    }

    let worker = null;
    let initPromise = null;
    let reqCounter = 0;
    const pendingReqs = new Map();
    let isBusy = false;
    let timerHandle = null;
    let tJobStart = 0;
    let currentState = null;
    let lastRenderedWSeed = 42;
    let baseW = randnSeeded(256 * NOISE_CH, 42);

    function scaledW(tau) {
      const out = new Float32Array(baseW.length);
      for (let i = 0; i < baseW.length; i++) out[i] = baseW[i] * tau;
      return out;
    }

    function startBusyUI(label) {
      isBusy = true;
      tJobStart = performance.now();
      stageEl.classList.add("is-busy");
      if (busyLbl) busyLbl.textContent = label;
      if (statusDot) { statusDot.classList.remove("ok"); statusDot.classList.add("live"); }
      if (statusTxt) statusTxt.textContent = label;
      if (barFill) barFill.style.width = "4%";
      [btnGen, btnReroll, btnRandS, btnRandW].forEach((b) => { if (b) b.disabled = true; });
      const sp = btnGen ? btnGen.querySelector(".btn-spin") : null;
      if (sp) sp.hidden = false;
      clearInterval(timerHandle);
      timerHandle = setInterval(() => {
        if (timerEl) timerEl.textContent = `${((performance.now() - tJobStart) / 1000).toFixed(1)}s`;
      }, 100);
    }

    function stopBusyUI(finalText, ok = true) {
      isBusy = false;
      clearInterval(timerHandle);
      timerHandle = null;
      stageEl.classList.remove("is-busy");
      if (timerEl && tJobStart > 0) timerEl.textContent = `${((performance.now() - tJobStart) / 1000).toFixed(1)}s`;
      if (statusDot) { statusDot.classList.remove("live"); statusDot.classList.toggle("ok", ok); }
      if (statusTxt && finalText) statusTxt.textContent = finalText;
      if (barFill) barFill.style.width = ok ? "100%" : "0%";
      [btnGen, btnReroll, btnRandS, btnRandW].forEach((b) => { if (b) b.disabled = false; });
      const sp = btnGen ? btnGen.querySelector(".btn-spin") : null;
      if (sp) sp.hidden = true;
    }

    function callWorker(payload) {
      return new Promise((resolve, reject) => {
        const reqId = ++reqCounter;
        pendingReqs.set(reqId, { resolve, reject });
        worker.postMessage(Object.assign({}, payload, { reqId }));
      });
    }

    async function ensureWorkerReady() {
      const targetTier = selectedTier;
      if (worker && loadedTier === targetTier) return;
      if (initPromise) {
        await initPromise;
        if (loadedTier === targetTier) return;
      }
      initPromise = (async () => {
        if (!worker) {
          worker = new Worker(`static/js/gir-live-worker.js?v=${ASSET_VER_LIVE}`, { type: "module" });
          worker.onmessage = (ev) => {
            const msg = ev.data;
            if (msg.type === "progress") {
              if (barFill && typeof msg.pct === "number") barFill.style.width = `${msg.pct}%`;
              let txt = "";
              if (msg.phase === "download") txt = `Downloading ${MODEL_TIERS[selectedTier].label}: ${msg.loadedMB} / ${msg.totalMB} MB`;
              else if (msg.phase === "prior") txt = `State Prior (17 tokens) · step ${msg.step}/${msg.total}`;
              else if (msg.phase === "render") txt = `Renderer (256×256) · ${msg.step === msg.total ? "done" : "running…"}`;
              if (txt) {
                if (statusTxt) statusTxt.textContent = txt;
                if (busyLbl) busyLbl.textContent = txt;
              }
              return;
            }
            if (msg.type === "ready") {
              loadedTier = msg.tier || selectedTier;
              loadedTiers.add(loadedTier);
              if (statBackend) statBackend.textContent = `Engine: ${msg.backend}`;
              if (hwBadge) hwBadge.innerHTML = `Active: <b>${msg.backend}</b>`;
              const p = pendingReqs.get(msg.reqId);
              if (p) { pendingReqs.delete(msg.reqId); p.resolve(msg); }
              return;
            }
            if (msg.type === "result") {
              const p = pendingReqs.get(msg.reqId);
              if (p) { pendingReqs.delete(msg.reqId); p.resolve(msg); }
              return;
            }
            if (msg.type === "error") {
              const p = pendingReqs.get(msg.reqId);
              if (p) { pendingReqs.delete(msg.reqId); p.reject(new Error(msg.message)); }
            }
          };
        }
        const spec = MODEL_TIERS[targetTier];
        await callWorker({
          type: "init",
          tier: targetTier,
          expectedMB: spec.expectedMB,
          priorUrl: spec.priorUrl,
          rendererUrl: spec.renUrl,
          priorFallbackUrl: new URL(`static/models/${spec.priorFile}?v=${ASSET_VER_LIVE}`, window.location.href).href,
          rendererFallbackUrl: new URL(`static/models/${spec.renFile}?v=${ASSET_VER_LIVE}`, window.location.href).href,
        });
      })();
      try { await initPromise; } finally { initPromise = null; }
      if (loadedTier !== selectedTier) await ensureWorkerReady();
    }

    function paintRGBA(rgbaBytes, tagText) {
      ctx.putImageData(new ImageData(new Uint8ClampedArray(rgbaBytes), 256, 256), 0, 0);
      if (cornerTag && tagText) cornerTag.textContent = tagText;
    }

    async function runFullGenerate() {
      if (isBusy) return;
      const spec = MODEL_TIERS[selectedTier];
      const classId = parseInt(clsSelect.value || "985", 10);
      const clsName = clsSelect.options[clsSelect.selectedIndex]
        ? clsSelect.options[clsSelect.selectedIndex].textContent.replace(/^\d+\s*·\s*/, "")
        : `Class ${classId}`;
      const sSeed = readSeedInput(seedSInput, 42);
      const wSeed = readSeedInput(seedWInput, 42);
      const tau = parseFloat(tauInput ? tauInput.value : "0.85");
      const cfg = parseFloat(cfgInput ? cfgInput.value : "3.5");
      const needsLoad = loadedTier !== selectedTier;
      startBusyUI(needsLoad ? `Loading ${spec.label}…` : `Generating ${clsName}…`);
      try {
        await ensureWorkerReady();
        const z0 = randnSeeded(17 * spec.stateDim, sSeed);
        baseW = randnSeeded(256 * NOISE_CH, wSeed);
        lastRenderedWSeed = wSeed;
        const res = await callWorker({ type: "generate", classId, steps: liveSteps, cfg, z0, w: scaledW(tau) });
        currentState = new Float32Array(res.sHat);
        paintRGBA(res.rgba, `${clsName} · s=${sSeed}, w=${wSeed}`);
        if (statPrior) statPrior.textContent = `Prior (${liveSteps} steps): ${res.priorMs} ms`;
        if (statRender) statRender.textContent = `Render: ${res.renMs} ms`;
        stopBusyUI(`Generated "${clsName}" (s=${sSeed}, w=${wSeed} · Prior ${res.priorMs} ms + Render ${res.renMs} ms)`, true);
      } catch (err) {
        stopBusyUI(`Error: ${err.message}`, false);
      }
    }

    async function applyWSeedAndRender(wSeed) {
      if (isBusy) return;
      if (seedWInput) seedWInput.value = String(wSeed);
      if (!currentState) { await runFullGenerate(); return; }
      baseW = randnSeeded(256 * NOISE_CH, wSeed);
      lastRenderedWSeed = wSeed;
      if (tauInput && parseFloat(tauInput.value) === 0) {
        tauInput.value = "0.85";
        if (tauValEl) tauValEl.textContent = "0.85";
      }
      const tau = parseFloat(tauInput ? tauInput.value : "0.85");
      startBusyUI(`Rendering w=${wSeed}…`);
      try {
        await ensureWorkerReady();
        const res = await callWorker({ type: "render_only", sHat: currentState, w: scaledW(tau) });
        paintRGBA(res.rgba, `Locked ŝ · w=${wSeed}`);
        if (statPrior) statPrior.textContent = "Prior: 0 ms (locked)";
        if (statRender) statRender.textContent = `Render: ${res.renMs} ms`;
        stopBusyUI(`Re-rendered w=${wSeed} (${res.renMs} ms)`, true);
      } catch (err) {
        stopBusyUI(`Error: ${err.message}`, false);
      }
    }

    async function runPatchReroll() {
      if (isBusy) return;
      const typedW = readSeedInput(seedWInput, lastRenderedWSeed);
      if (currentState && typedW !== lastRenderedWSeed) {
        await applyWSeedAndRender(typedW);
      } else {
        await applyWSeedAndRender(randomSeedInt());
      }
    }

    async function runRenderWithCurrentTau() {
      if (isBusy) return;
      if (!currentState) { await runFullGenerate(); return; }
      const tau = parseFloat(tauInput ? tauInput.value : "0.85");
      startBusyUI(tau === 0 ? "Rendering w = 0 mean…" : `Rendering τ_w = ${tau.toFixed(2)}…`);
      try {
        await ensureWorkerReady();
        const res = await callWorker({ type: "render_only", sHat: currentState, w: scaledW(tau) });
        paintRGBA(res.rgba, tau === 0 ? "Deterministic mean (τ_w = 0)" : `Locked ŝ · τ_w = ${tau.toFixed(2)}`);
        if (statPrior) statPrior.textContent = "Prior: 0 ms (locked)";
        if (statRender) statRender.textContent = `Render: ${res.renMs} ms`;
        stopBusyUI(tau === 0 ? `Rendered w = 0 mean (${res.renMs} ms)` : `Rendered τ_w = ${tau.toFixed(2)} (${res.renMs} ms)`, true);
      } catch (err) {
        stopBusyUI(`Error: ${err.message}`, false);
      }
    }

    if (btnGen) btnGen.addEventListener("click", runFullGenerate);
    if (btnReroll) btnReroll.addEventListener("click", runPatchReroll);
    if (btnRandS) {
      btnRandS.addEventListener("click", () => {
        if (seedSInput) seedSInput.value = String(randomSeedInt());
        if (currentState !== null && !isBusy) runFullGenerate();
      });
    }
    if (btnRandW) {
      btnRandW.addEventListener("click", () => {
        const newW = randomSeedInt();
        if (seedWInput) seedWInput.value = String(newW);
        if (currentState !== null && !isBusy) applyWSeedAndRender(newW);
      });
    }
    if (seedSInput) {
      seedSInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); runFullGenerate(); }
      });
    }
    if (seedWInput) {
      seedWInput.addEventListener("change", () => {
        if (currentState !== null && !isBusy) applyWSeedAndRender(readSeedInput(seedWInput, 42));
      });
      seedWInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          if (currentState !== null && !isBusy) applyWSeedAndRender(readSeedInput(seedWInput, 42));
        }
      });
    }
  }

  // =========================================================================
  // 2. Synced Video Groups (SLERP + Speed-Locked Ortho Control)
  // =========================================================================
  const groups = {};
  document.querySelectorAll("video[data-group]").forEach((v) => {
    (groups[v.dataset.group] = groups[v.dataset.group] || []).push(v);
  });
  const each = (name, f) => (groups[name] || []).forEach(f);
  const syncToggleBtn = (name) => {
    const btn = document.querySelector(`button[data-action="toggle"][data-group="${name}"]`);
    const v = (groups[name] || [])[0];
    if (btn && v) btn.classList.toggle("is-paused", !!v.dataset.paused);
  };

  document.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const name = btn.dataset.group;
      const act = btn.dataset.action;
      each(name, (v) => load(v));
      if (act === "toggle") {
        each(name, (v) => {
          if (v.paused) { delete v.dataset.paused; tryPlay(v); }
          else { v.dataset.paused = "1"; v.pause(); }
        });
        syncToggleBtn(name);
      }
      if (act === "slower") each(name, (v) => { v.playbackRate = Math.max(0.25, v.playbackRate / 2); });
      if (act === "faster") each(name, (v) => { v.playbackRate = Math.min(4, v.playbackRate * 2); });
    });
  });

  Object.keys(groups).forEach((name) => {
    const vs = groups[name];
    const scrubber = document.querySelector(`input[data-scrub-for="${name}"]`);
    vs[0].addEventListener("timeupdate", () => {
      const t = vs[0].currentTime;
      const d0 = vs[0].duration || 0;
      if (vs.length >= 2 && d0 > 0 && !vs[0].paused) {
        vs.slice(1).forEach((v) => {
          const dv = v.duration || 0;
          if (!v.paused && v.readyState >= 2 && dv > 0 && Math.abs(dv - d0) <= 0.35) {
            const diff = Math.abs(v.currentTime - t);
            const wrapDiff = Math.abs(Math.min(diff, Math.abs(dv - diff)));
            if (wrapDiff > 0.35) v.currentTime = t;
          }
        });
      }
      if (scrubber && d0 > 0 && !scrubber.dataset.dragging) {
        scrubber.value = String(Math.round((t / d0) * 1000));
      }
    });
    if (scrubber) {
      scrubber.addEventListener("input", () => {
        scrubber.dataset.dragging = "1";
        each(name, (v) => {
          load(v);
          v.dataset.paused = "1";
          v.pause();
          if (v.duration > 0) v.currentTime = (parseFloat(scrubber.value) / 1000) * v.duration;
        });
        syncToggleBtn(name);
      });
      scrubber.addEventListener("change", () => { delete scrubber.dataset.dragging; });
    }
  });

  // Clickable SLERP Pill Bar (8 pairs + 1 5-class loop)
  const slerpBtns = Array.from(document.querySelectorAll("[data-slerp-pair]"));
  const btnSlerpMid = document.getElementById("btn-slerp-mid");
  let activeSlerpMid = 0.65;
  slerpBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      slerpBtns.forEach((b) => b.classList.toggle("active", b === btn));
      activeSlerpMid = parseFloat(btn.dataset.mid || "0.75");
      each("slerp", (v) => {
        const slot = v.dataset.slot;
        const src = btn.dataset[slot];
        if (!src) return;
        const poster = btn.dataset[slot + "Poster"];
        if (poster) v.poster = poster;
        v.dataset.src = src;
        v.src = src;
        v.dataset.loaded = "1";
        v.load();
        delete v.dataset.paused;
        tryPlay(v);
      });
      syncToggleBtn("slerp");
      const cap = document.querySelector(`[data-caption-for="slerp"]`);
      if (cap && btn.dataset.caption) cap.textContent = btn.dataset.caption;
    });
  });
  if (btnSlerpMid) {
    btnSlerpMid.addEventListener("click", () => {
      const scrubber = document.querySelector(`input[data-scrub-for="slerp"]`);
      each("slerp", (v) => {
        load(v);
        v.dataset.paused = "1";
        v.pause();
        const seekNow = () => {
          v.currentTime = activeSlerpMid;
          if (scrubber && v.duration > 0) scrubber.value = String(Math.round((activeSlerpMid / v.duration) * 1000));
        };
        if (v.readyState >= 1) seekNow();
        else v.addEventListener("loadedmetadata", seekNow, { once: true });
      });
      syncToggleBtn("slerp");
    });
  }

  // Diagnostic 3-tab switcher in #control
  const diagTabs = Array.from(document.querySelectorAll("[data-diag-tab]"));
  diagTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.diagTab;
      diagTabs.forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-diag-pane]").forEach((pane) => {
        pane.toggleAttribute("hidden", pane.dataset.diagPane !== target);
      });
    });
  });

  // =========================================================================
  // 3. Multi-Grid Token Scrubber (1x1 -> 16x16)
  // =========================================================================
  const MG_DATA = {
    "1x1": { label: "1×1 (2 tokens)", rfid: "18.74", gfid: "11.78", note: "1×1 discards spatial coordinates; the renderer invents plausible poses matching global semantics." },
    "2x2": { label: "2×2 (5 tokens)", rfid: "9.35", gfid: "6.24", note: "2×2 captures coarse quadrant layout while fur, web, and foliage textures stay free to vary." },
    "4x4": { label: "4×4 (17 tokens)", rfid: "3.34", gfid: "2.77", note: "4×4 (17 tokens) fixes global pose and layout while leaving fur, web, and grass detail to stochastic rendering." },
    "8x8": { label: "8×8 (65 tokens)", rfid: "2.25", gfid: "3.11", note: "8×8 lowers ground-truth rFID to 2.25, yet raises end-to-end gFID to 3.11 under the same prior budget." },
    "16x16": { label: "16×16 (257 tokens)", rfid: "2.12", gfid: "4.42", note: "Unpooled 16×16 lowers rFID to 2.12, yet raises end-to-end gFID to 4.42 at 257 prior tokens." }
  };
  const mgBtns = Array.from(document.querySelectorAll("[data-mg-grid]"));
  mgBtns.forEach((b) => {
    b.addEventListener("click", () => {
      const g = b.dataset.mgGrid;
      const info = MG_DATA[g];
      if (!info) return;
      mgBtns.forEach((x) => x.classList.toggle("active", x === b));
      for (let r = 0; r < 3; r++) {
        const img = document.getElementById(`mg-active-s${r}`);
        if (img) img.src = `static/figures/mg_${g}_s${r}.webp?v=${ASSET_VER_BASE}`;
      }
      const titleEl = document.getElementById("mg-active-title");
      const rfidEl = document.getElementById("mg-chip-rfid");
      const gfidEl = document.getElementById("mg-chip-gfid");
      const noteEl = document.getElementById("mg-note");
      if (titleEl) titleEl.textContent = info.label;
      if (rfidEl) rfidEl.textContent = info.rfid;
      if (gfidEl) gfidEl.textContent = info.gfid;
      if (noteEl) noteEl.textContent = info.note;
    });
  });

  // =========================================================================
  // 4. 256 -> 512 Transfer: 12 Classes x 3 Samples + Dual Split Curtains
  // =========================================================================
  const stages = Array.from(document.querySelectorAll(".curtain-stage"));
  if (stages.length) {
    let splitPct = 50;
    const applySplit = (pct) => {
      splitPct = Math.max(3, Math.min(97, pct));
      stages.forEach((st) => st.style.setProperty("--split", `${splitPct.toFixed(1)}%`));
    };
    stages.forEach((st) => {
      let dragging = false;
      const updateFromEvent = (e) => {
        const rect = st.getBoundingClientRect();
        if (rect.width <= 0) return;
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        applySplit(((clientX - rect.left) / rect.width) * 100);
      };
      st.addEventListener("pointerdown", (e) => { dragging = true; st.setPointerCapture(e.pointerId); updateFromEvent(e); });
      st.addEventListener("pointermove", (e) => { if (dragging) updateFromEvent(e); });
      st.addEventListener("pointerup", () => { dragging = false; });
      st.addEventListener("pointercancel", () => { dragging = false; });
    });

    const clsBtns512 = Array.from(document.querySelectorAll("[data-ft512-cls]"));
    const slotBtns512 = Array.from(document.querySelectorAll("[data-ft512-slot]"));
    const lbl512 = document.getElementById("ft512-active-lbl");
    let cur512Cls = "tiger";
    let cur512Label = "Bengal Tiger";
    let cur512Slot = 0;

    function update512View() {
      for (let k = 0; k < 3; k++) {
        const th = document.getElementById(`ft512-s${k}-img`);
        if (th) th.src = `static/figures/ft512_3x/${cur512Cls}_s${k}_thumb.webp?v=${ASSET_VER_V4}`;
      }
      const f256 = document.getElementById("ft512-full-256");
      const f512 = document.getElementById("ft512-full-512");
      const c256 = document.getElementById("ft512-crop-256");
      const c512 = document.getElementById("ft512-crop-512");
      if (f256) f256.src = `static/figures/ft512_3x/${cur512Cls}_s${cur512Slot}_full256.webp?v=${ASSET_VER_V4}`;
      if (f512) f512.src = `static/figures/ft512_3x/${cur512Cls}_s${cur512Slot}_full512.webp?v=${ASSET_VER_V4}`;
      if (c256) c256.src = `static/figures/ft512_3x/${cur512Cls}_s${cur512Slot}_crop256.webp?v=${ASSET_VER_V4}`;
      if (c512) c512.src = `static/figures/ft512_3x/${cur512Cls}_s${cur512Slot}_crop512.webp?v=${ASSET_VER_V4}`;
      clsBtns512.forEach((b) => b.classList.toggle("active", b.dataset.ft512Cls === cur512Cls));
      slotBtns512.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.ft512Slot, 10) === cur512Slot));
      if (lbl512) lbl512.textContent = `${cur512Label} · Sample ${cur512Slot + 1}`;
    }

    clsBtns512.forEach((b) => b.addEventListener("click", () => {
      cur512Cls = b.dataset.ft512Cls;
      cur512Label = b.dataset.ft512Label || b.textContent.trim();
      cur512Slot = 0;
      update512View();
    }));
    slotBtns512.forEach((b) => b.addEventListener("click", () => {
      cur512Slot = parseInt(b.dataset.ft512Slot, 10);
      update512View();
    }));
  }

  // =========================================================================
  // 5. Gallery Switcher, Unified 8-Encoder Tabs, Dog (0 PCA) & LIBERO Videos
  // =========================================================================
  const galTierBtns = Array.from(document.querySelectorAll("[data-gal-tier]"));
  const galCatBtns = Array.from(document.querySelectorAll("[data-gal-cat]"));
  const galTiles = Array.from(document.querySelectorAll("#gal-xl-grid .gal-tile"));
  galTiles.forEach((tile) => {
    const img = tile.querySelector("img");
    if (!img) return;
    const m = (img.getAttribute("src") || "").match(/\/([^/?]+)\.webp/);
    if (m) img.dataset.slug = m[1];
  });
  if (galTierBtns.length && galTiles.length) {
    galTierBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const tier = btn.dataset.galTier === "base" ? "base" : "xl";
        const dir = tier === "base" ? "gallery_base" : "gallery_xl";
        const ver = tier === "base" ? ASSET_VER_GAL : ASSET_VER_BASE;
        galTierBtns.forEach((b) => b.classList.toggle("active", b === btn));
        galTiles.forEach((tile) => {
          const img = tile.querySelector("img");
          if (img && img.dataset.slug) {
            img.src = `static/figures/${dir}/${img.dataset.slug}.webp?v=${ver}`;
          }
        });
      });
    });
  }
  galCatBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const cat = btn.dataset.galCat;
      galCatBtns.forEach((b) => b.classList.toggle("active", b === btn));
      galTiles.forEach((t) => t.toggleAttribute("hidden", cat !== "all" && t.dataset.cat !== cat));
    });
  });

  const encTabs = Array.from(document.querySelectorAll("[data-enc-tab]"));
  encTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.encTab;
      encTabs.forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-enc-pane]").forEach((pane) => {
        pane.toggleAttribute("hidden", pane.dataset.encPane !== target);
      });
    });
  });

  function wireVideoPillSwitcher(btnSelector, videoId, noteId, wrapId) {
    const btns = Array.from(document.querySelectorAll(btnSelector));
    const vid = document.getElementById(videoId);
    const note = document.getElementById(noteId);
    const wrap = wrapId ? document.getElementById(wrapId) : null;
    if (!btns.length || !vid) return;
    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        btns.forEach((b) => b.classList.toggle("active", b === btn));
        if (wrap) wrap.classList.toggle("two-col", btn.dataset.twocol === "1");
        if (btn.dataset.poster) vid.poster = btn.dataset.poster;
        if (btn.dataset.vid) {
          vid.dataset.src = btn.dataset.vid;
          vid.src = btn.dataset.vid;
          vid.dataset.loaded = "1";
          vid.load();
          delete vid.dataset.paused;
          tryPlay(vid);
        }
        if (note && btn.dataset.note) note.textContent = btn.dataset.note;
      });
    });
  }
  wireVideoPillSwitcher("[data-dog-enc]", "dog-enc-video", "dog-enc-note", "dog-video-wrap");
  wireVideoPillSwitcher("[data-libero-ep]", "libero-ood-video", "libero-ood-note", null);

  // Lightbox zoom (images + videos)
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbVid = document.getElementById("lightbox-vid");
  if (lb && lbImg) {
    const closeLightbox = () => {
      lb.classList.remove("open");
      if (lbVid) {
        lbVid.pause();
        lbVid.removeAttribute("src");
        lbVid.load();
        lbVid.hidden = true;
      }
      lbImg.hidden = true;
    };
    document.querySelectorAll(".zoomable").forEach((img) => {
      img.addEventListener("click", () => {
        if (lbVid) {
          lbVid.pause();
          lbVid.removeAttribute("src");
          lbVid.load();
          lbVid.hidden = true;
        }
        lbImg.hidden = false;
        lbImg.src = img.currentSrc || img.src;
        lb.classList.add("open");
      });
    });
    if (lbVid) {
      document.querySelectorAll("video.media").forEach((vid) => {
        vid.addEventListener("click", () => {
          load(vid);
          const src = vid.currentSrc || vid.src || vid.dataset.src;
          if (!src) return;
          const startAt = vid.currentTime || 0;
          lbImg.hidden = true;
          lbVid.hidden = false;
          lbVid.poster = vid.poster || "";
          lbVid.src = src;
          lb.classList.add("open");
          const syncAndPlay = () => {
            try { if (startAt > 0 && lbVid.duration >= startAt) lbVid.currentTime = startAt; } catch (_) {}
            tryPlay(lbVid);
          };
          if (lbVid.readyState >= 1) syncAndPlay();
          else lbVid.addEventListener("loadedmetadata", syncAndPlay, { once: true });
        });
      });
      lbVid.addEventListener("click", (e) => e.stopPropagation());
    }
    lb.addEventListener("click", closeLightbox);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });
  }

  // Page view and visitor counter (Vercount)
  const pvPill = document.getElementById("page-views-pill");
  const pvViews = document.getElementById("pv-views");
  const pvViewsLbl = document.getElementById("pv-views-lbl");
  const pvVisitors = document.getElementById("pv-visitors");
  const pvVisitorsLbl = document.getElementById("pv-visitors-lbl");
  if (pvPill && pvViews && pvVisitors) {
    const isLocal = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);
    if (!isLocal) {
      fetch("https://events.vercount.one/api/v2/log", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: "https://kamwoh.github.io/gir/" }),
        cache: "no-store",
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((res) => {
          const d = res && res.data;
          if (!d || typeof d.page_pv !== "number") return;
          const v = d.page_pv;
          const u = typeof d.site_uv === "number" ? d.site_uv : v;
          pvViews.textContent = v.toLocaleString("en-US");
          if (pvViewsLbl) pvViewsLbl.textContent = v === 1 ? "view" : "views";
          pvVisitors.textContent = u.toLocaleString("en-US");
          if (pvVisitorsLbl) pvVisitorsLbl.textContent = u === 1 ? "visitor" : "visitors";
          pvPill.title = `${v.toLocaleString("en-US")} views · ${u.toLocaleString("en-US")} visitors`;
          pvPill.hidden = false;
        })
        .catch(() => {});
    }
  }
})();
