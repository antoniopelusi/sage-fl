// Copyright 2026 Antonio Pelusi
// SPDX-License-Identifier: Apache-2.0

(() => {
  "use strict";

  // Timings, same as gui/app.py (milliseconds).
  const FADE = 300;
  const STEP_DELAY = 500;
  const LOG_DELAY = 100;
  const SCROLL_START = 150;
  const SCROLL_TIME = 600;
  const LOG_OPEN_DELAY = 200;
  const HOLD = 500;

  const mock = window.SAGE_MOCK;

  // ---------------------------------------------------------------- pipeline
  // Port of gui/pipeline.py.
  const PENDING = "pending";
  const RUNNING = "running";
  const DONE = "done";
  const ERROR = "error";

  const PHASES = {
    Generation: [
      "Setup",
      "LoadModel",
      "LoadData",
      "BuildPrompt",
      "SetupFinetuning",
      "Train",
      "Generate",
    ],
    Validation: ["Setup", "LoadData", "Fidelity", "Utility", "Privacy", "SaveResults"],
  };

  const PHASE_RE = /^\s*(GENERATION|VALIDATION)\s+\|\s*$/;
  const RULE_RE = /^-+\|\s*$/;
  const STAGE_RE = /^=+\|\s*(\w+) (started\.\.\.|completed\.)\s*$/;
  const BANNER_RE = /^=+\|\s*$/;
  const HEADING_RE = /^=+\|\s*(\S.*?)\.*\s*$/;
  const TEXT_RE = /^ {2}.{16}: /;

  const isText = (line) => TEXT_RE.test(line);

  function logLine(line, inBanner) {
    if (BANNER_RE.test(line)) return { kind: null, text: null, banner: !inBanner };
    if (inBanner) {
      const match = PHASE_RE.exec(line);
      if (match) return { kind: "phase", text: match[1], banner: true };
      return { kind: null, text: null, banner: true };
    }
    if (RULE_RE.test(line)) return { kind: "rule", text: null, banner: false };
    let match = STAGE_RE.exec(line);
    if (match) {
      if (match[2] === "completed.") return { kind: null, text: null, banner: false };
      return { kind: "heading", text: match[1], banner: false };
    }
    match = HEADING_RE.exec(line);
    if (match) return { kind: "heading", text: match[1], banner: false };
    if (!isText(line)) return { kind: null, text: null, banner: false };
    return { kind: "text", text: line, banner: false };
  }

  const label = (name) => name.replace(/(?<=[a-z])(?=[A-Z])/g, " ");

  class PipelineTracker {
    constructor() {
      this.order = [];
      for (const [phase, stages] of Object.entries(PHASES)) {
        for (const stage of stages) this.order.push([phase, stage]);
      }
      this.reset();
    }

    static id(key) {
      return `${key[0]}/${key[1]}`;
    }

    reset() {
      this.status = new Map(this.order.map((key) => [PipelineTracker.id(key), PENDING]));
      this.phase = null;
      this.current = null;
    }

    feed(line) {
      let match = PHASE_RE.exec(line);
      if (match) {
        this.phase = match[1][0] + match[1].slice(1).toLowerCase();
        return [];
      }
      match = STAGE_RE.exec(line);
      if (!match) return [];
      const key = [this.phase, match[1]];
      const id = PipelineTracker.id(key);
      if (!this.status.has(id)) return [];
      if (match[2] === "completed.") {
        this.status.set(id, DONE);
        this.current = null;
      } else {
        this.status.set(id, RUNNING);
        this.current = key;
      }
      return [key];
    }

    finish(returncode) {
      if (returncode === 0) return [];
      let key = this.current;
      if (key === null) {
        key = this.order.find((k) => this.status.get(PipelineTracker.id(k)) === PENDING);
      }
      if (!key) return [];
      this.status.set(PipelineTracker.id(key), ERROR);
      this.current = null;
      return [key];
    }
  }

  // ----------------------------------------------------------------- results
  // Port of gui/results.py (fmt and rating_color only).
  const SCALE = [
    [0, [201, 138, 138]],
    [50, [214, 179, 106]],
    [100, [143, 184, 154]],
  ];

  function ratingColor(value) {
    if (typeof value !== "number") return null;
    const v = Math.min(Math.max(value, 0), 100);
    for (let i = 0; i < SCALE.length - 1; i++) {
      const [lo, a] = SCALE[i];
      const [hi, b] = SCALE[i + 1];
      if (v <= hi) {
        const t = (v - lo) / (hi - lo);
        const [r, g, bl] = a.map((x, j) => Math.round(x + (b[j] - x) * t));
        return `rgb(${r}, ${g}, ${bl})`;
      }
    }
    return null;
  }

  function fmt(value) {
    if (value === null || value === undefined) return "n/a";
    if (typeof value === "number") return String(Number(value.toPrecision(4)));
    return String(value);
  }

  // --------------------------------------------------------------------- dom
  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const now = () => performance.now();
  const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  const header = document.querySelector(".sg-header");
  const statusWrap = $("status-wrap");
  const statusText = $("status-text");
  const statusDot = $("status-dot");
  const runButton = $("run-button");
  const stopButton = $("stop-button");
  const restartButton = $("restart-button");
  const pipeline = $("pipe");
  const pipelineCard = $("pipeline-card");
  const resultsCard = $("results-card");
  const resultsBox = $("results");
  const log = $("log");
  const logScroll = $("log-scroll");
  const logContent = $("log-content");
  const main = $("main");

  const tracker = new PipelineTracker();
  const state = { run: null, mode: "idle" };
  const boxes = new Map();

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function syncHeader() {
    document.documentElement.style.setProperty(
      "--sg-header-height",
      `${header.offsetHeight}px`,
    );
  }
  syncHeader();
  addEventListener("resize", syncHeader);

  for (const [phase, stages] of Object.entries(PHASES)) {
    pipeline.append(el("div", "sg-phase", phase));
    const flow = el("div", "sg-flow");
    stages.forEach((stage, position) => {
      if (position) flow.append(el("div", "sg-line"));
      const box = el("div", "sg-step", label(stage));
      boxes.set(PipelineTracker.id([phase, stage]), box);
      flow.append(box);
    });
    pipeline.append(flow);
  }

  resultsBox.style.setProperty("--sg-expand", `${SCROLL_TIME / 1000}s`);

  // ------------------------------------------------------------------ editor
  // Port of the EDITOR snippet in gui/app.py.
  const editor = $("editor-input");
  const editorLines = $("editor-lines");
  const editorCode = $("editor-code");
  const TOKEN =
    /("(?:[^"\\\n]|\\.)*")(\s*:)?|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null)\b/g;
  const escapeHtml = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

  function paintJson(text) {
    let html = "";
    let last = 0;
    for (const m of text.matchAll(TOKEN)) {
      let kind = "num";
      if (m[1]) kind = m[2] ? "key" : "str";
      else if (m[0] === "true" || m[0] === "false") kind = "bool";
      else if (/^[a-z]/.test(m[0])) kind = "kw";
      else if (/[.eE]/.test(m[0])) kind = "flt";
      const body = m[1] ? m[1] : m[0];
      html += escapeHtml(text.slice(last, m.index));
      html += `<span class="sg-${kind}">${escapeHtml(body)}</span>`;
      if (m[2]) html += escapeHtml(m[2]);
      last = m.index + m[0].length;
    }
    return html + escapeHtml(text.slice(last)) + "\n";
  }

  let editorCount = 0;
  let editorShown = null;
  function renderEditor() {
    const value = editor.value;
    if (value !== editorShown) {
      editorShown = value;
      editorCode.innerHTML = paintJson(value);
    }
    const n = value.split("\n").length;
    if (n !== editorCount) {
      editorCount = n;
      editorLines.textContent = Array.from({ length: n }, (_, i) => i + 1).join("\n");
    }
    editorLines.style.transform = `translateY(${-editor.scrollTop}px)`;
    editorCode.style.transform = `translate(${-editor.scrollLeft}px, ${-editor.scrollTop}px)`;
  }
  editor.addEventListener("input", renderEditor);
  editor.addEventListener("scroll", renderEditor);
  editor.value = window.SAGE_CONFIG || "";
  renderEditor();

  // ------------------------------------------------------------------ scroll
  const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);

  // Port of SCROLL: brings `card` just under the header.
  function scrollToCard(card, delay = 0) {
    setTimeout(() => {
      const headerHeight = header.offsetHeight;
      const target = () => card.getBoundingClientRect().top + scrollY - headerHeight - 12;
      const fit = () => {
        main.style.paddingBottom = "12px";
        const room = document.documentElement.scrollHeight - innerHeight;
        const top = target();
        if (top > room) main.style.paddingBottom = `${12 + top - room}px`;
      };
      fit();
      const from = scrollY;
      const to = target();
      const ms = reduced() ? 0 : SCROLL_TIME;
      if (!ms) {
        scrollTo(0, to);
        return;
      }
      const t0 = performance.now();
      const step = (time) => {
        const p = Math.min(1, (time - t0) / ms);
        scrollTo(0, from + (to - from) * ease(p));
        if (p < 1) requestAnimationFrame(step);
        else fit();
      };
      requestAnimationFrame(step);
    }, delay);
  }

  // Port of SCROLL_END: scrolls to the bottom and removes the extra padding.
  function scrollToEnd() {
    const base = 12;
    const bottom = () => {
      const pad = parseFloat(getComputedStyle(main).paddingBottom) || 0;
      return document.documentElement.scrollHeight - pad + base - innerHeight;
    };
    const from = scrollY;
    const ms = reduced() ? 0 : SCROLL_TIME;
    const finish = () => {
      const to = Math.max(from, bottom());
      main.style.paddingBottom = `${base}px`;
      scrollTo(0, to);
    };
    if (!ms) {
      finish();
      return;
    }
    const t0 = performance.now();
    const step = (time) => {
      const p = Math.min(1, (time - t0) / ms);
      const to = Math.max(from, bottom());
      scrollTo(0, from + (to - from) * ease(p));
      if (p < 1) requestAnimationFrame(step);
      else finish();
    };
    requestAnimationFrame(step);
  }

  // Port of FOLLOW: keeps the log pinned to the bottom while it is active.
  let following = false;
  let followFrame = 0;
  new MutationObserver(() => {
    if (followFrame) return;
    followFrame = requestAnimationFrame(() => {
      followFrame = 0;
      if (!following) return;
      logScroll.scrollTo({
        top: logScroll.scrollHeight,
        behavior: reduced() ? "auto" : "smooth",
      });
    });
  }).observe(logContent, { childList: true, subtree: true, characterData: true });

  function followLog(active) {
    following = active;
    log.classList.toggle("sg-locked", active);
  }

  // Ctrl/Cmd+A selects only the log content.
  log.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "a") {
      e.preventDefault();
      const range = document.createRange();
      range.selectNodeContents(logContent);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
  });

  // ------------------------------------------------------------ ui helpers
  function setStatus(text, kind) {
    statusText.textContent = text;
    statusDot.className = `sg-dot sg-dot-${kind}`;
  }

  function setMode(mode) {
    state.mode = mode;
    statusWrap.className = `sg-status-wrap sg-mode-${mode}`;
  }

  function paintAll() {
    for (const key of tracker.order) {
      const id = PipelineTracker.id(key);
      boxes.get(id).className = `sg-step sg-${tracker.status.get(id)}`;
    }
  }

  function showMessage(text) {
    resultsBox.classList.remove("sg-grow");
    resultsBox.replaceChildren(el("div", "sg-muted", text));
  }

  function showResults(ratings, details) {
    const tiles = el("div", "sg-tiles");
    for (const [title, value] of ratings) {
      const tile = el("div", "sg-tile");
      const valueNode = el("div", "sg-tile-value", fmt(value));
      const color = ratingColor(value);
      if (color) valueNode.style.color = color;
      tile.append(el("div", "sg-tile-title", title), valueNode);
      tiles.append(tile);
    }
    const list = el("div", "sg-details");
    for (const [title, value] of details) {
      const row = el("div", "sg-detail");
      row.append(el("div", null, title), el("div", null, fmt(value)));
      list.append(row);
    }
    const inner = el("div", "sg-results-inner");
    inner.append(tiles, list);
    resultsBox.classList.add("sg-grow");
    resultsBox.replaceChildren(inner);
  }

  const toastStack = el("div", "sg-toast-stack");
  document.body.append(toastStack);
  function notify(text) {
    const toast = el("div", "sg-toast", text);
    toastStack.append(toast);
    setTimeout(() => {
      toast.classList.add("sg-leave");
      setTimeout(() => toast.remove(), FADE);
    }, 2500);
  }

  // Disabled controls swallow clicks, so the wrapper reports them.
  function remindRestart() {
    if (!runButton.disabled) return;
    notify(
      state.mode === "running" || state.mode === "stopping"
        ? "Stop the run, then restart to start a new one."
        : "Restart to start a new run.",
    );
  }
  for (const guard of document.querySelectorAll(".sg-guard")) {
    guard.addEventListener("click", (e) => {
      if (e.target === guard || e.target.closest("[aria-disabled]")) remindRestart();
    });
  }

  // Confirmation dialog: resolves true on OK, false on Cancel/Escape/backdrop.
  const dialog = $("dialog");
  function confirmDialog(text) {
    if (document.activeElement) document.activeElement.blur();
    $("dialog-text").textContent = text;
    dialog.classList.add("sg-open");
    return new Promise((resolve) => {
      const close = (result) => {
        dialog.classList.remove("sg-open");
        removeEventListener("keydown", onKey, true);
        $("dialog-ok").onclick = null;
        $("dialog-cancel").onclick = null;
        dialog.onclick = null;
        resolve(result);
      };
      const onKey = (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          close(true);
        } else if (e.key === "Escape") {
          close(false);
        }
      };
      addEventListener("keydown", onKey, true);
      $("dialog-ok").onclick = () => close(true);
      $("dialog-cancel").onclick = () => close(false);
      dialog.onclick = (e) => {
        if (e.target === dialog) close(false);
      };
    });
  }

  // Keeps the Stop button from reappearing under the cursor after Cancel.
  function calm() {
    if (document.activeElement) document.activeElement.blur();
    statusWrap.classList.add("sg-calm");
    setTimeout(() => {
      const leave = (e) => {
        if (statusWrap.contains(e.target)) return;
        statusWrap.classList.remove("sg-calm");
        removeEventListener("mousemove", leave);
      };
      addEventListener("mousemove", leave);
    }, 400);
  }

  function reload() {
    window.sgRunning = false;
    history.scrollRestoration = "manual";
    scrollTo({ top: 0, behavior: "instant" });
    location.reload();
  }

  // ------------------------------------------------------------------- queue
  // Minimal async queue: items are handled one at a time, in order.
  function createQueue(handler) {
    const items = [];
    const waiters = [];
    let busy = false;
    async function pump() {
      if (busy) return;
      busy = true;
      while (items.length) {
        try {
          await handler(items.shift());
        } catch (error) {
          console.error(error);
        }
      }
      busy = false;
      waiters.splice(0).forEach((resolve) => resolve());
    }
    return {
      put(item) {
        items.push(item);
        pump();
      },
      join() {
        return busy || items.length ? new Promise((r) => waiters.push(r)) : Promise.resolve();
      },
      cancel() {
        items.length = 0;
      },
    };
  }

  // -------------------------------------------------------------------- run
  // Replays window.SAGE_MOCK instead of spawning the pipeline.
  async function run() {
    if (state.run !== null) return;
    const current = { stopped: false, returncode: 0 };

    runButton.disabled = true;
    editor.readOnly = true;
    tracker.reset();
    paintAll();
    logContent.replaceChildren();
    showMessage("Results will appear here when the run completes.");
    scrollToCard(pipelineCard, SCROLL_START);
    await sleep(SCROLL_START + LOG_OPEN_DELAY);
    log.classList.remove("sg-hidden");
    followLog(true);

    state.run = current;
    window.sgRunning = true;
    setStatus("Running", "running");
    setMode("running");

    let lastStart = null;
    const painter = createQueue(async ([key, status]) => {
      if (lastStart !== null) await sleep(Math.max(0, lastStart + STEP_DELAY - now()));
      boxes.get(PipelineTracker.id(key)).className = `sg-step sg-${status}`;
      if (status === RUNNING) lastStart = now();
    });

    let lastShown = null;
    let live = null;
    let banner = false;
    const logWriter = createQueue(async ({ lines, partial }) => {
      for (const line of lines) {
        const parsed = logLine(line, banner);
        banner = parsed.banner;
        if (parsed.kind === null) continue;
        if (lastShown !== null) await sleep(Math.max(0, lastShown + LOG_DELAY - now()));
        if (live !== null) {
          live.remove();
          live = null;
        }
        if (parsed.kind === "rule") logContent.append(el("div", "sg-end"));
        else if (parsed.kind === "heading" || parsed.kind === "phase")
          logContent.append(el("div", `sg-log-${parsed.kind}`, parsed.text));
        else logContent.append(el("div", null, parsed.text));
        lastShown = now();
      }
      if (isText(partial)) {
        if (live === null) {
          live = el("div", "sg-live", partial);
          logContent.append(live);
        } else {
          live.textContent = partial;
        }
      } else if (live !== null) {
        live.remove();
        live = null;
      }
    });

    const enqueue = (keys) => {
      for (const key of keys) painter.put([key, tracker.status.get(PipelineTracker.id(key))]);
    };
    const emit = (text) => {
      if (text.startsWith("\r")) {
        logWriter.put({ lines: [], partial: text.slice(1).trimEnd() });
        return;
      }
      const line = text.trimEnd();
      logWriter.put({ lines: [line], partial: "" });
      enqueue(tracker.feed(line));
    };

    try {
      for (const item of mock.lines) {
        if (current.stopped) break;
        const [ms, text] = Array.isArray(item) ? item : [mock.delay, item];
        await sleep(ms);
        if (current.stopped) break;
        emit(text);
      }
      if (current.stopped) {
        current.returncode = 1;
        emit("===========================| Run stopped by the GUI.");
      }

      state.run = null;
      window.sgRunning = false;
      setMode("finishing");
      enqueue(tracker.finish(current.returncode));
      await painter.join();
      await logWriter.join();
      const done = now();
      const ok = current.returncode === 0 && !current.stopped;
      if (current.stopped) setStatus("Stopped", "error");
      else setStatus(ok ? "Completed" : "Failed", ok ? "done" : "error");
      setMode("done");
      logContent.append(el("div", "sg-end"));
      await sleep(LOG_DELAY);
      followLog(false);
      if (!ok) {
        showMessage("The run was stopped, so no results are available.");
        return;
      }
      await sleep(Math.max(0, done + FADE + HOLD - now()));
      showResults(mock.results.ratings, mock.results.details);
      scrollToEnd();
    } finally {
      painter.cancel();
      logWriter.cancel();
      followLog(false);
      state.run = null;
      window.sgRunning = false;
      if (state.mode !== "done") setMode("done");
    }
  }

  async function stop() {
    if (state.run === null) return;
    if (!(await confirmDialog("The run will be stopped and cannot be resumed. Click OK to stop it."))) {
      calm();
      return;
    }
    if (state.run === null) return;
    setMode("stopping");
    setStatus("Stopping", "running");
    state.run.stopped = true;
  }

  async function reloadPage() {
    if (state.run !== null) {
      if (!(await confirmDialog("Reloading the page will stop the run. Click OK to stop it and reload."))) {
        return;
      }
      state.run.stopped = true;
    }
    reload();
  }

  runButton.addEventListener("click", run);
  stopButton.addEventListener("click", stop);
  restartButton.addEventListener("click", reload);

  // Reload guard while a run is in progress.
  window.sgRunning = false;
  addEventListener("beforeunload", (e) => {
    if (window.sgRunning) {
      e.preventDefault();
      e.returnValue = "";
    }
  });
  addEventListener("keydown", (e) => {
    if (!window.sgRunning) return;
    const key = e.key.toLowerCase();
    if (e.key === "F5" || ((e.metaKey || e.ctrlKey) && key === "r")) {
      e.preventDefault();
      reloadPage();
    }
  });

  showMessage("Results will appear here when the run completes.");
})();
