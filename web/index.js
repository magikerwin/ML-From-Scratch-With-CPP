const ASSET_VER = "1";
const DOMAIN_MIN = -1.25;
const DOMAIN_MAX = 1.25;
const DOMAIN_SPAN = DOMAIN_MAX - DOMAIN_MIN;

const CLASS_COLORS = [
    { hex: "#ff6b4a", rgb: [255, 107, 74], label: "Class 0" },
    { hex: "#38bdf8", rgb: [56, 189, 248], label: "Class 1" },
    { hex: "#34d399", rgb: [52, 211, 153], label: "Class 2" },
];

const CLUSTER_COLORS = [
    { hex: "#ff6b4a", rgb: [255, 107, 74] },
    { hex: "#38bdf8", rgb: [56, 189, 248] },
    { hex: "#34d399", rgb: [52, 211, 153] },
    { hex: "#fbbf24", rgb: [251, 191, 36] },
    { hex: "#c084fc", rgb: [192, 132, 252] },
    { hex: "#fb7185", rgb: [251, 113, 133] },
    { hex: "#94a3b8", rgb: [148, 163, 184] },
];

const OPTIMIZERS = [
    { name: "SGD", color: "#cbd5e1" },
    { name: "Momentum", color: "#38bdf8" },
    { name: "RMSProp", color: "#34d399" },
    { name: "Adam", color: "#ff6b4a" },
    { name: "AdamW", color: "#fbbf24" },
];

const CNN_CLASSES = ["Horizontal", "Vertical", "Cross", "Square"];

const MODE_PRESETS = {
    classify: {
        label: "Dataset",
        title: "Decision Boundary",
        hint: "Tap canvas to add a training point",
        items: [
            { id: 0, text: "Moons" },
            { id: 1, text: "Blobs" },
            { id: 2, text: "Spiral" },
        ],
    },
    kmeans: {
        label: "Dataset",
        title: "k-means++ Clustering",
        hint: "Step through Lloyd iterations or tap to add a point",
        items: [
            { id: 0, text: "Mall" },
            { id: 1, text: "Blobs" },
            { id: 2, text: "Rings" },
        ],
    },
    optimize: {
        label: "Surface",
        title: "Optimizer Landscape",
        hint: "Tap anywhere on the contour map to set the start point",
        items: [
            { id: 0, text: "Rosenbrock", start: [-1.2, 1.5], bounds: [-2.0, 2.0, -1.0, 2.5], opt: [1.0, 1.0], lr: 0.02 },
            { id: 1, text: "Ravine", start: [-1.8, 1.4], bounds: [-2.2, 2.2, -2.0, 2.0], opt: [0.0, 0.0], lr: 0.03 },
            { id: 2, text: "Beale", start: [0.6, 2.0], bounds: [-4.0, 4.5, -4.0, 4.0], opt: [3.0, 0.5], lr: 0.04 },
        ],
    },
    cnn: {
        label: "Pattern",
        title: "8×8 Input Grid",
        hint: "Click or drag cells to paint a pattern",
        items: [
            { id: 0, text: "Horiz" },
            { id: 1, text: "Vert" },
            { id: 2, text: "Cross" },
            { id: 3, text: "Square" },
        ],
    },
};

const MODEL_CONFIG = {
    0: { name: "k-NN", p1: { label: "Neighbors (k)", min: 1, max: 25, step: 1, val: 5 }, p2: null },
    1: { name: "CART", p1: { label: "Max Depth", min: 1, max: 12, step: 1, val: 6 }, p2: null },
    2: { name: "Random Forest", p1: { label: "Trees", min: 1, max: 50, step: 1, val: 15 }, p2: { label: "Max Depth", min: 1, max: 10, step: 1, val: 6 } },
    3: { name: "MLP + Adam", p1: { label: "Hidden Units", min: 4, max: 20, step: 2, val: 12 }, p2: { label: "Epochs", min: 40, max: 220, step: 20, val: 120 } },
    4: { name: "Logistic SGD", p1: { label: "LR × 100", min: 5, max: 80, step: 5, val: 25 }, p2: { label: "Epochs", min: 20, max: 200, step: 20, val: 80 } },
};

const state = {
    wasmReady: false,
    mod: null,
    mode: "classify",
    preset: { classify: 0, kmeans: 0, optimize: 0, cnn: 0 },
    // Classify
    clsData: { xs: [], ys: [], labels: [], numClasses: 2 },
    clsModel: 2,
    clsP1: 15,
    clsP2: 6,
    clsTapClass: 0,
    clsResult: null,
    // k-Means
    kmData: { xs: [], ys: [] },
    kmK: 5,
    kmSeed: 4,
    kmResult: null,
    kmStepIdx: 0,
    kmPlaying: false,
    // Optimize
    optStart: [-1.2, 1.5],
    optLr: 0.02,
    optSteps: 200,
    optResult: null,
    optFrame: 200,
    optPlaying: false,
    optContourCanvas: null,
    optContourSurface: -1,
    // CNN
    cnnPixels: new Array(64).fill(0),
    cnnEpochs: 36,
    cnnSeed: 4,
    cnnTrain: null,
    cnnPred: null,
    cnnPainting: false,
    cnnPaintVal: 1,
    // Canvas cached sizes (avoid forced reflows)
    mainCssW: 520,
    mainCssH: 520,
    mainDpr: 1,
    auxCssW: 400,
    auxCssH: 148,
    auxDpr: 1,
    // Animation control
    rafId: 0,
    animBusy: false,
    lastTick: 0,
};

const el = {
    status: document.getElementById("wasm-status"),
    modeTabs: document.getElementById("mode-tabs"),
    presetLabel: document.getElementById("preset-label"),
    presetTabs: document.getElementById("preset-tabs"),
    stageTitle: document.getElementById("stage-title"),
    stageHint: document.getElementById("stage-hint"),
    stageLegend: document.getElementById("stage-legend"),
    pillTime: document.getElementById("pill-time"),
    pillMetric: document.getElementById("pill-metric"),
    canvasFrame: document.getElementById("canvas-frame"),
    mainCanvas: document.getElementById("main-canvas"),
    auxCanvas: document.getElementById("aux-canvas"),
    auxTitle: document.getElementById("aux-title"),
    auxValue: document.getElementById("aux-value"),
    log: document.getElementById("telemetry-log"),
    // Classify
    panelClassify: document.getElementById("panel-classify"),
    clsModel: document.getElementById("cls-model"),
    clsP1: document.getElementById("cls-p1"),
    clsP1Label: document.getElementById("cls-p1-label"),
    clsP1Val: document.getElementById("cls-p1-val"),
    clsP2Wrap: document.getElementById("cls-p2-wrap"),
    clsP2: document.getElementById("cls-p2"),
    clsP2Label: document.getElementById("cls-p2-label"),
    clsP2Val: document.getElementById("cls-p2-val"),
    clsTapTabs: document.getElementById("cls-tap-tabs"),
    clsTap2: document.getElementById("cls-tap-2"),
    clsReset: document.getElementById("cls-reset"),
    clsCount: document.getElementById("cls-count"),
    // k-Means
    panelKMeans: document.getElementById("panel-kmeans"),
    kmK: document.getElementById("km-k"),
    kmKVal: document.getElementById("km-k-val"),
    kmSeed: document.getElementById("km-seed"),
    kmSeedVal: document.getElementById("km-seed-val"),
    kmPlay: document.getElementById("km-play"),
    kmStep: document.getElementById("km-step"),
    kmReset: document.getElementById("km-reset"),
    kmIterVal: document.getElementById("km-iter-val"),
    kmProgressBar: document.getElementById("km-progress-bar"),
    // Optimize
    panelOptimize: document.getElementById("panel-optimize"),
    optLr: document.getElementById("opt-lr"),
    optLrVal: document.getElementById("opt-lr-val"),
    optSteps: document.getElementById("opt-steps"),
    optStepsVal: document.getElementById("opt-steps-val"),
    optRace: document.getElementById("opt-race"),
    optReset: document.getElementById("opt-reset"),
    optScoreboard: document.getElementById("opt-scoreboard"),
    // CNN
    panelCnn: document.getElementById("panel-cnn"),
    cnnEpochs: document.getElementById("cnn-epochs"),
    cnnEpochsVal: document.getElementById("cnn-epochs-val"),
    cnnSeed: document.getElementById("cnn-seed"),
    cnnSeedVal: document.getElementById("cnn-seed-val"),
    cnnTrain: document.getElementById("cnn-train"),
    cnnNoise: document.getElementById("cnn-noise"),
    cnnClear: document.getElementById("cnn-clear"),
    cnnProbs: document.getElementById("cnn-probs"),
    cnnFilters: document.getElementById("cnn-filters"),
};

const mainCtx = el.mainCanvas.getContext("2d");
const auxCtx = el.auxCanvas.getContext("2d");

const gridOffscreen = document.createElement("canvas");
const gridOffCtx = gridOffscreen.getContext("2d");

// Pre-created DOM nodes updated in-place (zero innerHTML inside loops)
const scoreValNodes = [];
const probFillNodes = [];
const probPctNodes = [];
const kernelCanvases = [];
const fmapCanvases = [];

const logLines = [];
function logMsg(text) {
    const now = new Date();
    const ts = now.toTimeString().slice(0, 8);
    logLines.push(`[${ts}] ${text}`);
    if (logLines.length > 40) logLines.shift();
    el.log.textContent = logLines.join("\n");
}

function readOutCopy(len) {
    // Always read mod.HEAPF64 fresh in case ALLOW_MEMORY_GROWTH detached previous buffers.
    const ptr = state.mod._ml_out_ptr() >>> 3;
    return Array.from(state.mod.HEAPF64.subarray(ptr, ptr + len));
}

function writeIn(arr) {
    const ptrByte = state.mod._ml_in_ptr(arr.length);
    const ptr = ptrByte >>> 3;
    state.mod.HEAPF64.set(arr, ptr);
}

function buildStaticUiNodes() {
    el.optScoreboard.textContent = "";
    OPTIMIZERS.forEach((opt) => {
        const li = document.createElement("li");
        li.className = "score-row";
        const nameSpan = document.createElement("span");
        nameSpan.className = "score-name";
        const dot = document.createElement("span");
        dot.className = "legend-dot";
        dot.style.background = opt.color;
        nameSpan.append(dot, document.createTextNode(opt.name));
        const valSpan = document.createElement("span");
        valSpan.className = "score-val";
        valSpan.textContent = "--";
        li.append(nameSpan, valSpan);
        el.optScoreboard.appendChild(li);
        scoreValNodes.push(valSpan);
    });

    el.cnnProbs.textContent = "";
    CNN_CLASSES.forEach((name) => {
        const row = document.createElement("div");
        row.className = "prob-row";
        const lbl = document.createElement("span");
        lbl.className = "prob-name";
        lbl.textContent = name;
        const track = document.createElement("div");
        track.className = "prob-track";
        const fill = document.createElement("div");
        fill.className = "prob-fill";
        track.appendChild(fill);
        const pct = document.createElement("span");
        pct.className = "prob-pct";
        pct.textContent = "0%";
        row.append(lbl, track, pct);
        el.cnnProbs.appendChild(row);
        probFillNodes.push(fill);
        probPctNodes.push(pct);
    });

    el.cnnFilters.textContent = "";
    for (let f = 0; f < 6; f += 1) {
        const item = document.createElement("div");
        item.className = "filter-item";
        const pair = document.createElement("div");
        pair.className = "filter-pair";

        const kc = document.createElement("canvas");
        kc.width = 3;
        kc.height = 3;
        kc.style.width = "27px";
        kc.style.height = "27px";
        kc.className = "filter-canvas";
        kc.setAttribute("aria-label", `Conv filter ${f + 1} weights`);

        const fc = document.createElement("canvas");
        fc.width = 8;
        fc.height = 8;
        fc.style.width = "36px";
        fc.style.height = "36px";
        fc.className = "filter-canvas";
        fc.setAttribute("aria-label", `Conv filter ${f + 1} ReLU map`);

        pair.append(kc, fc);
        const label = document.createElement("span");
        label.className = "filter-label";
        label.textContent = `F${f + 1} 3×3 → 8×8`;
        item.append(pair, label);
        el.cnnFilters.appendChild(item);
        kernelCanvases.push(kc);
        fmapCanvases.push(fc);
    }
}

function measureCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const frameW = Math.max(240, Math.round(el.canvasFrame.clientWidth || 520));
    const frameH = Math.max(240, Math.round(el.canvasFrame.clientHeight || frameW));
    state.mainCssW = frameW;
    state.mainCssH = frameH;
    state.mainDpr = dpr;
    el.mainCanvas.width = Math.round(frameW * dpr);
    el.mainCanvas.height = Math.round(frameH * dpr);

    const auxW = Math.max(220, Math.round(el.auxCanvas.clientWidth || 360));
    const auxH = 148;
    state.auxCssW = auxW;
    state.auxCssH = auxH;
    state.auxDpr = dpr;
    el.auxCanvas.width = Math.round(auxW * dpr);
    el.auxCanvas.height = Math.round(auxH * dpr);

    renderCurrent();
}

function stopAnimation() {
    if (state.rafId) {
        cancelAnimationFrame(state.rafId);
        state.rafId = 0;
    }
    state.animBusy = false;
    state.kmPlaying = false;
    state.optPlaying = false;
    el.kmPlay.textContent = "Play Steps";
    el.optRace.textContent = "Race Optimizers";
}

function buildPresetTabs() {
    const cfg = MODE_PRESETS[state.mode];
    el.presetLabel.textContent = cfg.label;
    el.presetTabs.textContent = "";
    cfg.items.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tab-btn" + (state.preset[state.mode] === item.id ? " active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", state.preset[state.mode] === item.id ? "true" : "false");
        btn.textContent = item.text;
        btn.addEventListener("click", () => {
            if (state.preset[state.mode] === item.id && state.mode !== "cnn") return;
            state.preset[state.mode] = item.id;
            stopAnimation();
            buildPresetTabs();
            if (!state.wasmReady) return;
            if (state.mode === "classify") {
                loadClassifyDataset(item.id);
                runClassify();
            } else if (state.mode === "kmeans") {
                loadKMeansDataset(item.id);
                runKMeans();
            } else if (state.mode === "optimize") {
                applyOptimizePreset(item.id);
                runOptimizers(true);
            } else if (state.mode === "cnn") {
                loadCnnPreset(item.id, 0);
                runCnnPredict();
            }
        });
        el.presetTabs.appendChild(btn);
    });
}

function updateLegend() {
    el.stageLegend.textContent = "";
    let entries = [];
    if (state.mode === "classify") {
        const nc = state.clsData.numClasses || 2;
        entries = CLASS_COLORS.slice(0, nc).map((c) => ({ color: c.hex, text: c.label }));
    } else if (state.mode === "kmeans") {
        for (let i = 0; i < state.kmK; i += 1) {
            entries.push({ color: CLUSTER_COLORS[i].hex, text: `C${i}` });
        }
    } else if (state.mode === "optimize") {
        entries = OPTIMIZERS.map((o) => ({ color: o.color, text: o.name }));
    } else {
        entries = [
            { color: "#f4f0e6", text: "Active pixel" },
            { color: "#ff6b4a", text: "Positive weight" },
            { color: "#38bdf8", text: "Negative weight" },
        ];
    }
    entries.forEach((e) => {
        const span = document.createElement("span");
        span.className = "legend-item";
        const dot = document.createElement("span");
        dot.className = "legend-dot";
        dot.style.background = e.color;
        span.append(dot, document.createTextNode(e.text));
        el.stageLegend.appendChild(span);
    });
}

function syncModeUi() {
    const cfg = MODE_PRESETS[state.mode];
    el.stageTitle.textContent = cfg.title;
    el.stageHint.textContent = cfg.hint;
    el.mainCanvas.classList.toggle("draw-mode", state.mode === "cnn");

    el.panelClassify.hidden = state.mode !== "classify";
    el.panelKMeans.hidden = state.mode !== "kmeans";
    el.panelOptimize.hidden = state.mode !== "optimize";
    el.panelCnn.hidden = state.mode !== "cnn";

    Array.from(el.modeTabs.querySelectorAll(".tab-btn")).forEach((btn) => {
        const active = btn.dataset.mode === state.mode;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    buildPresetTabs();
    updateLegend();
}

function syncClassifySliders() {
    const cfg = MODEL_CONFIG[state.clsModel];
    el.clsP1Label.textContent = cfg.p1.label;
    el.clsP1.min = String(cfg.p1.min);
    el.clsP1.max = String(cfg.p1.max);
    el.clsP1.step = String(cfg.p1.step);
    el.clsP1.value = String(cfg.p1.val);
    state.clsP1 = cfg.p1.val;
    el.clsP1Val.textContent = String(cfg.p1.val);

    if (cfg.p2) {
        el.clsP2Wrap.hidden = false;
        el.clsP2Label.textContent = cfg.p2.label;
        el.clsP2.min = String(cfg.p2.min);
        el.clsP2.max = String(cfg.p2.max);
        el.clsP2.step = String(cfg.p2.step);
        el.clsP2.value = String(cfg.p2.val);
        state.clsP2 = cfg.p2.val;
        el.clsP2Val.textContent = String(cfg.p2.val);
    } else {
        el.clsP2Wrap.hidden = true;
        state.clsP2 = 0;
    }
}

// ---------- WASM data loaders & runners ----------

function loadClassifyDataset(datasetId) {
    const len = state.mod._ml_gen_classify_dataset(datasetId, 42);
    if (len < 2) return;
    const raw = readOutCopy(len);
    const numClasses = Math.round(raw[0]);
    const n = Math.round(raw[1]);
    const xs = new Array(n);
    const ys = new Array(n);
    const labels = new Array(n);
    for (let i = 0; i < n; i += 1) {
        xs[i] = raw[2 + i * 3];
        ys[i] = raw[2 + i * 3 + 1];
        labels[i] = Math.round(raw[2 + i * 3 + 2]);
    }
    state.clsData = { xs, ys, labels, numClasses };
    el.clsCount.textContent = `${n} samples`;
    el.clsTap2.hidden = numClasses < 3;
    if (state.clsTapClass >= numClasses) {
        state.clsTapClass = 0;
        Array.from(el.clsTapTabs.querySelectorAll(".tab-btn")).forEach((b) => {
            b.classList.toggle("active", Number(b.dataset.cls) === 0);
        });
    }
    updateLegend();
}

function runClassify() {
    if (!state.wasmReady || state.clsData.xs.length === 0) return;
    const n = state.clsData.xs.length;
    const packed = new Array(n * 3);
    for (let i = 0; i < n; i += 1) {
        packed[i * 3] = state.clsData.xs[i];
        packed[i * 3 + 1] = state.clsData.ys[i];
        packed[i * 3 + 2] = state.clsData.labels[i];
    }
    const gridRes = 64;
    const t0 = performance.now();
    writeIn(packed);
    const outLen = state.mod._ml_run_classify(
        n,
        state.clsData.numClasses,
        state.clsModel,
        state.clsP1,
        state.clsP2,
        gridRes,
        42,
    );
    const ms = performance.now() - t0;
    if (outLen < 3) {
        logMsg("Classify returned error");
        return;
    }
    const raw = readOutCopy(outLen);
    const acc = raw[0];
    const res = Math.round(raw[1]);
    const lossLen = Math.round(raw[2]);
    const gridCount = res * res;
    const gridClass = raw.slice(3, 3 + gridCount);
    const gridConf = raw.slice(3 + gridCount, 3 + gridCount * 2);
    const lossHist = raw.slice(3 + gridCount * 2, 3 + gridCount * 2 + lossLen);

    state.clsResult = { acc, res, gridClass, gridConf, lossHist };
    el.pillTime.textContent = `${ms.toFixed(1)} ms`;
    el.pillMetric.textContent = `${(acc * 100).toFixed(1)}% acc`;
    logMsg(`Classify ${MODEL_CONFIG[state.clsModel].name} (${n} pts, ${res}×${res} grid): ${(acc * 100).toFixed(1)}% in ${ms.toFixed(1)} ms`);
    renderCurrent();
}

function loadKMeansDataset(datasetId) {
    const len = state.mod._ml_gen_kmeans_dataset(datasetId, 42);
    if (len < 1) return;
    const raw = readOutCopy(len);
    const n = Math.round(raw[0]);
    const xs = new Array(n);
    const ys = new Array(n);
    for (let i = 0; i < n; i += 1) {
        xs[i] = raw[1 + i * 2];
        ys[i] = raw[1 + i * 2 + 1];
    }
    state.kmData = { xs, ys };
}

function runKMeans() {
    if (!state.wasmReady || state.kmData.xs.length === 0) return;
    const n = state.kmData.xs.length;
    const packed = new Array(n * 2);
    for (let i = 0; i < n; i += 1) {
        packed[i * 2] = state.kmData.xs[i];
        packed[i * 2 + 1] = state.kmData.ys[i];
    }
    const t0 = performance.now();
    writeIn(packed);
    const outLen = state.mod._ml_run_kmeans(n, state.kmK, 20, state.kmSeed);
    const ms = performance.now() - t0;
    if (outLen < 3) return;

    const raw = readOutCopy(outLen);
    const numSteps = Math.round(raw[0]);
    const k = Math.round(raw[1]);
    const count = Math.round(raw[2]);
    let off = 3;
    const wcss = raw.slice(off, off + numSteps);
    off += numSteps;
    const centroidsXy = raw.slice(off, off + numSteps * k * 2);
    off += numSteps * k * 2;
    const assignments = raw.slice(off, off + numSteps * count);

    state.kmResult = { numSteps, k, n: count, wcss, centroidsXy, assignments };
    state.kmStepIdx = Math.max(0, numSteps - 1);
    el.pillTime.textContent = `${ms.toFixed(1)} ms`;
    updateLegend();
    syncKMeansReadout();
    logMsg(`k-Means (k=${k}, seed=${state.kmSeed}, ${numSteps} iters): WCSS ${wcss[wcss.length - 1].toFixed(2)} in ${ms.toFixed(1)} ms`);
    renderCurrent();
}

function syncKMeansReadout() {
    if (!state.kmResult) return;
    const total = state.kmResult.numSteps;
    const cur = Math.min(state.kmStepIdx, total - 1);
    el.kmIterVal.textContent = `${cur + 1} / ${total}`;
    el.kmProgressBar.style.width = `${total > 0 ? ((cur + 1) / total) * 100 : 0}%`;
    const w = state.kmResult.wcss[cur];
    el.pillMetric.textContent = `WCSS ${w.toFixed(2)}`;
}

function applyOptimizePreset(surfaceId) {
    const preset = MODE_PRESETS.optimize.items[surfaceId];
    state.optStart = [...preset.start];
    state.optLr = preset.lr;
    el.optLr.value = String(preset.lr);
    el.optLrVal.textContent = preset.lr.toFixed(3);
    state.optContourSurface = -1;
}

function runOptimizers(animate = false) {
    if (!state.wasmReady) return;
    const surfaceId = state.preset.optimize;
    const t0 = performance.now();
    const outLen = state.mod._ml_run_optimizers(
        surfaceId,
        state.optStart[0],
        state.optStart[1],
        state.optLr,
        state.optSteps,
    );
    const ms = performance.now() - t0;
    if (outLen < 6) return;
    const raw = readOutCopy(outLen);
    const steps = Math.round(raw[0]);
    const diverged = raw.slice(1, 6).map((v) => v > 0.5);
    const traj = raw.slice(6);
    state.optResult = { surfaceId, steps, diverged, traj };
    el.pillTime.textContent = `${ms.toFixed(1)} ms`;
    logMsg(`Optimize ${MODE_PRESETS.optimize.items[surfaceId].text} (lr=${state.optLr.toFixed(3)}, ${steps} steps) in ${ms.toFixed(1)} ms`);

    if (animate) {
        startOptAnimation();
    } else {
        state.optFrame = steps;
        syncOptimizerReadout();
        renderCurrent();
    }
}

function formatLoss(v) {
    if (!Number.isFinite(v)) return "NaN";
    if (v >= 1000) return v.toExponential(2);
    if (v >= 10) return v.toFixed(2);
    if (v >= 0.01) return v.toFixed(4);
    return v.toExponential(2);
}

function syncOptimizerReadout() {
    if (!state.optResult) return;
    const { steps, diverged, traj } = state.optResult;
    const frame = Math.min(state.optFrame, steps);
    const stride = (steps + 1) * 3;
    let bestLoss = Infinity;
    for (let oi = 0; oi < 5; oi += 1) {
        const loss = traj[oi * stride + frame * 3 + 2];
        const isDiv = diverged[oi] && frame > 0;
        const node = scoreValNodes[oi];
        if (isDiv) {
            node.textContent = "Diverged";
            node.classList.add("diverged");
        } else {
            node.textContent = formatLoss(loss);
            node.classList.remove("diverged");
            if (loss < bestLoss) bestLoss = loss;
        }
    }
    el.pillMetric.textContent = Number.isFinite(bestLoss) ? `min ${formatLoss(bestLoss)}` : "Diverged";
}

function loadCnnPreset(cls, shift) {
    const len = state.mod._ml_cnn_preset(cls, shift);
    if (len !== 64) return;
    const raw = readOutCopy(64);
    state.cnnPixels = raw.map((v) => (v > 0.5 ? 1 : 0));
}

function runCnnTrain() {
    if (!state.wasmReady) return;
    const t0 = performance.now();
    const outLen = state.mod._ml_cnn_train(state.cnnEpochs, state.cnnSeed);
    const ms = performance.now() - t0;
    if (outLen < 2) return;
    const raw = readOutCopy(outLen);
    const trainAcc = raw[0];
    const histLen = Math.round(raw[1]);
    const lossHist = raw.slice(2, 2 + histLen);
    const accHist = raw.slice(2 + histLen, 2 + histLen * 2);
    const weights = raw.slice(2 + histLen * 2, 2 + histLen * 2 + 54);
    state.cnnTrain = { trainAcc, lossHist, accHist, weights };
    logMsg(`SimpleCNN trained (${state.cnnEpochs} epochs, seed=${state.cnnSeed}): ${(trainAcc * 100).toFixed(1)}% in ${ms.toFixed(1)} ms`);
    drawCnnKernels();
    runCnnPredict();
}

function runCnnPredict() {
    if (!state.wasmReady || !state.cnnTrain) return;
    const t0 = performance.now();
    writeIn(state.cnnPixels);
    const outLen = state.mod._ml_cnn_predict();
    const ms = performance.now() - t0;
    if (outLen < 4 + 384) return;
    const raw = readOutCopy(outLen);
    const probs = raw.slice(0, 4);
    const fmaps = raw.slice(4, 4 + 384);
    state.cnnPred = { probs, fmaps };

    let topIdx = 0;
    for (let i = 1; i < 4; i += 1) {
        if (probs[i] > probs[topIdx]) topIdx = i;
    }
    el.pillTime.textContent = `${ms.toFixed(2)} ms`;
    el.pillMetric.textContent = `${CNN_CLASSES[topIdx]} ${(probs[topIdx] * 100).toFixed(0)}%`;

    for (let i = 0; i < 4; i += 1) {
        const pct = Math.max(0, Math.min(100, probs[i] * 100));
        probFillNodes[i].style.width = `${pct.toFixed(1)}%`;
        probFillNodes[i].classList.toggle("top", i === topIdx);
        probPctNodes[i].textContent = `${pct.toFixed(0)}%`;
    }
    drawCnnFeatureMaps();
    renderCurrent();
}

function drawCnnKernels() {
    if (!state.cnnTrain) return;
    const w = state.cnnTrain.weights;
    for (let f = 0; f < 6; f += 1) {
        const slice = w.slice(f * 9, f * 9 + 9);
        let maxAbs = 0.05;
        for (let i = 0; i < 9; i += 1) {
            const a = Math.abs(slice[i]);
            if (a > maxAbs) maxAbs = a;
        }
        const ctx = kernelCanvases[f].getContext("2d");
        const img = ctx.createImageData(3, 3);
        for (let i = 0; i < 9; i += 1) {
            const t = slice[i] / maxAbs;
            const idx = i * 4;
            if (t >= 0) {
                img.data[idx] = Math.round(28 + (255 - 28) * t);
                img.data[idx + 1] = Math.round(30 + (107 - 30) * t);
                img.data[idx + 2] = Math.round(38 + (74 - 38) * t);
            } else {
                const nt = -t;
                img.data[idx] = Math.round(28 + (56 - 28) * nt);
                img.data[idx + 1] = Math.round(30 + (189 - 30) * nt);
                img.data[idx + 2] = Math.round(38 + (248 - 38) * nt);
            }
            img.data[idx + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
    }
}

function drawCnnFeatureMaps() {
    if (!state.cnnPred) return;
    const fm = state.cnnPred.fmaps;
    for (let f = 0; f < 6; f += 1) {
        const base = f * 64;
        let maxV = 0.05;
        for (let i = 0; i < 64; i += 1) {
            if (fm[base + i] > maxV) maxV = fm[base + i];
        }
        const ctx = fmapCanvases[f].getContext("2d");
        const img = ctx.createImageData(8, 8);
        for (let i = 0; i < 64; i += 1) {
            const t = Math.min(1, fm[base + i] / maxV);
            const idx = i * 4;
            img.data[idx] = Math.round(16 + (255 - 16) * t);
            img.data[idx + 1] = Math.round(18 + (165 - 18) * t);
            img.data[idx + 2] = Math.round(24 + (95 - 24) * t);
            img.data[idx + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
    }
}

// ---------- Animation loops (zero innerHTML, non-blocking rAF mutex) ----------

function startKMeansAnimation() {
    if (!state.kmResult || state.kmResult.numSteps <= 1) return;
    stopAnimation();
    state.kmPlaying = true;
    state.kmStepIdx = 0;
    state.lastTick = performance.now();
    el.kmPlay.textContent = "Pause";
    syncKMeansReadout();
    renderCurrent();

    const stepLoop = (now) => {
        if (!state.kmPlaying || state.animBusy) return;
        state.animBusy = true;
        if (now - state.lastTick >= 480) {
            state.lastTick = now;
            if (state.kmStepIdx < state.kmResult.numSteps - 1) {
                state.kmStepIdx += 1;
                syncKMeansReadout();
                renderCurrent();
            } else {
                stopAnimation();
                return;
            }
        }
        state.animBusy = false;
        state.rafId = requestAnimationFrame(stepLoop);
    };
    state.rafId = requestAnimationFrame(stepLoop);
}

function startOptAnimation() {
    if (!state.optResult) return;
    stopAnimation();
    state.optPlaying = true;
    state.optFrame = 0;
    state.lastTick = performance.now();
    el.optRace.textContent = "Pause";
    syncOptimizerReadout();
    renderCurrent();

    const raceLoop = (now) => {
        if (!state.optPlaying || state.animBusy) return;
        state.animBusy = true;
        const dt = Math.min(0.05, (now - state.lastTick) / 1000);
        state.lastTick = now;
        const stepSpeed = Math.max(40, state.optResult.steps / 2.2);
        const nextFrame = Math.min(state.optResult.steps, state.optFrame + Math.max(1, Math.round(stepSpeed * dt)));
        state.optFrame = nextFrame;
        syncOptimizerReadout();
        renderCurrent();
        state.animBusy = false;
        if (state.optFrame >= state.optResult.steps) {
            stopAnimation();
            return;
        }
        state.rafId = requestAnimationFrame(raceLoop);
    };
    state.rafId = requestAnimationFrame(raceLoop);
}

// ---------- Canvas rendering ----------

function worldToScreen(x, y, w, h, xMin = DOMAIN_MIN, xMax = DOMAIN_MAX, yMin = DOMAIN_MIN, yMax = DOMAIN_MAX) {
    return [
        ((x - xMin) / (xMax - xMin)) * w,
        ((yMax - y) / (yMax - yMin)) * h,
    ];
}

function screenToWorld(sx, sy, w, h, xMin = DOMAIN_MIN, xMax = DOMAIN_MAX, yMin = DOMAIN_MIN, yMax = DOMAIN_MAX) {
    return [
        xMin + (sx / w) * (xMax - xMin),
        yMax - (sy / h) * (yMax - yMin),
    ];
}

function drawGridLines(ctx, w, h) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i += 1) {
        const px = (w * i) / 4;
        const py = (h * i) / 4;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, py);
        ctx.lineTo(w, py);
        ctx.stroke();
    }
}

function renderClassifyMain(ctx, w, h) {
    ctx.fillStyle = "#101218";
    ctx.fillRect(0, 0, w, h);

    if (state.clsResult) {
        const { res, gridClass, gridConf } = state.clsResult;
        gridOffscreen.width = res;
        gridOffscreen.height = res;
        const img = gridOffCtx.createImageData(res, res);
        for (let r = 0; r < res; r += 1) {
            const screenRow = res - 1 - r;
            for (let c = 0; c < res; c += 1) {
                const i = r * res + c;
                const cls = Math.max(0, Math.min(2, Math.round(gridClass[i])));
                const conf = Math.max(0.2, Math.min(1, gridConf[i]));
                const rgb = CLASS_COLORS[cls].rgb;
                const alpha = 0.16 + 0.30 * conf;
                const p = (screenRow * res + c) * 4;
                img.data[p] = Math.round(16 + (rgb[0] - 16) * alpha);
                img.data[p + 1] = Math.round(18 + (rgb[1] - 18) * alpha);
                img.data[p + 2] = Math.round(24 + (rgb[2] - 24) * alpha);
                img.data[p + 3] = 255;
            }
        }
        gridOffCtx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(gridOffscreen, 0, 0, w, h);
    }

    drawGridLines(ctx, w, h);

    const { xs, ys, labels } = state.clsData;
    for (let i = 0; i < xs.length; i += 1) {
        const [px, py] = worldToScreen(xs[i], ys[i], w, h);
        const cls = Math.max(0, Math.min(2, labels[i]));
        ctx.beginPath();
        ctx.arc(px, py, 5.2, 0, Math.PI * 2);
        ctx.fillStyle = CLASS_COLORS[cls].hex;
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = "#101218";
        ctx.stroke();
    }
}

function renderKMeansMain(ctx, w, h) {
    ctx.fillStyle = "#101218";
    ctx.fillRect(0, 0, w, h);

    const res = 64;
    if (state.kmResult && state.kmResult.numSteps > 0) {
        const step = Math.min(state.kmStepIdx, state.kmResult.numSteps - 1);
        const k = state.kmResult.k;
        const cBase = step * k * 2;
        const centroids = [];
        for (let c = 0; c < k; c += 1) {
            centroids.push([state.kmResult.centroidsXy[cBase + c * 2], state.kmResult.centroidsXy[cBase + c * 2 + 1]]);
        }

        // Voronoi region shading derived directly from C++ ml::KMeans centroids
        gridOffscreen.width = res;
        gridOffscreen.height = res;
        const img = gridOffCtx.createImageData(res, res);
        for (let r = 0; r < res; r += 1) {
            const wy = DOMAIN_MAX - ((r + 0.5) / res) * DOMAIN_SPAN;
            for (let c = 0; c < res; c += 1) {
                const wx = DOMAIN_MIN + ((c + 0.5) / res) * DOMAIN_SPAN;
                let best = 0;
                let bestD = Infinity;
                for (let j = 0; j < k; j += 1) {
                    const dx = wx - centroids[j][0];
                    const dy = wy - centroids[j][1];
                    const d = dx * dx + dy * dy;
                    if (d < bestD) {
                        bestD = d;
                        best = j;
                    }
                }
                const rgb = CLUSTER_COLORS[best % CLUSTER_COLORS.length].rgb;
                const p = (r * res + c) * 4;
                img.data[p] = Math.round(16 + (rgb[0] - 16) * 0.22);
                img.data[p + 1] = Math.round(18 + (rgb[1] - 18) * 0.22);
                img.data[p + 2] = Math.round(24 + (rgb[2] - 24) * 0.22);
                img.data[p + 3] = 255;
            }
        }
        gridOffCtx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(gridOffscreen, 0, 0, w, h);
        drawGridLines(ctx, w, h);

        // Draw points colored by C++ assignment
        const aBase = step * state.kmResult.n;
        for (let i = 0; i < state.kmData.xs.length; i += 1) {
            const [px, py] = worldToScreen(state.kmData.xs[i], state.kmData.ys[i], w, h);
            const cl = state.kmResult.assignments[aBase + i] ?? 0;
            ctx.beginPath();
            ctx.arc(px, py, 4.6, 0, Math.PI * 2);
            ctx.fillStyle = CLUSTER_COLORS[Math.max(0, cl) % CLUSTER_COLORS.length].hex;
            ctx.fill();
            ctx.lineWidth = 1.4;
            ctx.strokeStyle = "#101218";
            ctx.stroke();
        }

        // Draw centroid trails across steps
        if (step > 0) {
            for (let c = 0; c < k; c += 1) {
                ctx.beginPath();
                for (let s = 0; s <= step; s += 1) {
                    const sb = s * k * 2 + c * 2;
                    const [tx, ty] = worldToScreen(state.kmResult.centroidsXy[sb], state.kmResult.centroidsXy[sb + 1], w, h);
                    if (s === 0) ctx.moveTo(tx, ty);
                    else ctx.lineTo(tx, ty);
                }
                ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
                ctx.lineWidth = 2;
                ctx.setLineDash([4, 4]);
                ctx.stroke();
                ctx.setLineDash([]);
            }
        }

        // Draw centroids as crisp target markers
        for (let c = 0; c < k; c += 1) {
            const [cx, cy] = worldToScreen(centroids[c][0], centroids[c][1], w, h);
            ctx.beginPath();
            ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
            ctx.fillStyle = "#14151a";
            ctx.fill();
            ctx.lineWidth = 2.6;
            ctx.strokeStyle = CLUSTER_COLORS[c % CLUSTER_COLORS.length].hex;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
            ctx.fillStyle = "#fdfbf6";
            ctx.fill();
        }
    } else {
        drawGridLines(ctx, w, h);
        for (let i = 0; i < state.kmData.xs.length; i += 1) {
            const [px, py] = worldToScreen(state.kmData.xs[i], state.kmData.ys[i], w, h);
            ctx.beginPath();
            ctx.arc(px, py, 4.4, 0, Math.PI * 2);
            ctx.fillStyle = "#b6b8c4";
            ctx.fill();
        }
    }
}

function evalSurfaceJs(surfaceId, x, y) {
    if (surfaceId === 1) return 0.5 * x * x + 25.0 * y * y;
    if (surfaceId === 2) {
        const y2 = y * y;
        const a = 1.5 - x + x * y;
        const b = 2.25 - x + x * y2;
        const c = 2.625 - x + x * y2 * y;
        return a * a + b * b + c * c;
    }
    const t1 = 1.0 - x;
    const t2 = y - x * x;
    return t1 * t1 + 100.0 * t2 * t2;
}

function ensureContourCanvas(surfaceId) {
    if (state.optContourCanvas && state.optContourSurface === surfaceId) return;
    const preset = MODE_PRESETS.optimize.items[surfaceId];
    const [xMin, xMax, yMin, yMax] = preset.bounds;
    const res = 260;
    const off = document.createElement("canvas");
    off.width = res;
    off.height = res;
    const octx = off.getContext("2d");
    const img = octx.createImageData(res, res);
    for (let r = 0; r < res; r += 1) {
        const y = yMax - ((r + 0.5) / res) * (yMax - yMin);
        for (let c = 0; c < res; c += 1) {
            const x = xMin + ((c + 0.5) / res) * (xMax - xMin);
            const val = evalSurfaceJs(surfaceId, x, y);
            const lv = Math.log10(Math.max(1e-3, val) + 1e-3);
            const norm = Math.max(0, Math.min(1, (lv + 2.2) / 5.4));
            const wave = 0.5 + 0.5 * Math.cos(lv * Math.PI * 4.8);
            const contour = Math.pow(wave, 20) * 26;
            const p = (r * res + c) * 4;
            img.data[p] = Math.min(255, Math.round(14 + 32 * norm + contour));
            img.data[p + 1] = Math.min(255, Math.round(19 + 46 * (1 - norm * 0.45) + contour));
            img.data[p + 2] = Math.min(255, Math.round(31 + 58 * (1 - norm * 0.5) + contour));
            img.data[p + 3] = 255;
        }
    }
    octx.putImageData(img, 0, 0);
    state.optContourCanvas = off;
    state.optContourSurface = surfaceId;
}

function renderOptimizeMain(ctx, w, h) {
    const surfaceId = state.preset.optimize;
    const preset = MODE_PRESETS.optimize.items[surfaceId];
    const [xMin, xMax, yMin, yMax] = preset.bounds;
    ensureContourCanvas(surfaceId);
    ctx.drawImage(state.optContourCanvas, 0, 0, w, h);

    // Draw global minimum marker
    const [ox, oy] = worldToScreen(preset.opt[0], preset.opt[1], w, h, xMin, xMax, yMin, yMax);
    ctx.strokeStyle = "#fdfbf6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ox - 8, oy);
    ctx.lineTo(ox + 8, oy);
    ctx.moveTo(ox, oy - 8);
    ctx.lineTo(ox, oy + 8);
    ctx.stroke();

    // Draw trajectories
    if (state.optResult && state.optResult.surfaceId === surfaceId) {
        const { steps, traj } = state.optResult;
        const frame = Math.min(state.optFrame, steps);
        const stride = (steps + 1) * 3;
        for (let oi = 0; oi < 5; oi += 1) {
            const base = oi * stride;
            ctx.beginPath();
            for (let s = 0; s <= frame; s += 1) {
                const wx = traj[base + s * 3];
                const wy = traj[base + s * 3 + 1];
                const [px, py] = worldToScreen(wx, wy, w, h, xMin, xMax, yMin, yMax);
                if (s === 0) ctx.moveTo(px, py);
                else ctx.lineTo(px, py);
            }
            ctx.strokeStyle = OPTIMIZERS[oi].color;
            ctx.lineWidth = oi === 3 ? 2.8 : 2.1;
            ctx.globalAlpha = 0.92;
            ctx.stroke();
            ctx.globalAlpha = 1;

            const lx = traj[base + frame * 3];
            const ly = traj[base + frame * 3 + 1];
            const [hx, hy] = worldToScreen(lx, ly, w, h, xMin, xMax, yMin, yMax);
            ctx.beginPath();
            ctx.arc(hx, hy, 5.2, 0, Math.PI * 2);
            ctx.fillStyle = OPTIMIZERS[oi].color;
            ctx.fill();
            ctx.lineWidth = 1.6;
            ctx.strokeStyle = "#101218";
            ctx.stroke();
        }
    }

    // Start marker
    const [sx, sy] = worldToScreen(state.optStart[0], state.optStart[1], w, h, xMin, xMax, yMin, yMax);
    ctx.beginPath();
    ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
    ctx.fillStyle = "#fdfbf6";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#e8431f";
    ctx.stroke();
}

function renderCnnMain(ctx, w, h) {
    ctx.fillStyle = "#0e1015";
    ctx.fillRect(0, 0, w, h);
    const pad = Math.round(w * 0.06);
    const size = w - pad * 2;
    const cell = size / 8;

    for (let r = 0; r < 8; r += 1) {
        for (let c = 0; c < 8; c += 1) {
            const v = state.cnnPixels[r * 8 + c];
            const x = pad + c * cell;
            const y = pad + r * cell;
            ctx.fillStyle = v > 0.5 ? "#f4f0e6" : "#1a1d26";
            ctx.fillRect(x + 2, y + 2, cell - 4, cell - 4);
            ctx.strokeStyle = v > 0.5 ? "rgba(255,107,74,0.75)" : "rgba(255,255,255,0.08)";
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 2, y + 2, cell - 4, cell - 4);
        }
    }
}

function renderAuxChart() {
    const w = state.auxCssW;
    const h = state.auxCssH;
    const dpr = state.auxDpr;
    auxCtx.save();
    auxCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    auxCtx.clearRect(0, 0, w, h);
    auxCtx.fillStyle = "#f4f0e6";
    auxCtx.fillRect(0, 0, w, h);

    if (state.mode === "classify") {
        if (state.clsResult && state.clsResult.lossHist.length > 1) {
            el.auxTitle.textContent = "MLP Cross-Entropy Loss";
            const lh = state.clsResult.lossHist;
            el.auxValue.textContent = lh[lh.length - 1].toFixed(3);
            drawSeriesChart(auxCtx, w, h, [{ color: "#c83716", values: lh }], false);
        } else {
            el.auxTitle.textContent = "Class Distribution";
            const counts = new Array(state.clsData.numClasses).fill(0);
            for (const l of state.clsData.labels) {
                if (l >= 0 && l < counts.length) counts[l] += 1;
            }
            el.auxValue.textContent = `${state.clsData.xs.length} pts`;
            drawBarChart(auxCtx, w, h, counts, CLASS_COLORS.map((c) => c.hex));
        }
    } else if (state.mode === "kmeans" && state.kmResult) {
        el.auxTitle.textContent = "WCSS Convergence";
        const cur = Math.min(state.kmStepIdx, state.kmResult.wcss.length - 1);
        el.auxValue.textContent = state.kmResult.wcss[cur].toFixed(2);
        drawSeriesChart(auxCtx, w, h, [{ color: "#c83716", values: state.kmResult.wcss, highlight: cur }], false);
    } else if (state.mode === "optimize" && state.optResult) {
        el.auxTitle.textContent = "Log10 Loss Race";
        el.auxValue.textContent = `step ${Math.min(state.optFrame, state.optResult.steps)}`;
        const { steps, traj, diverged } = state.optResult;
        const frame = Math.min(state.optFrame, steps);
        const stride = (steps + 1) * 3;
        const series = [];
        for (let oi = 0; oi < 5; oi += 1) {
            if (diverged[oi]) continue;
            const vals = [];
            for (let s = 0; s <= frame; s += 1) {
                vals.push(Math.log10(Math.max(1e-6, traj[oi * stride + s * 3 + 2])));
            }
            if (vals.length > 1) {
                series.push({ color: OPTIMIZERS[oi].color === "#cbd5e1" ? "#64748b" : OPTIMIZERS[oi].color, values: vals });
            }
        }
        drawSeriesChart(auxCtx, w, h, series, false);
    } else if (state.mode === "cnn" && state.cnnTrain) {
        el.auxTitle.textContent = "CNN Training Loss";
        const lh = state.cnnTrain.lossHist;
        el.auxValue.textContent = `${(state.cnnTrain.trainAcc * 100).toFixed(0)}% train`;
        drawSeriesChart(auxCtx, w, h, [{ color: "#1943b8", values: lh }], false);
    }

    auxCtx.restore();
}

function drawSeriesChart(ctx, w, h, series, isLog) {
    if (!series.length) return;
    const padL = 38;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    let minV = Infinity;
    let maxV = -Infinity;
    let maxLen = 1;
    for (const s of series) {
        if (s.values.length > maxLen) maxLen = s.values.length;
        for (const rawV of s.values) {
            const v = isLog ? Math.log10(Math.max(1e-6, rawV)) : rawV;
            if (Number.isFinite(v)) {
                if (v < minV) minV = v;
                if (v > maxV) maxV = v;
            }
        }
    }
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return;
    if (Math.abs(maxV - minV) < 1e-6) {
        maxV += 0.5;
        minV -= 0.5;
    }

    ctx.strokeStyle = "rgba(20, 21, 26, 0.1)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 2; i += 1) {
        const y = padT + (ph * i) / 2;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        const rawVal = maxV - ((maxV - minV) * i) / 2;
        const val = Math.abs(rawVal) < 0.05 ? 0 : rawVal;
        ctx.fillStyle = "#5a5963";
        ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(1), padL - 6, y);
    }

    for (const s of series) {
        if (s.values.length === 0) continue;
        ctx.beginPath();
        const denom = Math.max(1, maxLen - 1);
        for (let i = 0; i < s.values.length; i += 1) {
            const v = isLog ? Math.log10(Math.max(1e-6, s.values[i])) : s.values[i];
            const x = padL + (i / denom) * pw;
            const y = padT + ((maxV - v) / (maxV - minV)) * ph;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2.2;
        ctx.stroke();

        if (typeof s.highlight === "number" && s.highlight < s.values.length) {
            const hv = s.values[s.highlight];
            const hx = padL + (s.highlight / denom) * pw;
            const hy = padT + ((maxV - hv) / (maxV - minV)) * ph;
            ctx.beginPath();
            ctx.arc(hx, hy, 4, 0, Math.PI * 2);
            ctx.fillStyle = s.color;
            ctx.fill();
        }
    }
}

function drawBarChart(ctx, w, h, counts, colors) {
    const padL = 26;
    const padR = 26;
    const padT = 20;
    const padB = 26;
    const maxC = Math.max(1, ...counts);
    const slotW = (w - padL - padR) / counts.length;
    const barW = Math.min(68, slotW * 0.56);
    const ph = h - padT - padB;

    counts.forEach((c, i) => {
        const bh = (c / maxC) * ph;
        const x = padL + slotW * i + (slotW - barW) / 2;
        const y = padT + ph - bh;
        ctx.fillStyle = colors[i % colors.length];
        ctx.fillRect(x, y, barW, bh);
        ctx.fillStyle = "#14151a";
        ctx.font = "bold 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(c), x + barW / 2, y - 6);
        ctx.fillStyle = "#5a5963";
        ctx.fillText(`C${i}`, x + barW / 2, h - 10);
    });
}

function renderCurrent() {
    const w = state.mainCssW;
    const h = state.mainCssH;
    const dpr = state.mainDpr;
    mainCtx.save();
    mainCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    mainCtx.clearRect(0, 0, w, h);

    if (state.mode === "classify") renderClassifyMain(mainCtx, w, h);
    else if (state.mode === "kmeans") renderKMeansMain(mainCtx, w, h);
    else if (state.mode === "optimize") renderOptimizeMain(mainCtx, w, h);
    else renderCnnMain(mainCtx, w, h);

    mainCtx.restore();
    renderAuxChart();
}

// ---------- Event binding ----------

function canvasCoords(ev) {
    const rect = el.mainCanvas.getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top, w: rect.width, h: rect.height };
}

function paintCnnCell(ev, value) {
    const { x, y, w, h } = canvasCoords(ev);
    const pad = w * 0.06;
    const size = w - pad * 2;
    const col = Math.floor(((x - pad) / size) * 8);
    const row = Math.floor(((y - pad) / size) * 8);
    if (col < 0 || col >= 8 || row < 0 || row >= 8) return;
    const idx = row * 8 + col;
    if (state.cnnPixels[idx] === value) return;
    state.cnnPixels[idx] = value;
    runCnnPredict();
}

function bindEvents() {
    el.modeTabs.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".tab-btn");
        if (!btn || btn.dataset.mode === state.mode) return;
        stopAnimation();
        state.mode = btn.dataset.mode;
        syncModeUi();
        if (!state.wasmReady) {
            renderCurrent();
            return;
        }
        if (state.mode === "classify") {
            if (state.clsData.xs.length === 0) loadClassifyDataset(state.preset.classify);
            runClassify();
        } else if (state.mode === "kmeans") {
            if (state.kmData.xs.length === 0) loadKMeansDataset(state.preset.kmeans);
            runKMeans();
        } else if (state.mode === "optimize") {
            if (!state.optResult || state.optResult.surfaceId !== state.preset.optimize) {
                applyOptimizePreset(state.preset.optimize);
            }
            runOptimizers(true);
        } else if (state.mode === "cnn") {
            if (!state.cnnTrain) {
                loadCnnPreset(state.preset.cnn, 0);
                runCnnTrain();
            } else {
                runCnnPredict();
            }
        }
    });

    el.mainCanvas.addEventListener("pointerdown", (ev) => {
        if (!state.wasmReady) return;
        const { x, y, w, h } = canvasCoords(ev);
        if (state.mode === "cnn") {
            const pad = w * 0.06;
            const size = w - pad * 2;
            const col = Math.floor(((x - pad) / size) * 8);
            const row = Math.floor(((y - pad) / size) * 8);
            if (col < 0 || col >= 8 || row < 0 || row >= 8) return;
            state.cnnPaintVal = state.cnnPixels[row * 8 + col] > 0.5 ? 0 : 1;
            state.cnnPainting = true;
            el.mainCanvas.setPointerCapture(ev.pointerId);
            paintCnnCell(ev, state.cnnPaintVal);
            return;
        }
        if (state.mode === "classify") {
            const [wx, wy] = screenToWorld(x, y, w, h);
            state.clsData.xs.push(wx);
            state.clsData.ys.push(wy);
            state.clsData.labels.push(state.clsTapClass);
            el.clsCount.textContent = `${state.clsData.xs.length} samples`;
            runClassify();
        } else if (state.mode === "kmeans") {
            const [wx, wy] = screenToWorld(x, y, w, h);
            state.kmData.xs.push(wx);
            state.kmData.ys.push(wy);
            runKMeans();
        } else if (state.mode === "optimize") {
            const preset = MODE_PRESETS.optimize.items[state.preset.optimize];
            const [xMin, xMax, yMin, yMax] = preset.bounds;
            state.optStart = screenToWorld(x, y, w, h, xMin, xMax, yMin, yMax);
            runOptimizers(true);
        }
    });

    el.mainCanvas.addEventListener("pointermove", (ev) => {
        if (state.mode === "cnn" && state.cnnPainting) {
            paintCnnCell(ev, state.cnnPaintVal);
        }
    });
    const endPaint = () => {
        state.cnnPainting = false;
    };
    el.mainCanvas.addEventListener("pointerup", endPaint);
    el.mainCanvas.addEventListener("pointercancel", endPaint);

    // Classify controls
    el.clsModel.addEventListener("change", () => {
        state.clsModel = Number(el.clsModel.value);
        syncClassifySliders();
        runClassify();
    });
    el.clsP1.addEventListener("input", () => {
        state.clsP1 = Number(el.clsP1.value);
        el.clsP1Val.textContent = String(state.clsP1);
    });
    el.clsP1.addEventListener("change", runClassify);
    el.clsP2.addEventListener("input", () => {
        state.clsP2 = Number(el.clsP2.value);
        el.clsP2Val.textContent = String(state.clsP2);
    });
    el.clsP2.addEventListener("change", runClassify);
    el.clsTapTabs.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".tab-btn");
        if (!btn) return;
        state.clsTapClass = Number(btn.dataset.cls);
        Array.from(el.clsTapTabs.querySelectorAll(".tab-btn")).forEach((b) => {
            b.classList.toggle("active", b === btn);
        });
    });
    el.clsReset.addEventListener("click", () => {
        if (!state.wasmReady) return;
        loadClassifyDataset(state.preset.classify);
        runClassify();
    });

    // k-Means controls
    el.kmK.addEventListener("input", () => {
        state.kmK = Number(el.kmK.value);
        el.kmKVal.textContent = String(state.kmK);
    });
    el.kmK.addEventListener("change", runKMeans);
    el.kmSeed.addEventListener("input", () => {
        state.kmSeed = Number(el.kmSeed.value);
        el.kmSeedVal.textContent = String(state.kmSeed);
    });
    el.kmSeed.addEventListener("change", runKMeans);
    el.kmPlay.addEventListener("click", () => {
        if (state.kmPlaying) stopAnimation();
        else startKMeansAnimation();
    });
    el.kmStep.addEventListener("click", () => {
        if (!state.kmResult) return;
        stopAnimation();
        state.kmStepIdx = (state.kmStepIdx + 1) % state.kmResult.numSteps;
        syncKMeansReadout();
        renderCurrent();
    });
    el.kmReset.addEventListener("click", () => {
        if (!state.wasmReady) return;
        stopAnimation();
        loadKMeansDataset(state.preset.kmeans);
        runKMeans();
        state.kmStepIdx = 0;
        syncKMeansReadout();
        renderCurrent();
    });

    // Optimize controls
    el.optLr.addEventListener("input", () => {
        state.optLr = Number(el.optLr.value);
        el.optLrVal.textContent = state.optLr.toFixed(3);
    });
    el.optLr.addEventListener("change", () => runOptimizers(true));
    el.optSteps.addEventListener("input", () => {
        state.optSteps = Number(el.optSteps.value);
        el.optStepsVal.textContent = String(state.optSteps);
    });
    el.optSteps.addEventListener("change", () => runOptimizers(true));
    el.optRace.addEventListener("click", () => {
        if (state.optPlaying) stopAnimation();
        else runOptimizers(true);
    });
    el.optReset.addEventListener("click", () => {
        if (!state.wasmReady) return;
        stopAnimation();
        applyOptimizePreset(state.preset.optimize);
        runOptimizers(false);
    });

    // CNN controls
    el.cnnEpochs.addEventListener("input", () => {
        state.cnnEpochs = Number(el.cnnEpochs.value);
        el.cnnEpochsVal.textContent = String(state.cnnEpochs);
    });
    el.cnnSeed.addEventListener("input", () => {
        state.cnnSeed = Number(el.cnnSeed.value);
        el.cnnSeedVal.textContent = String(state.cnnSeed);
    });
    el.cnnTrain.addEventListener("click", runCnnTrain);
    el.cnnNoise.addEventListener("click", () => {
        for (let i = 0; i < 64; i += 1) {
            if (Math.random() < 0.08) state.cnnPixels[i] = state.cnnPixels[i] > 0.5 ? 0 : 1;
        }
        runCnnPredict();
    });
    el.cnnClear.addEventListener("click", () => {
        state.cnnPixels.fill(0);
        runCnnPredict();
    });
}

async function initWasm() {
    try {
        const t0 = performance.now();
        const { default: createMlWasm } = await import(`./pkg/ml_wasm.js?v=${ASSET_VER}`);
        const mod = await createMlWasm({
            locateFile: (path) => `./pkg/${path}?v=${ASSET_VER}`,
        });
        const initMs = performance.now() - t0;
        state.mod = mod;
        state.wasmReady = true;

        let sizeLabel = "SIMD128";
        try {
            const headResp = await fetch(`./pkg/ml_wasm.wasm?v=${ASSET_VER}`, { method: "HEAD" });
            const len = Number(headResp.headers.get("content-length") || 0);
            if (len > 0) sizeLabel = `SIMD128 · ${Math.round(len / 1024)} KB`;
        } catch {
            // Keep generic SIMD128 badge if HEAD is blocked.
        }
        el.status.textContent = `WASM ${sizeLabel}`;
        el.status.classList.add("ready");
        logMsg(`Loaded ml_wasm.wasm (${sizeLabel}) in ${initMs.toFixed(1)} ms`);

        loadClassifyDataset(state.preset.classify);
        runClassify();
    } catch (err) {
        el.status.textContent = "WASM load failed";
        el.status.classList.add("error");
        logMsg(`WASM init error: ${err instanceof Error ? err.message : String(err)}`);
    }
}

buildStaticUiNodes();
syncModeUi();
syncClassifySliders();
bindEvents();
measureCanvases();

if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => measureCanvases());
    ro.observe(el.canvasFrame);
    ro.observe(el.auxCanvas);
} else {
    window.addEventListener("resize", measureCanvases);
}

initWasm();
