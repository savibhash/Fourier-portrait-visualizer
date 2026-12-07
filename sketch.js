let fftSize = 16384;
let rawRe = new Float64Array(0);
let rawIm = new Float64Array(0);
let ifftRe = new Float64Array(0);
let ifftIm = new Float64Array(0);

// Sorted epicycle metadata (largest amplitude first)
let sortedBin = new Int32Array(0);
let sortedFreq = new Float64Array(0);
let sortedAmp = new Float64Array(0);
let sortedPhase = new Float64Array(0);

// Precomputed IFFT trajectory for all N steps
let tipX = new Float64Array(0);
let tipY = new Float64Array(0);
let curIdx = 0;

let userDrawing = [];
let activeSource = null; // { type: "LOOP"|"DRAW", pts, refWidth?, refHeight?, label }
let activeRef = null;    // { width, height, rgba: Uint8ClampedArray }
let layoutScale = 1.0;
let refCenterX = 0;
let refCenterY = 0;

let mode = "FOURIER";        // "DRAW" or "FOURIER"
let renderStyle = "PHOTO";   // "PHOTO" or "GOLD"
let strokeThickness = 3.2;

// Playback & inspection state
let isPaused = false;
let isCompleted = false;
let autoPauseOnFinish = true;
let showEpicycles = true;
let lastProgressPct = -1;

const ZOOM_FACTOR = 6.0;
const MAX_BUFFER_N = 32768;

// Persistent p5.Graphics offscreen trace buffer
let tracePg = null;

// Reusable typed buffers for once-per-frame live epicycle drawing
const segX1 = new Float64Array(MAX_BUFFER_N);
const segY1 = new Float64Array(MAX_BUFFER_N);
const segX2 = new Float64Array(MAX_BUFFER_N);
const segY2 = new Float64Array(MAX_BUFFER_N);
const segAmp = new Float64Array(MAX_BUFFER_N);

/**
 * In-place Radix-2 Cooley-Tukey FFT / IFFT on Float64Array buffers.
 * Forward (inverse = false) divides by N and uses -2*pi/len.
 * Inverse (inverse = true) uses +2*pi/len without dividing by N.
 */
function radix2FFT(re, im, inverse = false) {
    const N = re.length;
    for (let i = 1, j = 0; i < N; i++) {
        let bit = N >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            const tr = re[i];
            const ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }

    const dir = inverse ? 1.0 : -1.0;
    for (let len = 2; len <= N; len <<= 1) {
        const half = len >> 1;
        const ang = (dir * TWO_PI) / len;
        const wlenRe = Math.cos(ang);
        const wlenIm = Math.sin(ang);

        for (let i = 0; i < N; i += len) {
            let wRe = 1.0;
            let wIm = 0.0;
            for (let j = 0; j < half; j++) {
                const idx1 = i + j;
                const idx2 = idx1 + half;
                const tRe = re[idx2] * wRe - im[idx2] * wIm;
                const tIm = re[idx2] * wIm + im[idx2] * wRe;

                re[idx2] = re[idx1] - tRe;
                im[idx2] = im[idx1] - tIm;
                re[idx1] += tRe;
                im[idx1] += tIm;

                const nextWRe = wRe * wlenRe - wIm * wlenIm;
                wIm = wRe * wlenIm + wIm * wlenRe;
                wRe = nextWRe;
            }
        }
    }

    if (!inverse) {
        const invN = 1.0 / N;
        for (let k = 0; k < N; k++) {
            re[k] *= invN;
            im[k] *= invN;
        }
    }
}

function computeFFT(points) {
    const N = points.length;
    fftSize = N;
    rawRe = new Float64Array(N);
    rawIm = new Float64Array(N);
    ifftRe = new Float64Array(N);
    ifftIm = new Float64Array(N);

    for (let i = 0; i < N; i++) {
        rawRe[i] = points[i].x;
        rawIm[i] = points[i].y;
    }

    radix2FFT(rawRe, rawIm, false);

    // Sort frequency bins descending by amplitude
    const indices = new Int32Array(N);
    const amps = new Float64Array(N);
    for (let k = 0; k < N; k++) {
        indices[k] = k;
        amps[k] = Math.hypot(rawRe[k], rawIm[k]);
    }
    indices.sort((a, b) => amps[b] - amps[a]);

    sortedBin = indices;
    sortedFreq = new Float64Array(N);
    sortedAmp = new Float64Array(N);
    sortedPhase = new Float64Array(N);

    for (let i = 0; i < N; i++) {
        const k = indices[i];
        sortedFreq[i] = k <= N / 2 ? k : k - N;
        sortedAmp[i] = amps[k];
        sortedPhase[i] = Math.atan2(rawIm[k], rawRe[k]);
    }
}

/**
 * Keep only the top M highest-amplitude Fourier coefficients and run ONE Radix-2 IFFT
 * (~2-3ms) to precompute the exact (tipX[n], tipY[n]) trajectory for all N steps.
 */
function recomputeTrajectoryIFFT(numCircles, autoAdjustThickness = false) {
    const N = fftSize;
    if (N === 0) return;
    const M = Math.max(1, Math.min(numCircles, N));

    ifftRe.fill(0);
    ifftIm.fill(0);
    for (let i = 0; i < M; i++) {
        const k = sortedBin[i];
        ifftRe[k] = rawRe[k];
        ifftIm[k] = rawIm[k];
    }

    radix2FFT(ifftRe, ifftIm, true);
    tipX = ifftRe;
    tipY = ifftIm;

    if (autoAdjustThickness) {
        let totalLen = 0;
        for (let i = 0; i < N; i++) {
            const nxt = i + 1 < N ? i + 1 : 0;
            totalLen += Math.hypot(tipX[nxt] - tipX[i], tipY[nxt] - tipY[i]);
        }
        const meanSegLen = totalLen / N;
        const autoW = constrain(1.85 * meanSegLen, 3.0, 6.5);
        strokeThickness = Math.round(autoW * 10) / 10;
        const tSlider = document.getElementById("thicknessSlider");
        if (tSlider) {
            tSlider.value = strokeThickness;
            document.getElementById("thicknessValue").innerText = strokeThickness.toFixed(1);
        }
    }
}

function getLayout() {
    const boxX = 20;
    const boxY = 20;
    const boxW = constrain(width * 0.27, 220, 340);
    const boxH = constrain(height * 0.28, 160, 230);
    const wide = width > 820;
    const centerX = wide ? boxX + boxW + (width - (boxX + boxW)) * 0.5 : width * 0.5;
    const centerY = wide ? height * 0.5 : height * 0.52;
    const targetSpan = wide
        ? Math.min(height * 0.84, (width - (boxX + boxW) - 70) * 0.88)
        : Math.min(height * 0.56, width * 0.82);
    return { boxX, boxY, boxW, boxH, centerX, centerY, targetSpan };
}

function resampleClosedLoop(points, targetCount) {
    const M = points.length;
    if (M === 0) return [];
    const cum = new Float64Array(M + 1);
    for (let i = 0; i < M; i++) {
        const p0 = points[i];
        const p1 = points[(i + 1) % M];
        cum[i + 1] = cum[i] + Math.hypot(p1.x - p0.x, p1.y - p0.y);
    }
    const total = cum[M] || 1;
    const out = new Array(targetCount);
    let seg = 0;
    for (let k = 0; k < targetCount; k++) {
        const target = (k / targetCount) * total;
        while (seg < M - 1 && cum[seg + 1] < target) {
            seg++;
        }
        const segLen = cum[seg + 1] - cum[seg];
        const t = segLen > 1e-6 ? (target - cum[seg]) / segLen : 0;
        const p0 = points[seg];
        const p1 = points[(seg + 1) % M];
        out[k] = {
            x: p0.x + (p1.x - p0.x) * t,
            y: p0.y + (p1.y - p0.y) * t,
        };
    }
    return out;
}

function normalizeLoopToLayout(points, refW = null, refH = null) {
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < points.length; i++) {
        const p = points[i];
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
    }

    const spanW = refW ? Math.max(maxX - minX, refW * 0.82) : (maxX - minX);
    const spanH = refH ? Math.max(maxY - minY, refH * 0.82) : (maxY - minY);
    const span = Math.max(spanW, spanH) || 1;
    const { targetSpan } = getLayout();
    layoutScale = targetSpan / span;
    refCenterX = (minX + maxX) * 0.5;
    refCenterY = (minY + maxY) * 0.5;

    return points.map((p) => ({
        x: (p.x - refCenterX) * layoutScale,
        y: (p.y - refCenterY) * layoutScale,
    }));
}

function initTraceGraphics() {
    if (tracePg) {
        tracePg.remove();
    }
    tracePg = createGraphics(width, height);
    tracePg.strokeCap(ROUND);
    tracePg.strokeJoin(ROUND);
    tracePg.clear();
}

function clearTraceGraphics() {
    if (!tracePg || tracePg.width !== width || tracePg.height !== height) {
        initTraceGraphics();
        return;
    }
    tracePg.clear();
}

function extractRefImageData(imgEl) {
    const off = document.createElement("canvas");
    off.width = imgEl.naturalWidth || imgEl.width;
    off.height = imgEl.naturalHeight || imgEl.height;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(imgEl, 0, 0, off.width, off.height);
    const imgData = ctx.getImageData(0, 0, off.width, off.height);
    return { width: off.width, height: off.height, rgba: imgData.data };
}

function loadImageElement(src) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error(`Failed to load ${src}`));
        img.src = src;
    });
}

function parseSVGToSingleLoop(svgText) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgText, "image/svg+xml");
    if (doc.querySelector("parsererror")) {
        throw new Error("Invalid SVG file.");
    }
    const svgRoot = doc.querySelector("svg");
    if (!svgRoot) {
        throw new Error("No <svg> element found.");
    }

    const tempHost = document.createElement("div");
    tempHost.style.cssText =
        "position:fixed;left:-99999px;top:-99999px;width:0;height:0;overflow:hidden;visibility:hidden;pointer-events:none;";
    const imported = document.importNode(svgRoot, true);
    tempHost.appendChild(imported);
    document.body.appendChild(tempHost);

    try {
        const candidates = Array.from(
            imported.querySelectorAll("path, polygon, polyline, circle, ellipse, rect, line")
        ).filter((el) => typeof el.getTotalLength === "function" && el.getTotalLength() > 0.5);

        if (candidates.length === 0) {
            throw new Error("No drawable SVG paths found.");
        }

        const mainPath = candidates.reduce((a, b) =>
            a.getTotalLength() > b.getTotalLength() ? a : b
        );
        const totalLen = mainPath.getTotalLength();
        const denseSamples = MAX_BUFFER_N;
        const pts = new Array(denseSamples);
        for (let i = 0; i < denseSamples; i++) {
            const pt = mainPath.getPointAtLength((i / denseSamples) * totalLen);
            pts[i] = { x: pt.x, y: pt.y };
        }
        return pts;
    } finally {
        document.body.removeChild(tempHost);
    }
}

function updatePlaybackUI() {
    const btn = document.getElementById("btnPause");
    if (btn) {
        if (isPaused) {
            btn.innerText = isCompleted ? "Resume Loop (Space)" : "Resume (Space)";
            btn.classList.add("paused");
        } else {
            btn.innerText = "Pause (Space)";
            btn.classList.remove("paused");
        }
    }
    const epToggle = document.getElementById("showEpicyclesToggle");
    if (epToggle) {
        epToggle.checked = showEpicycles;
    }
}

function updateProgressUI(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    if (clamped !== lastProgressPct) {
        lastProgressPct = clamped;
        const el = document.getElementById("progressText");
        if (el) {
            el.innerText = isCompleted ? "100% Complete" : `${clamped}%`;
        }
    }
}

function togglePause() {
    const btn = document.getElementById("btnPause");
    if (btn) btn.blur();
    if (mode !== "FOURIER" || fftSize === 0) return;

    if (isCompleted) {
        restartLoop();
        return;
    }
    isPaused = !isPaused;
    updatePlaybackUI();
}

function restartLoop() {
    const btn = document.getElementById("btnRestart");
    if (btn) btn.blur();
    if (mode !== "FOURIER" || fftSize === 0) return;

    curIdx = 0;
    isPaused = false;
    isCompleted = false;
    showEpicycles = true;
    lastProgressPct = -1;
    clearTraceGraphics();
    updatePlaybackUI();
    updateProgressUI(0);
}

function downloadSnapshot() {
    const btn = document.getElementById("btnDownload");
    if (btn) btn.blur();

    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = width;
    exportCanvas.height = height;
    const eCtx = exportCanvas.getContext("2d");
    eCtx.fillStyle = "#050508";
    eCtx.fillRect(0, 0, width, height);

    if (showEpicycles) {
        // Capture current full visualization canvas (portrait + epicycles + zoom box)
        eCtx.drawImage(drawingContext.canvas, 0, 0, width, height);
    } else if (tracePg) {
        // Capture unobstructed portrait
        eCtx.drawImage(tracePg.elt, 0, 0, width, height);
    }

    const link = document.createElement("a");
    link.download = "fourier-portrait.png";
    link.href = exportCanvas.toDataURL("image/png");
    link.click();
}

function runSourceAtResolution(source, targetN, circleTarget = null, autoThickness = true) {
    activeSource = source;
    const resampled = resampleClosedLoop(source.pts, targetN);
    const points = source.type === "DRAW"
        ? resampled
        : normalizeLoopToLayout(resampled, source.refWidth || null, source.refHeight || null);

    computeFFT(points);

    const slider = document.getElementById("circlesSlider");
    slider.max = targetN;
    const M = circleTarget !== null ? Math.min(circleTarget, targetN) : targetN;
    slider.value = M;
    document.getElementById("circleCount").innerText = M;

    recomputeTrajectoryIFFT(M, autoThickness);
    curIdx = 0;
    isPaused = false;
    isCompleted = false;
    showEpicycles = true;
    lastProgressPct = -1;
    mode = "FOURIER";
    clearTraceGraphics();
    updatePlaybackUI();
    updateProgressUI(0);
    document.getElementById("status").innerText = `${source.label} (${targetN.toLocaleString()} pts)`;
}

async function loadPortraitSVG() {
    const statusEl = document.getElementById("status");
    statusEl.innerText = "Loading portrait.svg & portrait_ref.png...";
    try {
        const [svgRes, refImg] = await Promise.all([
            fetch("./portrait.svg", { cache: "no-store" }),
            loadImageElement(`./portrait_ref.png?t=${Date.now()}`).catch(() => null),
        ]);
        if (!svgRes.ok) throw new Error(`HTTP ${svgRes.status}`);
        const svgText = await svgRes.text();
        const pts = parseSVGToSingleLoop(svgText);

        activeRef = refImg ? extractRefImageData(refImg) : null;
        const targetN = parseInt(document.getElementById("resolutionSelect").value, 10) || 16384;

        runSourceAtResolution(
            {
                type: "LOOP",
                pts,
                refWidth: activeRef ? activeRef.width : null,
                refHeight: activeRef ? activeRef.height : null,
                label: "Tracing portrait.svg",
            },
            targetN,
            targetN,
            true
        );
    } catch (err) {
        statusEl.innerText = `Could not load portrait.svg (${err.message}). Open via Live Server or upload a photo/SVG.`;
    }
}

/**
 * Pure-JS Client-Side Dense Photo Stippler (Spatial Hash Grid accelerated):
 *   1. Dense density map D(x, y) = 0.70 + 0.55 * normSobel + 0.30 * localContrast
 *   2. Importance sample N points via CDF
 *   3. Spatial Hash Grid Lloyd Voronoi relaxation (8 iterations)
 *   4. Spatial Hash Grid Greedy Nearest-Neighbor + fast candidate 2-Opt TSP
 */
function stipplePhotoToSingleLoop(imgEl, numPoints = 16384) {
    const maxDim = 560;
    const scale = maxDim / Math.max(imgEl.width, imgEl.height);
    const w = Math.max(64, Math.round(imgEl.width * scale));
    const h = Math.max(64, Math.round(imgEl.height * scale));

    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(imgEl, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    const data = imgData.data;
    const refData = { width: w, height: h, rgba: data };

    const nPix = w * h;
    const gray = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) {
        const idx = i * 4;
        gray[i] = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
    }

    const grad = new Float32Array(nPix);
    const detail = new Float32Array(nPix);
    let maxGrad = 1;
    let maxDetail = 1;

    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            const i = y * w + x;
            const gx =
                -gray[i - w - 1] + gray[i - w + 1] -
                2 * gray[i - 1] + 2 * gray[i + 1] -
                gray[i + w - 1] + gray[i + w + 1];
            const gy =
                -gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1] +
                gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1];
            const m = Math.hypot(gx, gy);
            grad[i] = m;
            if (m > maxGrad) maxGrad = m;

            const localAvg = (
                gray[i - w - 1] + gray[i - w] + gray[i - w + 1] +
                gray[i - 1] + gray[i] + gray[i + 1] +
                gray[i + w - 1] + gray[i + w] + gray[i + w + 1]
            ) / 9.0;
            const d = Math.abs(gray[i] - localAvg);
            detail[i] = d;
            if (d > maxDetail) maxDetail = d;
        }
    }

    const density = new Float32Array(nPix);
    const cdf = new Float64Array(nPix);
    const gScale = 1.0 / Math.max(1, maxGrad * 0.40);
    const dScale = 1.0 / Math.max(1, maxDetail * 0.45);
    let totalW = 0;

    for (let i = 0; i < nPix; i++) {
        const a = data[i * 4 + 3];
        if (a < 128) {
            density[i] = 0;
            cdf[i] = totalW;
            continue;
        }
        const normS = Math.min(1.0, grad[i] * gScale);
        const normD = Math.min(1.0, detail[i] * dScale);
        const dVal = 0.70 + 0.55 * normS + 0.30 * normD;
        density[i] = dVal;
        totalW += dVal;
        cdf[i] = totalW;
    }

    const ptsX = new Float64Array(numPoints);
    const ptsY = new Float64Array(numPoints);
    for (let p = 0; p < numPoints; p++) {
        const r = Math.random() * totalW;
        let lo = 0, hi = nPix - 1;
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (cdf[mid] < r) lo = mid + 1;
            else hi = mid;
        }
        ptsX[p] = (lo % w) + (Math.random() - 0.5) * 0.6;
        ptsY[p] = ((lo / w) | 0) + (Math.random() - 0.5) * 0.6;
    }

    const cellSize = Math.max(3, Math.round(Math.sqrt(nPix / numPoints)));
    const gw = Math.ceil(w / cellSize);
    const gh = Math.ceil(h / cellSize);
    const numCells = gw * gh;
    const cellHead = new Int32Array(numCells);
    const nextInCell = new Int32Array(numPoints);

    const wSum = new Float64Array(numPoints);
    const xSum = new Float64Array(numPoints);
    const ySum = new Float64Array(numPoints);

    function rebuildGrid() {
        cellHead.fill(-1);
        for (let p = 0; p < numPoints; p++) {
            const cx = Math.max(0, Math.min(gw - 1, (ptsX[p] / cellSize) | 0));
            const cy = Math.max(0, Math.min(gh - 1, (ptsY[p] / cellSize) | 0));
            const cIdx = cy * gw + cx;
            nextInCell[p] = cellHead[cIdx];
            cellHead[cIdx] = p;
        }
    }

    for (let iter = 0; iter < 8; iter++) {
        rebuildGrid();
        wSum.fill(0);
        xSum.fill(0);
        ySum.fill(0);

        for (let py = 0; py < h; py++) {
            const cy = (py / cellSize) | 0;
            const y0 = Math.max(0, cy - 2);
            const y1 = Math.min(gh - 1, cy + 2);
            for (let px = 0; px < w; px++) {
                const dw = density[py * w + px];
                if (dw <= 0) continue;

                const cx = (px / cellSize) | 0;
                const x0 = Math.max(0, cx - 2);
                const x1 = Math.min(gw - 1, cx + 2);

                let bestP = -1;
                let bestD2 = Infinity;
                for (let gy = y0; gy <= y1; gy++) {
                    const rowOff = gy * gw;
                    for (let gx = x0; gx <= x1; gx++) {
                        let p = cellHead[rowOff + gx];
                        while (p !== -1) {
                            const dx = ptsX[p] - px;
                            const dy = ptsY[p] - py;
                            const d2 = dx * dx + dy * dy;
                            if (d2 < bestD2) {
                                bestD2 = d2;
                                bestP = p;
                            }
                            p = nextInCell[p];
                        }
                    }
                }
                if (bestP !== -1) {
                    wSum[bestP] += dw;
                    xSum[bestP] += px * dw;
                    ySum[bestP] += py * dw;
                }
            }
        }

        for (let p = 0; p < numPoints; p++) {
            if (wSum[p] > 1e-6) {
                ptsX[p] = xSum[p] / wSum[p];
                ptsY[p] = ySum[p] / wSum[p];
            }
        }
    }

    rebuildGrid();
    const visited = new Uint8Array(numPoints);
    const tour = new Int32Array(numPoints);
    let curr = 0;
    tour[0] = 0;
    visited[0] = 1;

    for (let step = 1; step < numPoints; step++) {
        const px = ptsX[curr];
        const py = ptsY[curr];
        const cx = Math.max(0, Math.min(gw - 1, (px / cellSize) | 0));
        const cy = Math.max(0, Math.min(gh - 1, (py / cellSize) | 0));

        let best = -1;
        let bestD2 = Infinity;

        for (let rad = 2; rad <= 8 && best === -1; rad += 3) {
            const x0 = Math.max(0, cx - rad);
            const x1 = Math.min(gw - 1, cx + rad);
            const y0 = Math.max(0, cy - rad);
            const y1 = Math.min(gh - 1, cy + rad);
            for (let gy = y0; gy <= y1; gy++) {
                const rowOff = gy * gw;
                for (let gx = x0; gx <= x1; gx++) {
                    let p = cellHead[rowOff + gx];
                    while (p !== -1) {
                        if (!visited[p]) {
                            const dx = ptsX[p] - px;
                            const dy = ptsY[p] - py;
                            const d2 = dx * dx + dy * dy;
                            if (d2 < bestD2) {
                                bestD2 = d2;
                                best = p;
                            }
                        }
                        p = nextInCell[p];
                    }
                }
            }
        }

        if (best === -1) {
            for (let p = 0; p < numPoints; p++) {
                if (!visited[p]) {
                    const dx = ptsX[p] - px;
                    const dy = ptsY[p] - py;
                    const d2 = dx * dx + dy * dy;
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        best = p;
                    }
                }
            }
        }

        tour[step] = best;
        visited[best] = 1;
        curr = best;
    }

    const windowSize = 60;
    const dist = (u, v) => Math.hypot(ptsX[u] - ptsX[v], ptsY[u] - ptsY[v]);

    for (let pass = 0; pass < 2; pass++) {
        let improved = false;
        for (let i = 0; i < numPoints; i++) {
            const a = tour[i];
            const iNext = i + 1 < numPoints ? i + 1 : 0;
            let b = tour[iNext];
            let dab = dist(a, b);
            const jMax = Math.min(numPoints - 1, i + windowSize);
            for (let j = i + 2; j <= jMax; j++) {
                const jNext = j + 1 < numPoints ? j + 1 : 0;
                if (jNext === i) continue;
                const c = tour[j];
                const d = tour[jNext];
                if (dist(a, c) + dist(b, d) + 1e-5 < dab + dist(c, d)) {
                    let l = i + 1;
                    let r = j;
                    while (l < r) {
                        const tmp = tour[l];
                        tour[l] = tour[r];
                        tour[r] = tmp;
                        l++;
                        r--;
                    }
                    b = tour[iNext];
                    dab = dist(a, b);
                    improved = true;
                }
            }
        }
        if (!improved) break;
    }

    const orderedLoop = new Array(numPoints);
    for (let i = 0; i < numPoints; i++) {
        const idx = tour[i];
        orderedLoop[i] = { x: ptsX[idx], y: ptsY[idx] };
    }
    return { loop: orderedLoop, refData };
}

function repaintTraceToCurrentStep() {
    if (mode !== "FOURIER" || tipX.length === 0) return;
    clearTraceGraphics();
    const { centerX, centerY } = getLayout();
    const tCtx = tracePg.drawingContext;
    const limit = isCompleted ? tipX.length : curIdx;
    for (let i = 1; i < limit; i++) {
        drawPhotoSegment(tCtx, tipX[i - 1], tipY[i - 1], tipX[i], tipY[i], centerX, centerY, 1.0);
    }
    if (isCompleted && tipX.length > 1) {
        drawPhotoSegment(tCtx, tipX[tipX.length - 1], tipY[tipX.length - 1], tipX[0], tipY[0], centerX, centerY, 1.0);
    }
}

function toggleRenderStyle() {
    renderStyle = renderStyle === "PHOTO" ? "GOLD" : "PHOTO";
    const btn = document.getElementById("btnStyle");
    btn.innerText = renderStyle === "PHOTO" ? "Style: True Photo Color" : "Style: Classic Gold Stipple";
    if (btn) btn.blur();
    repaintTraceToCurrentStep();
}

function enableDrawMode() {
    mode = "DRAW";
    userDrawing = [];
    activeRef = null;
    isPaused = false;
    isCompleted = false;
    lastProgressPct = -1;
    clearTraceGraphics();
    updatePlaybackUI();
    updateProgressUI(0);
    document.getElementById("status").innerText =
        "Click and drag anywhere on the canvas to draw your own closed curve.";
}

function isPointerOverUI() {
    const ui = document.getElementById("ui");
    if (!ui) return false;
    const r = ui.getBoundingClientRect();
    return mouseX >= r.left - 4 && mouseX <= r.right + 4 && mouseY >= r.top - 4 && mouseY <= r.bottom + 4;
}

function mousePressed() {
    if (mode === "DRAW" && !isPointerOverUI()) {
        userDrawing = [];
    }
}

function mouseDragged() {
    if (mode === "DRAW" && !isPointerOverUI()) {
        const { centerX, centerY } = getLayout();
        userDrawing.push({ x: mouseX - centerX, y: mouseY - centerY });
    }
}

function mouseReleased() {
    if (mode === "DRAW" && userDrawing.length > 10) {
        activeRef = null;
        const targetN = parseInt(document.getElementById("resolutionSelect").value, 10) || 16384;
        runSourceAtResolution(
            { type: "DRAW", pts: [...userDrawing], label: "Tracing custom drawing" },
            targetN,
            targetN,
            true
        );
    }
}

function setup() {
    createCanvas(windowWidth, windowHeight);
    initTraceGraphics();

    const resSelect = document.getElementById("resolutionSelect");
    const circlesSlider = document.getElementById("circlesSlider");
    const speedSlider = document.getElementById("speedSlider");
    const thicknessSlider = document.getElementById("thicknessSlider");
    const autoPauseToggle = document.getElementById("autoPauseToggle");
    const showEpicyclesToggle = document.getElementById("showEpicyclesToggle");

    resSelect.value = "16384";
    circlesSlider.max = 16384;
    circlesSlider.value = 16384;
    document.getElementById("circleCount").innerText = "16384";
    speedSlider.value = 80;
    document.getElementById("speedValue").innerText = "80";
    thicknessSlider.value = strokeThickness.toFixed(1);
    document.getElementById("thicknessValue").innerText = strokeThickness.toFixed(1);

    autoPauseOnFinish = autoPauseToggle.checked;
    showEpicycles = showEpicyclesToggle.checked;

    autoPauseToggle.addEventListener("change", (e) => {
        autoPauseOnFinish = e.target.checked;
    });

    showEpicyclesToggle.addEventListener("change", (e) => {
        showEpicycles = e.target.checked;
    });

    resSelect.addEventListener("change", (e) => {
        const targetN = parseInt(e.target.value, 10) || 16384;
        if (activeSource) {
            runSourceAtResolution(activeSource, targetN, targetN, true);
        }
    });

    circlesSlider.addEventListener("input", (e) => {
        const val = parseInt(e.target.value, 10);
        document.getElementById("circleCount").innerText = val;
        if (fftSize > 0) {
            recomputeTrajectoryIFFT(val, false);
            curIdx = 0;
            isCompleted = false;
            isPaused = false;
            showEpicycles = true;
            lastProgressPct = -1;
            clearTraceGraphics();
            updatePlaybackUI();
            updateProgressUI(0);
        }
    });

    speedSlider.addEventListener("input", (e) => {
        document.getElementById("speedValue").innerText = parseInt(e.target.value, 10);
    });

    thicknessSlider.addEventListener("input", (e) => {
        strokeThickness = parseFloat(e.target.value) || 3.2;
        document.getElementById("thicknessValue").innerText = strokeThickness.toFixed(1);
        repaintTraceToCurrentStep();
    });

    document.getElementById("svgUpload").addEventListener("change", async (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        try {
            const svgText = await file.text();
            const pts = parseSVGToSingleLoop(svgText);
            activeRef = null;
            const targetN = parseInt(resSelect.value, 10) || 16384;
            runSourceAtResolution(
                { type: "LOOP", pts, label: `Tracing ${file.name}` },
                targetN,
                targetN,
                true
            );
        } catch (err) {
            document.getElementById("status").innerText = `SVG upload error: ${err.message}`;
        } finally {
            e.target.value = "";
        }
    });

    document.getElementById("photoUpload").addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        const statusEl = document.getElementById("status");
        const targetN = parseInt(resSelect.value, 10) || 16384;
        statusEl.innerText = `Stippling ${file.name} (${targetN.toLocaleString()} pts)...`;
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
            requestAnimationFrame(() => {
                try {
                    const { loop, refData } = stipplePhotoToSingleLoop(img, targetN);
                    activeRef = refData;
                    runSourceAtResolution(
                        {
                            type: "LOOP",
                            pts: loop,
                            refWidth: refData.width,
                            refHeight: refData.height,
                            label: `Tracing photo: ${file.name}`,
                        },
                        targetN,
                        targetN,
                        true
                    );
                } catch (err) {
                    statusEl.innerText = `Photo stipple error: ${err.message}`;
                } finally {
                    URL.revokeObjectURL(url);
                    e.target.value = "";
                }
            });
        };
        img.onerror = () => {
            URL.revokeObjectURL(url);
            e.target.value = "";
            statusEl.innerText = "Failed to load selected image.";
        };
        img.src = url;
    });

    window.addEventListener("keydown", (e) => {
        const active = document.activeElement;
        const tag = active ? active.tagName : "";
        const isTyping =
            tag === "TEXTAREA" ||
            (tag === "INPUT" && ["text", "search", "email", "number", "password", "url"].includes(active.type));
        if (isTyping) return;

        if (e.code === "Space" || e.key === " ") {
            e.preventDefault();
            togglePause();
        } else if (e.key === "r" || e.key === "R") {
            e.preventDefault();
            restartLoop();
        }
    });

    loadPortraitSVG();
}

function windowResized() {
    resizeCanvas(windowWidth, windowHeight);
    initTraceGraphics();
    if (mode === "FOURIER" && activeSource) {
        const prevVal = parseInt(document.getElementById("circlesSlider").value, 10);
        runSourceAtResolution(activeSource, fftSize || 16384, prevVal, false);
    }
}

/**
 * Draw one shaded micro-segment with ROUND caps/joins and thickness driven by
 * the Stroke Fill / Thickness slider + local pixel darkness.
 */
function drawPhotoSegment(ctx, x1, y1, x2, y2, originX, originY, scale) {
    let strokeStyle = "#facc15";
    let lineWidth = strokeThickness * (scale > 1 ? 1.5 : 1.0);

    if (activeRef) {
        const mx = (x1 + x2) * 0.5;
        const my = (y1 + y2) * 0.5;
        const ix = Math.max(0, Math.min(activeRef.width - 1, Math.round(mx / layoutScale + refCenterX)));
        const iy = Math.max(0, Math.min(activeRef.height - 1, Math.round(my / layoutScale + refCenterY)));
        const off = (iy * activeRef.width + ix) * 4;
        const r = activeRef.rgba[off];
        const g = activeRef.rgba[off + 1];
        const b = activeRef.rgba[off + 2];

        const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
        const darkness = 1.0 - lum;

        if (renderStyle === "PHOTO") {
            const liftR = Math.min(255, Math.round(r * 1.03 + 10));
            const liftG = Math.min(255, Math.round(g * 1.03 + 10));
            const liftB = Math.min(255, Math.round(b * 1.03 + 12));
            strokeStyle = `rgb(${liftR},${liftG},${liftB})`;
            lineWidth = strokeThickness * (1.05 + 0.25 * darkness) * (scale > 1 ? 1.45 : 1.0);
        } else {
            const alpha = (0.18 + 0.82 * Math.pow(darkness, 0.82)).toFixed(3);
            strokeStyle = `rgba(250,204,21,${alpha})`;
            lineWidth = strokeThickness * (0.60 + 0.65 * darkness) * (scale > 1 ? 1.45 : 1.0);
        }
    }

    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(originX + x1 * scale, originY + y1 * scale);
    ctx.lineTo(originX + x2 * scale, originY + y2 * scale);
    ctx.stroke();
}

function drawArrowhead(ctx, x1, y1, x2, y2, size) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 1e-4) return;
    const ux = dx / len;
    const uy = dy / len;
    const px = -uy;
    const py = ux;
    const bx = x2 - ux * size;
    const by = y2 - uy * size;
    const halfW = size * 0.45;

    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(bx + px * halfW, by + py * halfW);
    ctx.lineTo(bx - px * halfW, by - py * halfW);
    ctx.closePath();
    ctx.fill();
}

function drawEpicyclesBatch(ctx, segCount, originX, originY, scale, minR, arrowThresh, clipBounds = null) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    let drawnCircles = 0;
    const maxCirclesToDraw = 450;
    for (let i = 0; i < segCount && drawnCircles < maxCirclesToDraw; i++) {
        const r = segAmp[i] * scale;
        if (r > minR && r < 4000) {
            const cx = originX + segX1[i] * scale;
            const cy = originY + segY1[i] * scale;
            if (clipBounds) {
                if (cx + r < clipBounds.x0 || cx - r > clipBounds.x1 || cy + r < clipBounds.y0 || cy - r > clipBounds.y1) {
                    continue;
                }
            }
            ctx.moveTo(cx + r, cy);
            ctx.arc(cx, cy, r, 0, TWO_PI);
            drawnCircles++;
        }
    }
    ctx.stroke();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let i = 0; i < segCount; i++) {
        const r = segAmp[i] * scale;
        if (r > minR) {
            const x1 = originX + segX1[i] * scale;
            const y1 = originY + segY1[i] * scale;
            const x2 = originX + segX2[i] * scale;
            const y2 = originY + segY2[i] * scale;
            if (clipBounds) {
                if (Math.max(x1, x2) < clipBounds.x0 || Math.min(x1, x2) > clipBounds.x1 ||
                    Math.max(y1, y2) < clipBounds.y0 || Math.min(y1, y2) > clipBounds.y1) {
                    continue;
                }
            }
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
        }
    }
    ctx.stroke();

    ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
    for (let i = 0; i < segCount; i++) {
        const r = segAmp[i] * scale;
        if (r > arrowThresh) {
            const x2 = originX + segX2[i] * scale;
            const y2 = originY + segY2[i] * scale;
            if (clipBounds) {
                if (x2 < clipBounds.x0 || x2 > clipBounds.x1 || y2 < clipBounds.y0 || y2 > clipBounds.y1) {
                    continue;
                }
            }
            drawArrowhead(
                ctx,
                originX + segX1[i] * scale,
                originY + segY1[i] * scale,
                x2,
                y2,
                scale > 1 ? 7 : 6.5
            );
        }
    }
}

function drawZoomInset(ctx, layout, segCount, tipCurX, tipCurY) {
    const { boxX, boxY, boxW, boxH } = layout;
    const boxCenterX = boxX + boxW / 2;
    const boxCenterY = boxY + boxH / 2;

    ctx.save();
    ctx.beginPath();
    ctx.rect(boxX, boxY, boxW, boxH);
    ctx.clip();

    ctx.fillStyle = "#080a12";
    ctx.fillRect(boxX, boxY, boxW, boxH);

    // Subtle crosshair
    ctx.strokeStyle = "rgba(51, 65, 85, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(boxCenterX, boxY);
    ctx.lineTo(boxCenterX, boxY + boxH);
    ctx.moveTo(boxX, boxCenterY);
    ctx.lineTo(boxX + boxW, boxCenterY);
    ctx.stroke();

    const originX = boxCenterX - tipCurX * ZOOM_FACTOR;
    const originY = boxCenterY - tipCurY * ZOOM_FACTOR;

    // Frustum-culled photo-shaded trace segments up to curIdx inside the 6x zoom box
    const halfW = (boxW / ZOOM_FACTOR) * 0.65;
    const halfH = (boxH / ZOOM_FACTOR) * 0.65;
    const drawLimit = isCompleted ? tipX.length - 1 : curIdx;
    for (let i = 1; i <= drawLimit; i++) {
        const x0 = tipX[i - 1];
        const y0 = tipY[i - 1];
        const x1 = tipX[i];
        const y1 = tipY[i];
        if (
            (Math.abs(x0 - tipCurX) <= halfW && Math.abs(y0 - tipCurY) <= halfH) ||
            (Math.abs(x1 - tipCurX) <= halfW && Math.abs(y1 - tipCurY) <= halfH)
        ) {
            drawPhotoSegment(ctx, x0, y0, x1, y1, originX, originY, ZOOM_FACTOR);
        }
    }

    drawEpicyclesBatch(ctx, segCount, originX, originY, ZOOM_FACTOR, 0.15, 14, {
        x0: boxX,
        y0: boxY,
        x1: boxX + boxW,
        y1: boxY + boxH,
    });

    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(boxCenterX, boxCenterY, 2.6, 0, TWO_PI);
    ctx.fill();

    ctx.restore();

    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(boxX, boxY, boxW, boxH);

    ctx.fillStyle = "#60a5fa";
    ctx.font = "bold 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`${ZOOM_FACTOR}x ZOOM`, boxX + 8, boxY + 7);
}

function draw() {
    const ctx = drawingContext;
    ctx.fillStyle = "#050508";
    ctx.fillRect(0, 0, width, height);

    const layout = getLayout();
    const { centerX, centerY, boxW, boxH } = layout;

    if (mode === "DRAW") {
        if (userDrawing.length > 1) {
            ctx.strokeStyle = "#facc15";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(centerX + userDrawing[0].x, centerY + userDrawing[0].y);
            for (let i = 1; i < userDrawing.length; i++) {
                ctx.lineTo(centerX + userDrawing[i].x, centerY + userDrawing[i].y);
            }
            ctx.stroke();
        }
        return;
    }

    const N = fftSize;
    if (N === 0 || tipX.length === 0) return;

    const sliderVal = parseInt(document.getElementById("circlesSlider").value, 10) || N;
    const M = Math.min(sliderVal, N);
    const speed = parseInt(document.getElementById("speedSlider").value, 10) || 80;

    // 1. Advance and stamp `speed` precomputed IFFT segments onto tracePg when not paused
    if (!isPaused && !isCompleted) {
        const tCtx = tracePg.drawingContext;
        for (let s = 0; s < speed; s++) {
            const nextIdx = curIdx + 1;
            if (nextIdx >= N) {
                drawPhotoSegment(tCtx, tipX[curIdx], tipY[curIdx], tipX[0], tipY[0], centerX, centerY, 1.0);
                if (autoPauseOnFinish) {
                    curIdx = N - 1;
                    isCompleted = true;
                    isPaused = true;
                    showEpicycles = false;
                    updatePlaybackUI();
                    updateProgressUI(100);
                    break;
                } else {
                    curIdx = 0;
                    clearTraceGraphics();
                }
            } else {
                drawPhotoSegment(tCtx, tipX[curIdx], tipY[curIdx], tipX[nextIdx], tipY[nextIdx], centerX, centerY, 1.0);
                curIdx = nextIdx;
            }
        }
        if (!isCompleted) {
            updateProgressUI(Math.floor((curIdx / N) * 100));
        }
    }

    // 2. Composite persistent offscreen trace buffer onto main canvas
    ctx.drawImage(tracePg.elt, 0, 0, width, height);

    if (!showEpicycles) {
        return;
    }

    // 3. Evaluate and draw live spinning epicycles ONCE per frame at curIdx
    const evalIdx = isCompleted ? 0 : curIdx;
    const time = (evalIdx / N) * TWO_PI;
    let rx = 0;
    let ry = 0;
    let activeCount = 0;
    const maxLiveEval = Math.min(M, 900);

    for (let i = 0; i < maxLiveEval; i++) {
        const a = sortedAmp[i];
        if (a * ZOOM_FACTOR <= 0.15) break;
        const ang = sortedFreq[i] * time + sortedPhase[i];
        const nx = rx + a * Math.cos(ang);
        const ny = ry + a * Math.sin(ang);
        segX1[activeCount] = rx;
        segY1[activeCount] = ry;
        segX2[activeCount] = nx;
        segY2[activeCount] = ny;
        segAmp[activeCount] = a;
        rx = nx;
        ry = ny;
        activeCount++;
    }

    const curTipX = tipX[evalIdx];
    const curTipY = tipY[evalIdx];
    if (activeCount > 0) {
        const remAmp = Math.hypot(curTipX - rx, curTipY - ry);
        if (remAmp > 0.05) {
            segX1[activeCount] = rx;
            segY1[activeCount] = ry;
            segX2[activeCount] = curTipX;
            segY2[activeCount] = curTipY;
            segAmp[activeCount] = remAmp;
            activeCount++;
        }
    }

    drawEpicyclesBatch(ctx, activeCount, centerX, centerY, 1.0, 0.35, 12);

    // Blue tracking rectangle following the drawing tip on the main portrait
    const tw = boxW / ZOOM_FACTOR;
    const th = boxH / ZOOM_FACTOR;
    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(centerX + curTipX - tw / 2, centerY + curTipY - th / 2, tw, th);

    // 4. Top-left 6x Picture-in-Picture Zoom Inset Box
    drawZoomInset(ctx, layout, activeCount, curTipX, curTipY);
}
