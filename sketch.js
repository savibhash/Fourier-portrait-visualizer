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
let activeSource = null;      // { type: "JSON"|"LOOP"|"DRAW", ... }
let activeRef = null;         // { width, height, rgba: Uint8ClampedArray }
let precomputedColors = null; // Uint8Array [r0,g0,b0,...] for 16384 points from portrait_data.json
let layoutScale = 1.0;
let refCenterX = 0;
let refCenterY = 0;

let mode = "FOURIER";         // "DRAW" or "FOURIER"
let renderStyle = "PHOTO";    // "PHOTO" or "GOLD"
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
 * Load precomputed, amplitude-sorted FFT coefficients directly from portrait_data.json
 * without running a startup FFT.
 */
function loadPrecomputedFFT(fftBlock, targetSpan) {
    const N = fftBlock.n;
    const f = fftBlock.f;
    const a = fftBlock.a;
    const p = fftBlock.p;
    const count = f.length;

    fftSize = N;
    rawRe = new Float64Array(N);
    rawIm = new Float64Array(N);
    ifftRe = new Float64Array(N);
    ifftIm = new Float64Array(N);

    sortedBin = new Int32Array(count);
    sortedFreq = new Float64Array(count);
    sortedAmp = new Float64Array(count);
    sortedPhase = new Float64Array(count);

    for (let i = 0; i < count; i++) {
        const freq = f[i];
        const amp = a[i] * targetSpan;
        const phase = p[i];
        const bin = freq >= 0 ? freq : N + freq;

        rawRe[bin] = amp * Math.cos(phase);
        rawIm[bin] = amp * Math.sin(phase);

        sortedBin[i] = bin;
        sortedFreq[i] = freq;
        sortedAmp[i] = amp;
        sortedPhase[i] = phase;
    }
}

/**
 * Keep only the top M highest-amplitude Fourier coefficients and run ONE Radix-2 IFFT
 * (~2ms) to precompute the exact (tipX[n], tipY[n]) trajectory for all N steps.
 */
function recomputeTrajectoryIFFT(numCircles, autoAdjustThickness = false) {
    const N = fftSize;
    if (N === 0) return;
    const avail = sortedBin.length;
    const M = Math.max(1, Math.min(numCircles, avail));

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
    const boxX = 18;
    const boxY = 76;
    const boxW = constrain(width * 0.22, 210, 310);
    const boxH = constrain(height * 0.25, 148, 210);
    const wide = width > 960;
    const leftPad = wide ? boxX + boxW + 24 : 20;
    const rightPad = wide ? width - 340 : width - 20;
    const centerX = (leftPad + rightPad) * 0.5;
    const centerY = height * 0.485;
    const targetSpan = wide
        ? Math.min((height - 178) * 0.90, Math.max(260, (rightPad - leftPad) * 0.88))
        : Math.min((height - 200) * 0.72, width * 0.78);
    return { boxX, boxY, boxW, boxH, centerX, centerY, targetSpan };
}

/**
 * Resample a closed polyline by arc length using a cumulative arc-length table
 * and binary search (O(N log V)).
 */
function resampleClosedLoop(points, targetCount) {
    const M = points.length;
    if (M === 0) return [];
    if (M === 1) return Array.from({ length: targetCount }, () => ({ x: points[0].x, y: points[0].y }));

    const cum = new Float64Array(M + 1);
    for (let i = 0; i < M; i++) {
        const p0 = points[i];
        const p1 = points[i + 1 < M ? i + 1 : 0];
        cum[i + 1] = cum[i] + Math.hypot(p1.x - p0.x, p1.y - p0.y);
    }
    const total = cum[M] || 1;
    const out = new Array(targetCount);

    for (let k = 0; k < targetCount; k++) {
        const target = (k / targetCount) * total;
        let lo = 0;
        let hi = M - 1;
        while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (cum[mid] <= target) lo = mid;
            else hi = mid - 1;
        }
        const segLen = cum[lo + 1] - cum[lo];
        const t = segLen > 1e-6 ? (target - cum[lo]) / segLen : 0;
        const p0 = points[lo];
        const p1 = points[lo + 1 < M ? lo + 1 : 0];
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

/**
 * Pure-JS SVG Path/Shape Parser (eliminates slow DOM getPointAtLength() calls):
 * Supports M/L/H/V/C/S/Q/T/A/Z path commands plus polyline, polygon, line, rect, circle, ellipse.
 */
function flattenSVGPathD(dStr) {
    const tokens = dStr.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g);
    if (!tokens) return [];

    const subpaths = [];
    let curSub = [];
    let idx = 0;
    let cmd = "";
    let cx = 0, cy = 0;
    let sx = 0, sy = 0;
    let prevCtrlX = 0, prevCtrlY = 0;
    let prevCmd = "";

    const isCmd = (t) => /^[a-zA-Z]$/.test(t);
    const nextNum = () => parseFloat(tokens[idx++]);
    const nextFlag = () => {
        const tok = tokens[idx];
        if (tok && tok.length > 1 && (tok[0] === "0" || tok[0] === "1")) {
            const val = parseInt(tok[0], 10);
            tokens[idx] = tok.slice(1);
            return val;
        }
        idx++;
        return parseInt(tok, 10);
    };

    const pushPt = (x, y) => {
        if (curSub.length === 0 || Math.hypot(x - curSub[curSub.length - 1].x, y - curSub[curSub.length - 1].y) > 1e-4) {
            curSub.push({ x, y });
        }
    };

    const addCubic = (x0, y0, x1, y1, x2, y2, x3, y3) => {
        const polyLen =
            Math.hypot(x1 - x0, y1 - y0) +
            Math.hypot(x2 - x1, y2 - y1) +
            Math.hypot(x3 - x2, y3 - y2);
        const steps = Math.max(4, Math.min(24, Math.ceil(polyLen / 6)));
        for (let s = 1; s <= steps; s++) {
            const t = s / steps;
            const mt = 1 - t;
            const x = mt * mt * mt * x0 + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x3;
            const y = mt * mt * mt * y0 + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y3;
            pushPt(x, y);
        }
    };

    const addQuad = (x0, y0, x1, y1, x2, y2) => {
        const polyLen = Math.hypot(x1 - x0, y1 - y0) + Math.hypot(x2 - x1, y2 - y1);
        const steps = Math.max(4, Math.min(20, Math.ceil(polyLen / 6)));
        for (let s = 1; s <= steps; s++) {
            const t = s / steps;
            const mt = 1 - t;
            const x = mt * mt * x0 + 2 * mt * t * x1 + t * t * x2;
            const y = mt * mt * y0 + 2 * mt * t * y1 + t * t * y2;
            pushPt(x, y);
        }
    };

    const addArc = (x0, y0, rxIn, ryIn, phiDeg, largeArc, sweep, x, y) => {
        if (x0 === x && y0 === y) return;
        let rx = Math.abs(rxIn);
        let ry = Math.abs(ryIn);
        if (rx < 1e-6 || ry < 1e-6) {
            pushPt(x, y);
            return;
        }
        const phi = (phiDeg * Math.PI) / 180;
        const cosPhi = Math.cos(phi);
        const sinPhi = Math.sin(phi);
        const dx2 = (x0 - x) * 0.5;
        const dy2 = (y0 - y) * 0.5;
        const x1p = cosPhi * dx2 + sinPhi * dy2;
        const y1p = -sinPhi * dx2 + cosPhi * dy2;

        let rx2 = rx * rx;
        let ry2 = ry * ry;
        const x1p2 = x1p * x1p;
        const y1p2 = y1p * y1p;
        const lam = x1p2 / rx2 + y1p2 / ry2;
        if (lam > 1) {
            const s = Math.sqrt(lam);
            rx *= s;
            ry *= s;
            rx2 = rx * rx;
            ry2 = ry * ry;
        }

        const num = Math.max(0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
        const den = rx2 * y1p2 + ry2 * x1p2;
        const coef = (largeArc === sweep ? -1 : 1) * Math.sqrt(den > 1e-12 ? num / den : 0);
        const cxp = coef * ((rx * y1p) / ry);
        const cyp = coef * (-(ry * x1p) / rx);

        const acx = cosPhi * cxp - sinPhi * cyp + (x0 + x) * 0.5;
        const acy = sinPhi * cxp + cosPhi * cyp + (y0 + y) * 0.5;

        const vecAng = (ux, uy, vx, vy) => {
            const dot = ux * vx + uy * vy;
            const len = Math.hypot(ux, uy) * Math.hypot(vx, vy);
            let a = Math.acos(Math.max(-1, Math.min(1, dot / (len || 1))));
            if (ux * vy - uy * vx < 0) a = -a;
            return a;
        };

        const theta1 = vecAng(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry);
        let dTheta = vecAng((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry);
        if (!sweep && dTheta > 0) dTheta -= TWO_PI;
        if (sweep && dTheta < 0) dTheta += TWO_PI;

        const steps = Math.max(4, Math.min(48, Math.ceil(Math.abs(dTheta) / 0.18)));
        for (let s = 1; s <= steps; s++) {
            const th = theta1 + (dTheta * s) / steps;
            const px = rx * Math.cos(th);
            const py = ry * Math.sin(th);
            pushPt(acx + cosPhi * px - sinPhi * py, acy + sinPhi * px + cosPhi * py);
        }
    };

    while (idx < tokens.length) {
        if (isCmd(tokens[idx])) {
            cmd = tokens[idx++];
            if (cmd === "Z" || cmd === "z") {
                if (curSub.length > 0) {
                    pushPt(sx, sy);
                    subpaths.push(curSub);
                    curSub = [];
                }
                cx = sx;
                cy = sy;
                prevCmd = cmd;
                continue;
            }
        } else {
            if (cmd === "M") cmd = "L";
            else if (cmd === "m") cmd = "l";
        }

        const rel = cmd === cmd.toLowerCase();
        const uCmd = cmd.toUpperCase();

        if (uCmd === "M") {
            if (curSub.length > 1) subpaths.push(curSub);
            curSub = [];
            cx = (rel ? cx : 0) + nextNum();
            cy = (rel ? cy : 0) + nextNum();
            sx = cx;
            sy = cy;
            pushPt(cx, cy);
        } else if (uCmd === "L") {
            cx = (rel ? cx : 0) + nextNum();
            cy = (rel ? cy : 0) + nextNum();
            pushPt(cx, cy);
        } else if (uCmd === "H") {
            cx = (rel ? cx : 0) + nextNum();
            pushPt(cx, cy);
        } else if (uCmd === "V") {
            cy = (rel ? cy : 0) + nextNum();
            pushPt(cx, cy);
        } else if (uCmd === "C") {
            const x1 = (rel ? cx : 0) + nextNum();
            const y1 = (rel ? cy : 0) + nextNum();
            const x2 = (rel ? cx : 0) + nextNum();
            const y2 = (rel ? cy : 0) + nextNum();
            const x = (rel ? cx : 0) + nextNum();
            const y = (rel ? cy : 0) + nextNum();
            addCubic(cx, cy, x1, y1, x2, y2, x, y);
            prevCtrlX = x2;
            prevCtrlY = y2;
            cx = x;
            cy = y;
        } else if (uCmd === "S") {
            const x1 = (prevCmd === "C" || prevCmd === "c" || prevCmd === "S" || prevCmd === "s")
                ? 2 * cx - prevCtrlX : cx;
            const y1 = (prevCmd === "C" || prevCmd === "c" || prevCmd === "S" || prevCmd === "s")
                ? 2 * cy - prevCtrlY : cy;
            const x2 = (rel ? cx : 0) + nextNum();
            const y2 = (rel ? cy : 0) + nextNum();
            const x = (rel ? cx : 0) + nextNum();
            const y = (rel ? cy : 0) + nextNum();
            addCubic(cx, cy, x1, y1, x2, y2, x, y);
            prevCtrlX = x2;
            prevCtrlY = y2;
            cx = x;
            cy = y;
        } else if (uCmd === "Q") {
            const x1 = (rel ? cx : 0) + nextNum();
            const y1 = (rel ? cy : 0) + nextNum();
            const x = (rel ? cx : 0) + nextNum();
            const y = (rel ? cy : 0) + nextNum();
            addQuad(cx, cy, x1, y1, x, y);
            prevCtrlX = x1;
            prevCtrlY = y1;
            cx = x;
            cy = y;
        } else if (uCmd === "T") {
            const x1 = (prevCmd === "Q" || prevCmd === "q" || prevCmd === "T" || prevCmd === "t")
                ? 2 * cx - prevCtrlX : cx;
            const y1 = (prevCmd === "Q" || prevCmd === "q" || prevCmd === "T" || prevCmd === "t")
                ? 2 * cy - prevCtrlY : cy;
            const x = (rel ? cx : 0) + nextNum();
            const y = (rel ? cy : 0) + nextNum();
            addQuad(cx, cy, x1, y1, x, y);
            prevCtrlX = x1;
            prevCtrlY = y1;
            cx = x;
            cy = y;
        } else if (uCmd === "A") {
            const rx = nextNum();
            const ry = nextNum();
            const rot = nextNum();
            const largeArc = nextFlag();
            const sweep = nextFlag();
            const x = (rel ? cx : 0) + nextNum();
            const y = (rel ? cy : 0) + nextNum();
            addArc(cx, cy, rx, ry, rot, largeArc, sweep, x, y);
            cx = x;
            cy = y;
        } else {
            idx++;
        }
        prevCmd = cmd;
    }

    if (curSub.length > 1) subpaths.push(curSub);
    return subpaths;
}

function polylineLength(pts) {
    let len = 0;
    for (let i = 1; i < pts.length; i++) {
        len += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    }
    return len;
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

    const candidates = [];
    const addPoly = (pts) => {
        if (pts.length >= 2) {
            const len = polylineLength(pts);
            if (len > 0.5) candidates.push({ pts, len });
        }
    };

    svgRoot.querySelectorAll("path").forEach((el) => {
        const d = el.getAttribute("d") || "";
        for (const sub of flattenSVGPathD(d)) addPoly(sub);
    });

    svgRoot.querySelectorAll("polyline, polygon").forEach((el) => {
        const nums = (el.getAttribute("points") || "").match(/[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g);
        if (!nums || nums.length < 4) return;
        const pts = [];
        for (let i = 0; i + 1 < nums.length; i += 2) {
            pts.push({ x: parseFloat(nums[i]), y: parseFloat(nums[i + 1]) });
        }
        if (el.tagName.toLowerCase() === "polygon" && pts.length > 2) {
            pts.push({ x: pts[0].x, y: pts[0].y });
        }
        addPoly(pts);
    });

    svgRoot.querySelectorAll("line").forEach((el) => {
        addPoly([
            { x: parseFloat(el.getAttribute("x1") || "0"), y: parseFloat(el.getAttribute("y1") || "0") },
            { x: parseFloat(el.getAttribute("x2") || "0"), y: parseFloat(el.getAttribute("y2") || "0") },
        ]);
    });

    svgRoot.querySelectorAll("rect").forEach((el) => {
        const x = parseFloat(el.getAttribute("x") || "0");
        const y = parseFloat(el.getAttribute("y") || "0");
        const w = parseFloat(el.getAttribute("width") || "0");
        const h = parseFloat(el.getAttribute("height") || "0");
        if (w > 0 && h > 0) {
            addPoly([{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }, { x, y }]);
        }
    });

    svgRoot.querySelectorAll("circle, ellipse").forEach((el) => {
        const cx = parseFloat(el.getAttribute("cx") || "0");
        const cy = parseFloat(el.getAttribute("cy") || "0");
        const rx = parseFloat(el.getAttribute("rx") || el.getAttribute("r") || "0");
        const ry = parseFloat(el.getAttribute("ry") || el.getAttribute("r") || "0");
        if (rx > 0 && ry > 0) {
            const pts = [];
            for (let i = 0; i <= 64; i++) {
                const a = (i / 64) * TWO_PI;
                pts.push({ x: cx + rx * Math.cos(a), y: cy + ry * Math.sin(a) });
            }
            addPoly(pts);
        }
    });

    if (candidates.length === 0) {
        throw new Error("No drawable SVG paths found.");
    }

    const best = candidates.reduce((a, b) => (a.len > b.len ? a : b));
    return best.pts;
}

/* ==================== Studio UI Helpers ==================== */

function showToast(message) {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.innerText = message;
    container.appendChild(toast);

    requestAnimationFrame(() => toast.classList.add("show"));
    setTimeout(() => {
        toast.classList.remove("show");
        setTimeout(() => toast.remove(), 220);
    }, 2300);
}

function setActiveSourceTab(tabId) {
    ["srcPortrait", "srcPhoto", "srcSVG", "srcDraw"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.classList.toggle("active", id === tabId);
    });
}

function syncHarmonicChips(M) {
    document.querySelectorAll("[data-harmonic]").forEach((btn) => {
        const val = btn.getAttribute("data-harmonic");
        const active = (val === "MAX" && M === fftSize) || parseInt(val, 10) === M;
        btn.classList.toggle("active", active);
    });
}

function syncSpeedChips(speedVal) {
    document.querySelectorAll("[data-speed]").forEach((btn) => {
        const val = parseInt(btn.getAttribute("data-speed"), 10);
        btn.classList.toggle("active", val === speedVal);
    });
}

function updateTelemetryUI() {
    const slider = document.getElementById("circlesSlider");
    const M = slider ? parseInt(slider.value, 10) : fftSize;
    const telEl = document.getElementById("telemetryText");
    if (telEl && fftSize > 0) {
        telEl.innerText = `${M.toLocaleString()} / ${fftSize.toLocaleString()}`;
    }
    syncHarmonicChips(M);
}

function updatePlaybackUI() {
    const btn = document.getElementById("btnPause");
    const pauseIcon = document.getElementById("pauseIcon");
    const playIcon = document.getElementById("playIcon");
    if (btn && pauseIcon && playIcon) {
        btn.classList.toggle("paused", isPaused);
        pauseIcon.style.display = isPaused ? "none" : "block";
        playIcon.style.display = isPaused ? "block" : "none";
    }
    const epBtn = document.getElementById("btnEpicycles");
    if (epBtn) epBtn.classList.toggle("active", showEpicycles);
    const apBtn = document.getElementById("btnAutoPause");
    if (apBtn) apBtn.classList.toggle("active", autoPauseOnFinish);
}

function updateProgressUI(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    if (clamped !== lastProgressPct) {
        lastProgressPct = clamped;
        const textEl = document.getElementById("progressText");
        const fillEl = document.getElementById("progressFill");
        if (textEl) textEl.innerText = `${clamped}%`;
        if (fillEl) fillEl.style.width = `${clamped}%`;
    }
}

function toggleZenMode() {
    const btn = document.getElementById("btnZen");
    if (btn) btn.blur();
    document.body.classList.toggle("zen-mode");
}

function toggleInspector() {
    const drawer = document.getElementById("inspectorDrawer");
    const btn = document.getElementById("btnInspector");
    if (!drawer || !btn) return;
    btn.blur();
    const isCollapsed = drawer.classList.toggle("collapsed");
    btn.classList.toggle("active", !isCollapsed);
}

function toggleEpicycles() {
    const btn = document.getElementById("btnEpicycles");
    if (btn) btn.blur();
    showEpicycles = !showEpicycles;
    updatePlaybackUI();
}

function toggleAutoPause() {
    const btn = document.getElementById("btnAutoPause");
    if (btn) btn.blur();
    autoPauseOnFinish = !autoPauseOnFinish;
    updatePlaybackUI();
    showToast(autoPauseOnFinish ? "Auto-Pause on Finish: ON" : "Auto-Pause on Finish: OFF");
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

function applyHarmonicPreset(preset, label) {
    if (fftSize === 0) return;
    const M = preset === "MAX" ? fftSize : Math.min(preset, fftSize);
    const slider = document.getElementById("circlesSlider");
    if (slider) slider.value = M;
    document.getElementById("circleCount").innerText = M.toLocaleString();

    recomputeTrajectoryIFFT(M, false);
    curIdx = 0;
    isCompleted = false;
    isPaused = false;
    showEpicycles = true;
    lastProgressPct = -1;
    clearTraceGraphics();
    updatePlaybackUI();
    updateTelemetryUI();
    updateProgressUI(0);
    showToast(`Harmonics: ${M.toLocaleString()} (${label})`);
}

function applySpeedPreset(speedVal) {
    const slider = document.getElementById("speedSlider");
    if (slider) slider.value = speedVal;
    document.getElementById("speedValue").innerText = speedVal;
    syncSpeedChips(speedVal);
    showToast(`Trace speed: ${speedVal}x`);
}

function downloadSnapshot() {
    const btn = document.getElementById("btnDownload");
    if (btn) btn.blur();

    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = width;
    exportCanvas.height = height;
    const eCtx = exportCanvas.getContext("2d");
    eCtx.fillStyle = "#06080d";
    eCtx.fillRect(0, 0, width, height);

    if (showEpicycles) {
        eCtx.drawImage(drawingContext.canvas, 0, 0, width, height);
    } else if (tracePg) {
        eCtx.drawImage(tracePg.elt, 0, 0, width, height);
    }

    const link = document.createElement("a");
    link.download = "fourier-portrait.png";
    link.href = exportCanvas.toDataURL("image/png");
    link.click();
    showToast("Saved snapshot: fourier-portrait.png");
}

function runSourceAtResolution(source, targetN, circleTarget = null, autoThickness = true) {
    activeSource = source;

    if (source.type === "JSON") {
        const data = source.data;
        const { targetSpan } = getLayout();
        precomputedColors = source.colors;

        if (targetN === 16384 && data.fft16) {
            loadPrecomputedFFT(data.fft16, targetSpan);
        } else if (targetN === 8192 && data.fft8) {
            loadPrecomputedFFT(data.fft8, targetSpan);
        } else {
            loadPrecomputedFFT(data.fft16, targetSpan);
            recomputeTrajectoryIFFT(data.fft16.n, false);
            const pts16 = new Array(data.fft16.n);
            for (let i = 0; i < data.fft16.n; i++) {
                pts16[i] = { x: tipX[i], y: tipY[i] };
            }
            const resampled = resampleClosedLoop(pts16, targetN);
            computeFFT(resampled);
        }
    } else {
        precomputedColors = null;
        const resampled = resampleClosedLoop(source.pts, targetN);
        const points = source.type === "DRAW"
            ? resampled
            : normalizeLoopToLayout(resampled, source.refWidth || null, source.refHeight || null);
        computeFFT(points);
    }

    const slider = document.getElementById("circlesSlider");
    slider.max = targetN;
    const M = circleTarget !== null ? Math.min(circleTarget, targetN) : targetN;
    slider.value = M;
    document.getElementById("circleCount").innerText = M.toLocaleString();

    recomputeTrajectoryIFFT(M, autoThickness);
    curIdx = 0;
    isPaused = false;
    isCompleted = false;
    showEpicycles = true;
    lastProgressPct = -1;
    mode = "FOURIER";
    clearTraceGraphics();
    updatePlaybackUI();
    updateTelemetryUI();
    updateProgressUI(0);
    document.getElementById("status").innerText = source.label;
}

/**
 * Instant startup loader: fetches precomputed portrait_data.json (< 50ms)
 * and falls back to SVG+PNG parsing only if JSON is missing.
 */
async function loadPortraitSVG() {
    setActiveSourceTab("srcPortrait");
    const statusEl = document.getElementById("status");
    statusEl.innerText = "Loading portrait...";
    const targetN = parseInt(document.getElementById("resolutionSelect").value, 10) || 16384;

    try {
        const jsonRes = await fetch("./portrait_data.json", { cache: "no-store" });
        if (jsonRes.ok) {
            const data = await jsonRes.json();
            const colors = Uint8Array.from(data.rgb);
            activeRef = null;
            runSourceAtResolution(
                { type: "JSON", data, colors, label: "Portrait (Voronoi TSP)" },
                targetN,
                targetN,
                true
            );
            showToast(`Loaded portrait (${targetN.toLocaleString()} harmonics)`);
            return;
        }
    } catch (_) {
        // Fall back to portrait.svg + portrait_ref.png
    }

    try {
        const [svgRes, refImg] = await Promise.all([
            fetch("./portrait.svg", { cache: "no-store" }),
            loadImageElement(`./portrait_ref.png?t=${Date.now()}`).catch(() => null),
        ]);
        if (!svgRes.ok) throw new Error(`HTTP ${svgRes.status}`);
        const svgText = await svgRes.text();
        const pts = parseSVGToSingleLoop(svgText);

        activeRef = refImg ? extractRefImageData(refImg) : null;
        runSourceAtResolution(
            {
                type: "LOOP",
                pts,
                refWidth: activeRef ? activeRef.width : null,
                refHeight: activeRef ? activeRef.height : null,
                label: "Portrait (portrait.svg)",
            },
            targetN,
            targetN,
            true
        );
        showToast(`Loaded portrait.svg (${targetN.toLocaleString()} pts)`);
    } catch (err) {
        statusEl.innerText = `Could not load portrait (${err.message})`;
        showToast("Serve via HTTP or drop a JPG/PNG/SVG file");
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
        drawPhotoSegment(tCtx, tipX[i - 1], tipY[i - 1], tipX[i], tipY[i], centerX, centerY, 1.0, i - 1);
    }
    if (isCompleted && tipX.length > 1) {
        const last = tipX.length - 1;
        drawPhotoSegment(tCtx, tipX[last], tipY[last], tipX[0], tipY[0], centerX, centerY, 1.0, last);
    }
}

function setRenderStyle(style) {
    renderStyle = style;
    const photoBtn = document.getElementById("stylePhotoBtn");
    const goldBtn = document.getElementById("styleGoldBtn");
    if (photoBtn) photoBtn.classList.toggle("active", style === "PHOTO");
    if (goldBtn) {
        goldBtn.classList.toggle("active", style === "GOLD");
        goldBtn.classList.toggle("gold", style === "GOLD");
    }
    repaintTraceToCurrentStep();
}

function enableDrawMode() {
    setActiveSourceTab("srcDraw");
    mode = "DRAW";
    userDrawing = [];
    activeRef = null;
    precomputedColors = null;
    isPaused = false;
    isCompleted = false;
    lastProgressPct = -1;
    clearTraceGraphics();
    updatePlaybackUI();
    updateProgressUI(0);
    document.getElementById("status").innerText = "Freehand mode — drag on the canvas to draw";
    showToast("Click and drag anywhere on the canvas to draw");
}

function isPointerOverUI() {
    const panels = document.querySelectorAll(".hud-panel, #zenExitBtn");
    for (const el of panels) {
        const style = window.getComputedStyle(el);
        if (style.display === "none" || style.visibility === "hidden" || style.pointerEvents === "none") {
            continue;
        }
        const r = el.getBoundingClientRect();
        if (mouseX >= r.left - 4 && mouseX <= r.right + 4 && mouseY >= r.top - 4 && mouseY <= r.bottom + 4) {
            return true;
        }
    }
    return false;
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
        precomputedColors = null;
        const targetN = parseInt(document.getElementById("resolutionSelect").value, 10) || 16384;
        runSourceAtResolution(
            { type: "DRAW", pts: [...userDrawing], label: "Freehand drawing" },
            targetN,
            targetN,
            true
        );
        showToast(`Tracing freehand curve (${targetN.toLocaleString()} pts)`);
    }
}

async function handleImageFile(file) {
    setActiveSourceTab("srcPhoto");
    const statusEl = document.getElementById("status");
    const targetN = parseInt(document.getElementById("resolutionSelect").value, 10) || 16384;
    statusEl.innerText = `Vectorizing ${file.name}...`;
    const url = URL.createObjectURL(file);
    try {
        const img = await loadImageElement(url);
        requestAnimationFrame(() => {
            try {
                const { loop, refData } = stipplePhotoToSingleLoop(img, targetN);
                activeRef = refData;
                precomputedColors = null;
                runSourceAtResolution(
                    {
                        type: "LOOP",
                        pts: loop,
                        refWidth: refData.width,
                        refHeight: refData.height,
                        label: `Photo: ${file.name}`,
                    },
                    targetN,
                    targetN,
                    true
                );
                showToast(`Vectorized ${file.name} (${targetN.toLocaleString()} pts)`);
            } catch (err) {
                statusEl.innerText = `Photo stipple error: ${err.message}`;
                showToast(`Photo error: ${err.message}`);
            } finally {
                URL.revokeObjectURL(url);
            }
        });
    } catch (_) {
        URL.revokeObjectURL(url);
        statusEl.innerText = "Failed to load selected image.";
        showToast("Failed to load image file");
    }
}

async function handleSVGFile(file) {
    setActiveSourceTab("srcSVG");
    try {
        const svgText = await file.text();
        const pts = parseSVGToSingleLoop(svgText);
        activeRef = null;
        precomputedColors = null;
        const targetN = parseInt(document.getElementById("resolutionSelect").value, 10) || 16384;
        runSourceAtResolution(
            { type: "LOOP", pts, label: `SVG: ${file.name}` },
            targetN,
            targetN,
            true
        );
        showToast(`Loaded ${file.name} (${targetN.toLocaleString()} pts)`);
    } catch (err) {
        document.getElementById("status").innerText = `SVG error: ${err.message}`;
        showToast(`SVG error: ${err.message}`);
    }
}

function setupDragAndDrop() {
    const overlay = document.getElementById("dropOverlay");
    let dragDepth = 0;

    window.addEventListener("dragenter", (e) => {
        e.preventDefault();
        dragDepth++;
        if (overlay) overlay.classList.add("active");
    });

    window.addEventListener("dragover", (e) => {
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    });

    window.addEventListener("dragleave", (e) => {
        e.preventDefault();
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0 && overlay) overlay.classList.remove("active");
    });

    window.addEventListener("drop", async (e) => {
        e.preventDefault();
        dragDepth = 0;
        if (overlay) overlay.classList.remove("active");
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (!file) return;

        const name = file.name.toLowerCase();
        if (name.endsWith(".svg") || file.type === "image/svg+xml") {
            await handleSVGFile(file);
        } else if (file.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|gif)$/i.test(name)) {
            await handleImageFile(file);
        } else {
            showToast("Unsupported file — drop a JPG, PNG, or SVG");
        }
    });
}

function setup() {
    createCanvas(windowWidth, windowHeight);
    initTraceGraphics();

    const resSelect = document.getElementById("resolutionSelect");
    const circlesSlider = document.getElementById("circlesSlider");
    const speedSlider = document.getElementById("speedSlider");
    const thicknessSlider = document.getElementById("thicknessSlider");

    resSelect.value = "16384";
    circlesSlider.max = 16384;
    circlesSlider.value = 16384;
    document.getElementById("circleCount").innerText = "16,384";
    speedSlider.value = 80;
    document.getElementById("speedValue").innerText = "80";
    thicknessSlider.value = strokeThickness.toFixed(1);
    document.getElementById("thicknessValue").innerText = strokeThickness.toFixed(1);

    resSelect.addEventListener("change", (e) => {
        const targetN = parseInt(e.target.value, 10) || 16384;
        if (activeSource) {
            runSourceAtResolution(activeSource, targetN, targetN, true);
            showToast(`FFT resolution set to ${targetN.toLocaleString()} pts`);
        }
    });

    circlesSlider.addEventListener("input", (e) => {
        const val = parseInt(e.target.value, 10);
        document.getElementById("circleCount").innerText = val.toLocaleString();
        if (fftSize > 0) {
            recomputeTrajectoryIFFT(val, false);
            curIdx = 0;
            isCompleted = false;
            isPaused = false;
            showEpicycles = true;
            lastProgressPct = -1;
            clearTraceGraphics();
            updatePlaybackUI();
            updateTelemetryUI();
            updateProgressUI(0);
        }
    });

    speedSlider.addEventListener("input", (e) => {
        const val = parseInt(e.target.value, 10);
        document.getElementById("speedValue").innerText = val;
        syncSpeedChips(val);
    });

    thicknessSlider.addEventListener("input", (e) => {
        strokeThickness = parseFloat(e.target.value) || 3.2;
        document.getElementById("thicknessValue").innerText = strokeThickness.toFixed(1);
        repaintTraceToCurrentStep();
    });

    document.getElementById("svgUpload").addEventListener("change", async (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        await handleSVGFile(file);
        e.target.value = "";
    });

    document.getElementById("photoUpload").addEventListener("change", async (e) => {
        const file = e.target.files && e.target.files[0];
        if (!file) return;
        await handleImageFile(file);
        e.target.value = "";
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
        } else if (e.key === "h" || e.key === "H") {
            e.preventDefault();
            toggleZenMode();
        }
    });

    setupDragAndDrop();
    updatePlaybackUI();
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
 * Draw one shaded micro-segment using precomputedColors (from portrait_data.json)
 * or activeRef image data (from uploaded photos / fallback PNG).
 */
function drawPhotoSegment(ctx, x1, y1, x2, y2, originX, originY, scale, stepIdx = -1) {
    let strokeStyle = "#facc15";
    let lineWidth = strokeThickness * (scale > 1 ? 1.5 : 1.0);
    let r = -1, g = 0, b = 0;

    if (precomputedColors && stepIdx >= 0) {
        const colorCount = (precomputedColors.length / 3) | 0;
        const cIdx = Math.floor((stepIdx / fftSize) * colorCount) % colorCount;
        const off = cIdx * 3;
        r = precomputedColors[off];
        g = precomputedColors[off + 1];
        b = precomputedColors[off + 2];
    } else if (activeRef) {
        const mx = (x1 + x2) * 0.5;
        const my = (y1 + y2) * 0.5;
        const ix = Math.max(0, Math.min(activeRef.width - 1, Math.round(mx / layoutScale + refCenterX)));
        const iy = Math.max(0, Math.min(activeRef.height - 1, Math.round(my / layoutScale + refCenterY)));
        const off = (iy * activeRef.width + ix) * 4;
        r = activeRef.rgba[off];
        g = activeRef.rgba[off + 1];
        b = activeRef.rgba[off + 2];
    }

    if (r >= 0) {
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

    ctx.fillStyle = "#080b12";
    ctx.fillRect(boxX, boxY, boxW, boxH);

    ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(boxCenterX, boxY);
    ctx.lineTo(boxCenterX, boxY + boxH);
    ctx.moveTo(boxX, boxCenterY);
    ctx.lineTo(boxX + boxW, boxCenterY);
    ctx.stroke();

    const originX = boxCenterX - tipCurX * ZOOM_FACTOR;
    const originY = boxCenterY - tipCurY * ZOOM_FACTOR;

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
            drawPhotoSegment(ctx, x0, y0, x1, y1, originX, originY, ZOOM_FACTOR, i - 1);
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

    ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(boxX, boxY, boxW, boxH);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "700 10.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`${ZOOM_FACTOR}x ZOOM`, boxX + 9, boxY + 8);
}

function draw() {
    const ctx = drawingContext;
    ctx.fillStyle = "#06080d";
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

    if (!isPaused && !isCompleted) {
        const tCtx = tracePg.drawingContext;
        for (let s = 0; s < speed; s++) {
            const nextIdx = curIdx + 1;
            if (nextIdx >= N) {
                drawPhotoSegment(tCtx, tipX[curIdx], tipY[curIdx], tipX[0], tipY[0], centerX, centerY, 1.0, curIdx);
                if (autoPauseOnFinish) {
                    curIdx = N - 1;
                    isCompleted = true;
                    isPaused = true;
                    showEpicycles = false;
                    updatePlaybackUI();
                    updateProgressUI(100);
                    showToast("100% Complete — Portrait Ready");
                    break;
                } else {
                    curIdx = 0;
                    clearTraceGraphics();
                }
            } else {
                drawPhotoSegment(tCtx, tipX[curIdx], tipY[curIdx], tipX[nextIdx], tipY[nextIdx], centerX, centerY, 1.0, curIdx);
                curIdx = nextIdx;
            }
        }
        if (!isCompleted) {
            updateProgressUI(Math.floor((curIdx / N) * 100));
        }
    }

    ctx.drawImage(tracePg.elt, 0, 0, width, height);

    if (!showEpicycles) {
        return;
    }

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

    const tw = boxW / ZOOM_FACTOR;
    const th = boxH / ZOOM_FACTOR;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
    ctx.lineWidth = 1.3;
    ctx.strokeRect(centerX + curTipX - tw / 2, centerY + curTipY - th / 2, tw, th);

    drawZoomInset(ctx, layout, activeCount, curTipX, curTipY);
}
