# Fourier Portrait Visualizer

An interactive, 60 FPS **Complex Fourier Series Epicycle Visualizer** and **Weighted Voronoi Stippling + 2-Opt TSP** portrait pipeline inspired by 3Blue1Brown. It transforms any photograph into a single continuous closed curve of up to **32,768 rotating epicycles** and renders it in **True Photo Color** or **Classic Gold Stipple** with a live **6x Picture-in-Picture Zoom Lens**.

**[Live Web Demo](https://savibhash.github.io/Fourier-portrait-visualizer/)**

![Portrait Preview](./portrait_preview.png)

---

## How It Works (The Math & Algorithms)

### 1. Weighted Voronoi Stippling (Lloyd's Relaxation)
To turn a continuous-tone photograph into a dense, gap-free line drawing, [`generate_portrait_svg.py`](./generate_portrait_svg.py) isolates the foreground subject with `rembg` (`u2net` + alpha matting) and builds an importance density field $D(x, y)$ strictly inside the foreground mask:

$$D(x, y) = 0.70 + 0.55\,\|\nabla I_{\text{Sobel}}(x, y)\| + 0.30\,|I(x, y) - (G_\sigma * I)(x, y)|$$

Initial stipples ($N = 16{,}384$) are sampled from $D(x, y)$ and iteratively relaxed via **vectorized pixel-grid Lloyd Voronoi relaxation**:
1. Map every foreground pixel $(x, y)$ to its nearest stipple point using a `scipy.spatial.cKDTree`.
2. Move each stipple point to the $D(x, y)$-weighted centroid of its Voronoi cell via vectorized `np.bincount`.

This preserves tight uniform coverage across skin and fabric while concentrating stipples along high-detail edges (eyes, eyelids, eyebrows, nose, mustache, lips, and collar).

### 2. Single-Loop 2-Opt Traveling Salesman (TSP) Routing
All 16,384 stipples are connected into **one unbroken closed path** without pen-lift jumps:
- **Greedy Nearest-Neighbor Tour:** Uses a `cKDTree` ($k = 80$ neighbor lookup with unvisited fallback) in $O(N \log N)$ time, avoiding any $O(N^2)$ distance matrix.
- **Candidate-List 2-Opt Untangling:** Checks edge swaps $(a, b) + (c, d) \to (a, c) + (b, d)$ across the $k = 28$ nearest neighbors of each vertex until edge crossings are eliminated.

### 3. Complex Fourier Series & $\mathcal{O}(N \log N)$ Radix-2 FFT / IFFT
Any closed 2D loop $(x_n, y_n)$ can be represented as complex samples $z_n = x_n + i y_n$ and decomposed into a sum of counter-rotating complex exponentials (epicycles):

$$z(t) = \sum_{k} c_k \, e^{i 2\pi k t}, \qquad c_k = \frac{1}{N} \sum_{n=0}^{N-1} z_n \, e^{-i \frac{2\pi k n}{N}}$$

Instead of evaluating $\mathcal{O}(N^2)$ trig sums every animation frame:
1. A `Float64Array` **Radix-2 Cooley-Tukey FFT** decomposes the path (`8,192`, `16,384`, or `32,768` points) and sorts frequency bins by amplitude $|c_k|$ descending.
2. Whenever `Circles Used` ($M$) changes, the browser zeroes out bins outside the top $M$ amplitudes and runs a single **Radix-2 Inverse FFT (IFFT)** (~2–3 ms) to precompute the exact `(tipX[n], tipY[n])` trajectory for every step.
3. During `draw()`, consecutive IFFT sub-steps are stamped incrementally onto a persistent offscreen canvas while the live rotating epicycles are drawn once per frame.

---

## Interactive Features

- **Render Style Toggle:**
  - **True Photo Color (Default):** Samples exact RGB colors from [`portrait_ref.png`](./portrait_ref.png) (or any uploaded photo) at each segment midpoint with rounded caps and darkness-weighted thickness.
  - **Classic Gold Stipple:** Monochrome gold strokes whose opacity and thickness scale with local pixel darkness.
- **6x Picture-in-Picture Zoom Inset:** Top-left live zoom box with a blue tracking rectangle following the epicycle drawing tip at 6x magnification.
- **Real-Time Controls:**
  - **FFT Points ($N$):** Switch live between `8,192`, `16,384` (default), and `32,768` points.
  - **Circles Used:** Dial from `5` up to `N` circles to watch low-frequency approximations converge to photorealism.
  - **Speed:** `1x – 250x` batched sub-stepping (default `80x`).
  - **Stroke Fill / Thickness:** `0.8px – 8.0px` live stroke width control to dial between intricate line art and a solid gap-free painting.
- **Client-Side Upload & Freehand Drawing:**
  - **Upload Photo (JPG/PNG):** Runs dense importance mapping, Spatial Hash Grid Lloyd relaxation, and NN/2-Opt TSP 100% client-side in JavaScript.
  - **Upload SVG:** Load any custom `.svg` file directly in the browser.
  - **Draw With Mouse:** Sketch any closed shape on the canvas and watch Fourier epicycles immediately trace it.

---

## Project Architecture

```text
Fourier-portrait-visualizer/
├── index.html               # GitHub Pages entry point (interactive visualizer UI)
├── fourier.html             # Identical local entry point
├── sketch.js                # Radix-2 FFT/IFFT engine, 6x zoom inset, & client-side photo stippler
├── generate_portrait_svg.py # rembg + Voronoi stippling + 2-Opt TSP generator
├── fourier.py               # Manim Community scene (FourierPortraitWithZoom)
├── portrait.svg             # Generated 16,384-point single-loop portrait path
├── portrait_ref.png         # Clean background-removed reference image for RGB sampling
├── portrait_preview.png     # Rendered preview of the stippled portrait
├── map.svg                  # Auxiliary SVG sample
└── requirements.txt         # Python dependencies
```

---

## Local Setup

### 1. Run the Interactive Web Visualizer
Static browsers block `fetch("./portrait.svg")` on `file://`, so serve the folder over HTTP (e.g. VS Code Live Server or Python):

```bash
python -m http.server 3000
```

Then open `http://localhost:3000/` in your browser.

### 2. Generate a Portrait SVG from Your Own Photo
Install the Python dependencies and run [`generate_portrait_svg.py`](./generate_portrait_svg.py):

```bash
pip install -r requirements.txt
python generate_portrait_svg.py
```

This generates `portrait.svg`, `portrait_ref.png`, and `portrait_preview.png`.

### 3. Render High-Resolution Video with Manim (Optional)

```bash
manim -pqh fourier.py FourierPortraitWithZoom
```
