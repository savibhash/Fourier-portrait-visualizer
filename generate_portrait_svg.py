"""
Dense, Gap-Free Weighted Voronoi Stippling + Fast cKDTree TSP Portrait Generator.

Pipeline:
1. Isolate subject from IMG_20250507_124504.jpg via rembg (alpha matting), crop tightly
   to head + shoulders, resize to ~600px max side, and save portrait_ref.png.
2. Build dense gap-free importance map strictly inside foreground mask:
     D(x, y) = 0.70 + 0.55 * norm_Sobel_edges + 0.30 * local_contrast_detail
3. Sample N = 16384 points proportional to D(x, y) and run 12 iterations of vectorized
   cKDTree Lloyd Voronoi relaxation (np.bincount weighted centroids).
4. Connect all 16384 points into ONE unbroken closed loop via cKDTree-accelerated Greedy
   Nearest Neighbor (k=40 + unvisited fallback) + 3 fast passes of k=20 2-Opt untangling.
5. Export single-path portrait.svg and realistic photo-shaded portrait_preview.png.
"""

import json
import math
import os
import time
import cv2
import numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove
from scipy.spatial import cKDTree

INPUT_IMAGE = "IMG_20250507_124504.jpg"
OUTPUT_SVG = "portrait.svg"
OUTPUT_REF = "portrait_ref.png"
OUTPUT_PREVIEW = "portrait_preview.png"
OUTPUT_DATA = "portrait_data.json"

NUM_POINTS = 16384
LLOYD_ITERS = 12
TARGET_MAX_DIM = 600


def load_upright_rgb(path: str) -> np.ndarray:
    """Load an image with EXIF orientation applied as an RGB uint8 array."""
    pil_img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.array(pil_img)


def isolate_and_crop_portrait(rgb_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Isolate the foreground person via rembg alpha matting, keep primary component,
    crop tightly to head + shoulders, and resize to ~600px max side.
    """
    h0, w0 = rgb_img.shape[:2]
    pre_scale = min(1.0, 768.0 / max(h0, w0))
    if pre_scale < 1.0:
        w = int(round(w0 * pre_scale))
        h = int(round(h0 * pre_scale))
        rgb_work = cv2.resize(rgb_img, (w, h), interpolation=cv2.INTER_AREA)
    else:
        rgb_work = rgb_img
        h, w = h0, w0

    session = new_session("u2net")
    rgba_pil = remove(
        Image.fromarray(rgb_work),
        session=session,
        alpha_matting=True,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=15,
        alpha_matting_erode_size=8,
    )
    rgba = np.array(rgba_pil)
    alpha = rgba[..., 3]
    binary = (alpha > 145).astype(np.uint8) * 255

    # Keep primary person component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        main_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        binary = np.where(labels == main_label, 255, 0).astype(np.uint8)

    # Locate top of head and narrowest neck row to frame a tight head-and-shoulders bust
    ys_all, _ = np.where(binary > 0)
    y_top = int(ys_all.min())
    y_bot_full = int(ys_all.max())
    span_y = y_bot_full - y_top

    row_widths = np.sum(binary > 0, axis=1)
    search_y0 = y_top + int(0.32 * span_y)
    search_y1 = min(h - 1, y_top + int(0.62 * span_y))
    neck_y = (
        search_y0 + int(np.argmin(row_widths[search_y0:search_y1]))
        if search_y1 > search_y0
        else y_top + int(0.5 * span_y)
    )
    head_h = max(32, neck_y - y_top)
    bust_bottom_y = min(h, int(neck_y + 0.42 * head_h))
    binary[bust_bottom_y:, :] = 0

    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    shoulder_y = min(h - 1, neck_y + int(0.02 * head_h))
    binary[shoulder_y:, :] = cv2.morphologyEx(
        binary[shoulder_y:, :], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        main_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        binary = np.where(labels == main_label, 255, 0).astype(np.uint8)

    alpha_clean = np.minimum(alpha, binary)
    ys, xs = np.where(binary > 0)
    pad = 12
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    y1 = min(h, int(ys.max()) + pad)

    crop_rgb = rgb_work[y0:y1, x0:x1]
    crop_alpha = alpha_clean[y0:y1, x0:x1]
    crop_rgba = np.dstack([crop_rgb, crop_alpha])

    ch, cw = crop_rgba.shape[:2]
    scale = TARGET_MAX_DIM / max(ch, cw)
    new_w = int(round(cw * scale))
    new_h = int(round(ch * scale))
    ref_rgba = cv2.resize(crop_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return ref_rgba, (ref_rgba[..., 3] > 128).astype(np.uint8)


def build_dense_importance_map(ref_rgba: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """
    Build dense gap-free density map strictly inside the foreground mask:
      D(x, y) = 0.70 + 0.55 * normalized_Sobel_edges + 0.30 * local_contrast_detail
    """
    gray = cv2.cvtColor(ref_rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)

    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    g_hi = float(np.percentile(grad[fg_mask > 0], 98.0))
    norm_sobel = np.clip(grad / max(1.0, g_hi), 0.0, 1.0)

    local_mean = cv2.GaussianBlur(gray, (15, 15), 4.0)
    detail = np.abs(gray - local_mean)
    d_hi = float(np.percentile(detail[fg_mask > 0], 98.0))
    local_contrast = np.clip(detail / max(1.0, d_hi), 0.0, 1.0)

    density = 0.70 + 0.55 * norm_sobel + 0.30 * local_contrast
    density = np.where(fg_mask > 0, density, 0.0)
    return density.astype(np.float64)


def weighted_voronoi_stipple(density: np.ndarray, num_points: int = NUM_POINTS, iters: int = LLOYD_ITERS) -> np.ndarray:
    """
    Sample N = 16384 points proportional to D(x, y) and run 12 iterations of vectorized
    cKDTree Lloyd Voronoi relaxation.
    """
    fg_ys, fg_xs = np.where(density > 0)
    w_fg = density[fg_ys, fg_xs]
    probs = w_fg / np.sum(w_fg)

    rng = np.random.default_rng(42)
    chosen = rng.choice(len(w_fg), size=min(num_points, len(w_fg)), replace=False, p=probs)
    pts = np.column_stack([
        fg_xs[chosen].astype(np.float64) + rng.uniform(-0.35, 0.35, size=len(chosen)),
        fg_ys[chosen].astype(np.float64) + rng.uniform(-0.35, 0.35, size=len(chosen)),
    ])

    fg_coords = np.column_stack([fg_xs.astype(np.float64), fg_ys.astype(np.float64)])
    wx = fg_coords[:, 0] * w_fg
    wy = fg_coords[:, 1] * w_fg
    n_pts = len(pts)

    for _ in range(iters):
        tree = cKDTree(pts)
        _, nearest_idx = tree.query(fg_coords, workers=-1)
        w_sum = np.bincount(nearest_idx, weights=w_fg, minlength=n_pts)
        x_sum = np.bincount(nearest_idx, weights=wx, minlength=n_pts)
        y_sum = np.bincount(nearest_idx, weights=wy, minlength=n_pts)
        valid = w_sum > 1e-9
        pts[valid, 0] = x_sum[valid] / w_sum[valid]
        pts[valid, 1] = y_sum[valid] / w_sum[valid]

    return pts


def solve_fast_tsp_2opt(pts: np.ndarray) -> np.ndarray:
    """
    Memory-safe O(N log N) single-loop TSP:
      1. cKDTree-accelerated Greedy Nearest Neighbor (k=80 first, fallback to unvisited pool)
      2. 4 fast passes of k=28 candidate-list 2-Opt untangling
    """
    n = len(pts)
    tree = cKDTree(pts)
    _, nn_all = tree.query(pts, k=min(81, n), workers=-1)
    nn80 = nn_all[:, 1:].tolist()
    knn28 = nn_all[:, 1 : min(29, n)].tolist()

    # 1. cKDTree Greedy Nearest Neighbor
    visited = [False] * n
    tour = [0] * n
    curr = 0
    visited[0] = True
    pts_x = pts[:, 0].tolist()
    pts_y = pts[:, 1].tolist()
    pts32 = pts.astype(np.float32)

    for step in range(1, n):
        nxt = -1
        for cand in nn80[curr]:
            if not visited[cand]:
                nxt = cand
                break
        if nxt == -1:
            unvisited = np.flatnonzero(~np.array(visited, dtype=bool))
            diff = pts32[unvisited] - pts32[curr]
            d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            nxt = int(unvisited[int(np.argmin(d2))])
        tour[step] = nxt
        visited[nxt] = True
        curr = nxt

    # 2. Fast candidate-list 2-Opt untangling
    pos = [0] * n
    for idx, node in enumerate(tour):
        pos[node] = idx

    hypot = math.hypot
    for _pass in range(4):
        swaps = 0
        for i in range(n):
            a = tour[i]
            i_next = i + 1 if i + 1 < n else 0
            b = tour[i_next]
            ax, ay = pts_x[a], pts_y[a]
            bx, by = pts_x[b], pts_y[b]
            dab = hypot(ax - bx, ay - by)

            for cand in knn28[a]:
                j = pos[cand]
                if j == i or j == i_next:
                    continue
                j_next = j + 1 if j + 1 < n else 0
                if j_next == i:
                    continue

                c = tour[j]
                d = tour[j_next]
                cx, cy = pts_x[c], pts_y[c]
                dx, dy = pts_x[d], pts_y[d]

                if hypot(ax - cx, ay - cy) + hypot(bx - dx, by - dy) + 1e-6 < dab + hypot(cx - dx, cy - dy):
                    if i < j:
                        lo, hi = i + 1, j
                    else:
                        lo, hi = j + 1, i
                    l, r = lo, hi
                    while l < r:
                        nl, nr = tour[l], tour[r]
                        tour[l], tour[r] = nr, nl
                        pos[nl] = r
                        pos[nr] = l
                        l += 1
                        r -= 1
                    b = tour[i_next]
                    bx, by = pts_x[b], pts_y[b]
                    dab = hypot(ax - bx, ay - by)
                    swaps += 1
        if swaps == 0:
            break

    return pts[np.array(tour, dtype=np.int32)]


def resample_closed_loop_np(pts: np.ndarray, target_n: int) -> np.ndarray:
    """Uniformly resample a closed 2D loop by arc length to `target_n` points."""
    m = len(pts)
    closed = np.vstack([pts, pts[0:1]])
    seg_lens = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.hstack(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1]) or 1.0
    targets = np.linspace(0.0, total, target_n, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    return np.column_stack([xs, ys])


def export_portrait_json(ordered_pts: np.ndarray, ref_rgba: np.ndarray, json_path: str) -> None:
    """
    Export compact portrait_data.json (< 600 KB) with normalized coordinates,
    [r, g, b] colors, and pre-computed amplitude-sorted FFT coefficients for instant startup.
    """
    h, w = ref_rgba.shape[:2]
    pts16 = resample_closed_loop_np(ordered_pts, 16384)

    mn = np.min(pts16, axis=0)
    mx = np.max(pts16, axis=0)
    center = 0.5 * (mn + mx)
    span = float(max(mx - mn)) or 1.0
    norm16 = (pts16 - center) / span

    # Sample [r, g, b] pixel colors from portrait_ref.png at each point
    xs_px = np.clip(np.round(pts16[:, 0]).astype(int), 0, w - 1)
    ys_px = np.clip(np.round(pts16[:, 1]).astype(int), 0, h - 1)
    rgb_arr = ref_rgba[ys_px, xs_px, :3].reshape(-1).tolist()

    def build_fft_block(norm_pts: np.ndarray, max_terms: int | None = None) -> dict:
        n = len(norm_pts)
        z = norm_pts[:, 0] + 1j * norm_pts[:, 1]
        coeffs = np.fft.fft(z) / n
        freqs = np.fft.fftfreq(n, d=1.0 / n)
        amps = np.abs(coeffs)
        order = np.argsort(amps)[::-1]
        if max_terms is not None:
            order = order[:max_terms]
        return {
            "n": n,
            "f": [int(freqs[i]) for i in order],
            "a": [round(float(amps[i]), 5) for i in order],
            "p": [round(float(np.angle(coeffs[i])), 5) for i in order],
        }

    # Full 16,384 FFT + top 4,096 terms for 8,192 mode keeps JSON cleanly under 600 KB
    norm8 = resample_closed_loop_np(ordered_pts, 8192)
    norm8 = (norm8 - center) / span

    payload = {
        "w": int(w),
        "h": int(h),
        "rgb": rgb_arr,
        "fft16": build_fft_block(norm16, max_terms=None),
        "fft8": build_fft_block(norm8, max_terms=4096),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))


def save_outputs(ordered_pts: np.ndarray, ref_rgba: np.ndarray) -> None:
    """Save portrait_ref.png, single-path portrait.svg, and gap-free photo-shaded portrait_preview.png."""
    h, w = ref_rgba.shape[:2]
    Image.fromarray(ref_rgba, mode="RGBA").save(OUTPUT_REF)

    path_d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in ordered_pts) + " Z"
    svg_content = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n'
        f'  <path d="{path_d}" fill="none" stroke="#facc15" stroke-width="1.2" '
        f'stroke-linecap="round" stroke-linejoin="round"/>\n'
        f"</svg>\n"
    )
    with open(OUTPUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg_content)

    # Render 2x gap-free preview PNG with realistic photo colors and adaptive stroke width
    scale = 2
    pw, ph = w * scale, h * scale
    canvas = np.full((ph, pw, 3), (5, 5, 8), dtype=np.uint8)
    diffs = np.linalg.norm(np.diff(np.vstack([ordered_pts, ordered_pts[0:1]]), axis=0), axis=1)
    mean_seg = float(np.mean(diffs))
    base_thick = max(2, min(8, int(round(1.55 * mean_seg * scale))))

    n = len(ordered_pts)
    for i in range(n):
        p1 = ordered_pts[i]
        p2 = ordered_pts[(i + 1) % n]
        mx = int(np.clip(round(0.5 * (p1[0] + p2[0])), 0, w - 1))
        my = int(np.clip(round(0.5 * (p1[1] + p2[1])), 0, h - 1))
        r, g, b, _ = ref_rgba[my, mx]
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        col_bgr = (
            int(min(255, b * 1.03 + 12)),
            int(min(255, g * 1.03 + 12)),
            int(min(255, r * 1.03 + 12)),
        )
        thick = max(2, int(round(base_thick * (0.85 + 0.35 * (1.0 - lum)))))
        pt1 = (int(round(p1[0] * scale)), int(round(p1[1] * scale)))
        pt2 = (int(round(p2[0] * scale)), int(round(p2[1] * scale)))
        cv2.line(canvas, pt1, pt2, col_bgr, thickness=thick, lineType=cv2.LINE_AA)

    cv2.imwrite(OUTPUT_PREVIEW, canvas)


def main() -> None:
    t0 = time.perf_counter()
    rgb_img = load_upright_rgb(INPUT_IMAGE)
    ref_rgba, fg_mask = isolate_and_crop_portrait(rgb_img)
    density = build_dense_importance_map(ref_rgba, fg_mask)
    stipples = weighted_voronoi_stipple(density, num_points=NUM_POINTS, iters=LLOYD_ITERS)
    t_tsp = time.perf_counter()
    ordered_pts = solve_fast_tsp_2opt(stipples)
    tsp_elapsed = time.perf_counter() - t_tsp
    save_outputs(ordered_pts, ref_rgba)
    export_portrait_json(ordered_pts, ref_rgba, OUTPUT_DATA)
    json_kb = os.path.getsize(OUTPUT_DATA) / 1024.0
    total_elapsed = time.perf_counter() - t0
    print(
        f"Done in {total_elapsed:.2f}s (TSP+2opt: {tsp_elapsed:.2f}s)! "
        f"Saved {OUTPUT_SVG} ({len(ordered_pts)} pts, {ref_rgba.shape[1]}x{ref_rgba.shape[0]}), "
        f"{OUTPUT_REF}, {OUTPUT_PREVIEW}, and {OUTPUT_DATA} ({json_kb:.1f} KB).",
        flush=True,
    )


if __name__ == "__main__":
    main()
