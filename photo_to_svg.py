import cv2
import numpy as np

# 1. Load your photo and crop tightly around your head & shoulders (removes background)
img = cv2.imread("IMG_20250507_124504.jpg")
h, w, _ = img.shape
crop = img[int(h * 0.15):int(h * 0.85), int(w * 0.22):int(w * 0.78)]

# 2. Smooth skin texture and detect sharp facial edges (hair, eyes, eyebrows, mustache, collar)
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
blur = cv2.bilateralFilter(gray, 9, 75, 75)
edges = cv2.Canny(blur, 45, 130)

# 3. Extract edge coordinates and subsample ~900 key points
ys, xs = np.where(edges > 0)
pts = np.column_stack((xs, ys)).astype(float)
step = max(1, len(pts) // 900)
pts = pts[::step]

# 4. Nearest-Neighbor TSP sort: connects all edge points into ONE continuous line
visited = np.zeros(len(pts), dtype=bool)
order = [0]
visited[0] = True
for _ in range(len(pts) - 1):
    curr = pts[order[-1]]
    dists = np.sum((pts - curr) ** 2, axis=1)
    dists[visited] = np.inf
    nxt = int(np.argmin(dists))
    visited[nxt] = True
    order.append(nxt)

ordered_pts = pts[order]

# 5. Write out a clean, single-path map.svg
path_data = "M " + " L ".join(f"{x},{y}" for x, y in ordered_pts) + " Z"
svg_content = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {crop.shape[1]} {crop.shape[0]}">
  <path d="{path_data}" fill="none" stroke="black" stroke-width="2"/>
</svg>'''

with open("map.svg", "w") as f:
    f.write(svg_content)

print(f"Saved sharp single-path map.svg with {len(ordered_pts)} points!")