"""
Brightfield tile stitching (unknown overlap) -> one larger mosaic.

Goal
----
Given multiple overlapping brightfield TIFF (Tagged Image File Format) images (tiles),
automatically estimate how they overlap (translation shifts in x and y), then merge them
into a single mosaic image.

Key idea
--------
1) For each pair of tiles, estimate the shift (dx, dy) that aligns the moving tile to the reference tile.
   - First try feature matching using ORB (Oriented FAST and Rotated BRIEF).
   - If that fails (common in low-texture brightfield), fallback to phase correlation (very robust for pure translations).
2) Build a "best connection" graph between tiles (maximum spanning tree based on match quality).
3) Convert pairwise shifts into global tile positions (one position per tile).
4) Warp each tile onto a big canvas and blend overlaps (simple feather blending).

Assumptions
-----------
- Tiles differ mainly by translation (no rotation, no scale change).
- Overlap is not extremely tiny (a few percent overlap usually works; more is better).
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2  # Open Source Computer Vision Library (OpenCV)
import tifffile as tiff


# ----------------------------
# Data structure for shift result
# ----------------------------
@dataclass
class ShiftResult:
    dx: float       # shift in x (pixels) to apply to moving tile
    dy: float       # shift in y (pixels) to apply to moving tile
    score: float    # match quality (higher is better)
    method: str     # "orb" or "phase_correlation"


# ----------------------------
# I/O and basic conversions
# ----------------------------
def read_tiff(path: str) -> np.ndarray:
    """
    Read a TIFF file into a NumPy array.

    Returns
    -------
    img : np.ndarray
        Either grayscale (height, width) or color (height, width, channels).
    """
    img = tiff.imread(path)

    # Some TIFF files can be multi-page: (pages, height, width).
    # If that happens, take the first page.
    if img.ndim == 3 and img.shape[0] not in (3, 4) and img.shape[-1] not in (3, 4):
        img = img[0]

    return img


def to_gray_float01(img: np.ndarray) -> np.ndarray:
    """
    Convert image to grayscale float32 normalized in [0, 1].

    Brightfield often has uneven illumination, so normalization helps.
    """
    if img.ndim == 3 and img.shape[2] in (3, 4):
        # If it looks like color, convert to grayscale.
        # If your TIFF is not in BGR order, this is still usually fine for stitching.
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = img.astype(np.float32, copy=False)

    # Normalize to [0,1]
    mn, mx = float(np.min(img)), float(np.max(img))
    if mx > mn:
        img = (img - mn) / (mx - mn)
    return img


def preprocess_for_matching(gray01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Create two versions of the same tile for robust alignment:

    1) u8_for_orb (uint8): contrast-enhanced image for ORB feature detection.
    2) hp_for_phasecorr (float32): high-pass filtered image for phase correlation
       (removes slow illumination gradients that can break correlation).

    Returns
    -------
    u8_for_orb : np.ndarray uint8
    hp_for_phasecorr : np.ndarray float32
    """
    # Convert to uint8 for feature detection
    u8 = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)

    # CLAHE = contrast-limited adaptive histogram equalization
    # This often makes brightfield texture more detectable.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    u8 = clahe.apply(u8)

    # High-pass filtering for phase correlation:
    # subtract a heavily blurred version to remove illumination background.
    f = u8.astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(f, (0, 0), sigmaX=15, sigmaY=15)
    hp = f - blur

    return u8, hp.astype(np.float32)


# ----------------------------
# Shift estimation methods
# ----------------------------
def estimate_shift_orb(ref_u8: np.ndarray, mov_u8: np.ndarray) -> ShiftResult | None:
    """
    Estimate translation using ORB features + robust statistics.

    Process
    -------
    - Detect ORB keypoints + descriptors in ref and moving images.
    - Match descriptors with ratio test.
    - Each match implies a translation sample (dx, dy).
    - Use median + median absolute deviation (MAD) to filter outliers.

    Returns
    -------
    ShiftResult or None if not enough reliable matches were found.
    """
    # ORB = Oriented FAST and Rotated BRIEF
    # fastThreshold low to detect more keypoints in microscopy images.
    orb = cv2.ORB_create(nfeatures=6000, fastThreshold=5)

    kpr, desr = orb.detectAndCompute(ref_u8, None)
    kpm, desm = orb.detectAndCompute(mov_u8, None)

    if desr is None or desm is None or len(kpr) < 20 or len(kpm) < 20:
        return None

    # Brute-force matcher for binary descriptors (Hamming distance)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(desm, desr, k=2)  # query = moving, train = reference

    # Ratio test to keep good matches
    good = []
    for m_n in knn:
        if len(m_n) != 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 25:
        return None

    # For each match:
    # dx = x_ref - x_mov, dy = y_ref - y_mov
    dxs, dys = [], []
    for m in good:
        xm, ym = kpm[m.queryIdx].pt
        xr, yr = kpr[m.trainIdx].pt
        dxs.append(xr - xm)
        dys.append(yr - ym)

    dxs = np.array(dxs, dtype=np.float32)
    dys = np.array(dys, dtype=np.float32)

    med_dx = float(np.median(dxs))
    med_dy = float(np.median(dys))

    # Robust outlier filtering using MAD = median absolute deviation
    r = np.sqrt((dxs - med_dx) ** 2 + (dys - med_dy) ** 2)
    mad = float(np.median(np.abs(r - np.median(r)))) + 1e-6
    # Convert MAD to a "sigma-like" scale: 1.4826*MAD approximates standard deviation for normal data
    thr = max(3.0, 3.0 * 1.4826 * mad)  # pixels

    inliers = r < thr
    nin = int(np.sum(inliers))
    if nin < 25:
        return None

    dx = float(np.median(dxs[inliers]))
    dy = float(np.median(dys[inliers]))

    # Score: number of inliers (bigger means better)
    return ShiftResult(dx=dx, dy=dy, score=float(nin), method="orb")


def estimate_shift_phasecorr(ref_hp: np.ndarray, mov_hp: np.ndarray) -> ShiftResult:
    """
    Estimate translation using phase correlation.

    OpenCV returns the shift (dx, dy) that, when applied to the moving image,
    best aligns it to the reference image (assuming translation only).

    response is a quality indicator (often ~0..1).
    """
    (dx, dy), response = cv2.phaseCorrelate(ref_hp, mov_hp)
    # Scale response to be more comparable with ORB scores (purely for sorting edges)
    score = float(response * 100.0)
    return ShiftResult(dx=float(dx), dy=float(dy), score=score, method="phase_correlation")


def estimate_pair_shift(ref_img: np.ndarray, mov_img: np.ndarray) -> ShiftResult:
    """
    Try ORB first, and if it fails, use phase correlation.

    Returns
    -------
    ShiftResult:
        The shift that should be applied to the moving tile to align it to the reference tile.
    """
    ref_gray = to_gray_float01(ref_img)
    mov_gray = to_gray_float01(mov_img)

    ref_u8, ref_hp = preprocess_for_matching(ref_gray)
    mov_u8, mov_hp = preprocess_for_matching(mov_gray)

    res_orb = estimate_shift_orb(ref_u8, mov_u8)
    if res_orb is not None:
        return res_orb

    return estimate_shift_phasecorr(ref_hp, mov_hp)


# ----------------------------
# Graph utilities (maximum spanning tree)
# ----------------------------
class UnionFind:
    """Disjoint-set union structure for building a spanning tree."""
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def build_global_positions(images: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int, ShiftResult]]]:
    """
    Compute global (x,y) positions for each tile.

    Steps
    -----
    1) Compute pairwise shifts for all pairs (i, j): shift maps tile j -> tile i.
    2) Build a maximum spanning tree (keep the strongest overlaps).
    3) Traverse the tree to assign global positions using breadth-first search (BFS).

    Returns
    -------
    positions : np.ndarray shape (N,2)
        Global top-left positions for each tile (x, y) in pixels.
    mst_edges : list
        The edges used in the spanning tree: (i, j, shift_ij).
    """
    n = len(images)

    # Compute pairwise edges: for each (i, j) store shift that aligns j to i
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            res_ij = estimate_pair_shift(images[i], images[j])
            edges.append((res_ij.score, i, j, res_ij))

    # Sort by score descending and keep the best edges that connect all nodes
    edges_sorted = sorted(edges, key=lambda x: x[0], reverse=True)
    uf = UnionFind(n)
    mst_edges = []
    for score, i, j, res_ij in edges_sorted:
        if uf.union(i, j):
            mst_edges.append((i, j, res_ij))
        if len(mst_edges) == n - 1:
            break

    # Build adjacency list with signed shifts:
    # If shift aligns j -> i by (dx,dy), then global_pos[j] = global_pos[i] + (dx,dy)
    adj = [[] for _ in range(n)]
    for i, j, res in mst_edges:
        adj[i].append((j, +res.dx, +res.dy))
        adj[j].append((i, -res.dx, -res.dy))

    # BFS from tile 0 to assign positions
    positions = np.full((n, 2), np.nan, dtype=np.float32)
    positions[0] = (0.0, 0.0)
    queue = [0]

    while queue:
        a = queue.pop(0)
        for b, dx, dy in adj[a]:
            if np.isnan(positions[b, 0]):
                positions[b] = positions[a] + (dx, dy)
                queue.append(b)

    # If anything remained unassigned (should not happen), set it to (0,0)
    positions[np.isnan(positions)] = 0.0

    return positions, mst_edges



def warp_and_pick_first_no_overlap(images: list[np.ndarray], positions_xy: np.ndarray) -> np.ndarray:
    """
    Create the final mosaic by placing each tile at its global position.

    Difference from feather blending:
    - In overlapping regions, keep only the FIRST tile that occupies a pixel.
    - Later tiles are cut away wherever pixels are already occupied.

    Important
    ---------
    The order of `images` (therefore of `tif_paths`) defines priority:
    - tile 0 has highest priority
    - tile 1 fills only still-empty pixels
    - tile 2 fills only still-empty pixels
    - etc.
    """
    # Convert tiles to float32 for warping, but remember original dtype
    first_dtype = images[0].dtype

    float_tiles = []
    is_color = False
    for im in images:
        if im.ndim == 3 and im.shape[2] in (3, 4):
            is_color = True
            float_tiles.append(im[..., :3].astype(np.float32))
        else:
            float_tiles.append(im.astype(np.float32))

    heights = np.array([im.shape[0] for im in float_tiles], dtype=np.float32)
    widths = np.array([im.shape[1] for im in float_tiles], dtype=np.float32)
    xs = positions_xy[:, 0]
    ys = positions_xy[:, 1]

    # Canvas bounds
    min_x = float(np.min(xs))
    min_y = float(np.min(ys))
    max_x = float(np.max(xs + widths))
    max_y = float(np.max(ys + heights))

    canvas_w = int(np.ceil(max_x - min_x))
    canvas_h = int(np.ceil(max_y - min_y))

    if is_color:
        out = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    else:
        out = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    # Track which canvas pixels are already occupied
    occupied = np.zeros((canvas_h, canvas_w), dtype=bool)

    for tile, (x, y) in zip(float_tiles, positions_xy):
        tx = float(x - min_x)
        ty = float(y - min_y)

        # Translation only
        M = np.array([[1.0, 0.0, tx],
                      [0.0, 1.0, ty]], dtype=np.float32)

        # Warp tile to canvas
        warped = cv2.warpAffine(
            tile,
            M,
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderValue=0
        )

        # Warp binary mask of the tile
        base_mask = np.ones((tile.shape[0], tile.shape[1]), dtype=np.float32)
        mask = cv2.warpAffine(
            base_mask,
            M,
            (canvas_w, canvas_h),
            flags=cv2.INTER_NEAREST,
            borderValue=0
        )

        # Pixels that belong to this tile and are still empty on canvas
        new_pixels = (mask > 0.5) & (~occupied)

        if is_color:
            out[new_pixels] = warped[new_pixels]
        else:
            out[new_pixels] = warped[new_pixels]

        occupied[new_pixels] = True

    # Convert back to original dtype range without renormalizing
    if np.issubdtype(first_dtype, np.integer):
        info = np.iinfo(first_dtype)
        out = np.clip(out, info.min, info.max).astype(first_dtype)
    else:
        out = out.astype(first_dtype)

    return out


# ----------------------------
# High-level function to stitch tiles
# ----------------------------
def stitch_brightfield_tiles(tif_paths: list[str], out_path: str = "brightfield_mosaic.tif") -> np.ndarray:
    """
    Load tiles, estimate overlaps, compute global positions, and create the final mosaic.

    Parameters
    ----------
    tif_paths : list[str]
        Paths to the TIFF tiles (for example 4 fields of view (FOV)).
    out_path : str
        Output path for the stitched mosaic.

    Returns
    -------
    mosaic : np.ndarray
        The stitched image array.
    """
    # Load tiles
    images = [read_tiff(p) for p in tif_paths]

    # Estimate global positions from pairwise overlaps
    positions, mst_edges = build_global_positions(images)

    # Print results for debugging / sanity check
    print("\nEstimated tile positions (top-left corner, in pixels):")
    for i, (x, y) in enumerate(positions):
        print(f"  tile {i}: x={x:.2f}, y={y:.2f}   ({Path(tif_paths[i]).name})")

    print("\nEdges used (maximum spanning tree):")
    for i, j, res in mst_edges:
        print(f"  reference={i}, moving={j}, shift(dx,dy)=({res.dx:.2f},{res.dy:.2f}), "
              f"score={res.score:.2f}, method={res.method}")

    # Build mosaic
    # mosaic = warp_and_feather_blend(images, positions)
    mosaic = warp_and_pick_first_no_overlap(images, positions)

    # Save
    tiff.imwrite(out_path, mosaic)
    print(f"\nSaved mosaic to: {out_path}")

    return mosaic


# ----------------------------
# Example usage in PyCharm
# ----------------------------
if __name__ == "__main__":
    # 1) Put your tile paths here (order does not matter).
    # Use raw strings r"..." on Windows paths to avoid backslash escaping.
    tif_paths = [
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#1.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#2.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#3.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#4.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#5.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#6.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#7.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#8.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#9.tif",
        r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/ihc_colon_d15614_raman_fov_20x_#10.tif",
    ]

    # 2) Choose output path
    out_path = r"data/measurements_from_Sept2026/ihc_colon_d15614_#2/brightfield_mosaic.tif"

    # 3) Run stitching
    stitched = stitch_brightfield_tiles(tif_paths, out_path=out_path)
