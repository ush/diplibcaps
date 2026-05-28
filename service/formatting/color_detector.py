"""
Text-color detection algorithm.

Implements the algorithm specified in report §3.5.3:
  1. Global white-balance correction (top-decile luminance = paper).
  2. Sauvola binarization + 1px erosion to extract core ink pixels per word.
  3. Geometric median (Weiszfeld) over core pixels for robust per-word colour.
  4. K-means clustering with silhouette-based K selection, palette mapping
     to named colours via CIELAB ΔE76 distance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ----------------------------------------------------------------------------
# Named palette (per report §3.5.3.4)
# ----------------------------------------------------------------------------

NAMED_PALETTE: dict[str, tuple[int, int, int]] = {
    "Black":    (0, 0, 0),
    "Red":      (192, 0, 0),
    "Blue":     (0, 32, 96),
    "Green":    (0, 128, 0),
    "DarkGray": (89, 89, 89),
}


# ----------------------------------------------------------------------------
# Word dataclass
# ----------------------------------------------------------------------------

@dataclass
class Word:
    """A single word with bbox for colour detection."""

    text: str
    bbox: list[int]  # [x, y, w, h]
    id: Optional[int] = None


@dataclass
class ColorConfig:
    """Tunable parameters of the colour-detection algorithm."""

    # White-balance: top-decile means top X% of luminance (Y channel).
    top_decile_fraction: float = 0.10

    # Sauvola binarization parameters
    sauvola_window: int = 15      # window side length (odd)
    sauvola_k: float = 0.2        # k coefficient

    # Erosion: 3x3 kernel. Two iterations by default — empirically removes
    # antialiasing fringe on documents rendered at 150+ DPI while preserving
    # core pixels on words ≥ 8px tall. For very small words an additional
    # adaptive mode can be enabled (use_adaptive_erosion=True).
    erosion_iterations: int = 2

    # Adaptive erosion (off by default): use fewer iterations on small words
    erosion_min_word_height: int = 8   # below this height: no erosion
    erosion_iterations_small: int = 1  # for height in [min, 20)
    erosion_iterations_large: int = 2  # for height >= 20

    # Per-word reassignment: if a word's individual colour is far from the
    # center of the cluster it was assigned to (ΔE > threshold), reassign it
    # directly to the nearest named-palette colour instead. This solves the
    # "rare coloured words drown in the dominant cluster" problem.
    use_per_word_reassignment: bool = True
    reassignment_threshold_delta_e: float = 15.0

    # Weiszfeld iteration
    weiszfeld_max_iter: int = 20
    weiszfeld_tol: float = 1e-3
    weiszfeld_eps: float = 1e-6   # numerical safety for 1/|c - x|

    # Silhouette-based K selection
    k_min: int = 1
    k_max: int = 5
    silhouette_min_threshold: float = 0.50  # below this, force K=1 (anti-spurious)

    # Random seed for K-means reproducibility
    random_state: int = 42

    # Ablation toggles
    use_white_balance: bool = True
    use_erosion: bool = True
    use_adaptive_erosion: bool = False  # adaptive number of iterations per word
    use_geometric_median: bool = True   # else use channel-wise median
    use_lab_distance: bool = True        # else use RGB distance

    # Local white balance: estimate paper colour in a window around each word's
    # bbox, instead of using a single global value. Handles uneven lighting
    # (e.g. localised shadows from a hand near the camera) — under a shadow,
    # the local paper estimate is darker, so per-word scaling correctly lifts
    # the shadowed ink back toward pure black instead of leaving it as gray.
    use_local_white_balance: bool = True
    # Window size as a multiple of the word's bbox dimensions, on each side
    # (so 2.0 → window is 5× the word size: 1× word + 2× context per side).
    local_wb_window_multiplier: float = 2.0
    # Floor on the absolute padding in pixels — protects tiny words.
    local_wb_min_padding: int = 30
    # Top-fraction-by-luminance for local paper estimate.
    local_wb_top_fraction: float = 0.10

    # Snap-to-black: after clustering, merge "near-black" clusters into one.
    # Catches the case where local lighting still leaves multiple slightly
    # different gray clusters that semantically represent the same black text.
    # A cluster is "near-black" if BOTH (a) its nearest named-palette colour
    # is in `snap_black_named_set`, AND (b) its center sits within
    # `snap_black_max_delta_e_from_black` of pure black in CIELAB. Snap fires
    # when ≥ 2 such clusters exist, OR when a lone near-black cluster's name
    # is not literally "Black" (e.g. a lone "DarkGray" cluster ≈ shadowed
    # black text on a homogeneously-lit document).
    use_snap_to_black: bool = True
    snap_black_named_set: tuple = ("Black", "DarkGray", "DimGray", "Gray")
    snap_black_max_delta_e_from_black: float = 50.0


@dataclass
class ColorResult:
    """Output of the colour-detection algorithm."""

    # Per-word predictions (aligned with input order):
    word_colors_rgb: list[tuple[int, int, int]]  # raw geometric median in RGB
    word_named: list[str]                         # mapped to named palette
    word_cluster_id: list[int]                    # cluster assignment

    # Palette-level info:
    cluster_centers_rgb: list[tuple[int, int, int]]
    cluster_named: list[str]
    n_clusters: int
    silhouette_score: float

    # Diagnostics:
    paper_color_rgb: tuple[int, int, int]   # estimated paper colour (post-WB → near 255,255,255)
    paper_color_before_wb: tuple[int, int, int]

    # Number of per-word colours that snap-to-black overrode (Step 5).
    n_snapped_to_black: int = 0


# ----------------------------------------------------------------------------
# Stage 1: white-balance correction
# ----------------------------------------------------------------------------

def estimate_paper_color(image_rgb: np.ndarray, fraction: float = 0.10) -> tuple[int, int, int]:
    """Estimate paper colour as mean RGB of the top-fraction-by-luminance pixels.

    image_rgb: HxWx3 uint8 array.
    Returns (R, G, B) tuple, integer 0..255.
    """
    # Luminance via Y' = 0.299 R + 0.587 G + 0.114 B (BT.601)
    y = 0.299 * image_rgb[..., 0] + 0.587 * image_rgb[..., 1] + 0.114 * image_rgb[..., 2]
    threshold = np.percentile(y, 100 * (1 - fraction))
    mask = y >= threshold
    # Mean colour of those pixels
    if mask.sum() == 0:
        return (255, 255, 255)
    r = float(image_rgb[..., 0][mask].mean())
    g = float(image_rgb[..., 1][mask].mean())
    b = float(image_rgb[..., 2][mask].mean())
    return (int(round(r)), int(round(g)), int(round(b)))


def apply_white_balance(image_rgb: np.ndarray, paper_rgb: tuple[int, int, int]) -> np.ndarray:
    """Apply per-channel scaling so that paper_rgb becomes (255, 255, 255).

    Returns a new HxWx3 uint8 array.
    """
    paper = np.asarray(paper_rgb, dtype=float)
    paper = np.where(paper < 1.0, 1.0, paper)  # avoid division by zero
    scales = 255.0 / paper  # shape (3,)
    corrected = image_rgb.astype(float) * scales[None, None, :]
    return np.clip(corrected, 0, 255).astype(np.uint8)


def estimate_local_paper_color(
    image_rgb: np.ndarray,
    bbox: list[int],
    window_multiplier: float = 2.0,
    min_padding: int = 30,
    top_fraction: float = 0.10,
) -> tuple[int, int, int]:
    """Estimate paper colour in a window around a word's bbox.

    Top-fraction-by-luminance over pixels in a rectangle extending
    `window_multiplier` × word size (with `min_padding` pixel floor) on each
    side, clipped to image bounds. Falls back to global estimation when the
    window degenerates (e.g. word right at the corner of the image).
    """
    x, y, w, h = bbox
    H, W = image_rgb.shape[:2]
    pad_x = max(int(round(w * window_multiplier)), min_padding)
    pad_y = max(int(round(h * window_multiplier)), min_padding)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(W, x + w + pad_x)
    y1 = min(H, y + h + pad_y)
    if x1 <= x0 or y1 <= y0:
        return estimate_paper_color(image_rgb, fraction=top_fraction)
    window = image_rgb[y0:y1, x0:x1]
    if window.size < 100:
        return estimate_paper_color(image_rgb, fraction=top_fraction)
    return estimate_paper_color(window, fraction=top_fraction)


def apply_white_balance_to_pixels(
    pixels_rgb: np.ndarray,
    paper_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Apply WB scaling to an Nx3 pixel array. Same math as apply_white_balance."""
    paper = np.asarray(paper_rgb, dtype=float)
    paper = np.where(paper < 1.0, 1.0, paper)
    scales = 255.0 / paper
    corrected = pixels_rgb.astype(float) * scales[None, :]
    return np.clip(corrected, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Stage 2: extract core ink pixels (Sauvola → erosion)
# ----------------------------------------------------------------------------

def sauvola_threshold(gray: np.ndarray, window: int = 15, k: float = 0.2,
                      r: float = 128.0) -> np.ndarray:
    """Sauvola adaptive thresholding.

    Returns a boolean mask: True where pixel is INK (gray < threshold).
    gray: HxW float (0..255).
    """
    from scipy.ndimage import uniform_filter
    gray = gray.astype(float)
    # Local mean
    mean = uniform_filter(gray, size=window, mode="reflect")
    # Local variance — E[X^2] - E[X]^2
    mean_sq = uniform_filter(gray * gray, size=window, mode="reflect")
    var = mean_sq - mean * mean
    var = np.clip(var, 0, None)
    std = np.sqrt(var)
    threshold = mean * (1.0 + k * (std / r - 1.0))
    return gray < threshold


def erode_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Morphological erosion with 3x3 kernel."""
    from scipy.ndimage import binary_erosion
    return binary_erosion(mask, iterations=iterations)


def extract_core_pixels(
    image_rgb: np.ndarray,
    bbox: list[int],
    config: ColorConfig,
) -> Optional[np.ndarray]:
    """Crop word region, binarize, erode, return Nx3 array of core-pixel RGB.

    Returns None if no core pixels remain (very short word, all eroded away).
    """
    x, y, w, h = bbox
    H, W = image_rgb.shape[:2]
    # Clip to image bounds with a small padding for Sauvola window
    pad = max(1, config.sauvola_window // 2)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return None

    crop = image_rgb[y0:y1, x0:x1]
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return None

    gray = (0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2])
    mask = sauvola_threshold(gray, window=config.sauvola_window, k=config.sauvola_k)

    if config.use_erosion:
        # Adaptive erosion: number of iterations based on word size.
        # Very small words (h < erosion_min_word_height) — skip erosion entirely
        # to avoid removing all core pixels. Large words — use more iterations
        # to fully remove antialiasing fringe.
        if config.use_adaptive_erosion:
            if h < config.erosion_min_word_height:
                iters = 0
            elif h < 16:
                iters = config.erosion_iterations_small
            else:
                iters = config.erosion_iterations_large
        else:
            iters = config.erosion_iterations
        if iters > 0:
            mask = erode_mask(mask, iterations=iters)

    # Trim back to the original bbox in the padded coordinate system
    inner_x0 = x - x0
    inner_y0 = y - y0
    inner_x1 = inner_x0 + w
    inner_y1 = inner_y0 + h
    mask_inner = mask[inner_y0:inner_y1, inner_x0:inner_x1]
    crop_inner = crop[inner_y0:inner_y1, inner_x0:inner_x1]

    if mask_inner.size == 0 or mask_inner.sum() == 0:
        return None

    pixels = crop_inner[mask_inner]  # Nx3 uint8
    return pixels


# ----------------------------------------------------------------------------
# Stage 3: robust per-word colour aggregation
# ----------------------------------------------------------------------------

def channel_median(pixels: np.ndarray) -> np.ndarray:
    """Channel-wise median of Nx3 pixels."""
    return np.median(pixels, axis=0)


def geometric_median_weiszfeld(
    pixels: np.ndarray,
    max_iter: int = 20,
    tol: float = 1e-3,
    eps: float = 1e-6,
) -> np.ndarray:
    """Geometric median via Weiszfeld iteration.

    pixels: Nx3 array (float or int).
    Returns 3-vector.
    """
    if len(pixels) == 0:
        return np.zeros(3)
    if len(pixels) == 1:
        return pixels[0].astype(float)

    pts = pixels.astype(float)
    # Start from channel-wise median (good initial guess)
    c = np.median(pts, axis=0)

    for _ in range(max_iter):
        diff = pts - c          # Nx3
        d = np.linalg.norm(diff, axis=1)  # N
        # Replace zero distances with eps to avoid division-by-zero
        d = np.where(d < eps, eps, d)
        w = 1.0 / d                # N — weights
        c_new = (pts * w[:, None]).sum(axis=0) / w.sum()
        if np.linalg.norm(c_new - c) < tol:
            return c_new
        c = c_new
    return c


def aggregate_word_color(
    pixels: np.ndarray,
    config: ColorConfig,
) -> tuple[int, int, int]:
    """Aggregate Nx3 pixel array into a single RGB tuple."""
    if config.use_geometric_median:
        c = geometric_median_weiszfeld(
            pixels, max_iter=config.weiszfeld_max_iter,
            tol=config.weiszfeld_tol, eps=config.weiszfeld_eps,
        )
    else:
        c = channel_median(pixels)
    c = np.clip(c, 0, 255).astype(int)
    return (int(c[0]), int(c[1]), int(c[2]))


# ----------------------------------------------------------------------------
# Stage 4: palette clustering + mapping to named colours
# ----------------------------------------------------------------------------

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB (any shape ending in 3, values 0..255) to CIELAB.

    Standard sRGB → linear RGB → XYZ (D65) → LAB conversion.
    Returns float array of same shape.
    """
    rgb = np.asarray(rgb, dtype=float) / 255.0

    # sRGB → linear RGB
    def srgb_to_linear(c):
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    lin = srgb_to_linear(rgb)

    # Linear RGB → XYZ (D65), using standard matrix
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T

    # XYZ → LAB (D65 reference white)
    ref = np.array([0.95047, 1.00000, 1.08883])
    xyz_n = xyz / ref

    def f(t):
        delta = 6 / 29
        return np.where(t > delta ** 3, t ** (1 / 3), t / (3 * delta ** 2) + 4 / 29)

    fxyz = f(xyz_n)
    L = 116 * fxyz[..., 1] - 16
    a = 500 * (fxyz[..., 0] - fxyz[..., 1])
    b = 200 * (fxyz[..., 1] - fxyz[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e76(c1_lab: np.ndarray, c2_lab: np.ndarray) -> float:
    """ΔE76 (Euclidean distance in CIELAB)."""
    return float(np.linalg.norm(c1_lab - c2_lab))


def nearest_named_color(rgb: tuple[int, int, int], use_lab: bool = True) -> str:
    """Find the closest named colour."""
    rgb_arr = np.asarray(rgb, dtype=float)
    if use_lab:
        target_lab = rgb_to_lab(rgb_arr)
        best_name = None
        best_dist = float("inf")
        for name, ref_rgb in NAMED_PALETTE.items():
            ref_lab = rgb_to_lab(np.asarray(ref_rgb, dtype=float))
            d = delta_e76(target_lab, ref_lab)
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name
    else:
        # RGB Euclidean
        best_name = None
        best_dist = float("inf")
        for name, ref_rgb in NAMED_PALETTE.items():
            d = float(np.linalg.norm(rgb_arr - np.asarray(ref_rgb, dtype=float)))
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name


def cluster_palette(
    word_colors: list[tuple[int, int, int]],
    config: ColorConfig,
) -> tuple[list[int], list[tuple[int, int, int]], int, float]:
    """K-means clustering of word colours with silhouette-based K selection.

    Returns (cluster_id_per_word, cluster_centers_rgb, n_clusters, silhouette).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = np.asarray(word_colors, dtype=float)
    n = len(X)
    if n == 0:
        return [], [], 0, 0.0
    if n == 1:
        return [0], [tuple(int(x) for x in X[0])], 1, 1.0

    # Convert to LAB for clustering when we use LAB metric
    X_for_clustering = rgb_to_lab(X) if config.use_lab_distance else X

    k_max = min(config.k_max, n - 1)  # silhouette undefined for k >= n
    k_max = max(k_max, 1)

    best_k = 1
    best_score = -1.0
    best_labels = np.zeros(n, dtype=int)

    for k in range(max(config.k_min, 2), k_max + 1):
        try:
            km = KMeans(n_clusters=k, random_state=config.random_state, n_init=5)
            labels = km.fit_predict(X_for_clustering)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(X_for_clustering, labels)
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels
        except Exception:
            continue

    # Anti-spurious: if best silhouette below threshold, force K=1.
    if best_score < config.silhouette_min_threshold:
        best_k = 1
        best_labels = np.zeros(n, dtype=int)

    # Compute centers in RGB space (whichever space we clustered in)
    centers_rgb = []
    for c in range(best_k):
        cluster_pts = X[best_labels == c]
        if len(cluster_pts) == 0:
            centers_rgb.append((0, 0, 0))
            continue
        mean = cluster_pts.mean(axis=0)
        centers_rgb.append(tuple(int(round(v)) for v in mean))

    return best_labels.tolist(), centers_rgb, best_k, float(best_score)


# ----------------------------------------------------------------------------
# Top-level pipeline
# ----------------------------------------------------------------------------

def detect_colors(
    image_rgb: np.ndarray,
    words: list[Word],
    config: Optional[ColorConfig] = None,
) -> ColorResult:
    """Full colour-detection pipeline.

    image_rgb: HxWx3 uint8 array.
    words: list of Word objects with bbox in image coordinates.
    """
    config = config or ColorConfig()

    if not words:
        return ColorResult(
            word_colors_rgb=[], word_named=[], word_cluster_id=[],
            cluster_centers_rgb=[], cluster_named=[], n_clusters=0,
            silhouette_score=0.0,
            paper_color_rgb=(255, 255, 255),
            paper_color_before_wb=(255, 255, 255),
        )

    # --- Stage 1: white balance ---
    # Global paper estimate (always computed, used for reporting and as the
    # fallback when local WB is disabled).
    paper_before = estimate_paper_color(image_rgb, fraction=config.top_decile_fraction)

    if config.use_white_balance and not config.use_local_white_balance:
        # Classic mode: a single global scaling applied to the whole image.
        image_corrected = apply_white_balance(image_rgb, paper_before)
        paper_after = estimate_paper_color(image_corrected, fraction=config.top_decile_fraction)
    else:
        # Either WB disabled, or local WB — no full-image correction up front.
        image_corrected = image_rgb
        paper_after = paper_before

    # --- Stages 2 & 3: per-word colour aggregation ---
    # `had_ink_pixels[i]` records whether Sauvola+erosion left any pixels for
    # word i. Step 5 uses it as ground-truth "this word has visible ink" when
    # the palette is fully monochrome — it bypasses RGB measurement entirely
    # in that case, which is what rescues deep-shadow black text where even
    # local-WB scaling can't lift the ink reading back to near (0, 0, 0).
    word_colors: list[tuple[int, int, int]] = []
    had_ink_pixels: list[bool] = []
    for w in words:
        if config.use_white_balance and config.use_local_white_balance:
            local_paper = estimate_local_paper_color(
                image_rgb, w.bbox,
                window_multiplier=config.local_wb_window_multiplier,
                min_padding=config.local_wb_min_padding,
                top_fraction=config.local_wb_top_fraction,
            )
            pixels = extract_core_pixels(image_rgb, w.bbox, config)
        else:
            local_paper = None
            pixels = extract_core_pixels(image_corrected, w.bbox, config)

        if pixels is None or len(pixels) == 0:
            word_colors.append((0, 0, 0))
            had_ink_pixels.append(False)
        else:
            if local_paper is not None:
                pixels = apply_white_balance_to_pixels(pixels, local_paper)
            word_colors.append(aggregate_word_color(pixels, config))
            had_ink_pixels.append(True)

    # --- Stage 4: palette clustering + named-color mapping ---
    cluster_ids, cluster_centers, n_clusters, silhouette = cluster_palette(
        word_colors, config
    )
    cluster_named = [nearest_named_color(c, use_lab=config.use_lab_distance)
                     for c in cluster_centers]
    word_named = [cluster_named[cid] for cid in cluster_ids]

    # --- Step 4b: per-word reassignment for outliers ---
    # If a word's individual colour is far from its cluster center, reassign it
    # to the nearest named-palette colour. This rescues rare coloured words
    # (e.g. a single red "Итого:" line in an otherwise-black document) that
    # would otherwise be subsumed by the dominant black cluster.
    if config.use_per_word_reassignment and n_clusters > 0:
        for i, (wc, cid) in enumerate(zip(word_colors, cluster_ids)):
            wc_lab = rgb_to_lab(np.array(wc, dtype=float))
            cluster_center_lab = rgb_to_lab(np.array(cluster_centers[cid], dtype=float))
            d_to_cluster = delta_e76(wc_lab, cluster_center_lab)
            if d_to_cluster > config.reassignment_threshold_delta_e:
                # This word is an outlier — classify directly
                word_named[i] = nearest_named_color(wc, use_lab=config.use_lab_distance)

    # --- Step 5: snap to black ---
    # Two-level logic:
    #   (a) Palette is fully monochrome (every cluster's nearest named colour
    #       is in snap_black_named_set, i.e. no chromatic clusters at all).
    #       Trust the Sauvola binarization: any word with a non-empty ink
    #       mask is black, regardless of its measured RGB. This handles deep
    #       localised shadows where even local-WB scaling can't lift the ink
    #       reading back to near (0, 0, 0) — the ΔE-based path below would
    #       leave such words classified as DarkGray.
    #   (b) Mixed palette (some chromatic clusters present). Fall back to
    #       the ΔE-based snap on near-black clusters only, leaving Red /
    #       Blue / Green clusters untouched. This is the same logic as
    #       before this commit.
    # cluster_named / cluster_centers_rgb are deliberately left intact so
    # the diagnostic still shows what K-means actually found; only per-word
    # values get overridden.
    n_snapped = 0
    if config.use_snap_to_black and n_clusters > 0:
        pure_black_lab = rgb_to_lab(np.array([0, 0, 0], dtype=float))
        palette_is_monochrome = (
            len(cluster_named) > 0
            and all(name in config.snap_black_named_set for name in cluster_named)
        )

        if palette_is_monochrome:
            # Level (a): trust binarization. Words with empty ink mask keep
            # their (0, 0, 0) fallback and whatever name Stage 4 gave them.
            for i in range(len(word_colors)):
                if had_ink_pixels[i]:
                    word_colors[i] = (0, 0, 0)
                    word_named[i] = "Black"
                    n_snapped += 1
        else:
            # Level (b): ΔE-based snap on near-black clusters only.
            near_black_cluster_ids: set[int] = set()
            for cid, (center, name) in enumerate(zip(cluster_centers, cluster_named)):
                if name not in config.snap_black_named_set:
                    continue
                center_lab = rgb_to_lab(np.array(center, dtype=float))
                if delta_e76(center_lab, pure_black_lab) <= config.snap_black_max_delta_e_from_black:
                    near_black_cluster_ids.add(cid)
            should_snap = (
                len(near_black_cluster_ids) >= 2
                or (
                    len(near_black_cluster_ids) == 1
                    and any(cluster_named[cid] != "Black" for cid in near_black_cluster_ids)
                )
            )
            if should_snap:
                for i, cid in enumerate(cluster_ids):
                    if cid in near_black_cluster_ids:
                        word_colors[i] = (0, 0, 0)
                        word_named[i] = "Black"
                        n_snapped += 1

    return ColorResult(
        word_colors_rgb=word_colors,
        word_named=word_named,
        word_cluster_id=cluster_ids,
        cluster_centers_rgb=cluster_centers,
        cluster_named=cluster_named,
        n_clusters=n_clusters,
        silhouette_score=silhouette,
        paper_color_rgb=paper_after,
        paper_color_before_wb=paper_before,
        n_snapped_to_black=n_snapped,
    )
