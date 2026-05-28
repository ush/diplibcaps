"""
Font-style detection algorithm: bold + italic detectors.

Implements the algorithm specified in report §3.5.2:
  Bold detector:
    1. Sauvola binarization → ink mask
    2. Skeletonize ink mask
    3. Distance transform: width along skeleton
    4. tau_i = 2 * median(D over skeleton)
    5. tilde_tau_i = tau_i / h_i  (normalized stroke width)
    6. Bimodality test + adaptive Gaussian-mixture threshold

  Italic detector:
    1. Same binarization + skeleton
    2. Decompose skeleton into connected components
    3. PCA orientation of each component
    4. Filter: |theta| < 30°, length > 0.6 * h_i
    5. theta_word = median over filtered components
    6. Subtract global median (deskew compensation)
    7. Bimodality test + adaptive threshold
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger


# ----------------------------------------------------------------------------
# Word dataclass
# ----------------------------------------------------------------------------

@dataclass
class Word:
    text: str
    bbox: list[int]  # [x, y, w, h]
    id: Optional[int] = None
    # Optional: font-size cluster id for per-kegel grouping (per report §3.5.2.1)
    font_size_cluster_id: Optional[int] = None

    @property
    def height(self) -> int:
        return int(self.bbox[3])


# ----------------------------------------------------------------------------
# Algorithm configuration
# ----------------------------------------------------------------------------

@dataclass
class FontStyleConfig:
    """Tunable parameters of bold + italic detectors."""

    # Sauvola binarization
    sauvola_window: int = 15
    sauvola_k: float = 0.2

    # Bold thresholds: fixed values used as fallback when adaptive analysis
    # fails. Spec value 0.10 fits Times-like fonts; DejaVu Sans regular has
    # tilde_tau ≈ 0.17, so 0.10 misclassifies everything as bold. Empirical
    # value 0.18 lies between DejaVu regular (~0.17) and bold (~0.24).
    bold_fixed_threshold: float = 0.18

    # Italic thresholds: empirical value 8° for DejaVu Sans Oblique
    # (raw italic angle ≈ 11°, regular angle noise ≈ 0-4°).
    italic_fixed_threshold_deg: float = 8.0

    # Bimodality coefficient (BC) threshold. Spec value 5/9 ≈ 0.556 (Sarle).
    # On real noisy documents with DejaVu Sans, BC for bold/regular mixtures
    # often falls just below this threshold (~0.50-0.54), causing the algorithm
    # to incorrectly conclude unimodality. Empirical value 0.45 keeps the test
    # informative for documents with majority-regular + minority-bold
    # without falsely triggering on genuinely unimodal cases.
    bimodality_threshold: float = 0.45

    # Italic detector parameters
    # Search range: ±italic_max_angle_deg for the optimal shear angle.
    italic_max_angle_deg: float = 25.0

    # Legacy params from the original PCA-on-skeleton-components approach.
    # The current implementation uses shear-projection variance (more robust
    # to skeleton fragmentation in Cyrillic). Kept for ablation comparison.
    italic_min_length_ratio: float = 0.3
    italic_use_filtering: bool = True

    # Minimum number of words required to fit a Gaussian mixture; below this,
    # use a fixed threshold.
    min_words_for_mixture: int = 20

    # Minimum bbox size for which we'll attempt analysis (smaller words skipped)
    min_word_height: int = 6

    # Ablation toggles
    use_per_kegel_clustering: bool = False  # default: global analysis
    use_global_skew_compensation: bool = True   # subtract median angle
    use_adaptive_threshold: bool = True    # else fixed
    bold_use_median: bool = True           # else use mean
    italic_use_filtering: bool = True      # if False, use all skeleton components

    # Minimum adaptive-threshold floors. Adaptive analysis (GMM on a bimodal
    # distribution) can find "modes" inside a single homogeneous cluster when
    # deskew residuals or OCR-bbox noise smear the angle/tilde-tau distribution
    # over a few degrees / 0.05 units. The resulting threshold sits somewhere
    # in the middle of that single cluster and flips ~half of regular words
    # into italic/bold. The floors below are the physical detectability limit
    # — anything tighter is almost certainly spurious.
    adaptive_threshold_floor_italic_deg: float = 6.0
    adaptive_threshold_floor_bold: float = 0.15

    # Sanity check: if more than this fraction of words ends up classified as
    # bold/italic AND the threshold was clamped to its floor (i.e. adaptive
    # analysis already failed), revert the whole document to regular for that
    # attribute. The threshold-near-floor gate is what distinguishes "the
    # detector failed and produced a low threshold" from "the document is
    # genuinely mostly italic/bold" (rare but real for some headings or stylized
    # text), where the adaptive threshold settles at a high value (e.g. 12°).
    use_sanity_check: bool = True
    sanity_max_italic_fraction: float = 0.60
    sanity_max_bold_fraction: float = 0.60
    # Threshold is considered "near floor" when it is below floor * this factor.
    sanity_near_floor_factor: float = 1.25


@dataclass
class FontStyleResult:
    """Output of bold + italic detection."""

    # Per-word predictions (aligned with input order):
    is_bold: list[bool]
    is_italic: list[bool]

    # Continuous scores (for ROC analysis):
    tilde_tau: list[float]       # normalized stroke width
    theta_corr: list[float]      # corrected italic angle in degrees
    raw_theta: list[float]       # uncorrected angle (for diagnostics)

    # Diagnostics
    bold_threshold_used: float
    italic_threshold_used_deg: float
    bold_is_bimodal: bool
    italic_is_bimodal: bool
    bold_bc: float
    italic_bc: float
    global_skew_deg: float
    # Sanity-check fired and forced all is_bold / is_italic back to False:
    sanity_bold_reverted: bool = False
    sanity_italic_reverted: bool = False


# ----------------------------------------------------------------------------
# Bimodality coefficient (per report §3.5.2.1)
# ----------------------------------------------------------------------------

def bimodality_coefficient(values: np.ndarray) -> float:
    """Compute Sarle's BC = (g^2 + 1) / (k + 3(n-1)^2 / ((n-2)(n-3))).

    g — sample skewness; k — sample excess kurtosis; n — sample size.
    Values > 5/9 indicate likely bimodality.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 4:
        return float("nan")
    mean = arr.mean()
    std = arr.std(ddof=0)
    if std < 1e-9:
        return float("nan")
    z = (arr - mean) / std
    g = (z ** 3).mean()                    # skewness
    k = (z ** 4).mean() - 3                # excess kurtosis
    denom = k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    if abs(denom) < 1e-9:
        return float("nan")
    return float((g ** 2 + 1) / denom)


def gaussian_mixture_threshold(values: np.ndarray, random_state: int = 42) -> Optional[float]:
    """Fit 2-component Gaussian mixture; return decision boundary between the two means.

    NB: in the original spec the boundary is the crossing point of densities
    (where posterior probabilities are equal). On highly imbalanced data
    (e.g. 250 regular vs 3 italic words) the GMM under-estimates the minority
    component's variance and the crossing point sits very close to the majority
    mean. Using the midpoint between means is more robust in this case.
    Returns None if fit fails.
    """
    from sklearn.mixture import GaussianMixture
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    if len(arr) < 4:
        return None
    try:
        gmm = GaussianMixture(n_components=2, random_state=random_state, n_init=3)
        gmm.fit(arr)
    except Exception:
        return None

    means = gmm.means_.flatten()
    if len(means) < 2:
        return None
    # Midpoint between cluster means — robust to unequal cluster sizes/variances.
    return float((means[0] + means[1]) / 2)


# ----------------------------------------------------------------------------
# Sauvola binarization (shared with color detector — kept here for independence)
# ----------------------------------------------------------------------------

def sauvola_threshold(gray: np.ndarray, window: int = 15, k: float = 0.2,
                      r: float = 128.0) -> np.ndarray:
    """Sauvola adaptive thresholding. Returns boolean mask: True where ink."""
    from scipy.ndimage import uniform_filter
    gray = gray.astype(float)
    mean = uniform_filter(gray, size=window, mode="reflect")
    mean_sq = uniform_filter(gray * gray, size=window, mode="reflect")
    var = np.clip(mean_sq - mean * mean, 0, None)
    std = np.sqrt(var)
    threshold = mean * (1.0 + k * (std / r - 1.0))
    return gray < threshold


# ----------------------------------------------------------------------------
# Bold feature: normalized stroke width
# ----------------------------------------------------------------------------

def stroke_width_normalized(
    image_rgb: np.ndarray,
    bbox: list[int],
    config: FontStyleConfig,
) -> Optional[float]:
    """Compute tilde_tau = tau / h for a word bbox.

    Returns None if the bbox is too small or no skeleton extracted.
    """
    from skimage.morphology import skeletonize
    from scipy.ndimage import distance_transform_edt

    x, y, w, h = bbox
    if h < config.min_word_height:
        return None
    H, W = image_rgb.shape[:2]
    pad = max(1, config.sauvola_window // 2)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None

    crop = image_rgb[y0:y1, x0:x1]
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return None

    gray = (0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2])
    mask = sauvola_threshold(gray, window=config.sauvola_window, k=config.sauvola_k)

    # Trim back to the inner bbox
    inner_x0 = x - x0
    inner_y0 = y - y0
    inner_x1 = inner_x0 + w
    inner_y1 = inner_y0 + h
    mask_inner = mask[inner_y0:inner_y1, inner_x0:inner_x1]

    if mask_inner.sum() < 5:
        return None

    # Skeleton + distance transform
    skel = skeletonize(mask_inner)
    if skel.sum() < 2:
        return None
    dt = distance_transform_edt(mask_inner)  # distance from each ink pixel to background
    skel_distances = dt[skel]  # widths along skeleton
    if len(skel_distances) == 0:
        return None

    if config.bold_use_median:
        tau = 2.0 * float(np.median(skel_distances))
    else:
        tau = 2.0 * float(np.mean(skel_distances))

    return tau / float(h)


# ----------------------------------------------------------------------------
# Italic feature: angle of vertical strokes via PCA on skeleton components
# ----------------------------------------------------------------------------

def italic_angle_deg(
    image_rgb: np.ndarray,
    bbox: list[int],
    config: FontStyleConfig,
) -> Optional[float]:
    """Compute italic-angle in degrees using shear-projection variance.

    For each candidate shear angle φ in [-italic_max_angle_deg, +italic_max_angle_deg]:
    apply horizontal shear x' = x - tan(φ) · (y - y_center) and project the
    ink pixels onto the x' axis. The shear angle that maximizes column-profile
    variance is the one that "vertical-aligns" the strokes of the glyphs:
    italic strokes are vertically aligned when we cancel their slant.

    This replaces the spec's PCA-on-skeleton-components approach (which works
    poorly for Cyrillic — glyph intersections fragment the skeleton into 100+
    tiny components that fail the filter). Shear-projection is the standard
    OCR method for italic detection and is robust to skeleton fragmentation.

    Returns None if the bbox is too small or no ink found.
    """
    x, y, w, h = bbox
    if h < config.min_word_height:
        return None
    H, W = image_rgb.shape[:2]
    pad = max(1, config.sauvola_window // 2)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None

    crop = image_rgb[y0:y1, x0:x1]
    gray = (0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2])
    mask = sauvola_threshold(gray, window=config.sauvola_window, k=config.sauvola_k)

    inner_x0 = x - x0
    inner_y0 = y - y0
    inner_x1 = inner_x0 + w
    inner_y1 = inner_y0 + h
    mask_inner = mask[inner_y0:inner_y1, inner_x0:inner_x1]

    if mask_inner.sum() < 10:
        return None

    ys_arr, xs_arr = np.where(mask_inner)
    if len(xs_arr) < 10:
        return None
    y_center = (float(ys_arr.min()) + float(ys_arr.max())) / 2.0

    max_angle = config.italic_max_angle_deg
    # Search range: ±max_angle, step 1°. We pick the angle that maximizes the
    # variance of the column profile (sum of ink pixels per column) after
    # applying the inverse shear.
    angles = np.arange(-max_angle, max_angle + 1, 1.0)
    best_phi = 0.0
    best_var = -1.0
    for phi in angles:
        tan_phi = np.tan(np.radians(float(phi)))
        sheared_x = xs_arr - tan_phi * (ys_arr - y_center)
        x_int = sheared_x.astype(np.int32)
        x_min, x_max = int(x_int.min()), int(x_int.max())
        if x_max <= x_min:
            continue
        profile = np.bincount(x_int - x_min, minlength=x_max - x_min + 1)
        v = float(profile.var())
        if v > best_var:
            best_var = v
            best_phi = float(phi)

    return best_phi


# ----------------------------------------------------------------------------
# Top-level pipeline
# ----------------------------------------------------------------------------

def detect_font_styles(
    image_rgb: np.ndarray,
    words: list[Word],
    config: Optional[FontStyleConfig] = None,
) -> FontStyleResult:
    """Run bold + italic detection on a list of words from one document image."""
    config = config or FontStyleConfig()

    # --- Per-word features ---
    tilde_tau: list[Optional[float]] = []
    raw_theta: list[Optional[float]] = []
    for w in words:
        tilde_tau.append(stroke_width_normalized(image_rgb, w.bbox, config))
        raw_theta.append(italic_angle_deg(image_rgb, w.bbox, config))

    # Fill missing values for downstream array work
    tilde_tau_filled = [v if v is not None else float("nan") for v in tilde_tau]
    raw_theta_filled = [v if v is not None else float("nan") for v in raw_theta]
    tilde_tau_arr = np.asarray(tilde_tau_filled)
    raw_theta_arr = np.asarray(raw_theta_filled)

    # --- Italic: subtract global median angle (deskew compensation) ---
    valid_thetas = raw_theta_arr[~np.isnan(raw_theta_arr)]
    if config.use_global_skew_compensation and len(valid_thetas) > 0:
        global_skew = float(np.median(valid_thetas))
    else:
        global_skew = 0.0
    theta_corr_arr = raw_theta_arr - global_skew

    # --- Bold threshold ---
    valid_tau = tilde_tau_arr[~np.isnan(tilde_tau_arr)]
    bold_bc = bimodality_coefficient(valid_tau) if len(valid_tau) >= 4 else float("nan")
    bold_is_bimodal = (not np.isnan(bold_bc)) and bold_bc > config.bimodality_threshold

    if (config.use_adaptive_threshold
            and bold_is_bimodal
            and len(valid_tau) >= config.min_words_for_mixture):
        bold_thr = gaussian_mixture_threshold(valid_tau)
        if bold_thr is None:
            bold_thr = config.bold_fixed_threshold
        # Floor: don't let the adaptive threshold fall below the physical
        # detectability minimum (avoids spurious GMM "modes" inside a single
        # regular-word cluster).
        bold_thr = max(bold_thr, config.adaptive_threshold_floor_bold)
    else:
        # Unimodal or insufficient data: use median as one-vs-all decision
        # (если медиана < fixed threshold → весь документ regular; иначе bold)
        bold_thr = config.bold_fixed_threshold

    # --- Italic threshold ---
    valid_theta_corr = theta_corr_arr[~np.isnan(theta_corr_arr)]
    italic_bc = bimodality_coefficient(np.abs(valid_theta_corr)) if len(valid_theta_corr) >= 4 else float("nan")
    italic_is_bimodal = (not np.isnan(italic_bc)) and italic_bc > config.bimodality_threshold

    if (config.use_adaptive_threshold
            and italic_is_bimodal
            and len(valid_theta_corr) >= config.min_words_for_mixture):
        italic_thr = gaussian_mixture_threshold(np.abs(valid_theta_corr))
        if italic_thr is None:
            italic_thr = config.italic_fixed_threshold_deg
        # Floor: same rationale as bold above. The most common failure mode
        # on photographs of regular-text pages is GMM splitting the [0°, 6°]
        # deskew-residual cluster into "low" and "high" sub-modes, settling
        # the threshold at ~3-4° and flagging half the document as italic.
        italic_thr = max(italic_thr, config.adaptive_threshold_floor_italic_deg)
    else:
        italic_thr = config.italic_fixed_threshold_deg

    # --- Per-word decisions ---
    is_bold = []
    is_italic = []
    for tau, theta_c in zip(tilde_tau_arr, theta_corr_arr):
        # Bold
        if np.isnan(tau):
            is_bold.append(False)
        else:
            is_bold.append(bool(tau > bold_thr))
        # Italic — note: theta_c can be positive or negative; we test |theta|
        if np.isnan(theta_c):
            is_italic.append(False)
        else:
            is_italic.append(bool(abs(theta_c) > italic_thr))

    # --- Sanity check: catch runaway misclassification ---
    # Fires only when BOTH (a) most of the document was flagged as the
    # attribute and (b) the threshold ended up near its floor — i.e. the
    # adaptive analysis already gave up. A genuinely all-italic / all-bold
    # document settles the adaptive threshold at a much higher value, so it
    # passes this gate untouched.
    sanity_bold_reverted = False
    sanity_italic_reverted = False
    if config.use_sanity_check and len(is_bold) > 0:
        bold_thr_near_floor = (
            bold_thr < config.adaptive_threshold_floor_bold * config.sanity_near_floor_factor
        )
        bold_fraction = sum(is_bold) / len(is_bold)
        if bold_fraction > config.sanity_max_bold_fraction and bold_thr_near_floor:
            logger.warning(
                f"font_style: {bold_fraction:.1%} of words classified as bold "
                f"with threshold {bold_thr:.3f} near floor "
                f"{config.adaptive_threshold_floor_bold:.3f}; reverting all to regular "
                f"(suspected adaptive-threshold failure)"
            )
            is_bold = [False] * len(is_bold)
            sanity_bold_reverted = True

        italic_thr_near_floor = (
            italic_thr < config.adaptive_threshold_floor_italic_deg * config.sanity_near_floor_factor
        )
        italic_fraction = sum(is_italic) / len(is_italic)
        if italic_fraction > config.sanity_max_italic_fraction and italic_thr_near_floor:
            logger.warning(
                f"font_style: {italic_fraction:.1%} of words classified as italic "
                f"with threshold {italic_thr:.2f}° near floor "
                f"{config.adaptive_threshold_floor_italic_deg:.2f}°; reverting all to regular "
                f"(suspected adaptive-threshold failure)"
            )
            is_italic = [False] * len(is_italic)
            sanity_italic_reverted = True

    return FontStyleResult(
        is_bold=is_bold,
        is_italic=is_italic,
        tilde_tau=tilde_tau_filled,
        theta_corr=theta_corr_arr.tolist(),
        raw_theta=raw_theta_filled,
        bold_threshold_used=float(bold_thr),
        italic_threshold_used_deg=float(italic_thr),
        bold_is_bimodal=bool(bold_is_bimodal),
        italic_is_bimodal=bool(italic_is_bimodal),
        bold_bc=float(bold_bc) if not np.isnan(bold_bc) else 0.0,
        italic_bc=float(italic_bc) if not np.isnan(italic_bc) else 0.0,
        global_skew_deg=float(global_skew),
        sanity_bold_reverted=sanity_bold_reverted,
        sanity_italic_reverted=sanity_italic_reverted,
    )
