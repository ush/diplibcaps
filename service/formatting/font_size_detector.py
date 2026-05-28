"""
Font-size detection algorithm.

Implements the algorithm specified in report §3.5.1:
  1. Anatomical normalization — classify each word into 4 anatomical classes
     (no-ascender/no-descender, only-ascender, only-descender, both) and
     normalize bbox height by the corresponding typographic coefficient.
  2. GMM clustering with K chosen by BIC over K ∈ {1, 2, 3, 4, 5}.
  3. Conversion to points via DPI and quantization to standard DOCX font sizes.
  4. Fallback mode when DPI is unavailable: identify the dominant cluster as
     the body text at 12pt and infer effective DPI from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.mixture import GaussianMixture


# ----------------------------------------------------------------------------
# Anatomical classification
# ----------------------------------------------------------------------------

# Cyrillic + Latin lowercase letters with ascenders (extend beyond x-height
# upward, e.g. 'б', 'в', 'д' have ascenders; reference list per report §3.5.1.2).
ASCENDER_CHARS_LOWER = set("бвдйклтфhklt")

# Cyrillic + Latin lowercase letters with descenders (extend below baseline,
# e.g. 'д', 'р', 'у' in Cyrillic; 'g', 'j', 'p', 'q', 'y' in Latin).
DESCENDER_CHARS_LOWER = set("друфцщgjpqy")

# Anatomical class → typographic coefficient k (per report §3.5.1.2).
# Theoretical values for Times-like fonts: {1: 0.50, 2: 0.72, 3: 0.68, 4: 1.00}.
# Empirical values measured for DejaVu Sans (used by the synthetic generator)
# are noticeably higher for class 1 (short punctuation tokens) and lower for
# class 4 (full-em words):
#   class 1 → 0.72,  class 2 → 0.72,  class 3 → 0.77,  class 4 → 0.87
# We use values close to the empirical ones to give better baseline alignment;
# residual font-specific deviations are absorbed by GMM clustering.
ANATOMICAL_COEFFICIENTS = {1: 0.72, 2: 0.72, 3: 0.77, 4: 0.87}

# Standard DOCX font-size grid (per report §3.5.1.4).
STANDARD_FONT_SIZES_PT = [8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 28, 36, 48, 72]


def classify_anatomy(text: str) -> int:
    """Return anatomical class 1..4 for the given word text.

    Class assignment:
      - any uppercase letter or any ASCENDER_CHARS_LOWER character → has_ascender
      - any DESCENDER_CHARS_LOWER character → has_descender
      - combine into 4-way class
    """
    has_ascender = False
    has_descender = False
    for ch in text:
        if ch.isupper():
            has_ascender = True
        else:
            ch_lower = ch.lower()
            if ch_lower in ASCENDER_CHARS_LOWER:
                has_ascender = True
            if ch_lower in DESCENDER_CHARS_LOWER:
                has_descender = True
    if has_ascender and has_descender:
        return 4
    if has_ascender:
        return 2
    if has_descender:
        return 3
    return 1


# ----------------------------------------------------------------------------
# Word dataclass
# ----------------------------------------------------------------------------

@dataclass
class Word:
    """A single word for font-size detection.

    Only `text` and `bbox` are required. Other fields are kept for compatibility
    with the broader pipeline (paragraph alignment etc.).
    """

    text: str
    bbox: list[int]  # [x, y, w, h]
    id: Optional[int] = None

    @property
    def height(self) -> int:
        return int(self.bbox[3])


# ----------------------------------------------------------------------------
# Algorithm configuration
# ----------------------------------------------------------------------------

@dataclass
class FontSizeConfig:
    """Tunable parameters of the font-size detector."""

    # GMM K-selection range
    k_min: int = 1
    k_max: int = 5

    # Reproducibility
    random_state: int = 42

    # Fallback assumption: body text font size (used when DPI is unknown).
    fallback_body_pt: int = 12

    # Filter out words shorter than this in characters — they are too noisy.
    # (Single-letter abbreviations like "г." get included anyway via the bbox.)
    min_word_chars: int = 1

    # Minimum number of words to fit a GMM. With fewer words, return raw heights
    # without clustering.
    min_words_for_gmm: int = 5

    # Ablation toggles
    use_anatomical_normalization: bool = True
    use_gmm_clustering: bool = True
    use_quantization: bool = True

    # Close-cluster merge (post-GMM, pre-quantization). GMM with BIC tends to
    # over-split a single physical font size into 2-3 sub-clusters when there
    # is residual anatomical variance after normalization (e.g. uppercase
    # vs. descender words don't quite collapse onto the same h/k). The result:
    # one body-text size lands as two raw centers like 10.3pt and 11.7pt, the
    # standard-grid quantizer sends them to 10 and 12, and the DOCX shows
    # spurious size variation. After merge, any two cluster centers closer
    # than `close_cluster_merge_threshold_pt` collapse via single-linkage
    # iteration, and every word in the merged cluster shares one quantized
    # predicted_pt.
    use_close_cluster_merge: bool = True
    close_cluster_merge_threshold_pt: float = 1.5


# ----------------------------------------------------------------------------
# Algorithm: three stages + optional fallback
# ----------------------------------------------------------------------------

@dataclass
class FontSizeResult:
    """Per-word and per-cluster output of the algorithm."""

    # Per-word predictions, aligned with input word order.
    predicted_pt: list[int]  # quantized to STANDARD_FONT_SIZES_PT
    predicted_pt_raw: list[float]  # un-quantized, in pt
    cluster_id: list[int]  # which GMM cluster each word was assigned to
    normalized_height: list[float]  # the ~h_i value per word
    anatomical_class: list[int]  # 1..4 per word

    # Cluster-level info
    cluster_centers_norm: list[float]  # ~h centers of each cluster
    cluster_sizes: list[int]  # number of words per cluster
    cluster_centers_pt: list[float]  # cluster centers in points (unquantized)

    # Diagnostics
    n_clusters: int
    used_fallback: bool
    effective_dpi: float
    bic_scores: dict[int, float] = field(default_factory=dict)


def _normalize_heights(words: list[Word], config: FontSizeConfig) -> tuple[list[float], list[int]]:
    """Step 1: anatomical normalization.

    Returns (normalized_heights, anatomical_classes).
    With use_anatomical_normalization=False, returns raw heights and class=1 for all.
    """
    classes = [classify_anatomy(w.text) for w in words]
    if config.use_anatomical_normalization:
        normalized = [w.height / ANATOMICAL_COEFFICIENTS[c] for w, c in zip(words, classes)]
    else:
        normalized = [float(w.height) for w in words]
    return normalized, classes


def _fit_gmm_with_bic(values: np.ndarray, config: FontSizeConfig) -> tuple[GaussianMixture, int, dict]:
    """Step 2: fit GMM with K selected by BIC.

    Returns (best_model, best_k, dict_of_bic_scores).
    """
    bic_scores = {}
    best_model = None
    best_k = config.k_min
    best_bic = np.inf
    values_2d = values.reshape(-1, 1)
    k_max = min(config.k_max, len(values))  # can't have more clusters than points
    for k in range(config.k_min, k_max + 1):
        try:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=config.random_state,
                n_init=3,
                max_iter=200,
            )
            gmm.fit(values_2d)
            bic = gmm.bic(values_2d)
            bic_scores[k] = bic
            if bic < best_bic:
                best_bic = bic
                best_k = k
                best_model = gmm
        except Exception:
            # GMM fit can fail with very few points or singular covariance;
            # keep going and use whichever K succeeded.
            continue
    return best_model, best_k, bic_scores


def _quantize_to_grid(value_pt: float) -> int:
    """Step 3 (quantization): snap to nearest standard DOCX font size."""
    arr = np.asarray(STANDARD_FONT_SIZES_PT)
    idx = int(np.argmin(np.abs(arr - value_pt)))
    return int(arr[idx])


def _merge_close_clusters(
    cluster_id: list[int],
    cluster_centers_pt: list[float],
    cluster_sizes: list[int],
    cluster_centers_norm: list[float],
    threshold_pt: float,
) -> tuple[list[int], list[float], list[int], list[float]]:
    """Iteratively single-linkage merge pairs of clusters closer than threshold.

    Each round, find the closest pair of currently-active cluster centers
    (in pt); if that distance is below `threshold_pt`, merge them — size-weighted
    average for the merged center, summed sizes — and keep going. Stop when
    no pair is closer than the threshold or only one cluster remains.

    Returns the new (cluster_id, centers_pt, sizes, centers_norm) with
    cluster IDs renumbered contiguously from 0.
    """
    if len(cluster_centers_pt) <= 1:
        return cluster_id, cluster_centers_pt, cluster_sizes, cluster_centers_norm

    n_orig = len(cluster_centers_pt)
    parent = list(range(n_orig))
    centers_pt = list(cluster_centers_pt)
    centers_norm = list(cluster_centers_norm)
    sizes = list(cluster_sizes)

    def find_root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    while True:
        active_roots = sorted({find_root(i) for i in range(n_orig)})
        if len(active_roots) <= 1:
            break
        best_pair = None
        best_dist = float("inf")
        for a in range(len(active_roots)):
            for b in range(a + 1, len(active_roots)):
                ra, rb = active_roots[a], active_roots[b]
                d = abs(centers_pt[ra] - centers_pt[rb])
                if d < best_dist:
                    best_dist = d
                    best_pair = (ra, rb)
        if best_pair is None or best_dist >= threshold_pt:
            break
        ra, rb = best_pair
        total_size = sizes[ra] + sizes[rb]
        if total_size > 0:
            centers_pt[ra] = (
                centers_pt[ra] * sizes[ra] + centers_pt[rb] * sizes[rb]
            ) / total_size
            centers_norm[ra] = (
                centers_norm[ra] * sizes[ra] + centers_norm[rb] * sizes[rb]
            ) / total_size
        sizes[ra] = total_size
        sizes[rb] = 0
        parent[rb] = ra

    root_for_word = [find_root(cid) for cid in cluster_id]
    unique_roots = sorted(set(root_for_word))
    root_to_new_id = {r: i for i, r in enumerate(unique_roots)}

    new_cluster_id = [root_to_new_id[r] for r in root_for_word]
    new_cluster_centers_pt = [centers_pt[r] for r in unique_roots]
    new_cluster_centers_norm = [centers_norm[r] for r in unique_roots]
    new_cluster_sizes = [sizes[r] for r in unique_roots]

    return new_cluster_id, new_cluster_centers_pt, new_cluster_sizes, new_cluster_centers_norm


def detect_font_sizes(
    words: list[Word],
    dpi: Optional[float] = None,
    config: Optional[FontSizeConfig] = None,
) -> FontSizeResult:
    """Run the full font-size detection pipeline on a list of words.

    Args:
      words: list of Word objects with text and bbox.
      dpi: known DPI of the source image. If None, fallback mode is used.
      config: optional FontSizeConfig (default if None).
    """
    config = config or FontSizeConfig()

    if not words:
        return FontSizeResult(
            predicted_pt=[], predicted_pt_raw=[], cluster_id=[],
            normalized_height=[], anatomical_class=[],
            cluster_centers_norm=[], cluster_sizes=[], cluster_centers_pt=[],
            n_clusters=0, used_fallback=(dpi is None), effective_dpi=dpi or 0.0,
        )

    # --- Step 1: anatomical normalization ---
    normalized, classes = _normalize_heights(words, config)
    norm_arr = np.asarray(normalized, dtype=float)

    # --- Step 2: GMM clustering ---
    used_gmm = config.use_gmm_clustering and len(words) >= config.min_words_for_gmm
    if used_gmm:
        gmm, n_clusters, bic_scores = _fit_gmm_with_bic(norm_arr, config)
        if gmm is None:
            used_gmm = False
            bic_scores = {}
    else:
        bic_scores = {}

    if used_gmm:
        # Assign each word to the most likely component.
        proba = gmm.predict_proba(norm_arr.reshape(-1, 1))
        assignments = np.argmax(proba, axis=1)
        centers = gmm.means_.flatten()
        # Replace each word's normalized height with its cluster center.
        words_normalized = centers[assignments]
        cluster_id = assignments.tolist()
        # Cluster centers
        unique_clusters = sorted(set(assignments))
        cluster_centers_norm = [float(centers[c]) for c in unique_clusters]
        cluster_sizes = [int(np.sum(assignments == c)) for c in unique_clusters]
    else:
        # No clustering — use individual normalized heights directly.
        words_normalized = norm_arr
        cluster_id = list(range(len(words)))
        cluster_centers_norm = normalized
        cluster_sizes = [1] * len(words)
        n_clusters = len(words)

    # --- Step 3: convert to points via DPI, with fallback ---
    used_fallback = (dpi is None)
    if dpi is None:
        # Fallback: assume the largest cluster is body text at fallback_body_pt.
        if cluster_sizes:
            largest_cluster_idx = int(np.argmax(cluster_sizes))
            body_center_px = cluster_centers_norm[largest_cluster_idx]
            # Effective DPI from formula: D_eff = mu_body * 72 / s_body
            effective_dpi = body_center_px * 72.0 / config.fallback_body_pt
        else:
            effective_dpi = 150.0  # arbitrary safe default
    else:
        effective_dpi = float(dpi)

    # Compute pt for each word
    predicted_pt_raw = (words_normalized * 72.0 / effective_dpi).tolist()

    # Cluster centers in pt (initial, pre-merge).
    cluster_centers_pt = [c * 72.0 / effective_dpi for c in cluster_centers_norm]

    # --- Merge close clusters (post-GMM, pre-quantization) ---
    if config.use_close_cluster_merge and n_clusters > 1:
        cluster_id, cluster_centers_pt, cluster_sizes, cluster_centers_norm = _merge_close_clusters(
            cluster_id, cluster_centers_pt, cluster_sizes, cluster_centers_norm,
            threshold_pt=config.close_cluster_merge_threshold_pt,
        )
        n_clusters = len(cluster_centers_pt)

    # --- Quantization to standard grid ---
    # When merge is on, each word inherits its (merged) cluster's quantized pt,
    # so words that GMM/BIC split into adjacent sub-clusters of one physical
    # size land on the same DOCX value. Without merge, fall back to per-word
    # quantization of predicted_pt_raw (the report's original behaviour).
    if config.use_quantization:
        if config.use_close_cluster_merge:
            cluster_predicted_pt = [_quantize_to_grid(c) for c in cluster_centers_pt]
            predicted_pt = [cluster_predicted_pt[cid] for cid in cluster_id]
        else:
            predicted_pt = [_quantize_to_grid(v) for v in predicted_pt_raw]
    else:
        predicted_pt = [int(round(v)) for v in predicted_pt_raw]

    return FontSizeResult(
        predicted_pt=predicted_pt,
        predicted_pt_raw=predicted_pt_raw,
        cluster_id=cluster_id,
        normalized_height=normalized,
        anatomical_class=classes,
        cluster_centers_norm=cluster_centers_norm,
        cluster_sizes=cluster_sizes,
        cluster_centers_pt=cluster_centers_pt,
        n_clusters=n_clusters,
        used_fallback=used_fallback,
        effective_dpi=effective_dpi,
        bic_scores=bic_scores,
    )
