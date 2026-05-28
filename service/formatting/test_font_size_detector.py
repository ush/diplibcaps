"""Tests for service.formatting.font_size_detector — close-cluster merge.

Focused on the post-GMM merge step added after 153.jpg's "one body font
classified as three sizes (8/10/12 pt)" failure. GMM/BIC can over-split a
single physical font size into 2-3 sub-clusters due to residual anatomical
variance after normalization; the merge collapses sub-clusters that are
closer than `close_cluster_merge_threshold_pt` apart and quantizes every
word in a merged cluster to one shared standard pt.
"""
from __future__ import annotations

import numpy as np
import pytest

from service.formatting.font_size_detector import (
    FontSizeConfig,
    Word,
    _merge_close_clusters,
    detect_font_sizes,
)


# DPI=300 keeps the integer-pixel quantization noise small enough that target
# pts of 10.3 and 11.7 survive rounding (h_px ≈ 31 vs 35 for class 1 → measured
# back as 10.33 and 11.67 pt, Δ=1.34 below the 1.5 pt merge threshold). At
# DPI=150 the same targets round to h_px=15 vs 18 and measure back as 10.0
# and 12.0, which is exactly Δ=2.0 — above threshold — so the integration
# tests wouldn't exercise the merge.
DPI = 300.0
COEFF_CLASS1 = 0.72


def _word_at_pt(target_pt: float, idx: int) -> Word:
    """Synthesize a class-1 word (no ascender, no descender) whose bbox
    height corresponds to `target_pt` at DPI=150."""
    h_px = int(round(target_pt * (DPI / 72.0) * COEFF_CLASS1))
    # Text "оо" is all class-1 lowercase, no ascender/descender.
    return Word(text="оо", bbox=[10 + idx * 20, 10, 14, h_px], id=idx)


def _word_at_pt_jittered(target_pt: float, jitter_px: int, idx: int) -> Word:
    """Same as _word_at_pt but adds ±jitter_px to bbox height to create
    intra-cluster variance GMM can latch onto."""
    h_px = int(round(target_pt * (DPI / 72.0) * COEFF_CLASS1)) + jitter_px
    return Word(text="оо", bbox=[10 + idx * 20, 10, 14, h_px], id=idx)


# ---------------------------------------------------------------------------
# _merge_close_clusters unit behaviour (pure function, no detector).
# ---------------------------------------------------------------------------

def test_merge_collapses_two_close_centers():
    cluster_id = [0, 0, 0, 1, 1]
    centers_pt = [10.3, 11.7]
    sizes = [3, 2]
    centers_norm = [21.5, 24.4]

    new_id, new_pt, new_sizes, new_norm = _merge_close_clusters(
        cluster_id, centers_pt, sizes, centers_norm, threshold_pt=1.5
    )
    assert new_id == [0, 0, 0, 0, 0]
    assert len(new_pt) == 1
    assert new_sizes == [5]
    # Size-weighted average: (10.3*3 + 11.7*2)/5 = 10.86.
    assert new_pt[0] == pytest.approx(10.86, abs=0.01)


def test_merge_leaves_distant_centers_alone():
    cluster_id = [0, 1, 1]
    centers_pt = [10.0, 16.0]
    sizes = [1, 2]
    centers_norm = [20.0, 33.0]

    new_id, new_pt, new_sizes, new_norm = _merge_close_clusters(
        cluster_id, centers_pt, sizes, centers_norm, threshold_pt=1.5
    )
    assert new_id == cluster_id
    assert new_pt == centers_pt
    assert new_sizes == sizes


def test_merge_cascades_then_stops_when_next_pair_exceeds_threshold():
    """Three clusters at 9.8 / 11.2 / 12.5 pt with size 10 each.
    Round 1 collapses 11.2 + 12.5 (Δ=1.3) → 11.85 pt.
    Round 2: |9.8 − 11.85| = 2.05 ≥ 1.5 → stop. Two clusters survive."""
    cluster_id = [0] * 10 + [1] * 10 + [2] * 10
    centers_pt = [9.8, 11.2, 12.5]
    sizes = [10, 10, 10]
    centers_norm = [20.0, 23.0, 25.5]

    new_id, new_pt, new_sizes, new_norm = _merge_close_clusters(
        cluster_id, centers_pt, sizes, centers_norm, threshold_pt=1.5
    )
    assert len(new_pt) == 2
    # Cluster centers sorted by the order roots are visited; check by content.
    pts_sorted = sorted(new_pt)
    assert pts_sorted[0] == pytest.approx(9.8, abs=0.01)
    assert pts_sorted[1] == pytest.approx(11.85, abs=0.01)
    # Original cluster 0 stays alone (10 words). Original clusters 1+2 merge
    # into one with 20 words.
    sizes_sorted = sorted(new_sizes)
    assert sizes_sorted == [10, 20]


def test_merge_no_op_for_single_cluster():
    out = _merge_close_clusters([0, 0, 0], [12.0], [3], [25.0], threshold_pt=1.5)
    assert out == ([0, 0, 0], [12.0], [3], [25.0])


# ---------------------------------------------------------------------------
# Integration: merge is wired into detect_font_sizes and reaches predicted_pt.
# ---------------------------------------------------------------------------

def test_close_clusters_collapse_to_one_quantized_size():
    """30 class-1 words split into two GMM-distinguishable groups at ~10.3 pt
    and ~11.7 pt. Without merge: predicted_pt would split between 10 and 12.
    With merge: every word lands on one standard size (11 or 12 depending on
    the size-weighted center)."""
    rng = np.random.default_rng(0)
    words: list[Word] = []
    # 15 words near 10.3 pt — ±1 px jitter so GMM has variance to fit.
    for i in range(15):
        jitter = int(rng.integers(-1, 2))
        words.append(_word_at_pt_jittered(10.3, jitter, idx=i))
    # 15 words near 11.7 pt.
    for i in range(15):
        jitter = int(rng.integers(-1, 2))
        words.append(_word_at_pt_jittered(11.7, jitter, idx=15 + i))

    result = detect_font_sizes(words, dpi=DPI)
    assert result.n_clusters == 1, (
        f"merge should collapse the two close clusters; "
        f"got n_clusters={result.n_clusters}, centers={result.cluster_centers_pt}"
    )
    # All words share one quantized predicted_pt.
    assert len(set(result.predicted_pt)) == 1, (
        f"all words should land on one standard size; got {sorted(set(result.predicted_pt))}"
    )
    # And that one size lives in the standard grid neighbourhood (11 pt is in
    # the grid, so the size-weighted center ~11.0 should quantize to 11).
    assert result.predicted_pt[0] in (10, 11, 12)


def test_far_clusters_preserved_through_detector():
    """30 words split at 10 pt vs 16 pt — Δ=6 pt >> 1.5, both clusters survive
    and quantize to distinct standard sizes."""
    rng = np.random.default_rng(1)
    words: list[Word] = []
    for i in range(15):
        words.append(_word_at_pt_jittered(10.0, int(rng.integers(-1, 2)), idx=i))
    for i in range(15):
        words.append(_word_at_pt_jittered(16.0, int(rng.integers(-1, 2)), idx=15 + i))

    result = detect_font_sizes(words, dpi=DPI)
    assert result.n_clusters >= 2, (
        f"distant clusters must NOT merge; got n_clusters={result.n_clusters}"
    )
    distinct = sorted(set(result.predicted_pt))
    assert len(distinct) >= 2
    # The two surviving sizes should be (roughly) 10 and 16.
    assert min(distinct) <= 11
    assert max(distinct) >= 14


def test_merge_preserves_effective_dpi():
    """effective_dpi is computed in fallback mode BEFORE merge runs (from the
    largest pre-merge cluster), so merging mustn't shift it. Here we run with
    dpi=None to exercise the fallback path."""
    rng = np.random.default_rng(2)
    words: list[Word] = []
    for i in range(20):
        words.append(_word_at_pt_jittered(10.3, int(rng.integers(-1, 2)), idx=i))
    for i in range(20):
        words.append(_word_at_pt_jittered(11.7, int(rng.integers(-1, 2)), idx=20 + i))

    result_with = detect_font_sizes(words, dpi=None,
                                    config=FontSizeConfig(use_close_cluster_merge=True))
    result_without = detect_font_sizes(words, dpi=None,
                                       config=FontSizeConfig(use_close_cluster_merge=False))

    assert result_with.used_fallback is True
    assert result_without.used_fallback is True
    # Both runs should land on the same effective_dpi (merge is post-pt-conversion).
    assert result_with.effective_dpi == pytest.approx(result_without.effective_dpi, rel=1e-6)


def test_merge_can_be_disabled_via_config():
    rng = np.random.default_rng(3)
    words: list[Word] = []
    for i in range(15):
        words.append(_word_at_pt_jittered(10.3, int(rng.integers(-1, 2)), idx=i))
    for i in range(15):
        words.append(_word_at_pt_jittered(11.7, int(rng.integers(-1, 2)), idx=15 + i))

    off = detect_font_sizes(words, dpi=DPI,
                            config=FontSizeConfig(use_close_cluster_merge=False))
    on = detect_font_sizes(words, dpi=DPI,
                           config=FontSizeConfig(use_close_cluster_merge=True))

    # With merge off the detector may keep both sub-clusters; with merge on
    # they should collapse to one. We don't pin off's exact behaviour (GMM/BIC
    # may or may not split depending on jitter realization), but on must be ≤ off.
    assert on.n_clusters <= off.n_clusters
    if off.n_clusters >= 2:
        assert on.n_clusters == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
