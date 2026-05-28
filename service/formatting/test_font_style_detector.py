"""Tests for service.formatting.font_style_detector.

Focused on the two corrective additions made after 153.jpg overflagged
~80 % of regular body text as italic:
  - adaptive-threshold floors (italic 6.0°, bold 0.15) so GMM cannot pick
    a spurious "midpoint" inside a single homogeneous cluster,
  - sanity revert that fires only when the threshold ended up *at* its
    floor AND the resulting classification covers >60 % of the document.

The feature-extraction functions stroke_width_normalized and
italic_angle_deg are mocked so each test can drive a precise
tilde_tau / raw_theta distribution into the classifier without
rendering any real bitmaps.
"""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from service.formatting.font_style_detector import (
    FontStyleConfig,
    Word,
    bimodality_coefficient,
    detect_font_styles,
)


DUMMY_IMAGE = np.full((100, 4000, 3), 255, dtype=np.uint8)


def make_words(n: int) -> list[Word]:
    """N synthetic Word boxes laid out in a row; only count and bbox.h matter."""
    return [Word(text=f"w{i}", bbox=[10 + i * 35, 10, 30, 20], id=i) for i in range(n)]


def _patch_features(tau_values, theta_values):
    """Patch the per-word feature extractors to return the given sequences."""
    return (
        patch("service.formatting.font_style_detector.stroke_width_normalized",
              side_effect=list(tau_values)),
        patch("service.formatting.font_style_detector.italic_angle_deg",
              side_effect=list(theta_values)),
    )


# ---------------------------------------------------------------------------
# Test 1: italic floor clamps a spurious GMM midpoint.
# ---------------------------------------------------------------------------

def test_italic_threshold_is_floored_when_gmm_finds_low_midpoint():
    """Bimodal-ish raw_theta but both modes well within deskew-residual range.

    Without the floor, GMM would settle the threshold around 1.5° and the
    cluster at 3° would get flagged as italic. With the floor at 6° the
    threshold is bumped up and nothing is flagged.
    """
    # 30 words: 20 at raw_theta=1°, 10 at raw_theta=4°. After deskew the median
    # is 1°, so theta_corr becomes [0]*20 + [3]*10 — clearly bimodal on |·|.
    thetas = [1.0] * 20 + [4.0] * 10
    taus = [0.17] * 30  # uniform regular tilde_tau → no bold signal
    words = make_words(30)

    p_tau, p_theta = _patch_features(taus, thetas)
    with p_tau, p_theta:
        result = detect_font_styles(DUMMY_IMAGE, words)

    assert result.italic_is_bimodal, "setup should produce a bimodal |theta_corr|"
    assert result.italic_threshold_used_deg >= 6.0, (
        f"floor not applied: italic_threshold_used_deg={result.italic_threshold_used_deg}"
    )
    assert not any(result.is_italic), "no word should be classified as italic"
    assert not result.sanity_italic_reverted, (
        "sanity revert should not fire — 0 % italic is already below the fraction gate"
    )


# ---------------------------------------------------------------------------
# Test 2: sanity check does NOT fire on a genuinely all-italic document.
# ---------------------------------------------------------------------------

def test_sanity_does_not_revert_genuinely_italic_document():
    """All 50 words italic at ~14°.

    With global-skew compensation disabled (so deskew doesn't cancel the
    italic out), the distribution is unimodal at 14° → adaptive analysis
    bails out → fixed 8° threshold is used. 100 % of words get classified
    as italic, which exceeds the 60 % sanity-fraction gate, but the
    threshold (8°) is above the near-floor gate (6° * 1.25 = 7.5°), so
    sanity correctly stays silent.
    """
    config = FontStyleConfig(use_global_skew_compensation=False)
    thetas = [14.0] * 50
    taus = [0.17] * 50
    words = make_words(50)

    p_tau, p_theta = _patch_features(taus, thetas)
    with p_tau, p_theta:
        result = detect_font_styles(DUMMY_IMAGE, words, config=config)

    assert sum(result.is_italic) == 50, "all 50 words should be classified italic"
    assert not result.sanity_italic_reverted, (
        "sanity must not revert when threshold is comfortably above the floor"
    )
    assert result.italic_threshold_used_deg >= 8.0


def test_sanity_does_revert_when_threshold_is_at_floor_and_majority_flagged():
    """Pathological case: low-angle bimodal distribution flips half the document.

    With deskew off and 30 of 50 words at 2°, 20 at 5° — adaptive picks a
    midpoint ~3.5°, floor clamps to 6°. Now everyone with |theta| > 6° is
    flagged; we contrive a separate cluster at 10° to drive the flagged
    fraction past 60 % while keeping the GMM midpoint below the floor.
    """
    # Distribution: 5 words at 1°, 45 words at 10°. After deskew off, the
    # GMM midpoint sits around 5.5°, gets clamped to floor 6°. 45/50 = 90 %
    # of words have |theta|=10° > 6° → flagged italic. Threshold == floor →
    # near-floor gate trips → sanity reverts to all-regular.
    config = FontStyleConfig(use_global_skew_compensation=False)
    thetas = [1.0] * 5 + [10.0] * 45
    taus = [0.17] * 50
    words = make_words(50)

    p_tau, p_theta = _patch_features(taus, thetas)
    with p_tau, p_theta:
        result = detect_font_styles(DUMMY_IMAGE, words, config=config)

    assert result.italic_threshold_used_deg == pytest.approx(6.0, abs=0.01), (
        f"threshold should be clamped to floor 6.0, got {result.italic_threshold_used_deg}"
    )
    assert result.sanity_italic_reverted, "sanity must fire when threshold is at floor"
    assert not any(result.is_italic), "is_italic must be all False after revert"


# ---------------------------------------------------------------------------
# Test 3: bold floor clamps the same way.
# ---------------------------------------------------------------------------

def test_bold_threshold_is_floored_when_gmm_finds_low_midpoint():
    """tilde_tau bimodal at 0.10 vs 0.14 — GMM would put the boundary at 0.12,
    floor at 0.15 lifts it above the heavier cluster so nothing is bold."""
    # 20 at 0.10, 10 at 0.14 — bimodal but both well below DejaVu regular ~0.17.
    taus = [0.10] * 20 + [0.14] * 10
    thetas = [0.0] * 30  # flat angle → not italic
    words = make_words(30)

    p_tau, p_theta = _patch_features(taus, thetas)
    with p_tau, p_theta:
        result = detect_font_styles(DUMMY_IMAGE, words)

    assert result.bold_is_bimodal
    assert result.bold_threshold_used >= 0.15, (
        f"bold floor not applied: bold_threshold_used={result.bold_threshold_used}"
    )
    assert not any(result.is_bold), "no word should be classified as bold"
    assert not result.sanity_bold_reverted


# ---------------------------------------------------------------------------
# Test 4: end-to-end on an all-regular corpus.
# ---------------------------------------------------------------------------

def test_end_to_end_all_regular_corpus_emits_no_styles():
    """50 words with tilde_tau ≈ 0.17 and θ ∈ uniform[0°, 5°] (deskew residual).

    This is the 153.jpg failure mode in miniature: no real bold, no real
    italic, just OCR-bbox noise. The fixed-or-floored thresholds must
    leave every word as regular.
    """
    rng = np.random.default_rng(0)
    taus = [0.17] * 50
    thetas = rng.uniform(0.0, 5.0, size=50).tolist()
    words = make_words(50)

    p_tau, p_theta = _patch_features(taus, thetas)
    with p_tau, p_theta:
        result = detect_font_styles(DUMMY_IMAGE, words)

    assert not any(result.is_bold), (
        f"unexpected bold predictions: {sum(result.is_bold)}/50 "
        f"(threshold={result.bold_threshold_used:.3f})"
    )
    assert not any(result.is_italic), (
        f"unexpected italic predictions: {sum(result.is_italic)}/50 "
        f"(threshold={result.italic_threshold_used_deg:.2f}°)"
    )


# ---------------------------------------------------------------------------
# Bimodality coefficient: sanity check on the shared helper.
# ---------------------------------------------------------------------------

def test_bimodality_coefficient_recognizes_two_clusters():
    values = np.concatenate([np.zeros(20), np.full(20, 5.0)])
    bc = bimodality_coefficient(values)
    assert bc > 0.45, f"expected bimodal flag, got bc={bc}"


def test_bimodality_coefficient_silent_on_uniform_single_cluster():
    values = np.full(20, 3.0)
    bc = bimodality_coefficient(values)
    # std == 0 → BC is NaN, which downstream code treats as not-bimodal.
    assert np.isnan(bc)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
