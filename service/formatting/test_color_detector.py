"""Tests for service.formatting.color_detector.

Covers the two corrective additions made after 153.jpg flagged black
text under a hand-shadow as DarkGray:
  - per-word local white balance (estimate paper colour in a window
    around each word instead of one global estimate),
  - snap-to-black post-processing that collapses near-black K-means
    clusters into a single Black assignment when they likely represent
    the same ink under uneven lighting.

All tests synthesize images with numpy: each "word" is a filled
rectangle painted onto the background. Sauvola binarization in
extract_core_pixels picks those rectangles up as ink.
"""
from __future__ import annotations

import numpy as np
import pytest

from service.formatting.color_detector import (
    ColorConfig,
    Word,
    apply_white_balance_to_pixels,
    detect_colors,
    estimate_local_paper_color,
)


def _paint_word(canvas: np.ndarray, x: int, y: int, w: int, h: int,
                color_rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Paint a filled rectangle onto canvas; return bbox tuple."""
    canvas[y:y + h, x:x + w] = color_rgb
    return (x, y, w, h)


# ---------------------------------------------------------------------------
# Local white balance helpers.
# ---------------------------------------------------------------------------

def test_estimate_local_paper_color_returns_window_top_decile():
    """Make a canvas with bright top-left and dark bottom-right; estimating
    around a top-left bbox should pick up the bright value, around a
    bottom-right bbox the dark one."""
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    img[:200, :200] = (255, 255, 255)  # bright TL quadrant
    img[200:, 200:] = (100, 100, 100)  # dim BR quadrant

    bright = estimate_local_paper_color(img, [50, 50, 20, 20], window_multiplier=1.0)
    dim = estimate_local_paper_color(img, [300, 300, 20, 20], window_multiplier=1.0)

    assert bright[0] >= 250 and bright[1] >= 250 and bright[2] >= 250
    assert dim[0] <= 110 and dim[1] <= 110 and dim[2] <= 110


def test_apply_white_balance_to_pixels_scales_to_255():
    """A pixel that matches the paper colour should land at 255 after WB."""
    pixels = np.array([[180, 180, 180], [90, 90, 90]], dtype=np.uint8)
    out = apply_white_balance_to_pixels(pixels, (180, 180, 180))
    assert tuple(out[0]) == (255, 255, 255)
    # 90 * (255/180) = 127.5 → 127 after clip-and-cast.
    assert 126 <= int(out[1][0]) <= 128


# ---------------------------------------------------------------------------
# End-to-end: local WB on a shadowed page.
# ---------------------------------------------------------------------------

def _make_shadowed_canvas() -> tuple[np.ndarray, list[Word]]:
    """800×600 canvas: well-lit top half + shadowed bottom half.

    Top half: bg=(255,255,255), ink painted (0,0,0) — measured Black.
    Bottom half: bg=(180,180,180), ink painted (60,60,60) — simulates the
        measured value of pure-black ink under a ~30 % shadow (lights both
        the paper and the ink, leaving the ink visibly grayer than in the
        well-lit half).
    Five "words" (filled rectangles) in each half (10 total). The
    classification difference between halves is purely a function of how
    the white-balance stage handles localised lighting.
    """
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    img[300:] = (180, 180, 180)  # shadow over bottom half

    words: list[Word] = []
    wid = 0
    # Top (well-lit) row at y=100, painted pure black.
    for i in range(5):
        x = 60 + i * 130
        bbox = _paint_word(img, x, 100, 90, 30, (0, 0, 0))
        words.append(Word(text=f"top{i}", bbox=list(bbox), id=wid))
        wid += 1
    # Bottom (shadowed) row at y=400, painted as the camera would read black
    # under a ~30 % shadow.
    for i in range(5):
        x = 60 + i * 130
        bbox = _paint_word(img, x, 400, 90, 30, (60, 60, 60))
        words.append(Word(text=f"bot{i}", bbox=list(bbox), id=wid))
        wid += 1
    return img, words


def test_local_wb_classifies_shadowed_black_as_black():
    """With local WB enabled, all 10 words should land on Black (or get
    snapped to Black). Without local WB, the bottom row would measure at
    ~(127,127,127) and cluster as DarkGray."""
    img, words = _make_shadowed_canvas()
    result = detect_colors(img, words, config=ColorConfig())

    assert all(n == "Black" for n in result.word_named), (
        f"expected all 10 words Black, got {result.word_named}; "
        f"word_colors={result.word_colors_rgb}, palette={result.cluster_named}"
    )


def test_global_wb_misclassifies_shadowed_black_without_snap():
    """Regression check for the failure mode. Run with local WB and snap
    BOTH disabled — bottom-row words should NOT all come out as Black,
    confirming that the local-WB fix is what's doing the work."""
    img, words = _make_shadowed_canvas()
    config = ColorConfig(use_local_white_balance=False, use_snap_to_black=False)
    result = detect_colors(img, words, config=config)

    top_names = [result.word_named[i] for i in range(5)]
    bot_names = [result.word_named[i] for i in range(5, 10)]
    assert any(n != "Black" for n in bot_names), (
        f"shadowed words should NOT all be Black with global-only WB; "
        f"top={top_names}, bot={bot_names}"
    )


# ---------------------------------------------------------------------------
# Snap-to-black logic.
# ---------------------------------------------------------------------------

def _make_two_black_clusters_canvas() -> tuple[np.ndarray, list[Word]]:
    """Half the words painted pure black, half painted (50,50,50). On a
    uniformly white background, with local WB off, the per-word colours
    cluster into two near-black groups."""
    img = np.full((400, 1000, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    wid = 0
    # 10 pure-black words.
    for i in range(10):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 80, 70, 28, (0, 0, 0))
        words.append(Word(text=f"k{i}", bbox=list(bbox), id=wid))
        wid += 1
    # 10 dark-gray (50,50,50) words.
    for i in range(10):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 200, 70, 28, (50, 50, 50))
        words.append(Word(text=f"g{i}", bbox=list(bbox), id=wid))
        wid += 1
    return img, words


def test_snap_collapses_two_near_black_clusters_into_black():
    img, words = _make_two_black_clusters_canvas()
    # Local WB off so the dark-gray words stay measurably different from
    # the pure-black ones (local WB would otherwise lift both to black).
    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    assert result.n_clusters >= 2, (
        f"setup must produce ≥2 clusters; got n_clusters={result.n_clusters}, "
        f"palette={result.cluster_named}"
    )
    assert all(c in ("Black", "DarkGray") for c in result.cluster_named), (
        f"both clusters should be near-black, got {result.cluster_named}"
    )
    assert all(n == "Black" for n in result.word_named), (
        f"snap should have collapsed every word to Black, got {result.word_named}"
    )
    assert result.n_snapped_to_black > 0


def test_snap_leaves_legitimate_colored_clusters_alone():
    """10 black + 5 red words. Snap must touch the black cluster only."""
    img = np.full((400, 1000, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    wid = 0
    for i in range(10):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 80, 70, 28, (0, 0, 0))
        words.append(Word(text=f"k{i}", bbox=list(bbox), id=wid))
        wid += 1
    for i in range(5):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 200, 70, 28, (192, 0, 0))  # palette Red
        words.append(Word(text=f"r{i}", bbox=list(bbox), id=wid))
        wid += 1

    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    red_assignments = [result.word_named[i] for i in range(10, 15)]
    assert all(n == "Red" for n in red_assignments), (
        f"red words must stay Red after snap; got {red_assignments}"
    )
    black_assignments = [result.word_named[i] for i in range(10)]
    assert all(n == "Black" for n in black_assignments), (
        f"black words must stay (or be snapped to) Black; got {black_assignments}"
    )


def test_single_black_cluster_classifications_unchanged_by_snap():
    """10 identical black words → single Black cluster.

    The new monochrome-trust-binarization path does execute (the palette
    *is* fully monochrome), so n_snapped_to_black counts every word with
    a non-empty ink mask. But the classifications themselves don't change
    — they were Black before snap and stay Black after.
    """
    img = np.full((300, 1000, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    for i in range(10):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 80, 70, 28, (0, 0, 0))
        words.append(Word(text=f"k{i}", bbox=list(bbox), id=i))

    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    assert result.n_clusters == 1
    assert result.cluster_named == ["Black"]
    assert all(n == "Black" for n in result.word_named)
    assert all(c == (0, 0, 0) for c in result.word_colors_rgb)
    # All 10 words have visible ink, so all 10 pass through the monochrome
    # snap branch (the semantic of n_snapped_to_black after rev 6.1).
    assert result.n_snapped_to_black == 10


def test_snap_fires_on_lone_darkgray_cluster():
    """All words painted (60,60,60) → single near-black cluster mapped to
    DarkGray. The lone-non-Black branch of should_snap must fire."""
    img = np.full((300, 1000, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    for i in range(10):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 80, 70, 28, (60, 60, 60))
        words.append(Word(text=f"g{i}", bbox=list(bbox), id=i))

    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    assert result.n_clusters == 1
    assert result.cluster_named == ["DarkGray"]
    assert all(n == "Black" for n in result.word_named), (
        f"lone DarkGray cluster should be snapped to Black, got {result.word_named}"
    )
    assert result.n_snapped_to_black == 10


def test_snap_can_be_disabled_via_config():
    """Same lone-DarkGray scenario, but with snap turned off → stays DarkGray."""
    img = np.full((300, 1000, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    for i in range(10):
        x = 30 + i * 90
        bbox = _paint_word(img, x, 80, 70, 28, (60, 60, 60))
        words.append(Word(text=f"g{i}", bbox=list(bbox), id=i))

    config = ColorConfig(use_local_white_balance=False, use_snap_to_black=False)
    result = detect_colors(img, words, config=config)

    assert all(n == "DarkGray" for n in result.word_named)
    assert result.n_snapped_to_black == 0


# ---------------------------------------------------------------------------
# Snap rev 6.1: trust-binarization on a fully monochrome palette.
# ---------------------------------------------------------------------------

def test_monochrome_palette_trusts_binarization_for_deep_shadow():
    """Reproduces the 153.jpg residual failure: three near-black clusters
    where the darkest cluster's center sits beyond the ΔE-76 snap radius
    from pure black.

    Words painted at (10,10,10), (60,60,60), and (140,140,140) on a white
    background. Without local WB the per-word measurements stay close to
    those values. K-means finds three near-black clusters; the (140,140,140)
    cluster's CIELAB distance from (0,0,0) is ~58, beyond the default
    snap_black_max_delta_e_from_black=50.

    Old ΔE-only snap would leave that third cluster as DarkGray. The new
    monochrome-trust path sees that all three cluster names are in
    snap_black_named_set (no chromatic clusters at all) and overrides
    every ink-bearing word to Black regardless of its measured RGB.
    """
    img = np.full((500, 1200, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    wid = 0
    # 7 near-black words at (10,10,10).
    for i in range(7):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 50, 90, 32, (10, 10, 10))
        words.append(Word(text=f"k{i}", bbox=list(bbox), id=wid))
        wid += 1
    # 7 mid-gray words at (60,60,60).
    for i in range(7):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 180, 90, 32, (60, 60, 60))
        words.append(Word(text=f"m{i}", bbox=list(bbox), id=wid))
        wid += 1
    # 7 deeper-gray words at (140,140,140) — the cluster that was escaping
    # the ΔE snap in the original 153.jpg run.
    for i in range(7):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 320, 90, 32, (140, 140, 140))
        words.append(Word(text=f"d{i}", bbox=list(bbox), id=wid))
        wid += 1

    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    # Setup sanity: we got multiple near-black clusters and none chromatic.
    assert result.n_clusters >= 2, (
        f"expected ≥2 clusters, got {result.n_clusters}; palette={result.cluster_named}"
    )
    assert all(name in ("Black", "DarkGray") for name in result.cluster_named), (
        f"every cluster must be near-black for this test, got {result.cluster_named}"
    )

    # Trust-binarization must pull all 21 ink-bearing words to Black.
    assert all(n == "Black" for n in result.word_named), (
        f"expected every word Black, got {result.word_named}"
    )
    assert all(c == (0, 0, 0) for c in result.word_colors_rgb)
    assert result.n_snapped_to_black == 21


def test_mixed_palette_still_uses_delta_e_path_and_preserves_red():
    """One Red cluster + two near-black clusters → mixed palette → ΔE path.

    Red must stay Red; near-black clusters must snap to Black; the
    trust-binarization branch must NOT execute (otherwise red words would
    incorrectly become black).
    """
    img = np.full((500, 1200, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    wid = 0
    for i in range(7):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 50, 90, 32, (0, 0, 0))
        words.append(Word(text=f"k{i}", bbox=list(bbox), id=wid))
        wid += 1
    for i in range(7):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 180, 90, 32, (50, 50, 50))
        words.append(Word(text=f"g{i}", bbox=list(bbox), id=wid))
        wid += 1
    for i in range(5):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 320, 90, 32, (192, 0, 0))  # palette Red
        words.append(Word(text=f"r{i}", bbox=list(bbox), id=wid))
        wid += 1

    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    assert "Red" in result.cluster_named, (
        f"setup must produce a Red cluster, got {result.cluster_named}"
    )
    near_black_word_names = [result.word_named[i] for i in range(14)]
    red_word_names = [result.word_named[i] for i in range(14, 19)]
    assert all(n == "Black" for n in near_black_word_names), (
        f"near-black words must snap to Black via ΔE path, got {near_black_word_names}"
    )
    assert all(n == "Red" for n in red_word_names), (
        f"red words must be untouched, got {red_word_names}"
    )


def test_monochrome_path_skips_words_with_empty_ink_mask():
    """A word whose bbox sits entirely on the white background (no painted
    rectangle) yields an empty Sauvola+erosion mask → had_ink_pixels=False
    → trust-binarization branch must NOT bump n_snapped for it.
    """
    img = np.full((400, 1000, 3), 255, dtype=np.uint8)
    words: list[Word] = []
    wid = 0
    # 8 painted words.
    for i in range(8):
        x = 20 + i * 110
        bbox = _paint_word(img, x, 60, 90, 32, (10, 10, 10))
        words.append(Word(text=f"k{i}", bbox=list(bbox), id=wid))
        wid += 1
    # 2 bboxes pointing at unpainted background — extract_core_pixels
    # returns None for these (no ink in the crop).
    for i in range(2):
        x = 100 + i * 200
        words.append(Word(text=f"empty{i}", bbox=[x, 250, 90, 32], id=wid))
        wid += 1

    config = ColorConfig(use_local_white_balance=False)
    result = detect_colors(img, words, config=config)

    # Only the 8 ink-bearing words count toward n_snapped.
    assert result.n_snapped_to_black == 8, (
        f"expected n_snapped=8 (only ink-bearing words), got {result.n_snapped_to_black}"
    )
    # The empty-mask words fall through with their (0, 0, 0) fallback
    # untouched by snap — palette is monochrome so their Stage-4 name was
    # already "Black", which is fine.
    assert result.word_colors_rgb[8] == (0, 0, 0)
    assert result.word_colors_rgb[9] == (0, 0, 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
