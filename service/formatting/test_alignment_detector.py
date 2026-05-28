"""Tests for service.formatting.alignment_detector.

Covers the three improvements added after analyzing 153.jpg (dense book page):
  - lower paragraph_break_ratio default (1.0 instead of 1.5),
  - multi-cue paragraph break by font_size_pt difference,
  - split_headings_from_adjacent post-processing.
"""
from __future__ import annotations

import pytest

from service.formatting.alignment_detector import (
    AlignmentConfig,
    Line,
    PageContext,
    Paragraph,
    Word,
    _is_likely_heading,
    detect_alignment,
    group_lines_into_paragraphs,
    group_words_into_lines,
    split_headings_from_adjacent,
)


# Page geometry shared by most tests: 1000-wide page with 80-px margins,
# so the text area spans x ∈ [80, 920], width 840.
PAGE = PageContext(width=1000, height=1500, left_margin=80, right_margin=920)


def make_line(top: int, left: int, words_and_widths: list[tuple[str, int]],
              height: int = 28, font_pt: float | None = 12.0, line_id: int = 0) -> Line:
    """Construct a Line from (text, width) pairs laid out left-to-right with a 6px space."""
    words = []
    x = left
    for text, w in words_and_widths:
        words.append(Word(text=text, bbox=[x, top, w, height], font_size_pt=font_pt))
        x += w + 6
    return Line(words=words, id=line_id)


# ---------------------------------------------------------------------------
# Multi-cue: font-size change between consecutive lines triggers a break.
# ---------------------------------------------------------------------------

def test_font_size_cue_splits_lines_with_tiny_gap():
    """Two lines, almost no vertical gap, but kegl jumps 12 → 16 pt → must split."""
    l1 = make_line(top=100, left=80, words_and_widths=[("body", 60), ("text", 60)],
                   height=20, font_pt=12.0, line_id=0)
    # Tiny 2-px gap (much smaller than 1.0*h_bar=~20 px) but kegl jumps to 16 pt.
    l2 = make_line(top=122, left=400, words_and_widths=[("Heading", 100)],
                   height=24, font_pt=16.0, line_id=1)

    cfg = AlignmentConfig()  # defaults: use_font_size_cue=True, min_delta=1.5
    paragraphs = group_lines_into_paragraphs([l1, l2], cfg)
    assert len(paragraphs) == 2, (
        f"expected font-size cue to split, got {len(paragraphs)} paragraph(s)"
    )


def test_font_size_cue_disabled_keeps_lines_together():
    """Same scenario as above but with the cue switched off → glued together."""
    l1 = make_line(top=100, left=80, words_and_widths=[("body", 60), ("text", 60)],
                   height=20, font_pt=12.0, line_id=0)
    l2 = make_line(top=122, left=400, words_and_widths=[("Heading", 100)],
                   height=24, font_pt=16.0, line_id=1)

    cfg = AlignmentConfig(use_font_size_cue=False)
    paragraphs = group_lines_into_paragraphs([l1, l2], cfg)
    assert len(paragraphs) == 1


def test_font_size_cue_ignores_subthreshold_difference():
    """0.5 pt jump is below the 1.5 pt default → should NOT split."""
    l1 = make_line(top=100, left=80, words_and_widths=[("body", 60), ("text", 60)],
                   height=20, font_pt=12.0, line_id=0)
    l2 = make_line(top=122, left=80, words_and_widths=[("more", 60), ("body", 60)],
                   height=20, font_pt=12.5, line_id=1)

    cfg = AlignmentConfig()
    paragraphs = group_lines_into_paragraphs([l1, l2], cfg)
    assert len(paragraphs) == 1


def test_font_size_cue_silent_when_pt_missing():
    """If font_size_pt is None on either side, the cue must not fire."""
    l1 = make_line(top=100, left=80, words_and_widths=[("a", 60)], font_pt=None, line_id=0)
    l2 = make_line(top=122, left=80, words_and_widths=[("b", 60)], font_pt=None, line_id=1)

    cfg = AlignmentConfig()  # cue enabled, but no pt data
    paragraphs = group_lines_into_paragraphs([l1, l2], cfg)
    assert len(paragraphs) == 1


# ---------------------------------------------------------------------------
# Heading split: short centered first line is broken off.
# ---------------------------------------------------------------------------

def test_is_likely_heading_recognizes_centered_short_line():
    # 100-px word placed in the middle of the [80, 920] text area.
    heading_left = (PAGE.left_margin + PAGE.right_margin) // 2 - 50
    line = make_line(top=200, left=heading_left,
                     words_and_widths=[("Задача", 60), ("367", 40)],
                     height=28, font_pt=14.0)
    assert _is_likely_heading(line, PAGE)


def test_is_likely_heading_rejects_long_line():
    line = make_line(top=200, left=80,
                     words_and_widths=[("one", 40), ("two", 40), ("three", 50),
                                       ("four", 40), ("five", 40), ("six", 30)],
                     font_pt=12.0)
    assert not _is_likely_heading(line, PAGE)


def test_is_likely_heading_rejects_left_aligned_short_line():
    line = make_line(top=200, left=80, words_and_widths=[("short", 60)], font_pt=12.0)
    assert not _is_likely_heading(line, PAGE)


def test_split_headings_from_adjacent_splits_two_into_three():
    """heading + 3 body lines, all glued by tiny gaps → split into 2 paragraphs."""
    heading_left = (PAGE.left_margin + PAGE.right_margin) // 2 - 40
    heading = make_line(top=100, left=heading_left,
                        words_and_widths=[("Задача", 60), ("1", 20)], height=28,
                        font_pt=12.0, line_id=0)
    body1 = make_line(top=140, left=80, words_and_widths=[("body", 60), ("text", 60),
                                                          ("here", 60)], font_pt=12.0, line_id=1)
    body2 = make_line(top=170, left=80, words_and_widths=[("more", 60), ("body", 60),
                                                          ("text", 60)], font_pt=12.0, line_id=2)
    glued = Paragraph(lines=[heading, body1, body2], id=0)
    out = split_headings_from_adjacent([glued], PAGE, AlignmentConfig())

    assert len(out) == 2
    assert out[0].alignment == "center"
    assert out[0].rule_fired == "heading_heuristic"
    assert out[0].n_lines == 1
    assert out[1].n_lines == 2


def test_split_headings_is_noop_for_single_line_paragraph():
    line = make_line(top=100, left=400, words_and_widths=[("Heading", 100)])
    para = Paragraph(lines=[line])
    out = split_headings_from_adjacent([para], PAGE, AlignmentConfig())
    assert len(out) == 1
    assert out[0] is para


# ---------------------------------------------------------------------------
# End-to-end: 5-line minimal scenario that reproduces the 153.jpg failure mode.
# ---------------------------------------------------------------------------

def test_detect_alignment_separates_two_headings_and_body():
    """Heading + 3 body lines + heading 2, dense vertical spacing.

    Old defaults (ratio=1.5, no multi-cue, no heading split) would collapse
    this into one paragraph; the new defaults must yield three paragraphs
    with center / justify-or-left / center alignments.
    """
    center_x = (PAGE.left_margin + PAGE.right_margin) // 2

    # Heading 1 — short, centered, kegl 14.
    h1 = make_line(top=100, left=center_x - 40,
                   words_and_widths=[("Test", 80)],
                   height=24, font_pt=14.0)

    # Body — 3 lines spanning the full text area, kegl 12, tight gaps.
    b1 = make_line(top=140, left=PAGE.left_margin,
                   words_and_widths=[("first", 80), ("body", 80), ("line", 80),
                                     ("of", 40), ("text", 80)],
                   height=20, font_pt=12.0)
    # Right edge of b1/b2/b3 stretched close to the right margin so the
    # classifier sees a real justified block.
    b1.words[-1].bbox[0] = PAGE.right_margin - b1.words[-1].bbox[2]
    b2 = make_line(top=165, left=PAGE.left_margin,
                   words_and_widths=[("second", 100), ("line", 70), ("of", 40),
                                     ("body", 90), ("text", 80)],
                   height=20, font_pt=12.0)
    b2.words[-1].bbox[0] = PAGE.right_margin - b2.words[-1].bbox[2]
    b3 = make_line(top=190, left=PAGE.left_margin,
                   words_and_widths=[("third", 80), ("body", 80), ("line", 80),
                                     ("ends", 80), ("here", 80)],
                   height=20, font_pt=12.0)
    b3.words[-1].bbox[0] = PAGE.right_margin - b3.words[-1].bbox[2]

    # Heading 2 — short, centered, kegl 14 again, tight gap (only 22 px).
    # Line span = 60 + 6 + 20 = 86 px → half-width 43 keeps it perfectly symmetric.
    h2 = make_line(top=215, left=center_x - 43,
                   words_and_widths=[("Test", 60), ("2", 20)],
                   height=24, font_pt=14.0)

    all_words = [w for line in [h1, b1, b2, b3, h2] for w in line.words]
    paragraphs = detect_alignment(all_words, PAGE)

    assert len(paragraphs) == 3, (
        f"expected 3 paragraphs (heading, body, heading), got {len(paragraphs)}: "
        f"{[(p.alignment, [w.text for l in p.lines for w in l.words]) for p in paragraphs]}"
    )
    assert paragraphs[0].alignment == "center"
    assert paragraphs[2].alignment == "center"
    # Middle paragraph is the body — must be multi-line (3 lines).
    assert paragraphs[1].n_lines == 3


# ---------------------------------------------------------------------------
# Regression guard: well-spaced two-paragraph layout still splits correctly,
# and a single visibly-tight paragraph stays whole.
# ---------------------------------------------------------------------------

def test_normal_paragraph_break_still_works_at_ratio_1():
    """Two paragraphs separated by a large gap (≈ 2 * h_bar) — must split."""
    lines = [
        make_line(top=100 + i * 22, left=80,
                  words_and_widths=[("para1", 60), ("line", 60)],
                  height=18, font_pt=12.0, line_id=i)
        for i in range(3)
    ]
    # 60-px gap = ≈ 3 * line height → clear paragraph break.
    lines += [
        make_line(top=220 + i * 22, left=80,
                  words_and_widths=[("para2", 60), ("line", 60)],
                  height=18, font_pt=12.0, line_id=3 + i)
        for i in range(3)
    ]
    cfg = AlignmentConfig()
    paragraphs = group_lines_into_paragraphs(lines, cfg)
    assert len(paragraphs) == 2


def test_dense_uniform_paragraph_stays_together():
    """All lines identical kegl, gap < h_bar → must remain a single paragraph."""
    lines = [
        make_line(top=100 + i * 22, left=80,
                  words_and_widths=[("uniform", 80), ("body", 60)],
                  height=18, font_pt=12.0, line_id=i)
        for i in range(5)
    ]
    cfg = AlignmentConfig()
    paragraphs = group_lines_into_paragraphs(lines, cfg)
    assert len(paragraphs) == 1


# ---------------------------------------------------------------------------
# Sanity: existing line-grouping behaviour is untouched.
# ---------------------------------------------------------------------------

def test_group_words_into_lines_unchanged_after_refactor():
    words = [
        Word(text="a", bbox=[10, 10, 20, 20]),
        Word(text="b", bbox=[40, 12, 20, 20]),
        Word(text="c", bbox=[10, 50, 20, 20]),
    ]
    lines = group_words_into_lines(words, AlignmentConfig())
    assert len(lines) == 2
    assert [w.text for w in lines[0].words] == ["a", "b"]
    assert [w.text for w in lines[1].words] == ["c"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
