"""
Paragraph alignment detector.

Implements the algorithm specified in report §3.5.4:
  1. Group words into lines by vertical overlap.
  2. Group lines into paragraphs by local vertical-gap threshold (1.5 * local h_bar).
  3. For each paragraph compute five geometric features:
       delta_left  = median distance from left margin
       delta_right = median distance from right margin
       sigma_left  = MAD of left edge
       sigma_right = MAD of right edge
       sigma_sym   = MAD of line centers
     Exclude first line (red-line indent) and last line (justify trailing).
  4. Classify by four rules in order: justify → center → right → left,
     using thresholds eps_tight, eps_far normalized to local h_bar.
  5. Single-line paragraphs use a simplified rule set based on
     delta_left / delta_right only.
  6. Global heuristic: if a single alignment dominates (>60%), reclassify
     defaulted 'left' paragraphs to the dominant one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from loguru import logger


Alignment = Literal["left", "right", "center", "justify"]


@dataclass
class Word:
    """A single word with its bbox (in document image coordinates).

    bbox is [x, y, w, h] in pixels (top-left origin).
    """

    text: str
    bbox: list[int]
    id: Optional[int] = None
    font_size_pt: Optional[float] = None  # not used by alignment, kept for compatibility

    @property
    def left(self) -> int:
        return int(self.bbox[0])

    @property
    def top(self) -> int:
        return int(self.bbox[1])

    @property
    def width(self) -> int:
        return int(self.bbox[2])

    @property
    def height(self) -> int:
        return int(self.bbox[3])

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def center_y(self) -> float:
        return self.top + self.height / 2.0


@dataclass
class Line:
    """A horizontal group of words, sorted left-to-right."""

    words: list[Word]
    id: Optional[int] = None

    @property
    def left(self) -> int:
        return min(w.left for w in self.words)

    @property
    def right(self) -> int:
        return max(w.right for w in self.words)

    @property
    def top(self) -> int:
        return min(w.top for w in self.words)

    @property
    def bottom(self) -> int:
        return max(w.bottom for w in self.words)

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2.0

    @property
    def font_size_pt(self) -> Optional[float]:
        """Median font size of words in this line (None if unknown)."""
        sizes = [w.font_size_pt for w in self.words if w.font_size_pt is not None]
        if not sizes:
            return None
        return float(np.median(sizes))


@dataclass
class Paragraph:
    """A vertically grouped set of lines."""

    lines: list[Line]
    id: Optional[int] = None
    alignment: Optional[Alignment] = None
    # Diagnostic info populated by the classifier:
    features: dict = field(default_factory=dict)
    rule_fired: Optional[str] = None  # which rule classified it (for ablation)

    @property
    def n_lines(self) -> int:
        return len(self.lines)


@dataclass
class PageContext:
    """Information about the page that the paragraphs come from."""

    width: int
    height: int
    # Margins: x-coordinates of the left and right text-area boundaries.
    # If unknown, set to None and they will be estimated from the data.
    left_margin: Optional[int] = None
    right_margin: Optional[int] = None


@dataclass
class AlignmentConfig:
    """Tunable parameters of the algorithm. Defaults match report §3.5.4."""

    # Line-grouping: two words are in the same line iff their bboxes overlap
    # vertically by more than line_overlap_ratio * min(h_i, h_j).
    line_overlap_ratio: float = 0.5

    # Paragraph-break: vertical gap > paragraph_break_ratio * local h_bar.
    # Lowered from the report's 1.5 after analyzing real book pages (153.jpg —
    # economics problems with 4 centered headings + 4 justified bodies): on
    # dense print layouts the gap between logically distinct blocks routinely
    # falls below 1.5*h_bar, so the original threshold glued adjacent blocks
    # together. 1.0 trades a small amount of over-segmentation (which is
    # cheap to fix downstream) for not collapsing whole sections into one
    # paragraph.
    paragraph_break_ratio: float = 1.0

    # Window size (in lines, on each side) for the local h_bar median.
    local_h_window: int = 3

    # Classification thresholds, normalized to h_bar (global characteristic line height).
    eps_tight: float = 0.3
    eps_far: float = 2.0

    # Single-line paragraph rules: relative thresholds (also normalized to h_bar).
    single_line_tight: float = 0.3

    # Global heuristic: if a single alignment covers >dominance_threshold of paragraphs,
    # reclassify defaulted 'left' to that alignment.
    dominance_threshold: float = 0.60

    # Ablation toggles:
    use_first_line_exclusion: bool = True
    use_last_line_exclusion: bool = True
    use_global_heuristic: bool = True

    # Multi-cue: also break a paragraph when consecutive lines have different
    # dominant font sizes (font_size_pt). Requires words to have font_size_pt populated.
    use_font_size_cue: bool = True
    # Minimum pt-difference between consecutive lines that triggers a paragraph break.
    font_size_break_min_delta_pt: float = 1.5

    # Post-classification heuristic: if a multi-line paragraph starts with a
    # short, centered line, split that first line off as its own (heading)
    # paragraph. Catches the case where a heading sits close enough to body
    # text that neither the gap nor the font-size cue fires.
    use_heading_split: bool = True


# ----------------------------------------------------------------------------
# Step 1: words → lines
# ----------------------------------------------------------------------------

def _vertical_overlap(w1: Word, w2: Word) -> float:
    """Pixel overlap along Y between bboxes of two words."""
    top = max(w1.top, w2.top)
    bot = min(w1.bottom, w2.bottom)
    return max(0, bot - top)


def group_words_into_lines(words: list[Word], config: AlignmentConfig) -> list[Line]:
    """Group words into horizontal lines by vertical overlap.

    Algorithm (per §3.5.4): sort words by center_y; sequentially attach each
    word to an existing line if it overlaps any of its current members by
    more than 0.5*min(h_i, h_j); otherwise start a new line. Inside a line,
    words are then sorted by `left`.
    """
    if not words:
        return []
    # Sort by vertical center for stable grouping.
    sorted_words = sorted(words, key=lambda w: w.center_y)
    lines: list[list[Word]] = []
    for w in sorted_words:
        attached = False
        for line in lines:
            # Check overlap against representative — use the last attached word
            # (closest in vertical order, most likely to overlap if at all).
            # For robustness check against several candidates.
            for ref in line[-3:]:
                overlap = _vertical_overlap(w, ref)
                threshold = config.line_overlap_ratio * min(w.height, ref.height)
                if overlap > threshold:
                    line.append(w)
                    attached = True
                    break
            if attached:
                break
        if not attached:
            lines.append([w])

    result = []
    for i, line_words in enumerate(lines):
        line_words.sort(key=lambda w: w.left)
        result.append(Line(words=line_words, id=i))
    # Sort lines top-to-bottom for downstream consumers.
    result.sort(key=lambda l: l.top)
    for i, line in enumerate(result):
        line.id = i
    return result


# ----------------------------------------------------------------------------
# Step 2: lines → paragraphs
# ----------------------------------------------------------------------------

def _local_h_bar(lines: list[Line], idx: int, window: int) -> float:
    """Median line height in a window around position idx."""
    lo = max(0, idx - window)
    hi = min(len(lines), idx + window + 1)
    heights = [l.height for l in lines[lo:hi] if l.height > 0]
    if not heights:
        return 1.0  # safe fallback
    return float(np.median(heights))


def _line_median_pt(line: Line) -> Optional[float]:
    """Median font_size_pt across words of a line, or None if not available."""
    pts = [w.font_size_pt for w in line.words if getattr(w, "font_size_pt", None) is not None]
    if not pts:
        return None
    return float(np.median(pts))


def group_lines_into_paragraphs(lines: list[Line], config: AlignmentConfig) -> list[Paragraph]:
    """Group lines into paragraphs by vertical gap and (optionally) font size.

    A paragraph break is fixed between lines L_p and L_{p+1} when either:
      (a) gap_y > paragraph_break_ratio * local_h_bar, OR
      (b) |median font_size_pt(L_p) - median font_size_pt(L_{p+1})| >=
          font_size_break_min_delta_pt (when use_font_size_cue is enabled and
          both lines have font_size_pt populated).

    Condition (b) catches the case of densely-laid-out documents where a
    heading (different kegl) sits close to its body text in absolute pixels
    but represents a clear paragraph boundary visually.
    """
    if not lines:
        return []
    paragraphs: list[list[Line]] = [[lines[0]]]
    for p in range(len(lines) - 1):
        cur = lines[p]
        nxt = lines[p + 1]
        gap = nxt.top - cur.bottom
        h_bar = _local_h_bar(lines, p, config.local_h_window)
        break_by_gap = gap > config.paragraph_break_ratio * h_bar

        break_by_pt = False
        if config.use_font_size_cue:
            cur_pt = _line_median_pt(cur)
            nxt_pt = _line_median_pt(nxt)
            if cur_pt is not None and nxt_pt is not None:
                break_by_pt = abs(cur_pt - nxt_pt) >= config.font_size_break_min_delta_pt

        if break_by_gap or break_by_pt:
            if break_by_gap and break_by_pt:
                reason = "gap+font_size"
            elif break_by_gap:
                reason = "gap"
            else:
                reason = "font_size"
            logger.debug(
                f"paragraph break between line {cur.id} and {nxt.id} "
                f"(gap={gap:.1f}, h_bar={h_bar:.1f}, reason={reason})"
            )
            paragraphs.append([nxt])
        else:
            paragraphs[-1].append(nxt)

    result = []
    for i, para_lines in enumerate(paragraphs):
        result.append(Paragraph(lines=para_lines, id=i))
    return result


# ----------------------------------------------------------------------------
# Step 3: features + classification
# ----------------------------------------------------------------------------

def _mad(values: list[float]) -> float:
    """Median absolute deviation. Returns 0 for a single value."""
    if len(values) <= 1:
        return 0.0
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def _estimate_margins(paragraphs: list[Paragraph], page: PageContext) -> tuple[int, int]:
    """Estimate left/right text-area margins if not given.

    Uses 5th percentile of all line.left as left margin and 95th of line.right
    as right margin. Robust to outliers (centered headings, indented paragraphs).
    """
    if page.left_margin is not None and page.right_margin is not None:
        return page.left_margin, page.right_margin
    all_lefts = []
    all_rights = []
    for p in paragraphs:
        for l in p.lines:
            all_lefts.append(l.left)
            all_rights.append(l.right)
    if not all_lefts:
        return 0, page.width
    lm = page.left_margin if page.left_margin is not None else int(np.percentile(all_lefts, 5))
    rm = page.right_margin if page.right_margin is not None else int(np.percentile(all_rights, 95))
    return lm, rm


def compute_features(paragraph: Paragraph, page: PageContext, config: AlignmentConfig) -> dict:
    """Compute the five geometric features for a paragraph.

    Exclusions per §3.5.4: first line excluded from left features (red-line indent),
    last line excluded from right features (justify trailing line).
    """
    lines = paragraph.lines
    lm = page.left_margin if page.left_margin is not None else 0
    rm = page.right_margin if page.right_margin is not None else page.width

    if not lines:
        return {}

    if len(lines) == 1:
        # Single-line paragraph: features are degenerate.
        only = lines[0]
        return {
            "delta_left": only.left - lm,
            "delta_right": rm - only.right,
            "sigma_left": 0.0,
            "sigma_right": 0.0,
            "sigma_sym": 0.0,
            "n_lines": 1,
        }

    # Left-edge features: exclude first line (red-line indent).
    left_lines = lines[1:] if (config.use_first_line_exclusion and len(lines) >= 2) else lines
    # Right-edge features: exclude last line (justify trailing).
    right_lines = lines[:-1] if (config.use_last_line_exclusion and len(lines) >= 2) else lines

    if not left_lines:
        left_lines = lines
    if not right_lines:
        right_lines = lines

    lefts = [l.left for l in left_lines]
    rights = [l.right for l in right_lines]
    centers = [l.center_x for l in lines]  # for sigma_sym we use all lines

    return {
        "delta_left": float(np.median([l - lm for l in lefts])),
        "delta_right": float(np.median([rm - r for r in rights])),
        "sigma_left": _mad(lefts),
        "sigma_right": _mad(rights),
        "sigma_sym": _mad(centers),
        "n_lines": len(lines),
    }


def classify_paragraph(features: dict, h_bar: float, config: AlignmentConfig) -> tuple[Alignment, str]:
    """Apply the rule cascade (justify → center → right → left).

    Returns (alignment, rule_name) where rule_name documents which branch fired.
    Used by ablation experiments to disable rules selectively.
    """
    n = features["n_lines"]
    eps_tight = config.eps_tight * h_bar
    eps_far = config.eps_far * h_bar

    # Single-line paragraphs use a simplified rule set.
    if n == 1:
        dl = features["delta_left"]
        dr = features["delta_right"]
        tight = config.single_line_tight * h_bar
        # Center: both deltas large and roughly equal.
        if abs(dl - dr) < tight and dl > eps_far and dr > eps_far:
            return "center", "single_center"
        if dl > eps_far and dr < tight:
            return "right", "single_right"
        return "left", "single_left"

    sigma_l = features["sigma_left"]
    sigma_r = features["sigma_right"]
    sigma_sym = features["sigma_sym"]
    dl = features["delta_left"]
    dr = features["delta_right"]

    # Rule 1: justify — both edges tightly aligned AND both edges pressed against
    # margins, ≥2 lines. The "pressed against margins" condition (small delta)
    # is what distinguishes justify from a centered block (which also has
    # both edges aligned, but far from margins) or a right-aligned block (which
    # has aligned right edge but unaligned left).
    if (sigma_l < eps_tight and sigma_r < eps_tight
            and dl < eps_tight and dr < eps_tight
            and n >= 2):
        return "justify", "justify"

    # Rule 2: center — centers aligned, both edges far from their margins.
    if sigma_sym < eps_tight and dl > eps_far and dr > eps_far:
        return "center", "center"

    # Rule 3: right — right edge tightly aligned AND pressed to right margin,
    # left edge offset from left margin.
    if sigma_r < eps_tight and dr < eps_tight and dl > eps_far:
        return "right", "right"

    # Rule 4: left — default.
    return "left", "left_default"


# ----------------------------------------------------------------------------
# Step 3b: split short centered headings off the start of a paragraph.
# ----------------------------------------------------------------------------

def _is_likely_heading(line: Line, page: PageContext, max_words: int = 5,
                       asymmetry_tol: float = 0.10,
                       min_offset_ratio: float = 0.10) -> bool:
    """A short, centered single line probably is a heading.

    Two conditions, both required:
      - |left_offset - right_offset| / text_area_width < `asymmetry_tol` —
        the line sits in the middle of the text area within that fraction
        of its width.
      - min(left_offset, right_offset) / text_area_width > `min_offset_ratio`
        — both offsets are genuinely positive, ruling out lines that span
        the full text area (which would trivially satisfy the symmetry test
        with left_offset == right_offset == 0 but are obviously not centered).
    """
    if len(line.words) > max_words:
        return False
    if page.left_margin is None or page.right_margin is None:
        return False
    text_area_width = page.right_margin - page.left_margin
    if text_area_width <= 0:
        return False
    left_offset = line.left - page.left_margin
    right_offset = page.right_margin - line.right
    if left_offset < 0 or right_offset < 0:
        return False
    asymmetry = abs(left_offset - right_offset) / text_area_width
    if asymmetry >= asymmetry_tol:
        return False
    if min(left_offset, right_offset) < min_offset_ratio * text_area_width:
        return False
    return True


def split_headings_from_adjacent(paragraphs: list[Paragraph], page: PageContext,
                                 config: AlignmentConfig) -> list[Paragraph]:
    """If a paragraph starts with a heading-shaped line, split that line off.

    Handles the residual case where a centered heading (e.g. 'Задача 369')
    sits close enough to the body text below it that neither the gap nor the
    font-size cue triggered a break, yet logically it belongs in its own
    paragraph. The split-off heading is marked as 'center' with
    rule_fired='heading_heuristic'; the body paragraph keeps its lines and
    will be re-classified by the caller.
    """
    new_paragraphs: list[Paragraph] = []
    for para in paragraphs:
        if para.n_lines < 2:
            new_paragraphs.append(para)
            continue
        if _is_likely_heading(para.lines[0], page):
            heading = Paragraph(
                lines=[para.lines[0]],
                alignment="center",
                rule_fired="heading_heuristic",
            )
            body = Paragraph(lines=para.lines[1:])
            logger.debug(
                f"split heading off paragraph {para.id}: "
                f"line '{' '.join(w.text for w in para.lines[0].words)}'"
            )
            new_paragraphs.append(heading)
            new_paragraphs.append(body)
        else:
            new_paragraphs.append(para)
    for i, p in enumerate(new_paragraphs):
        p.id = i
    return new_paragraphs


# ----------------------------------------------------------------------------
# Step 4 (global heuristic): post-process defaulted left paragraphs.
# ----------------------------------------------------------------------------

def apply_global_heuristic(paragraphs: list[Paragraph], config: AlignmentConfig) -> None:
    """If a single alignment dominates >dominance_threshold of paragraphs,
    reclassify default 'left' (rule 'left_default') to the dominant alignment.

    Operates in place. Per-line designations from rule cascade remain in
    `rule_fired` so ablation can recover the pre-heuristic state.
    """
    if not config.use_global_heuristic or not paragraphs:
        return
    counts = {"left": 0, "right": 0, "center": 0, "justify": 0}
    for p in paragraphs:
        if p.alignment is not None:
            counts[p.alignment] += 1
    total = sum(counts.values())
    if total == 0:
        return
    # Find dominant alignment.
    dominant, dom_count = max(counts.items(), key=lambda kv: kv[1])
    if dominant == "left" or dom_count / total < config.dominance_threshold:
        return
    # Reclassify defaulted lefts to dominant.
    for p in paragraphs:
        if p.alignment == "left" and p.rule_fired == "left_default":
            p.alignment = dominant
            p.rule_fired = f"heuristic→{dominant}"


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------

def detect_alignment(
    words: list[Word],
    page: PageContext,
    config: Optional[AlignmentConfig] = None,
) -> list[Paragraph]:
    """Run the full alignment pipeline on a flat list of words.

    Returns paragraphs (with alignment, features and rule_fired populated).
    """
    config = config or AlignmentConfig()

    lines = group_words_into_lines(words, config)
    paragraphs = group_lines_into_paragraphs(lines, config)

    # Estimate margins once on the full set.
    lm, rm = _estimate_margins(paragraphs, page)
    page_with_margins = PageContext(
        width=page.width, height=page.height,
        left_margin=lm, right_margin=rm,
    )

    # Global characteristic line height for thresholds.
    all_heights = [l.height for p in paragraphs for l in p.lines if l.height > 0]
    h_bar = float(np.median(all_heights)) if all_heights else 1.0

    # Preliminary classification — needed so the heading-split heuristic and
    # the global heuristic both have a working alignment to inspect.
    for p in paragraphs:
        p.features = compute_features(p, page_with_margins, config)
        p.alignment, p.rule_fired = classify_paragraph(p.features, h_bar, config)

    # Split centered headings off the front of paragraphs that the gap and
    # font-size cues failed to separate (e.g. small absolute gap + same kegl).
    if config.use_heading_split:
        paragraphs = split_headings_from_adjacent(paragraphs, page_with_margins, config)
        # New body paragraphs from the split have empty features and no
        # alignment yet; (re)classify them. The heading half keeps its
        # 'center' / rule_fired='heading_heuristic' designation.
        for p in paragraphs:
            if not p.features:
                p.features = compute_features(p, page_with_margins, config)
            if p.alignment is None:
                p.alignment, p.rule_fired = classify_paragraph(p.features, h_bar, config)

    apply_global_heuristic(paragraphs, config)

    return paragraphs
