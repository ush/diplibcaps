import cv2
from loguru import logger
from service.formatting.alignment_detector import detect_alignment, AlignmentConfig, PageContext, Word as AlignmentWord
from service.formatting.color_detector import detect_colors, ColorConfig, Word as ColorWord
from service.formatting.font_size_detector import detect_font_sizes, FontSizeConfig, Word as FontSizeWord
from service.formatting.font_style_detector import detect_font_styles, FontStyleConfig, Word as FontStyleWord


class formattingService:
    def __init__(self):
        logger.info("formattingService initialized")

    def reconstructFormatting(self, extracted_data, image_path):
        word_refs = []
        font_size_words = []
        for line_idx, item in enumerate(extracted_data):
            if item.get("type") != "text_line":
                continue
            for word_idx, w in enumerate(item.get("words") or []):
                text = w.get("text", "")
                bbox = w.get("bbox")
                if not text or not bbox:
                    continue
                word_refs.append((line_idx, word_idx))
                font_size_words.append(FontSizeWord(
                    text=text,
                    bbox=list(bbox),
                    id=len(font_size_words),
                ))

        if not font_size_words:
            logger.warning("formattingService: no words to process, returning data unchanged")
            return extracted_data

        text_line_count = sum(1 for x in extracted_data if x.get("type") == "text_line")
        logger.info(
            f"formattingService: collected {len(font_size_words)} words from {text_line_count} text_lines"
        )

        font_size_result = detect_font_sizes(
            font_size_words,
            dpi=None,
            config=FontSizeConfig(),
        )

        logger.info(
            f"formattingService: font sizes detected; "
            f"n_clusters={font_size_result.n_clusters}, "
            f"used_fallback={font_size_result.used_fallback}, "
            f"effective_dpi={font_size_result.effective_dpi:.1f}, "
            f"cluster_centers_pt={[f'{c:.1f}' for c in font_size_result.cluster_centers_pt]}"
        )

        for i, (line_idx, word_idx) in enumerate(word_refs):
            word = extracted_data[line_idx]["words"][word_idx]
            word["font_size_pt"] = int(font_size_result.predicted_pt[i])
            word["font_size_cluster_id"] = int(font_size_result.cluster_id[i])

        font_style_words = []
        for i, (line_idx, word_idx) in enumerate(word_refs):
            word = extracted_data[line_idx]["words"][word_idx]
            font_style_words.append(FontStyleWord(
                text=word["text"],
                bbox=list(word["bbox"]),
                id=i,
                font_size_cluster_id=int(font_size_result.cluster_id[i]),
            ))

        image_bgr = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if image_bgr is not None else None
        if image_rgb is None:
            logger.error(
                f"formattingService: could not read image at {image_path}; skipping font style detection"
            )
            for line_idx, word_idx in word_refs:
                w = extracted_data[line_idx]["words"][word_idx]
                w["bold"] = False
                w["italic"] = False
        else:
            font_style_config = FontStyleConfig(use_per_kegel_clustering=True)
            font_style_result = detect_font_styles(image_rgb, font_style_words, config=font_style_config)
            n_total = len(font_style_result.is_bold)
            n_bold = sum(font_style_result.is_bold)
            n_italic = sum(font_style_result.is_italic)
            logger.info(
                f"formattingService: font styles detected; "
                f"bold_threshold={font_style_result.bold_threshold_used:.3f}, "
                f"italic_threshold={font_style_result.italic_threshold_used_deg:.2f}°, "
                f"bold_bimodal={font_style_result.bold_is_bimodal}, "
                f"italic_bimodal={font_style_result.italic_is_bimodal}, "
                f"n_bold={n_bold}/{n_total} ({100 * n_bold / max(n_total, 1):.1f}%), "
                f"n_italic={n_italic}/{n_total} ({100 * n_italic / max(n_total, 1):.1f}%), "
                f"sanity_bold_reverted={font_style_result.sanity_bold_reverted}, "
                f"sanity_italic_reverted={font_style_result.sanity_italic_reverted}"
            )
            for i, (line_idx, word_idx) in enumerate(word_refs):
                w = extracted_data[line_idx]["words"][word_idx]
                w["bold"] = bool(font_style_result.is_bold[i])
                w["italic"] = bool(font_style_result.is_italic[i])

        if image_rgb is None:
            logger.error(
                f"formattingService: image unavailable; defaulting all colors to black"
            )
            for line_idx, word_idx in word_refs:
                w = extracted_data[line_idx]["words"][word_idx]
                w["color_rgb"] = (0, 0, 0)
                w["color_name"] = "black"
        else:
            color_words = []
            for i, (line_idx, word_idx) in enumerate(word_refs):
                word = extracted_data[line_idx]["words"][word_idx]
                color_words.append(ColorWord(
                    text=word["text"],
                    bbox=list(word["bbox"]),
                    id=i,
                ))
            color_result = detect_colors(image_rgb, color_words, config=ColorConfig())
            n_total = len(color_result.word_named)
            n_black = sum(1 for n in color_result.word_named if n == "Black")
            logger.info(
                f"formattingService: colors detected; "
                f"n_clusters={color_result.n_clusters}, "
                f"silhouette={color_result.silhouette_score:.3f}, "
                f"paper={color_result.paper_color_before_wb} -> {color_result.paper_color_rgb}, "
                f"palette={color_result.cluster_named}, "
                f"n_black={n_black}/{n_total} ({100 * n_black / max(n_total, 1):.1f}%), "
                f"n_snapped_to_black={color_result.n_snapped_to_black}"
            )
            for i, (line_idx, word_idx) in enumerate(word_refs):
                w = extracted_data[line_idx]["words"][word_idx]
                w["color_rgb"] = tuple(int(c) for c in color_result.word_colors_rgb[i])
                w["color_name"] = color_result.word_named[i]

        alignment_words = []
        alignment_to_orig = {}
        for i, (line_idx, word_idx) in enumerate(word_refs):
            w = extracted_data[line_idx]["words"][word_idx]
            alignment_words.append(AlignmentWord(
                text=w["text"],
                bbox=list(w["bbox"]),
                id=i,
                font_size_pt=float(w.get("font_size_pt", 12)),
            ))
            alignment_to_orig[i] = (line_idx, word_idx)

        if image_bgr is not None:
            page_h, page_w = image_bgr.shape[:2]
        elif alignment_words:
            page_w = max(w.bbox[0] + w.bbox[2] for w in alignment_words) + 50
            page_h = max(w.bbox[1] + w.bbox[3] for w in alignment_words) + 50
        else:
            page_w, page_h = 1000, 1000

        page_ctx = PageContext(width=int(page_w), height=int(page_h))
        paragraphs = detect_alignment(alignment_words, page_ctx, config=AlignmentConfig())

        logger.info(
            f"formattingService: alignment detected; "
            f"{len(paragraphs)} paragraphs, "
            f"alignments={[p.alignment for p in paragraphs]}"
        )

        tables = [item for item in extracted_data if item.get("type") == "table"]
        new_extracted_data = []

        for paragraph in paragraphs:
            paragraph_lines = []
            for line in paragraph.lines:
                line_words = []
                for aw in line.words:
                    orig_line_idx, orig_word_idx = alignment_to_orig[aw.id]
                    orig_word = extracted_data[orig_line_idx]["words"][orig_word_idx]
                    line_words.append({
                        "text": orig_word["text"],
                        "bbox": orig_word["bbox"],
                        "font_size_pt": orig_word.get("font_size_pt", 12),
                        "bold": orig_word.get("bold", False),
                        "italic": orig_word.get("italic", False),
                        "color_rgb": orig_word.get("color_rgb", (0, 0, 0)),
                        "color_name": orig_word.get("color_name", "black"),
                    })

                if line_words:
                    line_left = min(w["bbox"][0] for w in line_words)
                    line_top = min(w["bbox"][1] for w in line_words)
                    line_right = max(w["bbox"][0] + w["bbox"][2] for w in line_words)
                    line_bottom = max(w["bbox"][1] + w["bbox"][3] for w in line_words)
                    line_bbox = (line_left, line_top, line_right - line_left, line_bottom - line_top)
                else:
                    line_bbox = (0, 0, 0, 0)

                paragraph_lines.append({"words": line_words, "bbox": line_bbox})

            if paragraph_lines:
                p_left = min(l["bbox"][0] for l in paragraph_lines)
                p_top = min(l["bbox"][1] for l in paragraph_lines)
                p_right = max(l["bbox"][0] + l["bbox"][2] for l in paragraph_lines)
                p_bottom = max(l["bbox"][1] + l["bbox"][3] for l in paragraph_lines)
                p_bbox = (p_left, p_top, p_right - p_left, p_bottom - p_top)
            else:
                p_bbox = (0, 0, 0, 0)

            new_extracted_data.append({
                "type": "paragraph",
                "alignment": paragraph.alignment or "left",
                "lines": paragraph_lines,
                "bbox": p_bbox,
            })

        new_extracted_data.extend(tables)

        return new_extracted_data
