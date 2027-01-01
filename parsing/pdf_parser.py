"""Layout-aware PDF extractor handling two-column layouts, tables, and scanned PDFs."""

import io
from collections import defaultdict

import pdfplumber

from config import Settings
from guardrails import BadInputError
from parsing.models import LocatedBlock, ParsedDocument


def _group_words_to_lines(words: list[dict], y_tolerance: float = 4.0) -> list[str]:
    """Group positioned words into reading-order lines sorted left-to-right."""
    if not words:
        return []
    sorted_words = sorted(
        words, key=lambda w: (round(float(w["top"]) / y_tolerance), float(w["x0"]))
    )
    lines: list[list[dict]] = []
    current_top: float | None = None
    for word in sorted_words:
        top = float(word["top"])
        if current_top is None or abs(top - current_top) > y_tolerance:
            lines.append([word])
            current_top = top
        else:
            lines[-1].append(word)
    rendered_lines: list[str] = []
    for line_words in lines:
        line_words.sort(key=lambda w: float(w["x0"]))
        text = " ".join(str(w["text"]).strip() for w in line_words if str(w["text"]).strip())
        if text:
            rendered_lines.append(text)
    return rendered_lines


def _detect_two_column_split(words: list[dict], page_width: float) -> float | None:
    """Detect whether a page uses a clear two-column layout and return gutter X coordinate.

    Checks if most horizontal bands keep words strictly left or right of the mid-page
    gutter rather than spanning across the center.
    """
    if page_width <= 0 or len(words) < 20:
        return None
    mid = page_width * 0.45
    gutter_min = page_width * 0.32
    gutter_max = page_width * 0.58

    rows: dict[int, list[dict]] = defaultdict(list)
    for w in words:
        rows[round(float(w["top"]) / 8.0)].append(w)

    left_only = 0
    right_only = 0
    both_without_bridge = 0
    spanning = 0

    for row_words in rows.values():
        has_left = any(float(w["x1"]) < gutter_max for w in row_words)
        has_right = any(float(w["x0"]) > gutter_min for w in row_words)
        bridges = any(
            float(w["x0"]) < gutter_min and float(w["x1"]) > gutter_max for w in row_words
        )
        if bridges:
            spanning += 1
        elif has_left and has_right:
            both_without_bridge += 1
        elif has_left:
            left_only += 1
        elif has_right:
            right_only += 1

    # Require multiple split rows and minimal center-bridging lines
    if both_without_bridge >= 4 and spanning <= max(2, len(rows) // 6):
        return mid
    return None


def extract_pdf(raw_bytes: bytes, settings: Settings) -> ParsedDocument:
    """Extract reading-order text blocks and tables from a PDF, rejecting scanned files."""
    blocks: list[LocatedBlock] = []
    warnings: list[str] = []
    total_non_ws_chars = 0

    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise BadInputError("Uploaded PDF contains zero pages.", field="cv_file")

            for page_idx, page in enumerate(pdf.pages, start=1):
                words = page.extract_words(keep_blank_chars=False, use_text_flow=False) or []
                split_x = _detect_two_column_split(words, float(page.width or 0.0))

                if split_x is not None:
                    warnings.append(
                        f"Page {page_idx}: two-column layout detected; reading left column first."
                    )
                    left_words = [w for w in words if float(w["x1"]) <= split_x + 12.0]
                    right_words = [
                        w
                        for w in words
                        if float(w["x0"]) >= split_x - 12.0 and w not in left_words
                    ]
                    ordered_lines = _group_words_to_lines(left_words) + _group_words_to_lines(
                        right_words
                    )
                else:
                    ordered_lines = _group_words_to_lines(words)

                for line_idx, line in enumerate(ordered_lines, start=1):
                    total_non_ws_chars += len("".join(line.split()))
                    blocks.append(
                        LocatedBlock(
                            locator=f"cv:p{page_idx}:b{line_idx}",
                            text=line,
                            page_number=page_idx,
                        )
                    )

                # Extract explicit grid tables if not already captured cleanly
                tables = page.extract_tables() or []
                for tbl_idx, table in enumerate(tables, start=1):
                    for row_idx, row in enumerate(table or [], start=1):
                        cells = [str(c).strip() for c in (row or []) if c and str(c).strip()]
                        row_text = " | ".join(cells)
                        if row_text and all(
                            row_text not in b.text for b in blocks[-len(ordered_lines) :]
                        ):
                            total_non_ws_chars += len("".join(row_text.split()))
                            blocks.append(
                                LocatedBlock(
                                    locator=f"cv:p{page_idx}:tbl{tbl_idx}:r{row_idx}",
                                    text=row_text,
                                    page_number=page_idx,
                                )
                            )
    except BadInputError:
        raise
    except Exception as exc:
        raise BadInputError(
            "Unable to parse PDF file; ensure it is unencrypted and uncorrupted.",
            field="cv_file",
        ) from exc

    avg_chars = total_non_ws_chars / max(page_count, 1)
    if total_non_ws_chars == 0 or avg_chars < settings.min_cv_chars_per_page:
        raise BadInputError(
            "Uploaded PDF has no extractable text (possible scanned image PDF). "
            "Please export a text-selectable PDF or upload a DOCX file.",
            field="cv_file",
        )

    return ParsedDocument(
        file_format="pdf",
        page_count=page_count,
        blocks=blocks,
        warnings=warnings,
    )
