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

    Checks whether multiple horizontal rows contain a wide inter-column whitespace gap
    (>= 24pt) near the page center, rather than normal 3-6pt word spacing.
    """
    if page_width <= 0 or len(words) < 20:
        return None
    gutter_min = page_width * 0.30
    gutter_max = page_width * 0.70

    rows: dict[int, list[dict]] = defaultdict(list)
    for w in words:
        rows[round(float(w["top"]) / 8.0)].append(w)

    split_rows = 0
    continuous_rows = 0
    gutter_centers: list[float] = []

    for row_words in rows.values():
        ordered = sorted(row_words, key=lambda w: float(w["x0"]))
        has_left = float(ordered[0]["x0"]) < gutter_min
        has_right = float(ordered[-1]["x1"]) > gutter_max
        if not (has_left and has_right):
            continue
        max_center_gap = 0.0
        gap_mid = page_width * 0.50
        for a, b in zip(ordered, ordered[1:], strict=False):
            gap_start = float(a["x1"])
            gap_end = float(b["x0"])
            gap = gap_end - gap_start
            mid_pt = (gap_start + gap_end) / 2.0
            if gutter_min <= mid_pt <= gutter_max and gap > max_center_gap:
                max_center_gap = gap
                gap_mid = mid_pt
        if max_center_gap >= 24.0:
            split_rows += 1
            gutter_centers.append(gap_mid)
        else:
            continuous_rows += 1

    if split_rows >= 4 and continuous_rows <= max(2, len(rows) // 6):
        gutter_centers.sort()
        return gutter_centers[len(gutter_centers) // 2]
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
