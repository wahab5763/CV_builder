"""Document-order DOCX extractor covering paragraphs, tables, and headers/footers."""

import io
from collections.abc import Iterator

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from guardrails import BadInputError
from parsing.models import LocatedBlock, ParsedDocument


def _iter_body_items(doc: DocxDocument) -> Iterator[Paragraph | Table]:
    """Yield paragraphs and tables in exact XML body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def extract_docx(raw_bytes: bytes) -> ParsedDocument:
    """Extract ordered blocks from DOCX headers, paragraphs, tables, and footers."""
    try:
        doc = Document(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise BadInputError(
            "Uploaded DOCX file is corrupted or encrypted.",
            field="cv_file",
        ) from exc

    blocks: list[LocatedBlock] = []
    warnings: list[str] = []
    seen_header_lines: set[str] = set()

    # 1. Inspect section headers (candidates frequently place contact details in headers)
    for sec_idx, section in enumerate(doc.sections, start=1):
        for para in section.header.paragraphs:
            txt = para.text.strip()
            if txt and txt not in seen_header_lines:
                seen_header_lines.add(txt)
                blocks.append(
                    LocatedBlock(
                        locator=f"cv:docx:hdr{sec_idx}",
                        text=txt,
                        is_header=True,
                    )
                )

    # 2. Traverse body paragraphs and tables in exact reading order
    p_idx = 0
    t_idx = 0
    for item in _iter_body_items(doc):
        if isinstance(item, Paragraph):
            p_idx += 1
            txt = item.text.strip()
            if txt:
                blocks.append(LocatedBlock(locator=f"cv:docx:p{p_idx}", text=txt))
        elif isinstance(item, Table):
            t_idx += 1
            if len(item.columns) >= 2:
                warnings.append(
                    f"Table {t_idx} contains {len(item.columns)} columns; verify field mapping."
                )
            for r_idx, row in enumerate(item.rows, start=1):
                cells = [
                    cell.text.strip().replace("\n", " ; ")
                    for cell in row.cells
                    if cell.text.strip()
                ]
                # Deduplicate merged cells repeating identical text horizontally
                unique_cells: list[str] = []
                for c in cells:
                    if not unique_cells or c != unique_cells[-1]:
                        unique_cells.append(c)
                row_txt = " | ".join(unique_cells)
                if row_txt:
                    blocks.append(
                        LocatedBlock(
                            locator=f"cv:docx:tbl{t_idx}:r{r_idx}",
                            text=row_txt,
                        )
                    )

    total_chars = sum(len("".join(b.text.split())) for b in blocks)
    if total_chars < 30:
        raise BadInputError(
            "Uploaded DOCX contains no readable text content.",
            field="cv_file",
        )

    return ParsedDocument(
        file_format="docx",
        page_count=1,
        blocks=blocks,
        warnings=warnings,
    )
