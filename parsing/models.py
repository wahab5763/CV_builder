"""Structured extraction models shared by PDF and DOCX parsers."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LocatedBlock:
    """Single extracted text block tagged with its exact source locator."""

    locator: str  # e.g., "cv:p1:b3" or "cv:docx:p4" or "cv:docx:tbl0:r1"
    text: str
    page_number: int = 1
    is_header: bool = False


@dataclass
class ParsedDocument:
    """Complete layout-aware extraction payload from a candidate CV file."""

    file_format: str  # "pdf" | "docx"
    page_count: int
    blocks: list[LocatedBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Render clean reading-order text annotated with block locators."""
        return "\n".join(f"[{b.locator}] {b.text}" for b in self.blocks if b.text.strip())

    @property
    def plain_text(self) -> str:
        """Return plain reading-order text without locator prefixes."""
        return "\n".join(b.text for b in self.blocks if b.text.strip())
