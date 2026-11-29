from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    source: str
    page: int
    text: str


def extract_pdf_pages(pdf_bytes: bytes, filename: str) -> list[PageText]:
    """Extract text from a PDF and reject documents that appear to need OCR."""
    import fitz

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"{filename} is not a readable PDF: {exc}") from exc

    with document:
        pages = [
            PageText(filename, page_number, page.get_text("text").strip())
            for page_number, page in enumerate(document, start=1)
        ]
    if not pages or not any(page.text for page in pages):
        raise ValueError(
            f"{filename} contains no extractable text. It may be scanned; OCR is not "
            "supported in this version."
        )
    return pages
