import fitz
import pytest

from src.ingestion import extract_pdf_pages


def _pdf_with_pages(text_by_page: list[str]) -> bytes:
    document = fitz.open()
    for text in text_by_page:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def test_extract_pdf_pages_keeps_filename_and_one_based_page_numbers() -> None:
    pages = extract_pdf_pages(_pdf_with_pages(["Paper title and abstract text.", "Second page content."]), "paper.pdf")

    assert [(page.source, page.page) for page in pages] == [
        ("paper.pdf", 1),
        ("paper.pdf", 2),
    ]
    assert "abstract" in pages[0].text


def test_extract_pdf_pages_explains_ocr_is_unsupported_for_image_only_pdf() -> None:
    with pytest.raises(ValueError, match="OCR is not supported"):
        extract_pdf_pages(_pdf_with_pages([""]), "scan.pdf")


def test_extract_pdf_pages_accepts_short_text_documents() -> None:
    pages = extract_pdf_pages(_pdf_with_pages(["Short text."]), "short.pdf")

    assert pages[0].text == "Short text."
