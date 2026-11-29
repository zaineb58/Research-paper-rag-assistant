from src.generation import OllamaGenerator
from src.retrieval import RetrievedPassage


def test_context_contains_exact_filename_and_page_citation() -> None:
    passage = RetrievedPassage(
        source="paper.pdf", page=7, text="Evidence text.", distance=0.1, document_id="id"
    )

    assert OllamaGenerator._context([passage]) == "[paper.pdf, p. 7]\nEvidence text."


def test_comparison_requires_two_papers() -> None:
    generator = OllamaGenerator("http://localhost:11434", "llama3.2")

    try:
        generator.compare(["only-one.pdf"], [])
    except ValueError as exc:
        assert "at least two" in str(exc)
    else:
        raise AssertionError("Expected ValueError for fewer than two papers")
