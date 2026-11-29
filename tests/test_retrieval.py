from src.retrieval import PaperIndex, RetrievedPassage, format_citations


def test_result_conversion_filters_weak_matches_and_preserves_page_metadata() -> None:
    result = {
        "documents": [["relevant text", "weak text"]],
        "metadatas": [
            [
                {"source": "paper.pdf", "page": 3, "document_id": "doc"},
                {"source": "other.pdf", "page": 1, "document_id": "other"},
            ]
        ],
        "distances": [[0.2, 0.8]],
    }

    passages = PaperIndex._to_passages(result, max_distance=0.5)

    assert len(passages) == 1
    assert passages[0].citation == "[paper.pdf, p. 3]"
    assert passages[0].text == "relevant text"


def test_citation_list_is_unique_and_keeps_source_pages() -> None:
    repeated = RetrievedPassage("paper.pdf", 3, "A", 0.1, "doc")
    other_page = RetrievedPassage("paper.pdf", 4, "B", 0.2, "doc")

    assert format_citations([repeated, repeated, other_page]) == (
        "[paper.pdf, p. 3], [paper.pdf, p. 4]"
    )
