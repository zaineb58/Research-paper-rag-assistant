import pytest

from src.chunking import split_text


def test_split_text_preserves_page_and_overlaps_content() -> None:
    chunks = split_text("alpha beta gamma delta epsilon", page=4, chunk_size=16, overlap=5)

    assert len(chunks) > 1
    assert all(chunk.page == 4 for chunk in chunks)
    assert chunks[0].text.startswith("alpha")
    assert set(" ".join(chunk.text for chunk in chunks).split()) >= {
        "alpha", "beta", "gamma", "delta", "epsilon"
    }
    assert chunks[0].text.split()[-1] in chunks[1].text.split()


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_split_text_rejects_invalid_chunk_settings(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("text", page=1, chunk_size=chunk_size, overlap=overlap)


def test_split_text_ignores_blank_content() -> None:
    assert split_text(" \n\t ", page=1, chunk_size=20, overlap=2) == []
