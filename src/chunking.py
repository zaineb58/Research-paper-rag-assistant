from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int
    chunk_index: int


def split_text(text: str, page: int, chunk_size: int, overlap: int) -> list[TextChunk]:
    """Split one page into overlapping, whitespace-aware character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(TextChunk(piece, page, len(chunks)))
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
        while start < len(normalized) and normalized[start].isspace():
            start += 1
    return chunks
