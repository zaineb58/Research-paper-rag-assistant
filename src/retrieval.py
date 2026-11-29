from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.chunking import split_text
from src.ingestion import PageText


@dataclass(frozen=True)
class RetrievedPassage:
    source: str
    page: int
    text: str
    distance: float
    document_id: str

    @property
    def citation(self) -> str:
        return f"[{self.source}, p. {self.page}]"


def format_citations(passages: list[RetrievedPassage]) -> str:
    return ", ".join(dict.fromkeys(passage.citation for passage in passages))


class PaperIndex:
    """Chroma-backed paper index; embeddings are generated locally."""

    def __init__(self, persist_directory: str, embedding_model: str) -> None:
        import chromadb

        from src.embeddings import SentenceTransformerEmbeddings

        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            "research_papers", metadata={"hnsw:space": "cosine"}
        )
        self._embeddings = SentenceTransformerEmbeddings(embedding_model)

    def close(self) -> None:
        """Release the persistent vector store before directory cleanup."""
        close = getattr(self._client, "close", None)
        if close is not None:
            close()

    def add_pages(
        self, pages: list[PageText], filename: str, chunk_size: int, overlap: int
    ) -> int:
        full_text = "\n".join(page.text for page in pages)
        document_id = hashlib.sha256(
            filename.encode("utf-8") + b"\0" + full_text.encode("utf-8")
        ).hexdigest()
        if any(paper["document_id"] == document_id for paper in self.list_documents()):
            return 0

        records: list[tuple[str, dict[str, Any], str]] = []
        for page in pages:
            for chunk in split_text(page.text, page.page, chunk_size, overlap):
                chunk_id = f"{document_id}-{page.page}-{chunk.chunk_index}"
                records.append(
                    (
                        chunk_id,
                        {
                            "source": filename,
                            "page": page.page,
                            "document_id": document_id,
                            "chunk_index": chunk.chunk_index,
                        },
                        chunk.text,
                    )
                )
        if not records:
            raise ValueError(f"{filename} contains no text that can be indexed.")

        self._collection.upsert(
            ids=[record[0] for record in records],
            metadatas=[record[1] for record in records],
            documents=[record[2] for record in records],
            embeddings=self._embeddings.embed_documents([record[2] for record in records]),
        )
        return len(records)

    def list_documents(self) -> list[dict[str, str]]:
        result = self._collection.get(include=["metadatas"])
        papers: dict[str, dict[str, str]] = {}
        for metadata in result.get("metadatas") or []:
            if metadata:
                document_id = str(metadata["document_id"])
                papers[document_id] = {
                    "document_id": document_id,
                    "source": str(metadata["source"]),
                }
        return sorted(papers.values(), key=lambda paper: paper["source"].casefold())

    def remove_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def search(
        self,
        question: str,
        top_k: int = 5,
        max_distance: float = 0.55,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedPassage]:
        query = self._embeddings.embed_query(question)
        if document_ids:
            passages: list[RetrievedPassage] = []
            for document_id in document_ids:
                result = self._collection.query(
                    query_embeddings=[query],
                    n_results=top_k,
                    where={"document_id": document_id},
                    include=["documents", "metadatas", "distances"],
                )
                passages.extend(self._to_passages(result, max_distance))
            return sorted(passages, key=lambda passage: passage.distance)[:top_k]
        result = self._collection.query(
            query_embeddings=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return self._to_passages(result, max_distance)

    def search_by_documents(
        self, query: str, document_ids: list[str], per_document: int = 4
    ) -> list[RetrievedPassage]:
        passages: list[RetrievedPassage] = []
        embedding = self._embeddings.embed_query(query)
        for document_id in document_ids:
            result = self._collection.query(
                query_embeddings=[embedding],
                n_results=per_document,
                where={"document_id": document_id},
                include=["documents", "metadatas", "distances"],
            )
            passages.extend(self._to_passages(result, max_distance=1.0))
        return passages

    @staticmethod
    def _to_passages(result: dict[str, Any], max_distance: float) -> list[RetrievedPassage]:
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        passages = [
            RetrievedPassage(
                source=str(metadata["source"]),
                page=int(metadata["page"]),
                text=text,
                distance=float(distance),
                document_id=str(metadata["document_id"]),
            )
            for text, metadata, distance in zip(documents, metadatas, distances)
            if metadata and float(distance) <= max_distance
        ]
        return passages
