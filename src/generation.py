from __future__ import annotations

from src.retrieval import RetrievedPassage
import requests


class OllamaGenerator:
    def __init__(self, base_url: str, model: str, timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _generate(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Answer only from the provided paper passages. Cite each "
                                "claim using the exact [filename, p. N] marker next to the "
                                "claim. If evidence is missing or unclear, say so plainly. "
                                "Never invent facts, quotations, or citations."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. Start Ollama and "
                f"make sure model '{self.model}' is available."
            ) from exc
        try:
            return str(payload["message"]["content"]).strip()
        except (KeyError, TypeError) as exc:
            raise RuntimeError("Ollama returned an unexpected chat response.") from exc

    @staticmethod
    def _context(passages: list[RetrievedPassage]) -> str:
        return "\n\n".join(f"{p.citation}\n{p.text}" for p in passages)

    def answer(self, question: str, passages: list[RetrievedPassage]) -> str:
        if not passages:
            return "I couldn't find enough relevant evidence in the indexed papers to answer."
        return self._generate(
            f"Question: {question}\n\nPaper passages:\n{self._context(passages)}"
        )

    def compare(
        self, paper_names: list[str], passages: list[RetrievedPassage]
    ) -> str:
        if len(paper_names) < 2:
            raise ValueError("Select at least two papers to compare.")
        if not passages:
            return "No evidence was retrieved for the selected papers."
        sections = (
            "Research objective",
            "Methodology",
            "Dataset",
            "Main results",
            "Limitations",
        )
        headings = "\n".join(f"## {section}" for section in sections)
        return self._generate(
            "Compare these papers: "
            + ", ".join(paper_names)
            + ". Complete each section below. Cite every factual claim with its exact "
            "source marker. For facts not established by the passages, write "
            "'Not stated in the retrieved passages.' Do not fill gaps from memory.\n\n"
            + headings
            + "\n\nPaper passages:\n"
            + self._context(passages)
        )
