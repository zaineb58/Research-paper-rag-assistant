from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import AppConfig
from src.evaluation import recall_at_k
from src.generation import OllamaGenerator
from src.ingestion import PageText
from src.retrieval import PaperIndex


def main() -> None:
    dataset = json.loads((ROOT / "data" / "evaluation.json").read_text(encoding="utf-8"))
    config = AppConfig()
    with TemporaryDirectory(prefix="paper-assistant-eval-") as directory:
        index = PaperIndex(directory, config.embedding_model)
        fixture = [
            PageText(dataset["fixture"]["source"], page["page"], page["text"])
            for page in dataset["fixture"]["pages"]
        ]
        index.add_pages(fixture, dataset["fixture"]["source"], 500, 60)
        generator = OllamaGenerator(config.ollama_url, config.ollama_model)
        scores: list[float] = []

        print("Retrieval evaluation (Recall@K)")
        for case in dataset["questions"]:
            retrieved = index.search(
                case["question"], top_k=dataset["k"], max_distance=1.0
            )
            retrieved_ids = [f"{p.source}|{p.page}" for p in retrieved]
            score = recall_at_k(
                retrieved_ids, case["relevant_source_pages"], dataset["k"]
            )
            scores.append(score)
            print(f"\nQ: {case['question']}\nRecall@{dataset['k']}: {score:.2f}")
            print("Retrieved:", ", ".join(p.citation for p in retrieved) or "(none)")
            print("Expected answer:", case["expected_answer"])
            print("Generated answer:", generator.answer(case["question"], retrieved))

        average = sum(scores) / len(scores) if scores else 0.0
        print(f"\nMean Recall@{dataset['k']}: {average:.2f}")
        print(
            "\nAnswer grounding requires human review. For each generated answer, "
            "score the documented rubric in docs/evaluation.md."
        )


if __name__ == "__main__":
    main()
