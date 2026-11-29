# Evaluation

## Retrieval dataset

`data/evaluation.json` contains a synthetic, manually checked corpus, expected
answers, and three gold question-to-source/page matches. It is deliberately
not represented as a published study. The checked fixture statements are:

| Source | Page | Passage |
|---|---:|---|
| evaluation_fixture.pdf | 1 | This example study investigates whether spaced practice improves retention of unfamiliar technical terms in adult learners. |
| evaluation_fixture.pdf | 2 | The study used 48 adult volunteers who were randomly assigned to either a spaced-practice group or a single-session group. |
| evaluation_fixture.pdf | 2 | The authors note that the small volunteer sample and the short two-week follow-up limit generalization. |

The evaluation script indexes this fixture into a temporary Chroma collection,
so no PDF upload or changes to the application's paper index are needed. Run
`python scripts/run_evaluation.py`. It reports per-question and mean Recall@K,
then asks the configured local Ollama model to answer each question. Matching
is at source-and-page level; each gold page is a relevant retrieval hit. The
dataset should be expanded with manually verified questions for real papers
before drawing conclusions about application quality.

Use `python scripts/run_evaluation.py --retrieval-only` for the repeatable
retrieval-only portion when Ollama is unavailable.

## Answer grounding rubric (manual)

Review a sample of generated answers alongside the retrieved passage viewer.
Score each category 0 (fail), 1 (partial), or 2 (pass):

1. **Evidence support:** every factual claim is entailed by a retrieved passage.
2. **Citation correctness:** each claim has a citation whose filename and page
   actually support it.
3. **Abstention:** unsupported or absent facts are explicitly identified rather
   than guessed.

Report the mean score per category and note any unsupported claim. This rubric
is intentionally human-scored: the local model must not grade its own
grounding.
