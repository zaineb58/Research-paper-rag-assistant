# Research Paper Assistant

I built this app to make it easier to explore research papers without losing
track of where an answer came from. Upload PDFs, ask questions, and get
responses grounded in passages from the papers, with filename and page
citations. You can also compare multiple papers across their objectives,
methods, datasets, results, and limitations.

The app runs locally with Streamlit, ChromaDB, Sentence Transformers, and
Ollama. It stores extracted text, embeddings, and source metadata in ChromaDB;
it does not keep copies of the original PDFs.

## What it can do

- Index one or more text-based research PDFs.
- Keep each passage linked to its source document and page.
- Search the indexed papers and show the passages used for an answer.
- Compare two or more selected papers, with citations for supported claims.
- Remove papers from the local index.
- Adjust chunk size, overlap, retrieval count, and similarity threshold.
- Explain when a PDF has no extractable text. OCR for scanned papers is not
  supported.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com/) installed and running locally
- A chat model pulled into Ollama, such as `llama3.2`
- Enough local memory for the embedding and chat models

Pinned package versions are listed in `requirements.txt`. Embeddings use
`sentence-transformers/all-MiniLM-L6-v2` by default. On its first run, this
model is downloaded from Hugging Face.

## Run locally

### Windows

Use Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

In one terminal, download the model and start Ollama:

```powershell
ollama pull llama3.2
ollama serve
```

In another terminal, with the virtual environment activated, start the app:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. The app reads settings from `.env`
when that file exists; environment variables set in the shell take precedence.

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

In separate terminals:

```bash
ollama pull llama3.2
ollama serve
```

```bash
source .venv/bin/activate
streamlit run app.py
```

## Using the app

1. Upload one or more PDFs and click **Index uploaded papers**.
2. Select papers in the indexed list to limit your questions or comparison.
   Leave all papers unselected to search the full index.
3. Ask a question in the chat. Expand the retrieved passages to check the
   evidence and citations behind the response.
4. Choose **Compare papers**, select at least two papers, and generate a
   structured comparison.
5. Use **Remove** to delete a paper and its passages from the index.

For example, try **“What was the research objective?”** or **“What
limitations did the authors report?”** Citations use the format
`[paper-filename.pdf, p. 4]`. I recommend checking the cited passage yourself:
the retrieval threshold is approximate, and a citation alone does not guarantee
that a claim is supported.

Scanned or image-only PDFs are not processed with OCR in this version. The app
will let you know when it cannot extract text.

## Tests and evaluation

Run the unit tests with:

```powershell
python -m pytest
```

I included a small synthetic evaluation set in `data/evaluation.json`. It is
for testing the evaluation flow, not a source of claims about a published
paper. See [`docs/evaluation.md`](docs/evaluation.md) for its questions and the
manual answer-grounding rubric.

To run it:

```powershell
python scripts/run_evaluation.py
```

Retrieval can be checked without Ollama:

```powershell
python scripts/run_evaluation.py --retrieval-only
```

The script builds a temporary index, reports per-question and mean Recall@K,
and prints generated answers alongside the expected answers. You need Ollama
and the configured chat model running for the answer-generation part.
Grounding is reviewed manually; the project does not include an automated
claim verifier.

## Architecture

The app keeps the RAG pipeline in one Streamlit application rather than
splitting it into services. The data flow is shown in the
[architecture diagram](docs/architecture.md).

## Docker

Ollama stays on the host; the container runs only the Streamlit app. On Docker
Desktop for Windows or macOS, point the app to the host's Ollama server:

```powershell
docker build -t research-paper-assistant .
docker run --rm -p 8501:8501 `
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
  -v "${PWD}\data:/app/data" research-paper-assistant
```

On Linux, set `OLLAMA_BASE_URL` to an address the container can reach. The
mounted `data` directory keeps the Chroma index between runs.

## Screenshots

To capture screenshots, start the app, index a real paper, and ask a question.
For the Q&A screen, expand the retrieved passages so the evidence and citation
are visible. For a comparison screen, select at least two papers and generate
the comparison. I have not included screenshots in this repository.
