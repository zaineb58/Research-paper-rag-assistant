# Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit app]
    UI --> PDF[PDF upload]
    PDF --> EX[PyMuPDF page extraction]
    EX --> CH[Overlapping page-aware chunking]
    CH --> EM[Sentence Transformers embeddings]
    EM --> DB[(Persistent ChromaDB)]
    UI --> Q[Question or comparison request]
    Q --> QE[Local query embedding]
    QE --> DB
    DB --> CTX[Retrieved passages with filename and page]
    CTX --> OL[Ollama local chat model]
    OL --> ANS[Grounded response and citations]
    ANS --> UI
```

The Streamlit process owns the pipeline; no separate services are needed beyond
the local Ollama server. ChromaDB and the embedding model run on the same
machine. Uploaded documents are stored as derived vectors and metadata in the
configured Chroma persistence directory, not as original PDFs.

## Technology choices

- **PyMuPDF:** extracts text and page numbers from text-based PDFs.
- **Sentence Transformers:** creates local dense embeddings for passages and
  questions.
- **ChromaDB:** persists the vector collection and metadata on disk.
- **Ollama:** runs a local chat model for answer and comparison generation.
- **Streamlit:** provides a small local web interface and chat UX.
- **Pytest:** validates chunking, ingestion, retrieval, generation helpers, and
  evaluation calculations.

## Limitations

- Scanned or image-only PDFs require OCR, which this version does not perform.
- Retrieval is lexical meaning through embeddings, not a guarantee of factual
  entailment.
- The chat model can still make unsupported claims; retrieved passages and
  source markers must be checked by the user.
- A fixed cosine-distance threshold is approximate and may need adjustment.
- This project does not store a separate user account, audit log, or original
  PDF files.
- Answer quality depends on the selected Ollama model and available hardware.
