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
