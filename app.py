from __future__ import annotations

import streamlit as st

from src.config import AppConfig
from src.generation import OllamaGenerator
from src.ingestion import extract_pdf_pages
from src.retrieval import PaperIndex, RetrievedPassage, format_citations


@st.cache_resource
def get_index(persist_directory: str, embedding_model: str) -> PaperIndex:
    return PaperIndex(persist_directory, embedding_model)


@st.cache_resource
def get_generator(base_url: str, model: str) -> OllamaGenerator:
    return OllamaGenerator(base_url=base_url, model=model)


def _show_passages(passages: list[RetrievedPassage]) -> None:
    with st.expander("Retrieved passages used", expanded=True):
        if not passages:
            st.write("No passages were retrieved.")
        for passage in passages:
            st.markdown(f"**{passage.source}, page {passage.page}**")
            st.write(passage.text)


def _render_chat(index: PaperIndex, generator: OllamaGenerator, config: AppConfig,
                 selected_ids: list[str]) -> None:
    messages = st.session_state.setdefault("messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                st.markdown("**Sources**")
                st.write(format_citations(message["passages"]) or "No supporting passages found.")
                _show_passages(message["passages"])

    question = st.chat_input("What would you like to know about the indexed papers?")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Finding evidence and asking the local model..."):
                passages = index.search(
                    question,
                    config.top_k,
                    config.max_distance,
                    document_ids=selected_ids or None,
                )
                if passages:
                    try:
                        answer = generator.answer(question, passages)
                    except RuntimeError as exc:
                        answer = f"Answer generation is unavailable: {exc}"
                else:
                    answer = (
                        "I couldn't find enough relevant evidence in the indexed papers "
                        "to answer that question."
                    )
            st.markdown(answer)
            st.markdown("**Sources**")
            st.write(format_citations(passages) or "No supporting passages found.")
            _show_passages(passages)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "passages": passages}
        )


def _settings() -> AppConfig:
    with st.sidebar:
        st.header("Configuration")
        chunk_size = st.slider("Chunk size (characters)", 300, 1800, 900, 100)
        overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 25)
        top_k = st.slider("Retrieved passages", 1, 12, 5)
        similarity_threshold = st.slider(
            "Maximum cosine distance", 0.0, 1.0, 0.55, 0.05,
            help="Passages farther away than this are treated as insufficient evidence.",
        )
        return AppConfig(
            chunk_size=chunk_size,
            chunk_overlap=min(overlap, chunk_size - 1),
            top_k=top_k,
            max_distance=similarity_threshold,
        )


def _render_library(index: PaperIndex, config: AppConfig) -> list[dict[str, str]]:
    st.subheader("Indexed papers")
    papers = index.list_documents()
    if not papers:
        st.info("No papers indexed yet.")
        return []

    selected_ids: list[str] = []
    for paper in papers:
        left, middle, right = st.columns([0.08, 0.72, 0.2])
        selected = left.checkbox(
            "Select " + paper["source"],
            key="select-" + paper["document_id"],
            label_visibility="collapsed",
        )
        middle.write(paper["source"])
        if selected:
            selected_ids.append(paper["document_id"])
        if right.button("Remove", key="remove-" + paper["document_id"]):
            index.remove_document(paper["document_id"])
            st.rerun()

    return [paper for paper in papers if paper["document_id"] in selected_ids]


def main() -> None:
    st.set_page_config(page_title="Research Paper Assistant", page_icon="📚", layout="wide")
    st.title("📚 Research Paper Assistant")
    st.caption("Ask questions about your papers and inspect the evidence behind every answer.")

    config = _settings()
    index = get_index(config.persist_directory, config.embedding_model)
    generator = get_generator(config.ollama_url, config.ollama_model)

    page = st.sidebar.radio("Workspace", ["Ask papers", "Compare papers"])
    uploads = st.file_uploader(
        "Upload research papers (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text-based PDFs are supported. OCR for scanned pages is not supported.",
    )
    if uploads and st.button("Index uploaded papers", type="primary"):
        for upload in uploads:
            try:
                pages = extract_pdf_pages(upload.getvalue(), upload.name)
                count = index.add_pages(
                    pages, upload.name, config.chunk_size, config.chunk_overlap
                )
                if count:
                    st.success(f"Indexed {upload.name}: {count} passages.")
                else:
                    st.info(f"{upload.name} is already indexed.")
            except ValueError as exc:
                st.warning(str(exc))

    st.divider()
    selected_papers = _render_library(index, config)

    if page == "Ask papers":
        st.subheader("Ask a question")
        st.caption(
            "Select papers above to limit retrieval to them; with no selection, all papers are searched."
        )
        _render_chat(
            index,
            generator,
            config,
            [paper["document_id"] for paper in selected_papers],
        )
    else:
        st.subheader("Compare papers")
        selected_names = [paper["source"] for paper in selected_papers]
        selected_ids = [paper["document_id"] for paper in selected_papers]
        if len(selected_ids) < 2:
            st.info("Select at least two indexed papers above to compare them.")
        elif st.button("Generate comparison", type="primary"):
            with st.spinner("Retrieving evidence for the selected papers..."):
                passages = index.search_by_documents(
                    "research objective methodology dataset results limitations",
                    selected_ids,
                    per_document=4,
                )
                if not passages:
                    st.warning("No passages were found for the selected papers.")
                else:
                    try:
                        comparison = generator.compare(selected_names, passages)
                    except RuntimeError as exc:
                        comparison = f"Answer generation is unavailable: {exc}"
                    st.markdown(comparison)
                    st.markdown("**Retrieved source passages**")
                    _show_passages(passages)


if __name__ == "__main__":
    main()
