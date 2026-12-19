
"""Streamlit chat interface for the RAG Document Q&A system.

Run with: streamlit run app.py
"""

import streamlit as st

from config import (
    GOOGLE_API_KEY,
    GOOGLE_MODEL,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    INDEX_DIR,
    UPLOAD_DIR,
)
from src.document_loader import load_document, save_uploaded_file
from src.embeddings import load_embeddings
from src.llm import get_llm
from src.rag_pipeline import RAGPipeline
from src.text_splitter import split_documents
from src.utils import clear_directory, ensure_directories
from src.vector_store import (
    add_to_vector_store,
    create_vector_store,
    delete_saved_index,
    load_manifest,
    load_vector_store,
    save_manifest,
    save_vector_store,
)

# Page setup
st.set_page_config(
    page_title="Ask Your Documents",
    page_icon="📖",
    layout="wide",
)

# Custom styling
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');

.stApp {
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}

.stApp button, .stApp input, .stApp textarea {
    font-family: 'IBM Plex Sans', system-ui, sans-serif;
}

.block-container {
    padding-top: 2rem;
    max-width: 1000px;
}

section[data-testid="stSidebar"] {
    border-right: 1px solid #DCE4E7;
}

.app-title {
    font-family: 'Source Serif 4', Georgia, serif;
    font-size: 2.3rem;
    font-weight: 700;
    color: #0F4C5C;
    line-height: 1.15;
    margin: 0;
}

.app-subtitle {
    color: #5B6B73;
    margin: 0.35rem 0 1.4rem 0;
    font-size: 1.02rem;
}

.doc-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    padding: 0.45rem 0;
    border-bottom: 1px solid #E6ECEE;
    font-size: 0.9rem;
}

.doc-name {
    font-weight: 500;
    word-break: break-word;
}

.doc-meta {
    color: #5B6B73;
    font-size: 0.8rem;
    white-space: nowrap;
}

.citation {
    border-left: 4px solid #E09F3E;
    background: #FFFFFF;
    padding: 0.6rem 0.9rem;
    margin: 0.55rem 0;
    border-radius: 0 6px 6px 0;
    border-top: 1px solid #E6ECEE;
    border-right: 1px solid #E6ECEE;
    border-bottom: 1px solid #E6ECEE;
}

.citation-head {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
}

.citation-file {
    font-weight: 600;
    color: #12232B;
    word-break: break-word;
}

.citation-page {
    background: #FBEFD7;
    color: #7A4B00;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.1rem 0.55rem;
    border-radius: 999px;
}

.citation-text {
    color: #4A5A62;
    font-size: 0.88rem;
    margin-top: 0.35rem;
    line-height: 1.5;
}

.empty-state {
    border: 1.5px dashed #AFC1C7;
    border-radius: 10px;
    padding: 1.6rem 1.4rem;
    background: #FFFFFF;
    color: #12232B;
}

.empty-state h4 {
    font-family: 'Source Serif 4', Georgia, serif;
    margin: 0 0 0.4rem 0;
    color: #0F4C5C;
}

.empty-state p {
    margin: 0.2rem 0;
    color: #4A5A62;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

ensure_directories(UPLOAD_DIR, INDEX_DIR)


# Cached embedding model
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return load_embeddings()


# Session state
def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
        st.session_state.manifest = load_manifest()

        if st.session_state.manifest:
            st.session_state.vector_store = load_vector_store(
                get_embeddings()
            )

            if st.session_state.vector_store is None:
                st.session_state.manifest = []

    if "manifest" not in st.session_state:
        st.session_state.manifest = []


init_session_state()


# Process uploaded documents
def process_uploaded_files(uploaded_files, chunk_size, chunk_overlap):
    already_indexed = {
        entry["name"] for entry in st.session_state.manifest
    }

    new_files = [
        file for file in uploaded_files
        if file.name not in already_indexed
    ]

    if not new_files:
        st.sidebar.info("These files are already indexed.")
        return

    embeddings = get_embeddings()
    added_any = False

    with st.sidebar.status(
        "Processing documents...", expanded=True
    ) as status:

        for uploaded in new_files:
            try:
                st.write(f"Reading {uploaded.name}")

                path = save_uploaded_file(
                    uploaded.name,
                    uploaded.getvalue()
                )

                pages = load_document(path)

                st.write(f"Splitting {len(pages)} pages into chunks")

                chunks = split_documents(
                    pages,
                    chunk_size,
                    chunk_overlap
                )

                st.write(f"Creating {len(chunks)} embeddings")

                if st.session_state.vector_store is None:
                    st.session_state.vector_store = create_vector_store(
                        chunks,
                        embeddings
                    )
                else:
                    add_to_vector_store(
                        st.session_state.vector_store,
                        chunks
                    )

                st.session_state.manifest.append({
                    "name": uploaded.name,
                    "pages": len(pages),
                    "chunks": len(chunks),
                })

                added_any = True

            except Exception as error:
                st.error(f"{uploaded.name}: {error}")

        if added_any:
            save_vector_store(st.session_state.vector_store)
            save_manifest(st.session_state.manifest)

            status.update(
                label="Documents are ready",
                state="complete",
                expanded=False,
            )
        else:
            status.update(
                label="No documents were added",
                state="error",
            )


# Clear all stored documents and chat
def clear_everything():
    delete_saved_index()
    clear_directory(UPLOAD_DIR)

    st.session_state.vector_store = None
    st.session_state.manifest = []
    st.session_state.messages = []

    st.session_state.uploader_key = (
        st.session_state.get("uploader_key", 0) + 1
    )


# Display source citations
def render_sources(sources):
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            st.markdown(
                f"""
                <div class="citation">
                    <div class="citation-head">
                        <span class="citation-file">
                            {source['source']}
                        </span>
                        <span class="citation-page">
                            Page {source['page']}
                        </span>
                    </div>
                    <div class="citation-text">
                        {source['snippet']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# Sidebar
with st.sidebar:
    st.header("Your documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.get('uploader_key', 0)}",
    )

    with st.expander("Processing settings"):
        chunk_size = st.slider(
            "Chunk size (characters)",
            300,
            2000,
            DEFAULT_CHUNK_SIZE,
            100,
        )

        chunk_overlap = st.slider(
            "Chunk overlap (characters)",
            0,
            500,
            DEFAULT_CHUNK_OVERLAP,
            50,
        )

        top_k = st.slider(
            "Passages sent to Gemini",
            1,
            10,
            DEFAULT_TOP_K,
        )

        st.caption(
            "Chunk settings apply to files processed after changing them."
        )

    if st.button(
        "Process documents",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        if chunk_overlap >= chunk_size:
            st.error(
                "Chunk overlap must be smaller than chunk size."
            )
        else:
            process_uploaded_files(
                uploaded_files,
                chunk_size,
                chunk_overlap,
            )

    if st.session_state.manifest:
        st.markdown("**Indexed**")

        rows = "".join(
            f"<div class='doc-row'>"
            f"<span class='doc-name'>{doc['name']}</span>"
            f"<span class='doc-meta'>{doc['pages']} pp · "
            f"{doc['chunks']} chunks</span></div>"
            for doc in st.session_state.manifest
        )

        st.markdown(rows, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        if col1.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if col2.button("Remove all", use_container_width=True):
            clear_everything()
            st.rerun()

    st.divider()

    st.subheader("Google Gemini API")

    if GOOGLE_API_KEY:
        api_key = GOOGLE_API_KEY
        st.success("Google API key loaded from .env")
    else:
        api_key = st.text_input(
            "Google API key",
            type="password",
            help="Add GOOGLE_API_KEY to your .env file.",
        )

    st.caption(f"Model: {GOOGLE_MODEL}")


# Main chat area
st.markdown(
    '<p class="app-title">Ask your documents</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="app-subtitle">'
    'Answers come only from your uploaded documents, '
    'with the page each answer was found on.'
    '</p>',
    unsafe_allow_html=True,
)

if st.session_state.vector_store is None:
    st.markdown(
        """
        <div class="empty-state">
            <h4>No documents yet</h4>
            <p>Upload a PDF or TXT file in the sidebar.</p>
            <p>Select Process documents, then ask questions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Display previous conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            render_sources(message.get("sources"))


# Handle new questions
question = st.chat_input(
    "Ask a question about your documents"
)

if question:
    history = list(st.session_state.messages)

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if st.session_state.vector_store is None:
            reply = (
                "Upload and process a document first, "
                "then ask again."
            )
            sources = []

        elif not api_key:
            reply = (
                "Add your Google API key in the sidebar "
                "or the .env file."
            )
            sources = []

        else:
            with st.spinner("Searching your documents..."):
                try:
                    pipeline = RAGPipeline(
                        st.session_state.vector_store,
                        get_llm(api_key),
                        top_k=top_k,
                    )

                    result = pipeline.ask(
                        question,
                        history=history,
                    )

                    reply = result.text
                    sources = result.sources

                except Exception as error:
                    reply = (
                        "Something went wrong while "
                        f"contacting Gemini: {error}"
                    )
                    sources = []

        st.markdown(reply)
        render_sources(sources)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "sources": sources,
    })
