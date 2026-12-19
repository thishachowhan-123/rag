"""Step 5: store the chunk embeddings in a FAISS vector database.

FAISS lives in memory; we also save it to ``data/faiss_index`` so your
documents are still there after you restart the app.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import INDEX_DIR
from src.utils import clear_directory, ensure_directories

MANIFEST_FILE = "documents.json"  # list of indexed files, shown in the sidebar


def create_vector_store(chunks: List[Document], embeddings) -> FAISS:
    """Embed all chunks and build a brand-new FAISS index."""
    return FAISS.from_documents(chunks, embeddings)


def add_to_vector_store(vector_store: FAISS, chunks: List[Document]) -> FAISS:
    """Add more chunks to an existing index (used for extra uploads)."""
    vector_store.add_documents(chunks)
    return vector_store


def save_vector_store(vector_store: FAISS, index_dir: Path = INDEX_DIR) -> None:
    ensure_directories(index_dir)
    vector_store.save_local(str(index_dir))


def index_exists(index_dir: Path = INDEX_DIR) -> bool:
    return (Path(index_dir) / "index.faiss").exists() and (Path(index_dir) / "index.pkl").exists()


def load_vector_store(embeddings, index_dir: Path = INDEX_DIR) -> Optional[FAISS]:
    """Load a saved index, or return None if nothing was saved yet."""
    if not index_exists(index_dir):
        return None
    # "allow_dangerous_deserialization" is safe here: we only load files
    # that this very application created on this computer.
    return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)


def delete_saved_index(index_dir: Path = INDEX_DIR) -> None:
    clear_directory(index_dir)


# ----- Manifest: a tiny JSON file listing which documents are indexed -----

def load_manifest(index_dir: Path = INDEX_DIR) -> List[Dict]:
    path = Path(index_dir) / MANIFEST_FILE
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_manifest(entries: List[Dict], index_dir: Path = INDEX_DIR) -> None:
    ensure_directories(index_dir)
    (Path(index_dir) / MANIFEST_FILE).write_text(
        json.dumps(entries, indent=2), encoding="utf-8"
    )
