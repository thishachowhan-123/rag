"""Step 1 + 2: save uploaded files and extract their text.

Every page of text becomes a LangChain ``Document`` with this metadata:
    source -> the file name (e.g. "report.pdf")
    page   -> the page number, starting at 1

TXT files have no real pages, so we cut them into "virtual pages" of about
3,000 characters. That way every answer can still point to a page number.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from config import SUPPORTED_EXTENSIONS, TXT_VIRTUAL_PAGE_CHARS, UPLOAD_DIR
from src.utils import ensure_directories


def save_uploaded_file(file_name: str, file_bytes: bytes) -> Path:
    """Write an uploaded file to ``data/uploads`` and return its path."""
    ensure_directories(UPLOAD_DIR)
    safe_name = Path(file_name).name  # strips any folder parts for safety
    destination = UPLOAD_DIR / safe_name
    destination.write_bytes(file_bytes)
    return destination


def load_pdf(path: Path) -> List[Document]:
    """Extract text from a PDF, one Document per page."""
    pages = PyPDFLoader(str(path)).load()

    documents = []
    for page in pages:
        if not page.page_content.strip():
            continue  # skip blank pages (or scanned images with no text)
        page.metadata = {
            "source": path.name,
            "page": int(page.metadata.get("page", 0)) + 1,  # PyPDF counts from 0
        }
        documents.append(page)
    return documents


def _split_into_virtual_pages(text: str, page_chars: int) -> List[str]:
    """Group lines of text into pages of roughly ``page_chars`` characters."""
    pages, current = [], ""
    for line in text.splitlines(keepends=True):
        if current and len(current) + len(line) > page_chars:
            pages.append(current)
            current = ""
        current += line
    if current.strip():
        pages.append(current)
    return pages


def load_txt(path: Path) -> List[Document]:
    """Read a TXT file and split it into virtual pages."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # fallback for older Windows files

    documents = []
    for number, page_text in enumerate(
        _split_into_virtual_pages(text, TXT_VIRTUAL_PAGE_CHARS), start=1
    ):
        if page_text.strip():
            documents.append(
                Document(page_content=page_text, metadata={"source": path.name, "page": number})
            )
    return documents


def load_document(path: Path) -> List[Document]:
    """Load a PDF or TXT file. Raises ValueError for bad or empty files."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"'{path.name}' is not supported. Upload a PDF or TXT file.")

    documents = load_pdf(path) if suffix == ".pdf" else load_txt(path)

    if not documents:
        raise ValueError(
            f"No readable text found in '{path.name}'. "
            "If it is a scanned PDF, run OCR on it first."
        )
    return documents
