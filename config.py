
"""Central configuration: paths, model names and default settings.

Everything that you might want to tweak lives here, so the rest of the
code never contains "magic numbers".
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Folder that contains this file (the project root)
BASE_DIR = Path(__file__).resolve().parent

# Read variables from the .env file (if it exists)
load_dotenv(BASE_DIR / ".env")

# ----- Folders -----
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
INDEX_DIR = BASE_DIR / "data" / "faiss_index"

# ----- Models -----
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ----- Text splitting defaults -----
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# ----- Retrieval defaults -----
DEFAULT_TOP_K = 4

# ----- LLM settings -----
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1024

# ----- Files -----
SUPPORTED_EXTENSIONS = [".pdf", ".txt"]
TXT_VIRTUAL_PAGE_CHARS = 3000

# ----- Required answer when the documents don't contain the information -----
NOT_FOUND_MESSAGE = "The answer is not available in the uploaded document."
