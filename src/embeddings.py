"""Step 4: turn text into vectors with a HuggingFace model.

The model runs locally on your computer (no API key needed). It is
downloaded automatically the first time you run the app (~90 MB).
"""

from config import EMBEDDING_MODEL


def load_embeddings(model_name: str = EMBEDDING_MODEL):
    """Create the HuggingFace embedding model."""
    # Imported here so the heavy libraries only load when really needed.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
