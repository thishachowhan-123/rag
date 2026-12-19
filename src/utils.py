"""Small helper functions used across the project."""

import shutil
from pathlib import Path


def ensure_directories(*directories: Path) -> None:
    """Create each folder if it does not exist yet."""
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def clear_directory(directory: Path) -> None:
    """Delete everything inside a folder but keep the folder (and .gitkeep)."""
    directory = Path(directory)
    if not directory.exists():
        return
    for item in directory.iterdir():
        if item.name == ".gitkeep":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def shorten(text: str, max_chars: int = 300) -> str:
    """Collapse whitespace and cut long text so it fits in the UI."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"
