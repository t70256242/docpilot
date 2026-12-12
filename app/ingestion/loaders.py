"""Turn uploaded files into plain text."""

import io
import re
from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".pdf"}


class UnsupportedFileType(ValueError):
    pass


def load_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if any(name.endswith(ext) for ext in SUPPORTED):
        return data.decode("utf-8", errors="replace")
    raise UnsupportedFileType(f"Unsupported file type: {filename}. Use one of {sorted(SUPPORTED)}")


def infer_title(filename: str, text: str) -> str:
    """First markdown H1, else a prettified file name."""
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else Path(filename).stem.replace("_", " ").title()
