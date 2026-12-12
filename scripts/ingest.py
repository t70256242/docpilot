"""Bulk-ingest a folder of .md/.txt/.pdf files.

Usage: python -m scripts.ingest data/sample_docs
"""

import asyncio
import sys
from pathlib import Path

from app.config import get_settings
from app.db import dispose_engine, get_sessionmaker
from app.embeddings import build_embedder
from app.ingestion.loaders import SUPPORTED, infer_title, load_text
from app.ingestion.pipeline import ingest_text


async def main(folder: str) -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        sys.exit(f"No supported files in {folder}")
    async with get_sessionmaker()() as session:
        for path in files:
            text = load_text(path.name, path.read_bytes())
            res = await ingest_text(
                session,
                embedder,
                settings,
                title=infer_title(path.name, text),
                text=text,
                source=str(path),
            )
            status = "skipped (duplicate)" if res.duplicate else f"{res.chunks} chunks"
            print(f"{path.name:40s} {status}")
    await dispose_engine()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs"))
