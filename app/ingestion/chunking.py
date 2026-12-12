"""Token-aware, structure-preserving chunking.

Strategy: split on markdown headings and paragraphs, then sentences, then pack
pieces greedily up to `chunk_size` tokens with sentence-level `overlap`. Each chunk
is prefixed with its section heading so that retrieval keeps context.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from app.text import sentences

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


@lru_cache
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline / encoding not cached: fall back to an approximation
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, round(len(text.split()) * 1.3))


@dataclass
class TextChunk:
    index: int
    content: str
    token_count: int
    section: str | None


def _sections(text: str) -> list[tuple[str | None, str]]:
    """Split markdown into (heading, body) pairs. Plain text yields one section."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [(None, text)]
    out: list[tuple[str | None, str]] = []
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        out.append((None, text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((m.group(2).strip(), text[m.end() : end]))
    return out


def _pieces(body: str, max_tokens: int) -> list[str]:
    """Paragraphs, split further into sentences when a paragraph is too long."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", body):
        para = " ".join(para.split())
        if not para:
            continue
        if count_tokens(para) <= max_tokens:
            out.append(para)
        else:
            out.extend(sentences(para))
    return out


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[TextChunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[TextChunk] = []
    for heading, body in _sections(text):
        prefix = f"{heading}\n" if heading else ""
        budget = chunk_size - count_tokens(prefix)
        current: list[str] = []
        current_tokens = 0
        for piece in _pieces(body, budget):
            t = count_tokens(piece)
            if current and current_tokens + t > budget:
                content = prefix + " ".join(current)
                chunks.append(TextChunk(len(chunks), content, count_tokens(content), heading))
                # carry the tail of the previous chunk forward as overlap
                carry: list[str] = []
                carry_tokens = 0
                for prev in reversed(current):
                    pt = count_tokens(prev)
                    if carry_tokens + pt > overlap:
                        break
                    carry.insert(0, prev)
                    carry_tokens += pt
                current, current_tokens = carry, carry_tokens
            current.append(piece)
            current_tokens += t
        if current:
            content = prefix + " ".join(current)
            chunks.append(TextChunk(len(chunks), content, count_tokens(content), heading))
    return chunks
