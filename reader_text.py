"""Turn extracted books into reader sections made of small, speakable chunks.

A chunk is a paragraph, or a group of sentences when a paragraph is long. Audio
is generated one chunk at a time, so the first chunk becomes playable quickly
and later chunks are appended while the reader listens.
"""

from __future__ import annotations

import re

CHUNK_TARGET = 200        # preferred upper bound for one synthesized chunk
CHUNK_HARD_LIMIT = 300    # never send more; Kokoro's memory grows with chunk length
PDF_PAGES_PER_PART = 12   # long PDF sections are split into parts of this size
TEXT_CHARS_PER_PART = 20_000

SENTENCE_END = re.compile(r"(?<=[.!?…;:»\"”])\s+")


def clean_pdf_page(text: str) -> list[str]:
    """Rebuild paragraphs from PDF line breaks and return them."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text.replace("\r", ""))
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        # Bare page numbers are layout, not text to read aloud.
        lines = [line.strip() for line in block.splitlines() if line.strip() and not re.fullmatch(r"\s*\d{1,4}\s*", line)]
        if not lines:
            continue
        longest = max(len(line) for line in lines)
        current: list[str] = []
        for position, line in enumerate(lines):
            current.append(line)
            ends_sentence = bool(re.search(r"[.!?…:»\"”]$", line))
            heading = position == 0 and len(lines) > 1 and len(line) < min(60, longest * 0.6) and not ends_sentence
            if heading or (ends_sentence and len(line) < longest * 0.72):
                paragraphs.append(" ".join(current))
                current = []
        if current:
            paragraphs.append(" ".join(current))
    return [re.sub(r"\s+", " ", p).strip() for p in paragraphs if p.strip()]


def split_paragraph(paragraph: str) -> list[str]:
    """Split one paragraph into sentence groups of roughly CHUNK_TARGET chars."""
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    if len(paragraph) <= CHUNK_TARGET:
        return [paragraph] if paragraph else []
    sentences: list[str] = []
    for sentence in SENTENCE_END.split(paragraph):
        while len(sentence) > CHUNK_HARD_LIMIT:
            cut = sentence.rfind(",", 0, CHUNK_HARD_LIMIT)
            if cut < CHUNK_HARD_LIMIT // 3:
                cut = sentence.rfind(" ", 0, CHUNK_HARD_LIMIT)
            if cut < CHUNK_HARD_LIMIT // 3:
                cut = CHUNK_HARD_LIMIT
            sentences.append(sentence[: cut + 1].strip())
            sentence = sentence[cut + 1:].strip()
        if sentence:
            sentences.append(sentence)
    groups: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > CHUNK_TARGET:
            groups.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        groups.append(current)
    return groups


def paragraphs_to_chunks(paragraphs: list[str], page: int | None = None) -> list[dict]:
    chunks: list[dict] = []
    for paragraph in paragraphs:
        for position, text in enumerate(split_paragraph(paragraph)):
            chunks.append({"text": text, "para": position == 0, "page": page})
    return chunks


def _pdf_sections(book: dict) -> list[dict]:
    pages = {page["number"]: page for page in book.get("pages") or []}
    result: list[dict] = []
    for source_index, section in enumerate(book["sections"]):
        numbers = list(range(section["pageStart"], section["pageEnd"] + 1))
        parts = [numbers[i:i + PDF_PAGES_PER_PART] for i in range(0, len(numbers), PDF_PAGES_PER_PART)] or [[]]
        for part in parts:
            chunks: list[dict] = []
            for number in part:
                chunks.extend(paragraphs_to_chunks(clean_pdf_page(pages.get(number, {}).get("text", "")), number))
            title = section["title"]
            if len(parts) > 1 and part:
                title = f"{title} · {part[0]}–{part[-1]}"
            result.append({
                "title": title, "source": source_index, "is_chapter": bool(section.get("isChapter")),
                "pages": part, "chunks": chunks,
            })
    return result


def _text_sections(book: dict) -> list[dict]:
    result: list[dict] = []
    for source_index, section in enumerate(book["sections"]):
        paragraphs = section.get("paragraphs") or [p for p in re.split(r"\n\s*\n", section.get("text", "")) if p.strip()]
        parts: list[list[str]] = [[]]
        size = 0
        for paragraph in paragraphs:
            if size and size + len(paragraph) > TEXT_CHARS_PER_PART:
                parts.append([])
                size = 0
            parts[-1].append(paragraph)
            size += len(paragraph)
        for part_index, part in enumerate(parts):
            title = section["title"] if len(parts) == 1 else f"{section['title']} ({part_index + 1}/{len(parts)})"
            result.append({
                "title": title, "source": source_index, "is_chapter": bool(section.get("isChapter", True)),
                "pages": [], "chunks": paragraphs_to_chunks(part),
            })
    return result


def build_reader_sections(book: dict) -> list[dict]:
    """Return reader sections: [{title, source, is_chapter, pages, chunks}]."""
    sections = _pdf_sections(book) if book["type"] == "pdf" else _text_sections(book)
    return sections or [{"title": book.get("title", ""), "source": 0, "is_chapter": False, "pages": [], "chunks": []}]


def first_readable_section(sections: list[dict]) -> int:
    with_text = [i for i, section in enumerate(sections) if section["chunks"]]
    chapters = [i for i in with_text if sections[i]["is_chapter"]]
    return (chapters or with_text or [0])[0]
