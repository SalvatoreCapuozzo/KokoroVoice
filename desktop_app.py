"""Local document extraction and Kokoro speech server for KokoroVoice."""

from __future__ import annotations

import re
import threading
from io import BytesIO
from functools import lru_cache
from pathlib import Path

from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub
from flask import Flask, jsonify, request, send_file, send_from_directory
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_EXTRACTED_CHARACTERS = 4_000_000
CHAPTER_HEADING = re.compile(
    r"^(?:chapter|capitolo|chapitre|kapitel|cap[ií]tulo|parte|part|section|libro|book)\s+"
    r"(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)\b.*$",
    re.IGNORECASE,
)
NUMBERED_HEADING = re.compile(r"^(?:\d{1,2}|[ivxlcdm]{1,8})[.)]?\s+[A-ZÀ-Þ][^.!?]{1,100}$", re.IGNORECASE)
FRONT_MATTER_HEADING = re.compile(r"^(?:front matter|preface|foreword|table of contents|table des matières|contents|indice|sommaire|inhaltsverzeichnis|contenido)$", re.IGNORECASE)
CONTENTS_HEADING = re.compile(r"^(?:contents|table of contents|table des matières|índice|indice|sommaire|inhaltsverzeichnis|contenido)$", re.IGNORECASE)
TOC_DOTS = re.compile(r"(?:\.{2,}|…{2,}|\s{2,}\d{1,4}$)")
MOOD_SPEED = {
    "natural": 1.0, "warm": 0.96, "calm": 0.90, "serious": 0.94, "solemn": 0.84,
    "light": 1.04, "funny": 1.08, "dramatic": 0.90, "mysterious": 0.88,
    "energetic": 1.12, "reflective": 0.88, "storyteller": 0.96,
}
TTS_LOCK = threading.Lock()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@lru_cache(maxsize=1)
def load_kokoro_model():
    from kokoro import KModel

    return KModel(repo_id="hexgrad/Kokoro-82M")


@lru_cache(maxsize=3)
def load_kokoro(language_code: str):
    from kokoro import KPipeline

    return KPipeline(lang_code=language_code, model=load_kokoro_model())


@app.post("/api/speech")
def synthesize_speech():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    language = str(payload.get("language") or "it-IT")
    voice = str(payload.get("voice") or "")
    mood = str(payload.get("mood") or "natural")
    voices = {
        "it-IT": {"if_sara", "im_nicola"},
        "en-US": {"af_heart", "af_bella", "af_nicole", "am_michael", "am_puck"},
        "en-GB": {"bf_emma"},
    }
    if not text:
        return jsonify(error="There is no text in this passage."), 400
    if len(text) > 4000:
        return jsonify(error="This passage is too long to synthesize at once."), 413
    if language not in voices or voice not in voices[language] or mood not in MOOD_SPEED:
        return jsonify(error="Choose a supported language, voice, and mood."), 400

    language_code = "i" if language == "it-IT" else "b" if language == "en-GB" else "a"
    try:
        import numpy as np
        import soundfile as sf

        audio_parts = []
        with TTS_LOCK:
            pipeline = load_kokoro(language_code)
            for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=MOOD_SPEED[mood]):
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                audio_parts.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        if not audio_parts:
            raise RuntimeError("The voice model returned no audio.")
        output = BytesIO()
        sf.write(output, np.concatenate(audio_parts), 24_000, format="WAV", subtype="PCM_16")
        output.seek(0)
        return send_file(output, mimetype="audio/wav", download_name="passage.wav")
    except Exception as exc:  # noqa: BLE001 - model downloads and inference failures are user-facing
        return jsonify(error=f"Speech generation failed: {exc}"), 503


def make_section(section_id: str, title: str, paragraphs: list[str]) -> dict:
    clean_paragraphs = [part.strip() for part in paragraphs if part.strip()]
    return {
        "id": section_id,
        "title": title,
        "paragraphs": clean_paragraphs,
    }


def extract_html_sections(data: bytes, fallback_title: str, id_prefix: str) -> list[dict]:
    soup = BeautifulSoup(data, "html.parser")
    for element in soup(["script", "style", "nav", "header", "footer"]):
        element.decompose()

    sections: list[dict] = []
    current_title = fallback_title
    current_paragraphs: list[str] = []

    for node in soup.find_all(["h1", "h2", "h3", "p", "pre"]):
        value = node.get_text(" ", strip=True)
        if not value:
            continue
        if node.name in {"h1", "h2", "h3"}:
            if current_paragraphs:
                sections.append(make_section(f"{id_prefix}-{len(sections) + 1}", current_title, current_paragraphs))
                current_paragraphs = []
            current_title = value
        else:
            current_paragraphs.append(value)

    if current_paragraphs:
        sections.append(make_section(f"{id_prefix}-{len(sections) + 1}", current_title, current_paragraphs))

    if not sections:
        fallback_text = soup.get_text("\n", strip=True)
        paragraphs = [line.strip() for line in fallback_text.splitlines() if line.strip()]
        if paragraphs:
            sections.append(make_section(f"{id_prefix}-1", fallback_title, paragraphs))
    return sections


def extract_epub(data: bytes) -> list[dict]:
    book = epub.read_epub(BytesIO(data))
    sections: list[dict] = []
    spine_items = []
    for entry in book.spine:
        item_id = entry[0] if isinstance(entry, tuple) else entry
        item = book.get_item_with_id(item_id)
        if item is not None and item.get_type() == ITEM_DOCUMENT:
            spine_items.append(item)

    if not spine_items:
        spine_items = list(book.get_items_of_type(ITEM_DOCUMENT))

    for chapter_number, item in enumerate(spine_items, start=1):
        filename_title = Path(item.get_name()).stem.replace("_", " ").replace("-", " ").strip()
        fallback = filename_title if filename_title and not filename_title.isdigit() else f"Chapter {chapter_number}"
        chapter_sections = extract_html_sections(item.get_content(), fallback, f"epub-{chapter_number}")
        sections.extend(chapter_sections)

    if not sections:
        raise ValueError("No readable chapter text was found in this EPUB.")
    return sections


def flatten_pdf_outline(reader: PdfReader) -> list[tuple[int, str]]:
    flattened: list[tuple[int, str]] = []

    def visit(items):
        for item in items:
            if isinstance(item, list):
                visit(item)
                continue
            try:
                page_index = reader.get_destination_page_number(item)
            except Exception:  # noqa: BLE001 - malformed outline entries can be ignored
                continue
            title = str(getattr(item, "title", "")).strip()
            if title and page_index is not None and page_index >= 0:
                flattened.append((page_index, title))

    try:
        visit(reader.outline or [])
    except Exception:  # noqa: BLE001 - some PDFs have a broken outline tree
        return []
    return flattened


def pdf_sections(pages: list[dict], outline: list[tuple[int, str]]) -> list[dict]:
    starts: list[tuple[int, str, bool]] = []
    if outline:
        # If several nested bookmarks point to one page, keep the last (most specific) label.
        for page_index, title in sorted(outline, key=lambda row: row[0]):
            if page_index < len(pages):
                is_chapter = not FRONT_MATTER_HEADING.match(title)
                if starts and starts[-1][0] == page_index:
                    starts[-1] = (page_index, title, is_chapter)
                else:
                    starts.append((page_index, title, is_chapter))

    if not starts:
        contents_mode = False
        for page_index, page in enumerate(pages):
            lines = [line.strip() for line in page["text"].splitlines() if line.strip()]
            if any(CONTENTS_HEADING.match(line) for line in lines[:3]):
                contents_mode = True
                continue
            toc_like_lines = sum(bool(TOC_DOTS.search(line)) for line in lines)
            headings_on_page = sum(bool(CHAPTER_HEADING.match(line) or NUMBERED_HEADING.match(line)) for line in lines[:12])
            if contents_mode and (toc_like_lines >= 2 or headings_on_page >= 3):
                continue
            if contents_mode and headings_on_page == 0:
                contents_mode = False
            for line in lines[:8]:
                if TOC_DOTS.search(line):
                    continue
                is_chapter_heading = bool(CHAPTER_HEADING.match(line) or NUMBERED_HEADING.match(line))
                if is_chapter_heading and len(line) < 120:
                    starts.append((page_index, line, True))
                    break

    if not starts:
        starts = [(0, "Full document", False)]
    elif starts[0][0] > 0:
        starts.insert(0, (0, "Front matter", False))

    sections = []
    for index, (page_index, title, is_chapter) in enumerate(starts):
        end_index = starts[index + 1][0] - 1 if index + 1 < len(starts) else len(pages) - 1
        if end_index < page_index:
            continue
        sections.append({
            "id": f"pdf-section-{index + 1}",
            "title": title,
            "isChapter": is_chapter,
            "pageStart": page_index + 1,
            "pageEnd": end_index + 1,
        })
    return sections


def extract_pdf(data: bytes) -> tuple[list[dict], list[dict], int, bool]:
    reader = PdfReader(BytesIO(data), strict=False)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001 - return a useful upload error
            raise ValueError("This PDF is password-protected. Remove its password and try again.") from exc
        if reader.is_encrypted:
            raise ValueError("This PDF is password-protected. Remove its password and try again.")

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        pages.append({"number": page_number, "text": (page.extract_text() or "").strip()})
    outline = flatten_pdf_outline(reader)
    sections = pdf_sections(pages, outline)
    return pages, sections, len(pages), bool(outline)


def extract_text_sections(text: str) -> list[dict]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    sections: list[dict] = []
    title = "Text"
    paragraphs: list[str] = []

    def flush():
        nonlocal paragraphs
        if paragraphs:
            sections.append(make_section(f"text-{len(sections) + 1}", title, paragraphs))
            paragraphs = []

    for block in blocks:
        value = re.sub(r"\s*\n\s*", " ", block).strip()
        is_heading = bool(CHAPTER_HEADING.match(value)) or (
            len(value) <= 90 and value.isupper() and not re.search(r"[.!?]$", value)
        )
        if is_heading:
            flush()
            title = value
        else:
            paragraphs.append(value)
    flush()
    if not sections and text.strip():
        sections.append(make_section("text-1", "Text", [text.strip()]))
    return sections


@app.get("/")
def home():
    return send_from_directory(ROOT, "main.html")


@app.post("/api/extract")
def extract_document():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose a document to open."), 400

    extension = Path(uploaded.filename).suffix.lower()
    title = Path(uploaded.filename).stem
    data = uploaded.read()
    try:
        pages = None
        if extension == ".txt":
            text = data.decode("utf-8-sig", errors="replace")
            sections = extract_text_sections(text)
        elif extension == ".pdf":
            pages, sections, page_count, has_outline = extract_pdf(data)
            text = "\n\n".join(page["text"] for page in pages)
        elif extension == ".epub":
            sections = extract_epub(data)
            text = "\n\n".join("\n\n".join(section["paragraphs"]) for section in sections)
        else:
            return jsonify(error="Supported formats are PDF, EPUB, and TXT."), 415
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:  # noqa: BLE001 - malformed documents should not crash the app
        return jsonify(error="I couldn't read this file. Check that it is a valid, unprotected document."), 400

    if len(text) > MAX_EXTRACTED_CHARACTERS:
        return jsonify(error="This document is too large to load in one session (over 4 million characters)."), 413

    response = {
        "title": title,
        "type": extension.lstrip("."),
        "sections": sections,
        "pages": pages,
    }
    if extension == ".pdf":
        response["pageCount"] = page_count
        response["hasOutline"] = has_outline
    return jsonify(response)


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="This file is over the 64 MB upload limit."), 413


if __name__ == "__main__":
    print("KokoroVoice is ready at http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000, debug=False)
