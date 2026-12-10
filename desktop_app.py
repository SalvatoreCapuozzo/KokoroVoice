"""Local document extraction and Kokoro speech server for KokoroVoice."""

from __future__ import annotations

import re
import threading
from io import BytesIO
from functools import lru_cache
from pathlib import Path
from flask import Flask, jsonify, request, send_file, send_from_directory

from utils import (
    extract_epub,
    extract_pdf,
    extract_text_sections,
    flatten_pdf_outline,
    pdf_sections,
)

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
