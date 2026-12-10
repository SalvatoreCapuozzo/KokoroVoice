"""Public, session-only Streamlit reader powered by open Kokoro TTS weights."""

from __future__ import annotations

import hashlib
import io
import os
import re
from pathlib import Path

# Tesseract starts one OpenMP thread per host core; Community Cloud gives ~2 CPUs.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import streamlit as st

import voice_engine
from player import reader_player
from reader_text import build_reader_sections, first_readable_section
from utils import (
    extract_epub,
    extract_pdf,
    extract_text_sections,
    flatten_pdf_outline,
    pdf_sections,
)
from voice_engine import MOOD_SPEED


MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_TEXT_CHARS = 4_000_000

UI = {
    "it": {
        "title": "KokoroVoice",
        "menu": "Menu",
        "language": "Lingua app",
        "open_tab": "Apri",
        "session_tab": "Sessione",
        "welcome": "Apri un PDF, un EPUB o un testo: la lettura parte da sola, paragrafo per paragrafo.",
        "file": "PDF, EPUB o TXT",
        "source_language": "Lingua del documento (per l’OCR)",
        "chapter": "Capitolo",
        "voice": "Voce",
        "mood": "Tono",
        "pages_short": "pag.",
        "finished": "Libro completato",
        "no_books": "Nessun libro aperto in questa sessione.",
        "library_note": "Libri e progressi restano solo per questa sessione.",
        "paste": "Incolla testo",
        "paste_label": "Testo da leggere",
        "save_text": "Apri testo",
        "pasted_title": "Testo incollato",
        "empty_text": "Scrivi o incolla un testo.",
        "ocr": "OCR automatico in corso",
        "unsupported": "Formato non supportato. Usa PDF, EPUB o TXT.",
        "too_large": "Il file supera il limite di 30 MB.",
        "no_text": "Non ho trovato testo leggibile nel documento.",
        "ocr_failed": "Non riesco a riconoscere le pagine scansite. Controlla che la lingua OCR sia installata.",
        "player": {
            "page": "Pagina",
            "empty": "Nessun testo leggibile in questa sezione. Usa ⏭ per andare avanti.",
            "error": "Non riesco a generare la voce.",
            "retry": "Riprova",
            "unreachable": "Non riesco a scaricare l’audio dal server.",
            "loadingModel": "Carico il modello (solo la prima volta)…",
            "preparing": "Preparo la voce",
            "queued": "In coda…",
            "ready": "Voce pronta: {n}/{t} paragrafi",
            "finished": "Libro completato",
            "buttons": {
                "prev": "Paragrafo precedente", "back": "Indietro di 10 secondi", "toggle": "Riproduci",
                "pause": "Pausa", "fwd": "Avanti di 10 secondi", "next": "Paragrafo successivo",
            },
        },
        "mood_names": {
            "natural": "Naturale", "warm": "Caldo", "calm": "Calmo", "serious": "Serio",
            "solemn": "Solenne", "light": "Leggero", "funny": "Ironico", "dramatic": "Dramma",
            "mysterious": "Mistero", "energetic": "Carica", "reflective": "Riflessivo", "storyteller": "Narratore",
        },
    },
    "en": {
        "title": "KokoroVoice",
        "menu": "Menu",
        "language": "App language",
        "open_tab": "Open",
        "session_tab": "Session",
        "welcome": "Open a PDF, EPUB, or text: reading starts on its own, paragraph by paragraph.",
        "file": "PDF, EPUB, or TXT",
        "source_language": "Document language (for OCR)",
        "chapter": "Chapter",
        "voice": "Voice",
        "mood": "Mood",
        "pages_short": "pp.",
        "finished": "Book finished",
        "no_books": "No books open in this session.",
        "library_note": "Books and progress stay in this session only.",
        "paste": "Paste text",
        "paste_label": "Text to read",
        "save_text": "Open text",
        "pasted_title": "Pasted text",
        "empty_text": "Enter or paste some text.",
        "ocr": "Running automatic OCR",
        "unsupported": "Unsupported format. Use PDF, EPUB, or TXT.",
        "too_large": "The file is larger than 30 MB.",
        "no_text": "No readable text was found in the document.",
        "ocr_failed": "Could not recognize scanned pages. Check that the OCR language is installed.",
        "player": {
            "page": "Page",
            "empty": "No readable text in this section. Use ⏭ to move on.",
            "error": "Could not generate speech.",
            "retry": "Retry",
            "unreachable": "Cannot download the audio from the server.",
            "loadingModel": "Loading the model (first run only)…",
            "preparing": "Preparing voice",
            "queued": "Queued…",
            "ready": "Voice ready: {n}/{t} paragraphs",
            "finished": "Book finished",
            "buttons": {
                "prev": "Previous paragraph", "back": "Back 10 seconds", "toggle": "Play",
                "pause": "Pause", "fwd": "Forward 10 seconds", "next": "Next paragraph",
            },
        },
        "mood_names": {
            "natural": "Natural", "warm": "Warm", "calm": "Calm", "serious": "Serious",
            "solemn": "Solemn", "light": "Light", "funny": "Funny", "dramatic": "Drama",
            "mysterious": "Mystery", "energetic": "Energy", "reflective": "Reflect", "storyteller": "Story",
        },
    },
}

VOICES = {
    "it": {"if_sara": "Sara", "im_nicola": "Nicola"},
    "en": {
        "af_heart": "Heart", "af_bella": "Bella", "af_nicole": "Nicole",
        "am_michael": "Michael", "am_puck": "Puck", "bf_emma": "Emma",
    },
}
VOICE_LANGUAGE = {voice: language for language, voices in VOICES.items() for voice in voices}

CSS = """
<style>
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display: none !important; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 680px; padding: .45rem .55rem .2rem !important; }
[data-testid="stVerticalBlock"] { gap: .4rem; }
.st-key-topbar, .st-key-controls { gap: .4rem; }
.st-key-topbar [data-testid="stPopover"] button { min-height: 38px; padding: 0 .8rem; font-size: 1.05rem; }
.st-key-topbar [data-testid="stMarkdownContainer"] p { margin: 0; font-weight: 700; font-size: 1.05rem; letter-spacing: -.02em; }
[data-baseweb="select"] > div { min-height: 38px; }
[data-testid="stSelectbox"] [data-baseweb="select"] div { font-size: .85rem; }
.st-key-mood [data-testid="stButtonGroup"] { gap: .22rem; flex-wrap: wrap; }
.st-key-mood button { min-height: 1.6rem !important; height: 1.6rem; padding: 0 .5rem !important; font-size: .7rem !important; line-height: 1; }
.st-key-mood button p { font-size: .7rem !important; }
[data-testid="stFileUploaderDropzone"] { padding: .6rem; }
[data-testid="stPopoverBody"] { width: min(92vw, 420px) !important; }
@media (max-width: 400px) {
  .st-key-mood button { padding: 0 .42rem !important; font-size: .66rem !important; }
  .st-key-mood button p { font-size: .66rem !important; }
}
</style>
"""


# ----- extraction -------------------------------------------------------------

def scan_page(page: dict) -> bool:
    return len(re.sub(r"\s", "", page.get("text", ""))) < 25


def run_pdf_ocr(data: bytes, pages: list[dict], language: str, progress, label: str) -> None:
    import fitz
    import pytesseract
    from PIL import Image

    targets = [page for page in pages if scan_page(page)]
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for completed, page_record in enumerate(targets, start=1):
            progress.progress(completed / max(1, len(targets)), text=f"{label} · {completed}/{len(targets)}")
            # Grayscale at 1.5x is enough for OCR and a third of the memory of
            # RGB; hand the pixels to PIL directly instead of encoding a PNG.
            pixmap = pdf.load_page(page_record["number"] - 1).get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5), colorspace=fitz.csGRAY, alpha=False,
            )
            image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
            del pixmap
            page_record["text"] = pytesseract.image_to_string(image, lang=language).strip()
            page_record["ocr"] = True
            image.close()


def read_upload(raw: bytes, file_name: str, ocr_language: str, ui_language: str) -> dict:
    t = UI[ui_language]
    extension = Path(file_name).suffix.lower()
    title = Path(file_name).stem or file_name
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(t["too_large"])

    if extension == ".pdf":
        pages, sections, page_count, has_outline = extract_pdf(raw)
        if any(scan_page(page) for page in pages):
            with st.status(t["ocr"], expanded=False):
                ocr_progress = st.progress(0.0, text=t["ocr"])
                run_pdf_ocr(raw, pages, ocr_language, ocr_progress, t["ocr"])
            from pypdf import PdfReader

            outline = flatten_pdf_outline(PdfReader(io.BytesIO(raw), strict=False))
            sections = pdf_sections(pages, outline)
        if not any((page.get("text") or "").strip() for page in pages):
            raise ValueError(t["no_text"])
        return {
            "title": title, "type": "pdf", "sections": sections, "pages": pages,
            "page_count": page_count, "has_outline": has_outline,
        }
    if extension == ".epub":
        return {"title": title, "type": "epub", "sections": extract_epub(raw), "pages": None, "page_count": 0}
    if extension == ".txt":
        text = raw.decode("utf-8-sig", errors="replace")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(t["too_large"])
        return {"title": title, "type": "txt", "sections": extract_text_sections(text), "pages": None, "page_count": 0}
    raise ValueError(t["unsupported"])


# ----- session state ----------------------------------------------------------

def ensure_state() -> None:
    defaults = {
        "ui_language": "it", "books": {}, "active_book": None, "source_language": "ita",
        "voice_choice": "if_sara", "voice_touched": False, "mood_choice": "natural",
        "upload_errors": {}, "uploads_seen": {}, "job_token": None, "last_event": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    # Widget keys are dropped when a widget is not drawn, so keep the canonical
    # values in plain keys and copy them into the widgets before drawing.
    st.session_state.ui_language_widget = st.session_state.ui_language
    st.session_state.voice = st.session_state.voice_choice
    st.session_state.mood = st.session_state.mood_choice
    st.session_state.source_language_widget = st.session_state.source_language


def new_book_record(data: dict, book_id: str) -> dict:
    reader = build_reader_sections(data)
    pages_with_text = {chunk["page"] for section in reader for chunk in section["chunks"] if chunk["page"] is not None}
    data.update({
        "id": book_id, "reader": reader, "section": first_readable_section(reader),
        "positions": {}, "heard": {}, "read_pages": set(), "finished": False,
        "text_pages": len(pages_with_text), "chunk_total": sum(len(section["chunks"]) for section in reader),
    })
    return data


def open_book(record: dict) -> None:
    st.session_state.books[record["id"]] = record
    st.session_state.active_book = record["id"]
    if not st.session_state.voice_touched:
        st.session_state.voice_choice = "if_sara" if st.session_state.source_language == "ita" else "af_heart"


def reading_progress(book: dict) -> tuple[int, int]:
    if book["type"] == "pdf":
        return len(book["read_pages"]), book["text_pages"]
    return sum(len(heard) for heard in book["heard"].values()), book["chunk_total"]


def mark_heard(book: dict, section_index: int, chunk_index: int) -> None:
    chunks = book["reader"][section_index]["chunks"]
    if not 0 <= chunk_index < len(chunks):
        return
    heard = book["heard"].setdefault(section_index, set())
    heard.add(chunk_index)
    page = chunks[chunk_index]["page"]
    if page is not None and all(i in heard for i, chunk in enumerate(chunks) if chunk["page"] == page):
        book["read_pages"].add(page)
    done, total = reading_progress(book)
    book["finished"] = total > 0 and done >= total


# ----- callbacks --------------------------------------------------------------

def on_ui_language() -> None:
    st.session_state.ui_language = st.session_state.ui_language_widget or st.session_state.ui_language


def on_voice() -> None:
    st.session_state.voice_choice = st.session_state.voice
    st.session_state.voice_touched = True


def on_mood() -> None:
    st.session_state.mood_choice = st.session_state.mood or st.session_state.mood_choice


def on_source_language() -> None:
    st.session_state.source_language = st.session_state.source_language_widget


def on_section(book_id: str) -> None:
    book = st.session_state.books.get(book_id)
    if book:
        book["section"] = int(st.session_state[f"section-{book_id}"])


def select_book(book_id: str) -> None:
    st.session_state.active_book = book_id


# ----- upload -----------------------------------------------------------------

def process_uploads(ui_language: str) -> None:
    t = UI[ui_language]
    for key in ("upload-main", "upload-menu"):
        uploaded = st.session_state.get(key)
        if uploaded is None:
            continue
        raw = uploaded.getvalue()
        book_id = hashlib.sha256(raw).hexdigest()[:20]
        if st.session_state.uploads_seen.get(key) == book_id:
            continue
        error_key = f"{book_id}:{st.session_state.source_language}:{ui_language}"
        if book_id in st.session_state.books:
            st.session_state.active_book = book_id
        elif error_key in st.session_state.upload_errors:
            st.error(st.session_state.upload_errors[error_key])
            continue
        else:
            try:
                # Hold speech generation while parsing: Kokoro and PDF/OCR
                # peaking together is what exceeded Community Cloud's memory.
                with voice_engine.paused_generation():
                    parsed = read_upload(raw, uploaded.name, st.session_state.source_language, ui_language)
            except Exception as error:  # noqa: BLE001 - malformed books and OCR errors belong in the app UI
                message = str(error) or (t["ocr_failed"] if Path(uploaded.name).suffix.lower() == ".pdf" else t["no_text"])
                st.session_state.upload_errors[error_key] = message
                st.error(message)
                continue
            open_book(new_book_record(parsed, book_id))
        st.session_state.uploads_seen[key] = book_id


def render_open_panel(ui_language: str, suffix: str) -> None:
    t = UI[ui_language]
    st.selectbox(
        t["source_language"], ["ita", "eng"],
        format_func=lambda code: "Italiano" if code == "ita" else "English",
        key="source_language_widget", on_change=on_source_language,
    )
    st.file_uploader(t["file"], type=["pdf", "epub", "txt"], key=f"upload-{suffix}", label_visibility="collapsed")
    with st.expander(t["paste"]):
        pasted = st.text_area(t["paste_label"], height=90, key=f"pasted-{suffix}")
        if st.button(t["save_text"], width="stretch", key=f"open-pasted-{suffix}"):
            text = pasted.strip()
            if not text:
                st.warning(t["empty_text"])
            else:
                book_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
                if book_id not in st.session_state.books:
                    open_book(new_book_record({
                        "title": t["pasted_title"], "type": "txt", "sections": extract_text_sections(text),
                        "pages": None, "page_count": 0,
                    }, book_id))
                st.session_state.active_book = book_id
                st.rerun()
    st.caption(t["library_note"])


def render_session_library(ui_language: str) -> None:
    t = UI[ui_language]
    books = st.session_state.books
    if not books:
        st.caption(t["no_books"])
        return
    for book_id, record in books.items():
        done, total = reading_progress(record)
        percent = round(100 * done / total) if total else 0
        mark = "✓ " if record.get("finished") else ("▶ " if book_id == st.session_state.active_book else "")
        st.button(
            f"{mark}{record['title']} · {percent}%", width="stretch", key=f"open-session-{book_id}",
            on_click=select_book, args=(book_id,),
        )


def render_menu(ui_language: str, has_book: bool) -> None:
    t = UI[ui_language]
    with st.popover("☰", help=t["menu"]):
        st.segmented_control(
            t["language"], ["it", "en"], format_func=lambda code: "Italiano" if code == "it" else "English",
            key="ui_language_widget", on_change=on_ui_language, required=True,
        )
        if has_book:
            open_tab, session_tab = st.tabs([t["open_tab"], f"{t['session_tab']} ({len(st.session_state.books)})"])
            with open_tab:
                render_open_panel(ui_language, "menu")
            with session_tab:
                render_session_library(ui_language)
        else:
            render_session_library(ui_language)


# ----- reader -----------------------------------------------------------------

def voice_choice_label(voice: str, ui_language: str) -> str:
    language = VOICE_LANGUAGE[voice]
    if ui_language == "it":
        kind = "britannica" if voice.startswith("bf_") else "femminile" if voice.startswith(("if_", "af_")) else "maschile"
        language_name = "Italiano" if language == "it" else "Inglese"
    else:
        kind = "British" if voice.startswith("bf_") else "female" if voice.startswith(("if_", "af_")) else "male"
        language_name = "Italian" if language == "it" else "English"
    return f"{VOICES[language][voice]} · {kind} · {language_name}"


def render_controls(book: dict, ui_language: str) -> None:
    t = UI[ui_language]
    book_id = book["id"]
    sections = book["reader"]
    st.session_state[f"section-{book_id}"] = book["section"]
    with st.container(horizontal=True, vertical_alignment="center", key="topbar"):
        render_menu(ui_language, has_book=True)
        st.selectbox(
            t["chapter"], range(len(sections)), format_func=lambda i: sections[i]["title"],
            key=f"section-{book_id}", on_change=on_section, args=(book_id,), label_visibility="collapsed",
        )
    st.selectbox(
        t["voice"], list(VOICE_LANGUAGE), format_func=lambda v: voice_choice_label(v, ui_language),
        key="voice", on_change=on_voice, label_visibility="collapsed",
    )
    st.pills(
        t["mood"], list(MOOD_SPEED), format_func=lambda code: t["mood_names"][code],
        key="mood", on_change=on_mood, required=True, label_visibility="collapsed", width="stretch",
    )


def handle_event(book: dict, event: dict, job) -> str | None:
    """Apply one player event. Returns 'app' or 'fragment' when a rerun is needed."""
    if not isinstance(event, dict) or event.get("n") == st.session_state.last_event:
        return None
    st.session_state.last_event = event.get("n")
    index = book["section"]
    if event.get("section") != f"{book['id']}:{index}":
        return None
    kind = event.get("type")
    sections = book["reader"]
    if kind == "progress":
        mark_heard(book, index, int(event.get("heard", -1)))
        book["positions"][index] = int(event.get("at", 0))
        if job:
            job.request(book["positions"][index])
        return "fragment"
    if kind == "at":
        book["positions"][index] = int(event.get("index", 0))
        if job:
            job.request(book["positions"][index])
        return None
    if kind == "retry" and job:
        job.retry(int(event.get("index", 0)))
        return None
    if kind == "end":
        if index + 1 < len(sections):
            book["section"] = index + 1
            book["positions"][index + 1] = 0
            return "app"
        return "fragment"
    if kind == "prev" and index > 0:
        book["section"] = index - 1
        return "app"
    return None


@st.fragment
def reader_fragment(book_id: str) -> None:
    book = st.session_state.books.get(book_id)
    if not book:
        return
    ui_language = st.session_state.ui_language
    t = UI[ui_language]
    sections = book["reader"]
    index = book["section"]
    section = sections[index]
    chunks = section["chunks"]
    voice = st.session_state.voice_choice
    mood = st.session_state.mood_choice

    job = None
    if chunks:
        job = voice_engine.get_job(book_id, index, chunks, voice, mood)
        previous = st.session_state.job_token
        if previous and previous != job.token:
            old = voice_engine.find_job(previous)
            if old:
                old.pause()
        st.session_state.job_token = job.token
        job.request(book["positions"].get(index, 0))

    done, total = reading_progress(book)
    ratio = done / total if total else 0.0
    if book["type"] == "pdf":
        read_text = f"{done}/{total} {t['pages_short']} · {round(ratio * 100)}%"
        pages = section["pages"]
        page_label = UI[ui_language]["player"]["page"].lower()
        section_label = f"{section['title']} · {page_label} {pages[0]}–{pages[-1]}" if pages else section["title"]
    else:
        read_text = f"{round(ratio * 100)}%"
        section_label = f"{section['title']} · {index + 1}/{len(sections)}"
    if book.get("finished"):
        read_text = f"✓ {t['finished']}"

    data = {
        "job": job.token if job else None,
        "base": job.url if job else "",
        "sectionKey": f"{book_id}:{index}",
        "chunks": [[chunk["text"], chunk["para"], chunk["page"]] for chunk in chunks],
        "start": book["positions"].get(index, 0),
        "heard": sorted(book["heard"].get(index, set())),
        "speed": MOOD_SPEED.get(mood, 1.0),
        "lang": VOICE_LANGUAGE.get(voice, "en"),
        "title": book["title"],
        "section": section_label,
        "readText": read_text,
        "readRatio": ratio,
        "hasPrev": index > 0,
        "hasNext": index + 1 < len(sections),
        "finished": bool(book.get("finished")),
        "labels": t["player"],
    }
    result = reader_player(data, key="reader")
    rerun = handle_event(book, getattr(result, "event", None), job)
    if rerun == "app":
        st.rerun()
    elif rerun == "fragment":
        st.rerun(scope="fragment")


def main() -> None:
    st.set_page_config(page_title="KokoroVoice", page_icon="📖", layout="centered", initial_sidebar_state="collapsed")
    ensure_state()
    st.markdown(CSS, unsafe_allow_html=True)
    ui_language = st.session_state.ui_language
    process_uploads(ui_language)

    book = st.session_state.books.get(st.session_state.active_book or "")
    if book:
        render_controls(book, ui_language)
        reader_fragment(book["id"])
        return

    t = UI[ui_language]
    with st.container(horizontal=True, vertical_alignment="center", key="topbar"):
        render_menu(ui_language, has_book=False)
        st.markdown(f"📖 {t['title']}")
    st.caption(t["welcome"])
    with st.container(border=True):
        render_open_panel(ui_language, "main")


if __name__ == "__main__":
    main()
