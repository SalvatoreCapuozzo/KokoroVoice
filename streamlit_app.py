"""Public, session-only Streamlit reader powered by open Kokoro TTS weights."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import re
from pathlib import Path

import streamlit as st

from utils import (
    extract_epub,
    extract_pdf,
    extract_text_sections,
    flatten_pdf_outline,
    pdf_sections,
)


MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_TEXT_CHARS = 4_000_000
MODEL_ID = "hexgrad/Kokoro-82M"

UI = {
    "it": {
        "title": "KokoroVoice",
        "language": "Lingua app",
        "upload": "Apri un libro",
        "file": "PDF, EPUB o TXT",
        "source_language": "Lingua del documento",
        "chapter": "Capitolo",
        "voice_language": "Voce",
        "voice": "Timbro",
        "mood": "Tono",
        "mood_note": "I toni regolano soprattutto il ritmo della voce.",
        "progress": "Pagine lette",
        "finished": "Libro completato",
        "page": "Pagina",
        "passage": "Passaggio",
        "generate": "Genera voce",
        "generate_again": "Rigenera voce",
        "previous": "← Indietro",
        "next": "Avanti →",
        "finish_page": "Segna pagina letta",
        "finished_section": "Capitolo completato",
        "session_library": "Questa sessione",
        "pages_label": "Pagine",
        "sections_label": "Passaggi",
        "library_note": "Libri e progressi restano solo per questa sessione.",
        "paste": "Incolla testo",
        "paste_label": "Testo da leggere",
        "save_text": "Apri testo",
        "empty_text": "Scrivi o incolla un testo.",
        "loading": "Estraggo il testo…",
        "ocr": "OCR automatico in corso",
        "open_book": "Il libro è pronto.",
        "unsupported": "Formato non supportato. Usa PDF, EPUB o TXT.",
        "too_large": "Il file supera il limite di 30 MB.",
        "no_text": "Non ho trovato testo leggibile nel documento.",
        "ocr_failed": "Non riesco a riconoscere le pagine scansite. Controlla che la lingua OCR sia installata.",
        "tts_error": "Non riesco a generare la voce. Riprova tra poco.",
        "empty_section": "Questo capitolo non contiene testo.",
        "empty_page": "Nessun testo riconosciuto in questa pagina.",
        "first": "Capitolo iniziale selezionato automaticamente.",
        "mood_names": {
            "natural": "Naturale", "warm": "Caldo", "calm": "Calmo", "serious": "Serio",
            "solemn": "Solenne", "light": "Leggero", "funny": "Ironico", "dramatic": "Drammatico",
            "mysterious": "Misterioso", "energetic": "Energico", "reflective": "Riflessivo", "storyteller": "Narratore",
        },
    },
    "en": {
        "title": "KokoroVoice",
        "language": "App language",
        "upload": "Open a book",
        "file": "PDF, EPUB, or TXT",
        "source_language": "Document language",
        "chapter": "Chapter",
        "voice_language": "Voice language",
        "voice": "Voice",
        "mood": "Mood",
        "mood_note": "Moods mainly adjust the speaking pace.",
        "progress": "Pages read",
        "finished": "Book finished",
        "page": "Page",
        "passage": "Passage",
        "generate": "Generate voice",
        "generate_again": "Regenerate voice",
        "previous": "← Previous",
        "next": "Next →",
        "finish_page": "Mark page read",
        "finished_section": "Chapter finished",
        "session_library": "This session",
        "pages_label": "Pages",
        "sections_label": "Passages",
        "library_note": "Books and progress stay in this session only.",
        "paste": "Paste text",
        "paste_label": "Text to read",
        "save_text": "Open text",
        "empty_text": "Enter or paste some text.",
        "loading": "Extracting text…",
        "ocr": "Running automatic OCR",
        "open_book": "Book is ready.",
        "unsupported": "Unsupported format. Use PDF, EPUB, or TXT.",
        "too_large": "The file is larger than 30 MB.",
        "no_text": "No readable text was found in the document.",
        "ocr_failed": "Could not recognize scanned pages. Check that the OCR language is installed.",
        "tts_error": "Could not generate speech. Please try again.",
        "empty_section": "This chapter has no text.",
        "empty_page": "No readable text was found on this page.",
        "first": "First available chapter selected automatically.",
        "mood_names": {
            "natural": "Natural", "warm": "Warm", "calm": "Calm", "serious": "Serious",
            "solemn": "Solemn", "light": "Light-hearted", "funny": "Funny", "dramatic": "Dramatic",
            "mysterious": "Mysterious", "energetic": "Energetic", "reflective": "Reflective", "storyteller": "Storyteller",
        },
    },
}

MOOD_SPEED = {
    "natural": 1.0, "warm": 0.96, "calm": 0.90, "serious": 0.94, "solemn": 0.84,
    "light": 1.04, "funny": 1.08, "dramatic": 0.90, "mysterious": 0.88,
    "energetic": 1.12, "reflective": 0.88, "storyteller": 0.96,
}

VOICES = {
    "it": {"if_sara": "Sara", "im_nicola": "Nicola"},
    "en": {
        "af_heart": "Heart", "af_bella": "Bella", "af_nicole": "Nicole",
        "am_michael": "Michael", "am_puck": "Puck", "bf_emma": "Emma",
    },
}


def voice_label(voice: str, language: str, ui_language: str) -> str:
    if ui_language == "it":
        descriptor = "britannica" if voice.startswith("bf_") else "femminile" if voice.startswith(("if_", "af_")) else "maschile"
    else:
        descriptor = "British" if voice.startswith("bf_") else "female" if voice.startswith(("if_", "af_")) else "male"
    return f"{VOICES[language][voice]} · {descriptor}"


def scan_page(page: dict) -> bool:
    return len(re.sub(r"\s", "", page.get("text", ""))) < 25


def run_pdf_ocr(data: bytes, pages: list[dict], language: str, progress) -> None:
    import fitz
    import pytesseract
    from PIL import Image

    pdf = fitz.open(stream=data, filetype="pdf")
    targets = [page for page in pages if scan_page(page)]
    for completed, page_record in enumerate(targets, start=1):
        progress.progress(completed / max(1, len(targets)), text=f"{UI[st.session_state.ui_language]['ocr']} · {completed}/{len(targets)}")
        page = pdf.load_page(page_record["number"] - 1)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        page_record["text"] = pytesseract.image_to_string(image, lang=language).strip()
        page_record["ocr"] = True


def read_upload(raw: bytes, file_name: str, ocr_language: str, ui_language: str) -> dict:
    extension = Path(file_name).suffix.lower()
    title = Path(file_name).stem or file_name
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(UI[ui_language]["too_large"])

    if extension == ".pdf":
        pages, sections, page_count, has_outline = extract_pdf(raw)
        if any(scan_page(page) for page in pages):
            with st.status(UI[ui_language]["ocr"], expanded=False):
                ocr_progress = st.progress(0.0, text=UI[ui_language]["ocr"])
                run_pdf_ocr(raw, pages, ocr_language, ocr_progress)
            from pypdf import PdfReader

            outline = flatten_pdf_outline(PdfReader(io.BytesIO(raw), strict=False))
            sections = pdf_sections(pages, outline)
        if not any((page.get("text") or "").strip() for page in pages):
            raise ValueError(UI[ui_language]["no_text"])
        return {
            "title": title, "type": "pdf", "sections": sections, "pages": pages,
            "page_count": page_count, "has_outline": has_outline,
        }
    if extension == ".epub":
        sections = extract_epub(raw)
        return {"title": title, "type": "epub", "sections": sections, "pages": None, "page_count": 0}
    if extension == ".txt":
        text = raw.decode("utf-8-sig", errors="replace")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(UI[ui_language]["too_large"])
        sections = extract_text_sections(text)
        return {"title": title, "type": "txt", "sections": sections, "pages": None, "page_count": 0}
    raise ValueError(UI[ui_language]["unsupported"])


def paragraph_passages(text: str, limit: int = 1700) -> list[str]:
    blocks = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    passages: list[str] = []
    current = ""
    for block in blocks:
        remaining = block
        while len(remaining) > limit:
            cut = remaining.rfind(" ", 0, limit)
            if cut < limit // 2:
                cut = limit
            part, remaining = remaining[:cut].strip(), remaining[cut:].strip()
            if part:
                if current:
                    passages.append(current)
                    current = ""
                passages.append(part)
        if current and len(current) + len(block) + 2 > limit:
            passages.append(current)
            current = ""
        current = f"{current}\n\n{remaining}".strip() if current else remaining
    if current:
        passages.append(current)
    return passages


def passages_by_section(book: dict) -> list[list[dict]]:
    result: list[list[dict]] = []
    if book["type"] == "pdf":
        for section_index, section in enumerate(book["sections"]):
            pages = []
            for page in book["pages"]:
                if section["pageStart"] <= page["number"] <= section["pageEnd"]:
                    pages.append({
                        "key": f"p{page['number']}", "number": page["number"],
                        "label": f"Pagina {page['number']}" if st.session_state.ui_language == "it" else f"Page {page['number']}",
                        "text": page["text"],
                    })
            result.append(pages)
    else:
        for section_index, section in enumerate(book["sections"]):
            text = "\n\n".join(section.get("paragraphs") or []) or section.get("text", "")
            snippets = paragraph_passages(text)
            result.append([
                {"key": f"s{section_index}-c{part_index}", "number": part_index + 1,
                 "label": f"Passaggio {part_index + 1}" if st.session_state.ui_language == "it" else f"Passage {part_index + 1}",
                 "text": snippet}
                for part_index, snippet in enumerate(snippets)
            ])
    return result


@st.cache_resource(show_spinner=False)
def load_kokoro_model():
    from kokoro import KModel

    return KModel(repo_id=MODEL_ID)


@st.cache_resource(show_spinner=False)
def load_kokoro(language_code: str):
    from kokoro import KPipeline

    return KPipeline(lang_code=language_code, model=load_kokoro_model())


@st.cache_resource(show_spinner=False)
def inference_lock():
    import threading

    return threading.Lock()


def synthesize(text: str, voice: str, language: str, mood: str) -> bytes:
    import numpy as np
    import soundfile as sf

    code = "i" if language == "it" else "b" if voice.startswith("bf_") else "a"
    audio_pieces = []
    with inference_lock():
        pipeline = load_kokoro(code)
        for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=MOOD_SPEED[mood]):
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            audio_pieces.append(np.asarray(audio, dtype=np.float32).reshape(-1))
    if not audio_pieces:
        raise RuntimeError("The voice model returned no audio.")
    buffer = io.BytesIO()
    sf.write(buffer, np.concatenate(audio_pieces), 24_000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def player_component(audio_bytes: bytes, text: str, page_label: str, ui_language: str) -> None:
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
    text_json = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    labels = {
        "play": "Riproduci" if ui_language == "it" else "Play",
        "pause": "Pausa" if ui_language == "it" else "Pause",
        "back": "Indietro di 10 secondi" if ui_language == "it" else "Back 10 seconds",
        "forward": "Avanti di 10 secondi" if ui_language == "it" else "Forward 10 seconds",
        "wave": "Forma d’onda audio" if ui_language == "it" else "Audio waveform",
    }
    labels_json = json.dumps(labels, ensure_ascii=False)
    page_json = json.dumps(page_label, ensure_ascii=False)
    markup = f"""<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#171b18;color:#f1f3eb;font:15px system-ui,-apple-system,sans-serif}}
.player{{border:1px solid #343b35;border-radius:17px;padding:13px;background:linear-gradient(145deg,#222923,#171b18);}}
.label{{display:flex;justify-content:space-between;align-items:center;color:#bec6b6;font-size:12px;margin:0 2px 8px}}
.transcript{{height:112px;overflow:auto;padding:13px 10px;border-radius:12px;background:#121612;font:19px/1.6 Georgia,'Times New Roman',serif;color:#dfe4d8;text-align:center;display:flex;align-items:center;justify-content:center;}}
.word{{border-radius:3px;transition:background .12s,color .12s}}.word.past{{color:#BDA5B7}}.word.now{{color:#321029;background:#E45AA5;box-shadow:0 0 0 2px #E45AA5}}
.timeline{{position:relative;margin:12px 0 9px;height:28px;display:flex;align-items:center}}
input[type=range]{{appearance:none;width:100%;height:28px;margin:0;border-radius:9px;outline:none;background-color:#39303A;background-image:linear-gradient(90deg,#E45AA5 var(--fill,0%),transparent var(--fill,0%)),url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='420' height='28' viewBox='0 0 420 28'%3E%3Cpath d='M0 14h10l4-4 5 9 5-15 6 22 6-14h8l5 8 5-13 6 17 6-10h9l5-5 5 11 5-17 6 23 6-14h9l4 7 6-11 5 15 6-9h9l5-3 5 8 5-14 6 19 6-12h9l5 7 5-13 6 18 5-11h9l5-5 5 12 5-16 6 20 6-12h9l5 7 5-12 5 16 6-11h9l4-4 6 10 5-15 6 21 5-13h9l5 7 5-12 5 15 6-10h9l5-5 5 10 5-15 6 21 6-13h9l4 7 6-12 5 15 6-10h9l5-4 5 9 5-14 6 19 6-11h9l5 7 5-13 5 17 6-11h9l5-4 5 9 5-14 6 19 6-11h9l5 7 5-13 5 16 6-10h9l5-5 5 10 5-14 6 20 6-12h10' fill='none' stroke='%23F5CDE2' stroke-opacity='.34' stroke-width='2'/%3E%3C/svg%3E");background-size:100% 100%;touch-action:pan-y}}
input[type=range]::-webkit-slider-thumb{{appearance:none;width:16px;height:16px;border:2px solid #321029;border-radius:50%;background:#E45AA5;box-shadow:0 0 0 2px #E45AA5}}
input[type=range]::-moz-range-thumb{{width:12px;height:12px;border:2px solid #321029;border-radius:50%;background:#E45AA5;box-shadow:0 0 0 2px #E45AA5}}
.controls{{display:grid;grid-template-columns:1fr 1fr 1.25fr 1fr 1fr;gap:7px;align-items:center}}
button{{min-height:43px;border:1px solid #414a40;border-radius:12px;background:#252c26;color:#f1f3eb;font-size:13px;font-weight:650;touch-action:manipulation}}
button.main{{background:#E45AA5;color:#321029;border-color:#E45AA5;font-size:14px}}button:active{{transform:scale(.97)}}
.time{{display:flex;justify-content:space-between;color:#9da697;font-size:10px;margin:2px 2px 7px}}
@media(max-width:390px){{.player{{padding:10px}}.controls{{gap:5px}}button{{min-height:45px;font-size:12px}}button.main{{font-size:13px}}.transcript{{height:100px;font-size:18px}}}}
</style></head><body><main class="player">
<div class="label"><span>{html.escape(page_label)}</span><span id="live-state">{html.escape(labels['play'])}</span></div>
<div class="transcript" id="transcript"></div>
<div class="timeline"><input id="seek" aria-label="Seek audio" type="range" min="0" max="1000" value="0"></div>
<div class="time"><span id="elapsed">0:00</span><span id="duration">0:00</span></div>
<div class="controls">
<button id="back" aria-label="{html.escape(labels['back'])}">↶ 10</button>
<button id="play" class="main" aria-label="{html.escape(labels['play'])}">▶</button>
<button id="pause" aria-label="{html.escape(labels['pause'])}">Ⅱ</button>
<button id="forward" aria-label="{html.escape(labels['forward'])}">10 ↷</button>
<button id="restart" aria-label="{html.escape('Da capo' if ui_language == 'it' else 'Restart')}">↻</button>
</div>
<audio id="audio" preload="metadata" src="data:audio/wav;base64,{audio_b64}"></audio>
</main><script>
const text={text_json},labels={labels_json},page={page_json},audio=document.getElementById('audio'),seek=document.getElementById('seek'),transcript=document.getElementById('transcript');
const tokens=text.match(/\\s+|\\S+/gu)||[],words=[];for(const token of tokens){{if(/^\\s+$/u.test(token))transcript.append(document.createTextNode(token));else{{const span=document.createElement('span');span.className='word';span.textContent=token;transcript.append(span);words.push(span)}}}}
const fmt=(n)=>{{if(!Number.isFinite(n))return'0:00';const s=Math.floor(n);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')}};
document.getElementById('play').onclick=()=>audio.play();document.getElementById('pause').onclick=()=>audio.pause();document.getElementById('back').onclick=()=>audio.currentTime=Math.max(0,audio.currentTime-10);document.getElementById('forward').onclick=()=>audio.currentTime=Math.min(audio.duration||0,audio.currentTime+10);document.getElementById('restart').onclick=()=>{{audio.currentTime=0;audio.play()}};
seek.oninput=()=>{{if(audio.duration)audio.currentTime=(Number(seek.value)/1000)*audio.duration}};
audio.ontimeupdate=()=>{{const ratio=audio.duration?audio.currentTime/audio.duration:0;seek.value=String(Math.round(ratio*1000));seek.style.setProperty('--fill',(ratio*100)+'%');document.getElementById('elapsed').textContent=fmt(audio.currentTime);if(words.length){{const idx=Math.min(words.length-1,Math.floor(ratio*words.length));words.forEach((word,i)=>{{word.classList.toggle('past',i<idx);word.classList.toggle('now',i===idx)}})}}}};
audio.onloadedmetadata=()=>document.getElementById('duration').textContent=fmt(audio.duration);audio.onplay=()=>document.getElementById('live-state').textContent=labels.pause;audio.onpause=()=>document.getElementById('live-state').textContent=labels.play;audio.onended=()=>{{words.forEach(word=>{{word.classList.add('past');word.classList.remove('now')}});document.getElementById('live-state').textContent=labels.play}};
</script></body></html>"""
    st.components.v1.html(markup, height=278, scrolling=False)


def ensure_state() -> None:
    defaults = {
        "ui_language": "it", "session_books": {}, "active_book": None,
        "source_language": "ita", "mood_code": "natural", "voice_language": "it",
        "generated_audio": None, "generated_audio_signature": None,
        "generate_audio_for": None, "last_upload_seen": None, "upload_errors": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_page_as_read(book: dict, passage: dict) -> None:
    book["completed_passages"].add(passage["key"])
    if book["type"] == "pdf":
        book["read_pages"].add(passage["number"])
        book["progress_page"] = max(book.get("progress_page", 0), passage["number"])


def move_reader(book_id: str, direction: int) -> None:
    book = st.session_state.session_books.get(book_id)
    if not book:
        return
    sections = passages_by_section(book)
    section_index = int(st.session_state.get(f"chapter-{book_id}", book.get("active_section", 0)))
    passage_index = int(st.session_state.get(f"passage-{book_id}", 0))
    passage = sections[section_index][passage_index] if sections and sections[section_index] else None
    if direction > 0 and passage:
        save_page_as_read(book, passage)
    next_section, next_passage = section_index, passage_index + direction
    if next_passage < 0:
        if next_section > 0:
            next_section -= 1
            next_passage = max(0, len(sections[next_section]) - 1)
        else:
            next_passage = 0
    elif next_passage >= len(sections[next_section]):
        if next_section + 1 < len(sections):
            next_section += 1
            next_passage = 0
        else:
            next_passage = max(0, len(sections[next_section]) - 1)
    st.session_state[f"chapter-{book_id}"] = next_section
    st.session_state[f"passage-{book_id}"] = next_passage
    book["active_section"] = next_section
    book["current_passage"] = next_passage
    st.session_state.generated_audio = None
    st.session_state.generated_audio_signature = None


def mark_current_passage(book_id: str) -> None:
    book = st.session_state.session_books.get(book_id)
    if not book:
        return
    groups = passages_by_section(book)
    section_index = int(st.session_state.get(f"chapter-{book_id}", book.get("active_section", 0)))
    passage_index = int(st.session_state.get(f"passage-{book_id}", 0))
    if groups and groups[section_index]:
        save_page_as_read(book, groups[section_index][passage_index])


def mood_rate_note(ui_language: str) -> str:
    return UI[ui_language]["mood_note"]


def render_upload_card(ui_language: str) -> None:
    t = UI[ui_language]
    with st.container(border=True):
        st.markdown(f"### {t['upload']}")
        st.selectbox(
            t["source_language"],
            options=[("Italiano", "ita"), ("English", "eng")],
            format_func=lambda choice: choice[0],
            index=0 if st.session_state.source_language == "ita" else 1,
            key="source_language_choice",
        )
        st.session_state.source_language = st.session_state.source_language_choice[1]
        st.file_uploader(t["file"], type=["pdf", "epub", "txt"], key="book_upload")
        with st.expander(t["paste"]):
            pasted = st.text_area(t["paste_label"], height=100, key="pasted_text")
            if st.button(t["save_text"], use_container_width=True, key="open_pasted_text"):
                text = pasted.strip()
                if not text:
                    st.warning(t["empty_text"])
                else:
                    sections = extract_text_sections(text)
                    book_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
                    st.session_state.session_books[book_id] = new_book_record({
                        "title": "Testo incollato" if ui_language == "it" else "Pasted text",
                        "type": "txt", "sections": sections, "pages": None, "page_count": 0,
                    }, book_id)
                    st.session_state.active_book = book_id
                    st.rerun()
        st.caption(t["library_note"])


def new_book_record(data: dict, book_id: str) -> dict:
    data.update({
        "id": book_id, "active_section": 0, "current_passage": 0,
        "completed_passages": set(), "read_pages": set(), "progress_page": 0,
    })
    sections = data.get("sections") or []
    if sections:
        def has_content(section: dict) -> bool:
            if data.get("type") == "pdf":
                return any(
                    section["pageStart"] <= page["number"] <= section["pageEnd"]
                    and page.get("text", "").strip()
                    for page in data.get("pages") or []
                )
            return bool("\n".join(section.get("paragraphs") or []).strip() or section.get("text", "").strip())

        available = [i for i, section in enumerate(sections) if has_content(section)]
        chapters = [i for i in available if sections[i].get("isChapter")]
        data["active_section"] = (chapters or available or [0])[0]
    return data


def process_upload_if_needed(ui_language: str) -> None:
    uploaded = st.session_state.get("book_upload")
    if uploaded is None:
        return
    raw = uploaded.getvalue()
    book_id = hashlib.sha256(raw).hexdigest()[:20]
    source_language = st.session_state.source_language
    error_key = f"{book_id}:{source_language}:{ui_language}"
    if book_id not in st.session_state.session_books:
        if error_key in st.session_state.upload_errors:
            st.error(st.session_state.upload_errors[error_key])
            return
        try:
            parsed = read_upload(raw, uploaded.name, source_language, ui_language)
        except Exception as error:  # noqa: BLE001 - malformed books and OCR errors belong in the app UI
            t = UI[ui_language]
            message = str(error) or (t["ocr_failed"] if Path(uploaded.name).suffix.lower() == ".pdf" else t["no_text"])
            st.session_state.upload_errors[error_key] = message
            st.error(message)
            return
        st.session_state.session_books[book_id] = new_book_record(parsed, book_id)
        st.session_state.active_book = book_id
        st.session_state.last_upload_seen = book_id
        st.session_state.upload_errors.pop(error_key, None)
    elif st.session_state.last_upload_seen != book_id:
        st.session_state.active_book = book_id
        st.session_state.last_upload_seen = book_id


def render_reader(book: dict, ui_language: str) -> None:
    t = UI[ui_language]
    book_id = book["id"]
    book_groups = passages_by_section(book)
    if not book_groups:
        st.error(t["no_text"])
        return
    chapter_key = f"chapter-{book_id}"
    passage_key = f"passage-{book_id}"
    if chapter_key not in st.session_state:
        st.session_state[chapter_key] = book.get("active_section", 0)
    if passage_key not in st.session_state:
        st.session_state[passage_key] = book.get("current_passage", 0)

    with st.container(border=True):
        st.markdown(f"### {html.escape(book['title'])}")
        section_index = st.selectbox(
            t["chapter"], range(len(book["sections"])),
            index=min(int(st.session_state[chapter_key]), len(book["sections"]) - 1),
            format_func=lambda index: book["sections"][index]["title"],
            key=chapter_key,
        )
        if section_index != book.get("active_section", 0):
            book["active_section"] = section_index
            st.session_state[passage_key] = 0
            st.session_state.generated_audio = None
            st.session_state.generated_audio_signature = None
        section_passages = book_groups[section_index]
        if not section_passages:
            st.info(t["empty_section"])
            return
        passage_index = max(0, min(int(st.session_state[passage_key]), len(section_passages) - 1))
        st.session_state[passage_key] = passage_index
        passage = section_passages[passage_index]
        book["current_passage"] = passage_index

        total_passages = sum(len(group) for group in book_groups)
        completed_count = len(book["completed_passages"])
        is_pdf = book["type"] == "pdf"
        total = book["page_count"] if is_pdf else total_passages
        read_count = len(book["read_pages"]) if is_pdf else completed_count
        current_page_text = f"{t['page']} {passage['number']} / {total}" if is_pdf else f"{t['passage']} {passage_index + 1} / {len(section_passages)}"
        percent = min(1.0, read_count / total) if total else 0.0
        st.progress(percent, text=f"{t['progress']}: {read_count} / {total}")
        st.caption(current_page_text)
        if book.get("finished"):
            st.success(t["finished"])

        voice_language = st.radio(
            t["voice_language"], ["it", "en"], horizontal=True,
            format_func=lambda value: "Italiano" if value == "it" else "English",
            index=0 if st.session_state.voice_language == "it" else 1,
            key=f"voice-language-{book_id}", label_visibility="collapsed",
        )
        st.session_state.voice_language = voice_language
        voice_options = VOICES[voice_language]
        voice_ids = list(voice_options)
        voice_key = f"voice-{book_id}-{voice_language}"
        if voice_key not in st.session_state or st.session_state[voice_key] not in voice_ids:
            st.session_state[voice_key] = voice_ids[0]
        voice = st.selectbox(t["voice"], voice_ids, format_func=lambda value: voice_label(value, voice_language, ui_language), key=voice_key)

        mood_names = t["mood_names"]
        mood_codes = list(mood_names)
        mood_key = f"mood-{book_id}-{ui_language}"
        if mood_key not in st.session_state:
            st.session_state[mood_key] = st.session_state.mood_code
        mood = st.radio(t["mood"], mood_codes, horizontal=True, format_func=lambda value: mood_names[value], key=mood_key)
        st.session_state.mood_code = mood
        st.caption(mood_rate_note(ui_language))

        signature = (book_id, section_index, passage["key"], voice_language, voice, mood)
        if st.session_state.generated_audio_signature != signature:
            st.session_state.generated_audio = None
            st.session_state.generated_audio_signature = None
        if not passage["text"].strip():
            st.info(t["empty_page"])
        elif st.session_state.generated_audio:
            player_component(st.session_state.generated_audio, passage["text"], current_page_text, ui_language)
        else:
            st.markdown(f"<div class='passage-text'>{html.escape(passage['text'])}</div>", unsafe_allow_html=True)

        left, center, right = st.columns([1, 1.25, 1])
        with left:
            st.button(t["previous"], use_container_width=True, disabled=section_index == 0 and passage_index == 0,
                      on_click=move_reader, args=(book_id, -1), key=f"previous-{book_id}")
        with center:
            st.button(t["generate_again"] if st.session_state.generated_audio else t["generate"],
                      use_container_width=True, disabled=not passage["text"].strip(), key=f"generate-{book_id}", on_click=request_audio,
                      args=(book_id, section_index, passage["key"], voice_language, voice, mood))
        with right:
            is_last = section_index == len(book_groups) - 1 and passage_index == len(section_passages) - 1
            st.button(t["finish_page"] if is_last else t["next"], use_container_width=True,
                      on_click=finish_or_advance, args=(book_id, is_last), key=f"next-{book_id}")


def request_audio(book_id: str, section_index: int, passage_key: str, voice_language: str, voice: str, mood: str) -> None:
    st.session_state.generate_audio_for = (book_id, section_index, passage_key, voice_language, voice, mood)


def finish_or_advance(book_id: str, is_last: bool) -> None:
    book = st.session_state.session_books.get(book_id)
    if not book:
        return
    groups = passages_by_section(book)
    section_index = int(st.session_state.get(f"chapter-{book_id}", book.get("active_section", 0)))
    passage_index = int(st.session_state.get(f"passage-{book_id}", 0))
    if groups[section_index]:
        save_page_as_read(book, groups[section_index][passage_index])
    if is_last:
        all_keys = {passage["key"] for group in groups for passage in group}
        book["finished"] = bool(all_keys) and all_keys.issubset(book["completed_passages"])
        if book["type"] == "pdf":
            book["finished"] = book["finished"] and len(book["read_pages"]) >= book["page_count"]
    else:
        move_reader(book_id, 1)


def generate_requested_audio(ui_language: str) -> None:
    request = st.session_state.get("generate_audio_for")
    if not request:
        return
    st.session_state.generate_audio_for = None
    book_id, section_index, passage_key, voice_language, voice, mood = request
    book = st.session_state.session_books.get(book_id)
    if not book:
        return
    groups = passages_by_section(book)
    passage = next((item for item in groups[section_index] if item["key"] == passage_key), None)
    if passage is None:
        return
    try:
        with st.spinner(UI[ui_language]["loading"]):
            st.session_state.generated_audio = synthesize(passage["text"], voice, voice_language, mood)
            st.session_state.generated_audio_signature = request
    except Exception as error:  # noqa: BLE001 - model download and inference errors are reported in-page
        st.session_state.generated_audio = None
        st.session_state.generated_audio_signature = None
        st.error(f"{UI[ui_language]['tts_error']} ({error})")


def render_session_library(ui_language: str) -> None:
    t = UI[ui_language]
    books = st.session_state.session_books
    if not books:
        return
    with st.container(border=True):
        st.markdown(f"### {t['session_library']}")
        for book_id, record in books.items():
            is_pdf = record["type"] == "pdf"
            total = record["page_count"] if is_pdf else sum(len(group) for group in passages_by_section(record))
            read = len(record["read_pages"]) if is_pdf else len(record["completed_passages"])
            label = t["pages_label"] if is_pdf else t["sections_label"]
            with st.container(border=True):
                st.button(record["title"], use_container_width=True, key=f"open-session-{book_id}",
                          on_click=select_session_book, args=(book_id,))
                st.progress(min(1.0, read / total) if total else 0.0, text=f"{label}: {read} / {total}")
                if record.get("finished"):
                    st.success(t["finished"])


def select_session_book(book_id: str) -> None:
    st.session_state.active_book = book_id
    st.session_state.generated_audio = None
    st.session_state.generated_audio_signature = None


def main() -> None:
    st.set_page_config(page_title="KokoroVoice", page_icon="📖", layout="centered", initial_sidebar_state="collapsed")
    ensure_state()
    st.markdown("""
<style>
[data-testid="stHeader"],footer,[data-testid="stSidebar"],#MainMenu{display:none}
[data-testid="stAppViewContainer"]>.main>.block-container{max-width:760px;padding:1rem .7rem 2rem}
h1,h2,h3{letter-spacing:-.035em}h3{margin:.2rem 0 .7rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#dbe4d7;border-radius:18px;background:linear-gradient(160deg,#fff 0%,#f8faf6 100%)}
[data-testid="stFileUploader"] section{padding:.5rem;border-radius:14px}
[data-testid="stProgressBar"]{margin:.2rem 0 .7rem}
[data-testid="stRadio"]>label{font-weight:650}
[data-testid="stRadio"] div[role="radiogroup"]{gap:.35rem;overflow-x:auto;flex-wrap:nowrap;padding:.15rem .1rem .45rem;scrollbar-width:thin}
[data-testid="stRadio"] div[role="radiogroup"] label{flex:0 0 auto;min-height:38px;padding:.2rem .7rem;border:1px solid #dfe5dc;border-radius:999px;background:#f6f8f3}
[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked){border-color:#B83280;background:#FBE5F1}
[data-testid="stButton"] button{min-height:46px;border-radius:13px;font-weight:650;touch-action:manipulation}
[data-testid="stSelectbox"] label,[data-testid="stTextArea"] label{font-size:.82rem}
.passage-text{max-height:300px;overflow:auto;padding:1rem;border-radius:14px;background:#f3f5ef;color:#30372f;font:1rem/1.7 Georgia,'Times New Roman',serif;white-space:pre-wrap}
@media(max-width:600px){[data-testid="stAppViewContainer"]>.main>.block-container{padding:.55rem .5rem 1rem}h3{font-size:1.12rem}[data-testid="stProgressBar"]{margin:.1rem 0 .5rem}}
</style>
""", unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with right:
        labels = ["Italiano", "English"]
        previous_language = st.session_state.ui_language
        current_label = "Italiano" if previous_language == "it" else "English"
        chosen = st.radio("App language", labels, horizontal=True, index=labels.index(current_label), label_visibility="collapsed", key="ui_language_choice")
        next_language = "it" if chosen == "Italiano" else "en"
        if next_language != previous_language and st.session_state.voice_language == previous_language:
            st.session_state.voice_language = next_language
            if st.session_state.active_book:
                st.session_state[f"voice-language-{st.session_state.active_book}"] = next_language
        st.session_state.ui_language = next_language
    ui_language = st.session_state.ui_language
    t = UI[ui_language]
    with left:
        st.markdown(f"## 📖 {t['title']}")

    process_upload_if_needed(ui_language)
    generate_requested_audio(ui_language)

    active_id = st.session_state.active_book
    book = st.session_state.session_books.get(active_id) if active_id else None
    if book:
        render_reader(book, ui_language)
        render_session_library(ui_language)
        render_upload_card(ui_language)
    else:
        render_upload_card(ui_language)


if __name__ == "__main__":
    main()

