from pathlib import Path
from ebooklib import ITEM_DOCUMENT, epub
from io import BytesIO
from pypdf import PdfReader
import re
from bs4 import BeautifulSoup

CHAPTER_HEADING = re.compile(
    r"^(?:chapter|capitolo|chapitre|kapitel|cap[ií]tulo|parte|part|section|libro|book)\s+"
    r"(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)\b.*$",
    re.IGNORECASE,
)
CONTENTS_HEADING = re.compile(r"^(?:contents|table of contents|table des matières|índice|indice|sommaire|inhaltsverzeichnis|contenido)$", re.IGNORECASE)
FRONT_MATTER_HEADING = re.compile(r"^(?:front matter|preface|foreword|table of contents|table des matières|contents|indice|sommaire|inhaltsverzeichnis|contenido)$", re.IGNORECASE)
NUMBERED_HEADING = re.compile(r"^(?:\d{1,2}|[ivxlcdm]{1,8})[.)]?\s+[A-ZÀ-Þ][^.!?]{1,100}$", re.IGNORECASE)
TOC_DOTS = re.compile(r"(?:\.{2,}|…{2,}|\s{2,}\d{1,4}$)")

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

# Internal functions for HTML section extraction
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