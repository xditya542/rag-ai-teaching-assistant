"""PDF, DOCX, PPTX aur TXT files ko knowledge base mein add karo.

Har chunk ke saath page/slide/section number save hota hai, taaki answer
ke saath source proof mil sake - video mein timestamp, document mein page.
Chunks bade (lagbhag 180 words) aur overlap ke saath bante hain, taaki
answer ke liye poora context mile, sirf ek keyword wali line nahi.
"""

import io
import re

import pandas as pd


def _clean(text):
    return " ".join(str(text).split())


def _split_text(text, max_words=180, overlap_words=40):
    """Lambe text ko overlap wale chunks mein todo.

    Overlap se ek chunk ke end aur agle chunk ke start ka context
    dono jagah rehta hai, isliye beech mein kata hua answer nahi milta.
    """
    words = _clean(text).split()
    if len(words) <= max_words:
        return [" ".join(words)] if len(words) >= 8 else []
    chunks = []
    step = max(1, max_words - overlap_words)
    for i in range(0, len(words), step):
        piece = " ".join(words[i:i + max_words]).strip()
        if len(piece.split()) >= 8:
            chunks.append(piece)
        if i + max_words >= len(words):
            break
    return chunks


def extract_docx_sections(file_bytes):
    """DOCX se heading-wise sections nikalo. Returns [(section_no, text), ...]

    Paragraphs aur tables dono padhe jate hain. Heading aane par naya
    section banta hai, taaki source proof mein section number mile.
    """
    from docx import Document

    document = Document(io.BytesIO(file_bytes))
    sections = []
    current = []

    def flush():
        text = _clean(" ".join(current))
        if text:
            sections.append((len(sections) + 1, text))
        current.clear()

    for paragraph in document.paragraphs:
        text = _clean(paragraph.text)
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style else ""
        if style.startswith("heading") and current:
            flush()
        current.append(text)
    flush()

    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [_clean(cell.text) for cell in row.cells if _clean(cell.text)]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            sections.append((len(sections) + 1, _clean(" ".join(rows))))
    return sections


def extract_pdf_pages(file_bytes):
    """PDF se har page ka text nikalo. Returns [(page_number, text), ...]"""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            pages.append((index, text))
    return pages


def extract_pptx_slides(file_bytes):
    """PPTX se har slide ka text nikalo. Returns [(slide_number, text), ...]"""
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(file_bytes))
    slides = []
    for index, slide in enumerate(presentation.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                value = _clean(shape.text)
                if value:
                    texts.append(value)
        if texts:
            slides.append((index, " ".join(texts)))
    return slides


def extract_txt(file_bytes):
    text = file_bytes.decode("utf-8", errors="ignore")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [(index, _clean(p)) for index, p in enumerate(paragraphs, start=1)]


def document_to_chunks(file_name, file_bytes):
    """Uploaded file ko RAG chunks (DataFrame) mein badlo."""
    lower = file_name.lower()
    if lower.endswith(".pdf"):
        sections, label = extract_pdf_pages(file_bytes), "Page"
    elif lower.endswith(".docx"):
        sections, label = extract_docx_sections(file_bytes), "Section"
    elif lower.endswith(".pptx"):
        sections, label = extract_pptx_slides(file_bytes), "Slide"
    elif lower.endswith(".txt"):
        sections, label = extract_txt(file_bytes), "Part"
    else:
        raise ValueError("Sirf PDF, DOCX, PPTX ya TXT file chalegi.")

    title = re.sub(r"\.(pdf|docx|pptx|txt)$", "", file_name, flags=re.IGNORECASE)
    rows = []
    for number, text in sections:
        for piece in _split_text(text):
            rows.append(
                {
                    "number": "DOC",
                    "title": title,
                    "start": 0,
                    "end": 0,
                    "text": piece,
                    "embedding": [0.0] * 384,
                    "youtube_url": "",
                    "source_type": "document",
                    "source_label": f"{label} {number}",
                }
            )
    return pd.DataFrame(rows)
