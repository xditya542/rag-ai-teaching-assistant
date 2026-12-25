"""PDF notes, PPT presentations aur TXT files ko knowledge base mein add karo.

Future scope wala feature: lecture video ke saath PDF/PPT bhi chalega.
Har chunk ke saath page/slide number save hota hai, taaki answer ke
saath source proof mil sake - video mein timestamp, document mein page.
"""

import io
import re

import pandas as pd


def _clean(text):
    return " ".join(str(text).split())


def _split_text(text, max_words=90):
    """Lambe page text ko chhote chunks mein todo."""
    words = _clean(text).split()
    chunks = []
    for i in range(0, len(words), max_words):
        piece = " ".join(words[i:i + max_words]).strip()
        if len(piece.split()) >= 8:
            chunks.append(piece)
    return chunks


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
    elif lower.endswith(".pptx"):
        sections, label = extract_pptx_slides(file_bytes), "Slide"
    elif lower.endswith(".txt"):
        sections, label = extract_txt(file_bytes), "Part"
    else:
        raise ValueError("Sirf PDF, PPTX ya TXT file chalegi.")

    title = re.sub(r"\.(pdf|pptx|txt)$", "", file_name, flags=re.IGNORECASE)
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
