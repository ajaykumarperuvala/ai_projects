from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

from app.config import MAX_CHUNK_SIZE, CHUNK_OVERLAP


def load_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = [page.extract_text() or '' for page in reader.pages]
    return '\n'.join(pages)


def load_text_from_file(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == '.pdf':
        return load_text_from_pdf(path)
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def _split_long_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start += step
    return chunks


def chunk_text(text: str, chunk_size: int = MAX_CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [paragraph.strip() for paragraph in text.split('\n\n') if paragraph.strip()]
    chunks: List[str] = []
    current = ''

    for paragraph in paragraphs:
        if not current:
            current = paragraph
            continue
        if len(current) + len(paragraph) + 2 <= chunk_size:
            current = f'{current}\n\n{paragraph}'
        else:
            if len(current) > chunk_size:
                chunks.extend(_split_long_text(current, chunk_size, overlap))
            else:
                chunks.append(current)
            current = paragraph

    if current:
        if len(current) > chunk_size:
            chunks.extend(_split_long_text(current, chunk_size, overlap))
        else:
            chunks.append(current)

    return chunks


def chunk_file(path: str) -> List[Tuple[str, str]]:
    text = load_text_from_file(path)
    chunks = chunk_text(text)
    return [(chunk, path) for chunk in chunks if chunk.strip()]
