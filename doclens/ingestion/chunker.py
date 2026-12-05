"""
Text chunker: splits extracted text into overlapping chunks
suitable for embedding and vector search.

Interview notes:
- Overlap ensures that if an answer spans a chunk boundary the user
  still gets the full context in at least one chunk.
- We try to split at natural boundaries (paragraph → sentence → word)
  instead of cutting mid-word, which preserves semantic meaning.
- Chunk size (800 chars) is tuned for the all-MiniLM-L6-v2 embedding
  model whose max token window is ~256 tokens (~1 000 chars).
"""

from dataclasses import dataclass


@dataclass
class TextChunk:
    """A single chunk of text ready for embedding."""

    text: str
    chunk_index: int         # Position in the chunk sequence
    page_number: int         # Source page (1-indexed)
    source_file: str
    source_type: str         # "text", "ocr", or "vision"
    start_char: int          # Char offset in the original page text
    end_char: int


# Sensible defaults for all-MiniLM-L6-v2
DEFAULT_CHUNK_SIZE = 800        # characters
DEFAULT_CHUNK_OVERLAP = 150     # characters


def chunk_text(
    text: str,
    page_number: int,
    source_file: str,
    source_type: str = "text",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """
    Split text into overlapping chunks.

    Break-point priority: paragraph break → sentence end → word boundary.
    """
    if not text or not text.strip():
        return []

    chunks: list[TextChunk] = []
    start = 0
    chunk_idx = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            end = _find_break_point(text, start, end)

        chunk_content = text[start:end].strip()

        if chunk_content:
            chunks.append(
                TextChunk(
                    text=chunk_content,
                    chunk_index=chunk_idx,
                    page_number=page_number,
                    source_file=source_file,
                    source_type=source_type,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_idx += 1

        # Advance, keeping overlap
        if end >= len(text):
            break
        next_start = end - chunk_overlap
        # Safety: always move forward
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def _find_break_point(text: str, start: int, end: int) -> int:
    """
    Find the best break point in ``text[start:end]`` without exceeding *end*.

    Priority: paragraph break > sentence end > word boundary > hard cut.
    """
    window = text[start:end]
    half = len(window) // 2  # only break in the second half of the window

    # 1. Paragraph break (double newline)
    pos = window.rfind("\n\n")
    if pos > half:
        return start + pos + 2

    # 2. Sentence-ending punctuation followed by whitespace
    for sep in [". ", ".\n", "? ", "?\n", "! ", "!\n"]:
        pos = window.rfind(sep)
        if pos > half:
            return start + pos + len(sep)

    # 3. Word boundary (space)
    pos = window.rfind(" ")
    if pos > half:
        return start + pos + 1

    # 4. Hard cut
    return end
