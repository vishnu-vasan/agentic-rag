"""
ingest.py — Load documents and split them into overlapping chunks

WHY chunking is necessary:
  LLMs have context window limits — you can't just paste a 50-page PDF into a prompt.
  More importantly, a vector embedding represents the MEANING of a passage.
  A chunk that's too large (e.g. a whole chapter) gets a "blurry" embedding that
  doesn't represent any specific topic well.

  The sweet spot: chunks small enough to be topically focused, large enough to
  give the LLM enough context to answer a question.

CHUNKING STRATEGY — Fixed-size with overlap:
  We use a sliding window of 500 words with 100-word overlap.

  WHY overlap? Imagine this sentence is split across a chunk boundary:
    "...the best retrieval strategy is [CHUNK BREAK] hybrid search which combines..."
  Without overlap, neither chunk has the full context. With overlap, the boundary
  region appears in BOTH chunks, so either one can answer questions about it.

  Visualization:
    [====== chunk 0 =======]
                    [====== chunk 1 =======]
                                    [====== chunk 2 =======]
    |<---- 500 words ---->|
                    |<100>|  ← overlap
"""

import os
import hashlib
from pathlib import Path
from typing import Optional


# Chunking parameters — these are tunable
CHUNK_SIZE_WORDS = 500   # Target words per chunk (not characters — more intuitive)
OVERLAP_WORDS = 100      # Words to repeat at the start of each new chunk


def load_text_file(filepath: str) -> str:
    """Load a plain text or markdown file."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def load_pdf_file(filepath: str) -> str:
    """
    Load a PDF file using PyMuPDF (imported as 'fitz').

    WHY PyMuPDF instead of pdfplumber or PyPDF2?
    - PyMuPDF is faster and handles more PDF variants
    - It extracts text in reading order (columns, headers, etc.)
    - pymupdf is the package name, but it's imported as 'fitz' (historical quirk)
    """
    try:
        import fitz  # pymupdf

        doc = fitz.open(filepath)
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n\n".join(pages)
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF files. Install with: uv add pymupdf"
        )


def load_document(filepath: str) -> Optional[str]:
    """
    Load a document file and return its text content.

    Supports: .txt, .md, .pdf
    Returns None if the file type is unsupported.
    """
    ext = Path(filepath).suffix.lower()

    if ext in (".txt", ".md"):
        return load_text_file(filepath)
    elif ext == ".pdf":
        return load_pdf_file(filepath)
    else:
        return None  # Skip unsupported files silently


def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = OVERLAP_WORDS) -> list[dict]:
    """
    Split text into overlapping fixed-size chunks.

    WHY word-based instead of character-based splitting?
    - Word count is more intuitive for humans to reason about
    - Character count varies wildly between languages and document types
    - "500 words" is a consistent mental model

    HOW deterministic IDs work:
    - ID = hash(source_filename + chunk_index)
    - Same file + same chunk always gets the same ID
    - This means re-ingesting the same file skips duplicates in the vector store

    Args:
        text:       Full document text
        source:     Filename (used in metadata and ID generation)
        chunk_size: Words per chunk
        overlap:    Words to repeat between consecutive chunks

    Returns:
        List of chunk dicts: {id, text, source, chunk_index}
    """
    # Split into words (simple whitespace split — good enough for embedding purposes)
    # Note: punctuation stays attached to words ("Hello," not "Hello" + ",")
    # This is intentional — we want natural text, not tokenized text
    words = text.split()

    if not words:
        return []

    chunks = []
    chunk_index = 0

    # Sliding window: start at 0, advance by (chunk_size - overlap) each step
    # WHY this formula? It ensures exactly `overlap` words are repeated.
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]

        # Skip tiny trailing chunks (less than 50 words) to avoid noise
        if len(chunk_words) < 50 and chunk_index > 0:
            break

        chunk_text_str = " ".join(chunk_words)

        # Generate a deterministic ID based on source + chunk_index
        # WHY not random UUIDs? Because re-ingesting the same file should
        # produce the same IDs → vector store can detect and skip duplicates.
        chunk_id = hashlib.md5(
            f"{source}::chunk_{chunk_index}".encode()
        ).hexdigest()

        chunks.append({
            "id": chunk_id,
            "text": chunk_text_str,
            "source": source,
            "chunk_index": chunk_index,
        })

        chunk_index += 1

    return chunks


def ingest_directory(
    directory: str,
    vector_store,  # VectorStore instance (typed loosely to avoid circular imports)
    verbose: bool = True,
) -> dict:
    """
    Load all supported documents from a directory and add them to the vector store.

    This is the main entry point for the `python main.py ingest` command.

    Args:
        directory:    Path to folder containing documents
        vector_store: VectorStore instance to add chunks to
        verbose:      Print progress messages

    Returns:
        Summary dict: {files_processed, chunks_added, files_skipped}
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    # Find all supported files recursively
    supported_extensions = {".txt", ".md", ".pdf"}
    all_files = [
        f for f in directory.rglob("*")
        if f.is_file() and f.suffix.lower() in supported_extensions
    ]

    if not all_files:
        print(f"⚠️  No supported files found in {directory}")
        print("   Drop .txt, .md, or .pdf files into the documents/ folder")
        return {"files_processed": 0, "chunks_added": 0, "files_skipped": 0}

    total_added = 0
    files_processed = 0
    files_skipped = 0

    for filepath in sorted(all_files):
        filename = filepath.name

        if verbose:
            print(f"📄 Processing: {filename}")

        # Load the document text
        text = load_document(str(filepath))

        if text is None:
            if verbose:
                print(f"   ⚠️  Skipping unsupported file type: {filename}")
            files_skipped += 1
            continue

        # Clean up the text a bit — normalize whitespace
        text = " ".join(text.split())

        if not text.strip():
            if verbose:
                print(f"   ⚠️  Skipping empty file: {filename}")
            files_skipped += 1
            continue

        # Chunk the document
        chunks = chunk_text(text, source=filename)

        if verbose:
            word_count = len(text.split())
            print(f"   Words: {word_count:,} → {len(chunks)} chunks")

        # Add to vector store (skips duplicates automatically)
        added = vector_store.add_chunks(chunks)

        if verbose:
            if added == len(chunks):
                print(f"   ✓ Added {added} new chunks")
            elif added == 0:
                print(f"   ⏭️  All {len(chunks)} chunks already in store (skipped)")
            else:
                print(f"   ✓ Added {added} new chunks ({len(chunks)-added} duplicates skipped)")

        total_added += added
        files_processed += 1

    summary = {
        "files_processed": files_processed,
        "chunks_added": total_added,
        "files_skipped": files_skipped,
    }

    if verbose:
        print(f"\n✅ Ingestion complete:")
        print(f"   Files processed: {files_processed}")
        print(f"   New chunks added: {total_added}")
        if files_skipped:
            print(f"   Files skipped: {files_skipped}")

    return summary
