"""
2_ingest.py
-----------
Reads transcripts and text sources, chunks them sensibly, attaches metadata
from config/metadata.csv, and stores everything in a local ChromaDB vector
database.

Run this every time you add new transcripts or text files.

Usage:
    python scripts/2_ingest.py
    python scripts/2_ingest.py --reset   # wipe and rebuild the database

Design notes:
    - Each "chunk" is roughly 400-600 characters, broken on sentence boundaries
      where possible. Smaller chunks = more precise retrieval but less context.
    - Every chunk stores metadata: who said it, when, in what language, what
      permissions apply. This is what makes citation possible.
    - Embeddings use multilingual-e5-large (handles English, Swahili, and many
      other languages in the same vector space).
"""

import argparse
import re
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

PROJECT_ROOT = Path(__file__).parent.parent
TRANSCRIPT_DIR = PROJECT_ROOT / "sources" / "transcripts"
TEXT_DIR = PROJECT_ROOT / "sources" / "text"
METADATA_CSV = PROJECT_ROOT / "config" / "metadata.csv"
DB_DIR = PROJECT_ROOT / "data" / "chroma"

COLLECTION_NAME = "community_knowledge"

# Multilingual embedding model — handles English, Swahili, and dozens of other
# languages in a shared vector space. 'intfloat/multilingual-e5-large' is a
# solid choice. For lower memory use, try 'intfloat/multilingual-e5-small'.
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"


def chunk_text(text: str, target_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into chunks of roughly target_size characters, breaking on
    sentence boundaries where possible. Overlap keeps context across chunks.

    For oral tradition content, we prefer slightly larger chunks so a full
    proverb or story beat stays together.
    """
    # Split into sentences (simple heuristic — works across languages well enough)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) < target_size:
            current += " " + sentence if current else sentence
        else:
            if current:
                chunks.append(current.strip())
            # Start new chunk with overlap from previous (last few words)
            if overlap and chunks:
                tail_words = current.split()[-8:]
                current = " ".join(tail_words) + " " + sentence
            else:
                current = sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks


def load_metadata() -> dict:
    """Load metadata.csv and index by filename for quick lookup."""
    if not METADATA_CSV.exists():
        print(f"Warning: {METADATA_CSV} not found. Sources will have minimal metadata.")
        return {}

    df = pd.read_csv(METADATA_CSV)
    # Remove example rows (anything with source_id starting with EXAMPLE_)
    df = df[~df["source_id"].astype(str).str.startswith("EXAMPLE_")]

    metadata_by_filename = {}
    for _, row in df.iterrows():
        # Store the stem (filename without extension) as key for flexible matching
        filename = str(row["filename"])
        stem = Path(filename).stem
        metadata_by_filename[stem] = row.to_dict()

    return metadata_by_filename


def collect_sources(metadata_by_filename: dict) -> list[dict]:
    """
    Walk the transcripts and text directories, matching each file to its
    metadata row. Returns a list of {text, metadata} dicts ready for chunking.
    """
    sources = []

    # Transcripts (from audio)
    for txt_file in TRANSCRIPT_DIR.glob("*.txt"):
        stem = txt_file.stem
        meta = metadata_by_filename.get(stem, {})

        if not meta:
            print(f"  ⚠ No metadata row for {txt_file.name} — add it to metadata.csv for proper citation.")

        sources.append({
            "text": txt_file.read_text(encoding="utf-8"),
            "filename": txt_file.name,
            "source_type": "audio_transcript",
            "metadata": meta,
        })

    # Plain text sources
    for txt_file in TEXT_DIR.glob("*.txt"):
        stem = txt_file.stem
        meta = metadata_by_filename.get(stem, {})

        sources.append({
            "text": txt_file.read_text(encoding="utf-8"),
            "filename": txt_file.name,
            "source_type": "text",
            "metadata": meta,
        })

    return sources


def build_chunk_metadata(source: dict, chunk_index: int) -> dict:
    """
    Build the metadata dict stored alongside each chunk in ChromaDB.
    ChromaDB requires string/number/bool values — no nested dicts or None.
    """
    meta = source.get("metadata", {}) or {}

    def clean(value, default=""):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return str(value)

    return {
        "filename": source["filename"],
        "source_type": source["source_type"],
        "chunk_index": chunk_index,
        "speaker_name": clean(meta.get("speaker_name"), "Unknown"),
        "speaker_role": clean(meta.get("speaker_role")),
        "location": clean(meta.get("location")),
        "date_recorded": clean(meta.get("date_recorded")),
        "language": clean(meta.get("language"), "unknown"),
        "topic": clean(meta.get("topic")),
        "permissions": clean(meta.get("permissions"), "public"),
        "notes": clean(meta.get("notes")),
    }


def main():
    parser = argparse.ArgumentParser(description="Ingest transcripts and text into the vector database.")
    parser.add_argument("--reset", action="store_true", help="Wipe the existing database and rebuild.")
    args = parser.parse_args()

    DB_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading metadata...")
    metadata_by_filename = load_metadata()
    print(f"  {len(metadata_by_filename)} metadata entries loaded.")

    print("Collecting source files...")
    sources = collect_sources(metadata_by_filename)
    print(f"  Found {len(sources)} source file(s).")

    if not sources:
        print("No sources to ingest. Add transcripts or text files and try again.")
        return

    print(f"Connecting to vector DB at {DB_DIR}...")
    client = chromadb.PersistentClient(path=str(DB_DIR))

    if args.reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"  Reset: deleted collection '{COLLECTION_NAME}'.")
        except Exception:
            pass  # Collection didn't exist

    print(f"Loading embedding model '{EMBEDDING_MODEL}' (first run downloads ~2GB)...")
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Track existing IDs so we don't duplicate on re-runs
    existing_ids = set(collection.get()["ids"])
    print(f"  Collection currently holds {len(existing_ids)} chunks.")

    print("\nChunking and ingesting...")
    new_chunks = 0

    for source in sources:
        chunks = chunk_text(source["text"])
        stem = Path(source["filename"]).stem

        ids_batch, docs_batch, metas_batch = [], [], []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{stem}__chunk_{i:04d}"
            if chunk_id in existing_ids:
                continue

            ids_batch.append(chunk_id)
            docs_batch.append(chunk)
            metas_batch.append(build_chunk_metadata(source, i))

        if ids_batch:
            collection.add(ids=ids_batch, documents=docs_batch, metadatas=metas_batch)
            new_chunks += len(ids_batch)
            print(f"  + {source['filename']}: {len(ids_batch)} new chunks")

    print(f"\nDone. Added {new_chunks} new chunks.")
    print(f"Total chunks in database: {collection.count()}")


if __name__ == "__main__":
    main()
