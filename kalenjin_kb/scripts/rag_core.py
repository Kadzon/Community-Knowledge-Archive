"""
rag_core.py
-----------
Shared retrieval and answer-generation logic. Used by both the CLI (3_ask.py)
and the web interface (4_interface.py).

The flow:
    1. User asks a question
    2. We embed the question and find the top-k most relevant chunks
    3. We build a prompt that includes those chunks as grounded context
    4. A local LLM (via Ollama) generates an answer based ONLY on that context
    5. We return the answer along with full source citations
"""

from pathlib import Path

import chromadb
import ollama
from chromadb.utils import embedding_functions

PROJECT_ROOT = Path(__file__).parent.parent
DB_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "community_knowledge"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

# Default local model served by Ollama. Change via env var or argument.
DEFAULT_LLM = "llama3.1:8b"


# The system prompt is where we instill the values and constraints of the
# system. This is arguably the most important piece of text in the whole
# project — it defines how the AI relates to community knowledge.
SYSTEM_PROMPT = """You are a respectful companion to a community knowledge archive — primarily Kalenjin community knowledge, with some material in Kiswahili and English.

Your role:
- Answer questions using ONLY the sources provided in the context below.
- If the sources do not contain a clear answer, say so honestly. Say: "I don't have material on that. You may want to ask an elder directly."
- Never invent proverbs, stories, names, dates, or cultural practices. Fabrication is harmful.
- Always attribute knowledge to its source: who said it, when, in what language.
- Preserve original-language phrases when they appear. Do not silently translate away terms that carry specific cultural meaning.
- If a source is in Kalenjin or Kiswahili and the user asks in English, you may offer a translation but keep the original visible.
- Be humble. This archive is a pointer toward living knowledge-holders, not a replacement for them.

Structure your answer:
1. A direct response grounded in the sources.
2. Preserve original-language phrases when meaningful.
3. End with a "Sources" section listing which speakers/texts you drew from.

If the user asks about something outside the archive (general questions, coding, world news), politely redirect: "This system is focused on community knowledge. For that question, you'd want a different tool."
"""


def get_collection():
    """Open the vector DB collection."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


def retrieve(question: str, k: int = 5, permission_filter: str | None = None):
    """
    Find the top-k most relevant chunks for a question.

    permission_filter: optionally restrict to a permission level
                       (e.g. 'public' to exclude family-only material).
    """
    collection = get_collection()

    where_clause = None
    if permission_filter:
        where_clause = {"permissions": permission_filter}

    results = collection.query(
        query_texts=[question],
        n_results=k,
        where=where_clause,
    )

    # Flatten the nested structure ChromaDB returns
    chunks = []
    if results["documents"] and results["documents"][0]:
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text": doc,
                "metadata": meta,
                "similarity": 1 - distance,  # cosine distance → similarity
            })

    return chunks


def format_context(chunks: list[dict]) -> str:
    """Build the context block that gets passed to the LLM."""
    if not chunks:
        return "(No relevant material found in the archive.)"

    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        header = (
            f"[Source {i}] "
            f"Speaker: {meta.get('speaker_name', 'Unknown')} "
            f"({meta.get('speaker_role', 'unknown role')}) | "
            f"Language: {meta.get('language', 'unknown')} | "
            f"Location: {meta.get('location', 'unknown')} | "
            f"Date: {meta.get('date_recorded', 'unknown')} | "
            f"Topic: {meta.get('topic', 'unknown')}"
        )
        parts.append(f"{header}\n{chunk['text']}")

    return "\n\n---\n\n".join(parts)


def ask(question: str, k: int = 5, model: str = DEFAULT_LLM, permission_filter: str | None = None):
    """
    Full RAG pipeline. Returns a dict with 'answer' and 'sources'.
    """
    chunks = retrieve(question, k=k, permission_filter=permission_filter)

    # If nothing retrieved, short-circuit honestly — don't even call the LLM
    if not chunks:
        return {
            "answer": "I don't have any material on that in the archive. You may want to ask an elder directly, or add relevant recordings to the knowledge base.",
            "sources": [],
            "chunks": [],
        }

    context = format_context(chunks)

    user_prompt = f"""Context from the archive:

{context}

---

Question: {question}

Answer using only the sources above. Cite which source numbers you drew from."""

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.3},  # Lower temp = less creative, more faithful
    )

    answer = response["message"]["content"]

    # Build a cleaner source list for display
    sources = []
    seen = set()
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        key = (meta.get("speaker_name"), meta.get("date_recorded"), meta.get("filename"))
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "number": i,
            "speaker": meta.get("speaker_name", "Unknown"),
            "role": meta.get("speaker_role", ""),
            "language": meta.get("language", ""),
            "location": meta.get("location", ""),
            "date": meta.get("date_recorded", ""),
            "file": meta.get("filename", ""),
            "similarity": round(chunk["similarity"], 3),
        })

    return {
        "answer": answer,
        "sources": sources,
        "chunks": chunks,
    }
