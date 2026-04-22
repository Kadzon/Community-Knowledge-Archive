"""
inspect_db.py
-------------
Quick diagnostic tool to see what's in the vector database.
Useful when debugging or showing community members what's been archived.

Usage:
    python scripts/inspect_db.py
    python scripts/inspect_db.py --speaker "Elder Kiprop"
    python scripts/inspect_db.py --language kalenjin-nandi
"""

import argparse
from collections import Counter
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

PROJECT_ROOT = Path(__file__).parent.parent
DB_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "community_knowledge"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"


def main():
    parser = argparse.ArgumentParser(description="Inspect the knowledge archive.")
    parser.add_argument("--speaker", help="Filter by speaker name")
    parser.add_argument("--language", help="Filter by language")
    parser.add_argument("--topic", help="Filter by topic")
    parser.add_argument("--show", type=int, default=0, help="Show N full chunks")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(DB_DIR))
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)

    where = {}
    if args.speaker:
        where["speaker_name"] = args.speaker
    if args.language:
        where["language"] = args.language
    if args.topic:
        where["topic"] = args.topic

    results = collection.get(where=where if where else None)
    total = len(results["ids"])

    print(f"\n📚 Archive summary")
    print(f"   Total chunks (after filter): {total}")
    print(f"   (Total in database: {collection.count()})\n")

    if not total:
        print("No chunks matched your filter.")
        return

    # Breakdown by speaker, language, topic
    metas = results["metadatas"]

    print("By speaker:")
    for speaker, count in Counter(m.get("speaker_name", "Unknown") for m in metas).most_common():
        print(f"   {speaker}: {count}")

    print("\nBy language:")
    for lang, count in Counter(m.get("language", "unknown") for m in metas).most_common():
        print(f"   {lang}: {count}")

    print("\nBy topic:")
    for topic, count in Counter(m.get("topic", "unknown") for m in metas).most_common():
        print(f"   {topic}: {count}")

    print("\nBy permissions:")
    for perm, count in Counter(m.get("permissions", "public") for m in metas).most_common():
        print(f"   {perm}: {count}")

    if args.show:
        print(f"\n--- First {args.show} chunk(s) ---")
        for i in range(min(args.show, total)):
            meta = metas[i]
            print(f"\n[{i+1}] {meta.get('speaker_name')} ({meta.get('language')}) — {meta.get('topic')}")
            print(f"    {results['documents'][i][:300]}...")


if __name__ == "__main__":
    main()
