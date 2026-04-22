"""
3_ask.py
--------
Simple command-line interface for testing the Q&A system.
Useful for quick iteration before launching the web interface.

Usage:
    python scripts/3_ask.py "What proverbs did Elder Kiprop share?"
    python scripts/3_ask.py                  # interactive mode
    python scripts/3_ask.py --k 8            # retrieve more chunks
    python scripts/3_ask.py --model qwen2.5:7b
"""

import argparse
import sys

from rag_core import ask, DEFAULT_LLM


def print_result(result: dict):
    """Pretty-print an answer and its sources."""
    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result["answer"])

    if result["sources"]:
        print("\n" + "=" * 70)
        print("SOURCES")
        print("=" * 70)
        for s in result["sources"]:
            print(f"  [{s['number']}] {s['speaker']} ({s['role']}) — "
                  f"{s['language']} | {s['location']} | {s['date']}")
            print(f"      File: {s['file']}  (relevance: {s['similarity']})")
    print()


def main():
    parser = argparse.ArgumentParser(description="Ask the community knowledge archive a question.")
    parser.add_argument("question", nargs="?", help="Question (leave blank for interactive mode)")
    parser.add_argument("--k", type=int, default=5, help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--model", default=DEFAULT_LLM, help=f"Ollama model (default: {DEFAULT_LLM})")
    parser.add_argument("--permission", default=None,
                        help="Filter by permission level (e.g. 'public')")
    args = parser.parse_args()

    if args.question:
        result = ask(args.question, k=args.k, model=args.model, permission_filter=args.permission)
        print_result(result)
    else:
        print("Interactive mode. Type a question and press Enter. Type 'quit' to exit.\n")
        while True:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break
            if not question:
                continue
            if question.lower() in {"quit", "exit", "q"}:
                print("Goodbye.")
                break
            try:
                result = ask(question, k=args.k, model=args.model, permission_filter=args.permission)
                print_result(result)
            except Exception as e:
                print(f"Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
