"""
4_interface.py
--------------
A simple web interface for the community knowledge archive.
Runs locally — opens at http://localhost:7860.

Usage:
    python scripts/4_interface.py
    python scripts/4_interface.py --model qwen2.5:7b
    python scripts/4_interface.py --share    # creates a temporary public URL
                                              (careful with community data!)
"""

import argparse

import gradio as gr

from rag_core import ask, DEFAULT_LLM


def respond(message: str, history: list, permission_filter: str, k: int, model: str):
    """
    Gradio chat callback.
    `history` is provided by Gradio but we don't feed it back to the LLM yet —
    each question is answered fresh against the archive. Adding conversation
    memory is a later iteration (see LlamaIndex or LangGraph).
    """
    if not message.strip():
        return "Please ask a question."

    permission = permission_filter if permission_filter != "all" else None

    try:
        result = ask(message, k=k, model=model, permission_filter=permission)
    except Exception as e:
        return f"Error: {e}\n\nIs Ollama running? Try: `ollama serve` in another terminal."

    # Build a clean markdown response
    answer_md = result["answer"]

    if result["sources"]:
        answer_md += "\n\n---\n\n**Sources consulted:**\n"
        for s in result["sources"]:
            answer_md += (
                f"- **[{s['number']}]** {s['speaker']}"
                f"{' (' + s['role'] + ')' if s['role'] else ''}"
                f" — *{s['language']}*"
                f"{', ' + s['location'] if s['location'] else ''}"
                f"{', ' + s['date'] if s['date'] else ''}"
                f"  \n  `{s['file']}`"
                "\n"
            )

    return answer_md


def build_interface(model: str):
    with gr.Blocks(title="Community Knowledge Archive", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # Community Knowledge Archive
            A companion to community knowledge. Answers are grounded in recorded sources —
            elders, family members, field notes. This tool does not replace speaking with
            knowledge-holders directly.

            *Every answer cites its sources. If nothing is found, the system will say so
            rather than guess.*
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.ChatInterface(
                    fn=lambda msg, hist, perm, k: respond(msg, hist, perm, k, model),
                    additional_inputs=[
                        gr.Radio(
                            choices=["all", "public", "family-only"],
                            value="all",
                            label="Permission filter",
                            info="Restrict which sources can be drawn from.",
                        ),
                        gr.Slider(
                            minimum=1, maximum=15, value=5, step=1,
                            label="Sources per answer",
                            info="More sources = broader but possibly less focused answers.",
                        ),
                    ],
                    examples=[
                        ["What proverbs are in the archive?"],
                        ["Tell me about kinship terms."],
                        ["What did elders say about planting seasons?"],
                    ],
                    type="messages",
                )

            with gr.Column(scale=1):
                gr.Markdown(
                    f"""
                    ### Model
                    `{model}`

                    ### Principles
                    - **Grounded answers only.** No invented proverbs or stories.
                    - **Original language preserved** where meaningful.
                    - **Sources always cited.**
                    - **Local & private.** All data stays on this machine.

                    ### When answers fall short
                    The archive is small and growing. If something is missing,
                    it probably means no one has recorded it yet. Consider
                    going into the field to collect that knowledge.
                    """
                )

    return app


def main():
    parser = argparse.ArgumentParser(description="Launch the community knowledge archive web interface.")
    parser.add_argument("--model", default=DEFAULT_LLM, help=f"Ollama model (default: {DEFAULT_LLM})")
    parser.add_argument("--share", action="store_true",
                        help="Create a temporary public URL. WARNING: exposes your local archive to the internet.")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on (default: 7860)")
    args = parser.parse_args()

    if args.share:
        print("⚠  --share will expose this interface publicly. Community data may be accessible.")
        confirm = input("   Continue? (type 'yes' to confirm): ")
        if confirm.strip().lower() != "yes":
            print("Aborted.")
            return

    app = build_interface(args.model)
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
