# Community Knowledge Archive — starting with Kalenjin

A local, community-controlled system for recording, preserving, and conversing with indigenous knowledge. Designed to run entirely on your own machine — no data leaves your laptop unless you choose.

## Why this exists

Modern AI systems are trained on a narrow slice of human intelligence — mostly text from the internet, mostly in dominant languages, mostly shaped by Western, rational, and individualistic ways of knowing. They are impressive at some things and absent from many others.

What they do not hold:

- **Ancestral intelligence** — knowledge carried through lineage, story, ceremony, and the body across generations.
- **Cultural intelligence** — the tacit understanding of how a specific people move through the world: kinship, humour, silence, reciprocity, protocol.
- **Land-based intelligence** — deep, reciprocal knowledge of a specific landscape, its plants, seasons, and beings.
- **Embodied and relational ways of knowing** — what is learned by doing, by being in relationship, by paying attention over a lifetime.

These intelligences live in communities, in elders, in languages that AI has barely encountered. They are at risk — not because they are fragile, but because the conditions for transmitting them are being disrupted. Young people move to cities. Languages lose speakers. Elders pass on before their knowledge is carried forward.

This project is a small attempt to build a different kind of AI tool — one that does not claim to replace these ways of knowing, but sits alongside them as a humble companion. It preserves original voices, cites every source, refuses to invent, and keeps the community in control of its own knowledge.

## What this is and isn't

**This is:** a pipeline for recording community knowledge, transcribing it, organising it with rich metadata (who, when, where, in what language, under what permissions), and making it searchable through conversation — always with citations back to the original source.

**This is not:** a replacement for elders, an attempt to encode sacred knowledge into model weights, or a tool for extracting cultural material for commercial use. Some knowledge belongs in relationship, not in a database.

## Starting with Kalenjin, open to many

The first build is focused on Kalenjin communities in Kenya — Nandi, Kipsigis, Tugen, Keiyo, Marakwet, Pokot, Sabaot, and related peoples. But the architecture is language-agnostic. The same pipeline can hold Yoruba proverbs, Quechua plant knowledge, Sámi reindeer practices, Māori whakapapa, or any community's knowledge — each on its own terms, with its own protocols, under its own control.

**This project is open to collaborators.** If you are:

- A young person reconnecting to your language or culture,
- A community member wanting to preserve knowledge for coming generations,
- A developer, linguist, or researcher interested in indigenous data sovereignty,
- An elder or knowledge-holder curious about what this could become,

you are warmly invited. Fork this repository, adapt it for your community, or get in touch about building together. The goal is not a single product but a family of community-owned archives that learn from one another while staying rooted in place.

Work in dialogue with frameworks that take this seriously: the [CARE Principles for Indigenous Data Governance](https://www.gida-global.org/care), [Local Contexts](https://localcontexts.org/) labels, the work of [Te Hiku Media](https://tehiku.nz/) with te reo Māori, [Masakhane](https://www.masakhane.io/) for African languages, and [Indigenous AI](https://www.indigenous-ai.net/).

## What this does technically

1. **Transcribes** audio recordings of elders/community members (Whisper)
2. **Stores** transcripts + metadata in a local vector database (ChromaDB)
3. **Retrieves** relevant passages when a question is asked
4. **Generates** answers grounded in retrieved material (local LLM via Ollama)
5. **Cites** every source — who said it, when, in what language

## Project structure

```
kalenjin_kb/
├── sources/
│   ├── audio/         # Drop audio recordings here (.mp3, .wav, .m4a)
│   ├── transcripts/   # Auto-generated transcripts live here
│   └── text/          # Any written sources (proverbs, notes, references)
├── data/              # Vector database lives here
├── config/
│   └── metadata.csv   # Track every source: who, when, language, permissions
├── scripts/
│   ├── 1_transcribe.py    # Audio → transcripts
│   ├── 2_ingest.py        # Transcripts + text → vector DB
│   ├── 3_ask.py           # Command-line Q&A
│   └── 4_interface.py     # Gradio web interface
└── requirements.txt
```

## Setup (one-time)

1. Install Python 3.10+ if you haven't
2. Install Ollama from https://ollama.com and pull a model:
   ```
   ollama pull llama3.1:8b
   ```
3. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

## Workflow

When you return from the field with recordings:

1. Copy audio files into `sources/audio/` with descriptive names like:
   `2026-04-15_elder-kiprop_proverbs_nandi.m4a`
2. Add a row to `config/metadata.csv` for each file
3. Run `python scripts/1_transcribe.py` — transcribes all new audio
4. Run `python scripts/2_ingest.py` — adds everything to the vector DB
5. Run `python scripts/4_interface.py` — launches the chat interface

## Principles

- **Originals are sacred.** Every answer cites its source. Transcripts always keep original language.
- **Refusal is a feature.** If nothing relevant is found, the system says so rather than inventing. There is no shame in "ask an elder."
- **Community sovereignty.** All data lives locally. Nothing is uploaded anywhere unless you decide. The community owns its knowledge and any tools built on it.
- **Consent is ongoing.** Anyone who contributes can withdraw, restrict, or amend their contribution at any time. See `config/consent_template.md`.
- **Slow is fine.** This system rewards careful curation over scale. One good recording with full context beats a thousand scraped pages.
- **The tool points beyond itself.** The archive is a companion to living knowledge-holders, not a substitute. Every use should gently return people to the people.

## Get involved

This is early-stage and wants collaborators more than users. If any of this resonates — whether you want to adapt it for your own community's language, contribute code, think through the ethics, or simply share what you're learning — reach out. The hope is to build a small, slow, honest community of people doing this work together, in conversation across languages and places.