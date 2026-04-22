"""
1_transcribe.py
---------------
Transcribes every new audio file in sources/audio/ using Whisper.
Saves transcripts as .txt and .json (with timestamps) in sources/transcripts/.

Usage:
    python scripts/1_transcribe.py
    python scripts/1_transcribe.py --model large-v3   # better for Kalenjin
    python scripts/1_transcribe.py --language sw      # force Swahili

Notes on language codes:
    - Whisper does not officially support Kalenjin. For Kalenjin audio, you can
      either leave --language blank (auto-detect, often fails on low-resource
      languages) or use --language sw (Swahili) as a phonetically similar
      fallback. Neither will be accurate; the output still needs human review.
    - For pure Swahili or English recordings, Whisper works well.
"""

import argparse
import json
from pathlib import Path

import whisper

# Paths relative to project root
PROJECT_ROOT = Path(__file__).parent.parent
AUDIO_DIR = PROJECT_ROOT / "sources" / "audio"
TRANSCRIPT_DIR = PROJECT_ROOT / "sources" / "transcripts"

# Audio formats Whisper handles
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".webm"}


def get_audio_files():
    """Find every audio file in the audio directory."""
    return [
        f for f in AUDIO_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
    ]


def is_already_transcribed(audio_path: Path) -> bool:
    """Skip files we've already processed."""
    transcript_path = TRANSCRIPT_DIR / f"{audio_path.stem}.txt"
    return transcript_path.exists()


def transcribe_file(model, audio_path: Path, language: str | None = None):
    """
    Transcribe a single audio file.

    Whisper returns a dict with:
        - 'text': full transcript
        - 'segments': list of timestamped chunks
        - 'language': detected language code
    """
    print(f"  Transcribing {audio_path.name}...")

    options = {}
    if language:
        options["language"] = language

    # verbose=False keeps the output clean
    result = model.transcribe(str(audio_path), verbose=False, **options)

    # Save plain text version (for easy reading and review)
    text_path = TRANSCRIPT_DIR / f"{audio_path.stem}.txt"
    text_path.write_text(result["text"].strip(), encoding="utf-8")

    # Save JSON version with timestamps (useful for later — jumping back to audio)
    json_path = TRANSCRIPT_DIR / f"{audio_path.stem}.json"
    json_data = {
        "source_file": audio_path.name,
        "detected_language": result.get("language"),
        "full_text": result["text"],
        "segments": [
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            }
            for seg in result["segments"]
        ],
    }
    json_path.write_text(json.dumps(json_data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"    ✓ Saved: {text_path.name}")
    print(f"    Detected language: {result.get('language')}")
    print(f"    Length: {len(result['text'])} characters")


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio files with Whisper.")
    parser.add_argument(
        "--model",
        default="medium",
        help="Whisper model size: tiny, base, small, medium, large, large-v3 (default: medium)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="ISO language code to force (e.g. 'sw' for Swahili, 'en' for English). Leave blank for auto-detect.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe files that already have transcripts",
    )
    args = parser.parse_args()

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = get_audio_files()
    if not audio_files:
        print(f"No audio files found in {AUDIO_DIR}")
        print("Drop recordings there (mp3, wav, m4a, etc.) and run this script again.")
        return

    if not args.force:
        audio_files = [f for f in audio_files if not is_already_transcribed(f)]

    if not audio_files:
        print("All audio files already transcribed. Use --force to re-transcribe.")
        return

    print(f"Found {len(audio_files)} file(s) to transcribe.")
    print(f"Loading Whisper model '{args.model}' (first run will download it)...")
    model = whisper.load_model(args.model)
    print("Model ready.\n")

    for audio_path in audio_files:
        try:
            transcribe_file(model, audio_path, args.language)
        except Exception as e:
            print(f"    ✗ Failed on {audio_path.name}: {e}")

    print("\nDone. Review transcripts in sources/transcripts/ before ingesting.")
    print("Transcription is never perfect — correct errors manually, especially for low-resource languages.")


if __name__ == "__main__":
    main()
