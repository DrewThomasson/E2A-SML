#!/usr/bin/env python3
"""Command-line interface for SML Book Dialog Extractor."""

import argparse
import os
import signal
import sys
from pathlib import Path

from sml_extractor.core import (
    configure_booknlp_cache,
    check_booknlp_installation,
    convert_ebook_to_txt,
    extract_characters,
    load_booknlp_output,
    run_booknlp,
    run_llm_reader,
)
from sml_extractor.llm_config import llm_api_key_env, llm_device_env, llm_devices, llm_model_auto, llm_models, llm_url_env
from sml_extractor.llm_server import stop_all
from sml_extractor.sml_generator import generate_sml_output, portable_voice_assignments, speaking_characters
from sml_extractor.voice_library import configured_library_root, ensure_voice_library
from sml_extractor.voice_matcher import (
    auto_assign_voices,
    get_voice_display_name,
    scan_custom_voices,
    scan_voices_for,
)


def main()->None:
    version = (Path(__file__).resolve().parent / "VERSION.txt").read_text().strip()
    parser = argparse.ArgumentParser(
        description="SML Book Dialog Extractor - Convert books to SML format for ebook2audiobook",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - process a book in any language with Qwen
  python cli.py input_book.txt

  # English only, faster without a GPU
  python cli.py input_book.txt --reader booknlp

  # With custom output directory
  python cli.py input_book.txt -o output/

  # Process an epub file (requires Calibre)
  python cli.py mybook.epub

  # Use pre-existing BookNLP output
  python cli.py --booknlp-dir existing_output/ --book-id mybook -o sml_output/

  # Launch web GUI instead
  python cli.py --gui
        """,
    )

    parser.add_argument(
        "input_file",
        nargs="?",
        help="Input book file (.txt, .epub, .mobi, .pdf, etc.)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--reader",
        choices=["llm", "booknlp"],
        help="Who reads the book: llm (Qwen, every language) or booknlp (English only). Default: llm, or booknlp with --model or --booknlp-dir",
    )
    parser.add_argument(
        "--llm-model",
        default=llm_model_auto,
        help=f"Model of the llm reader: {', '.join([llm_model_auto, *llm_models])}, a .gguf file, or a model of the server of --llm-url (default: auto)",
    )
    parser.add_argument(
        "--llm-url",
        help=f"OpenAI compatible server to use in place of Qwen on this machine, up to /v1. Its key goes in the environment variable {llm_api_key_env}",
    )
    parser.add_argument(
        "--device",
        choices=llm_devices,
        default="auto",
        help="Where the llm reader runs (default: auto)",
    )
    parser.add_argument(
        "--model",
        choices=["small", "big", "modern"],
        help="BookNLP model size, modern has the speaker model of ModernBookNLP (default: modern)",
    )
    parser.add_argument(
        "--voices-dir",
        help="Path to custom voice files directory",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Voice-library language code, for example fra (default: auto, the language of the book)",
    )
    parser.add_argument(
        "--booknlp-dir",
        help="Use existing BookNLP output directory instead of running BookNLP",
    )
    parser.add_argument(
        "--book-id",
        help="Book ID for loading existing BookNLP output (used with --booknlp-dir)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch web GUI instead of CLI mode",
    )
    parser.add_argument("--version", action="version", version=f"E2A-SML {version}")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for web GUI (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7861,
        help="Port for web GUI (default: 7861)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link",
    )

    args = parser.parse_args()

    # Voice files and BookNLP models live in this tool's own data directory.
    args.library_root = str(configured_library_root())
    if args.output_dir:
        args.output_dir = os.path.expanduser(args.output_dir)
    if args.voices_dir:
        args.voices_dir = os.path.expanduser(args.voices_dir)
    if args.booknlp_dir:
        args.booknlp_dir = os.path.expanduser(args.booknlp_dir)
    if args.input_file:
        args.input_file = os.path.expanduser(args.input_file)
    configure_booknlp_cache(args.library_root)
    # an exit as usual, that also stops the LLM server
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.llm_url:
        os.environ[llm_url_env] = args.llm_url
    if args.device != 'auto':
        os.environ[llm_device_env] = args.device
    if args.reader is None:
        args.reader = 'booknlp' if args.model or args.booknlp_dir else 'llm'
    args.model = args.model or 'modern'
    if args.gui:
        _launch_gui(args)
        return

    if not args.input_file and not args.booknlp_dir:
        parser.error("Either input_file or --booknlp-dir is required (or use --gui)")
    if args.booknlp_dir and args.reader == 'llm':
        parser.error("--booknlp-dir needs --reader booknlp")



    try:
        ensure_voice_library(args.library_root)
    except Exception as exc:
        parser.error(f"Unable to prepare the voice library: {exc}")

    _run_headless(args)


def _run_headless(args:argparse.Namespace)->None:
    """Run in headless/CLI mode."""

    def progress(msg:str, pct:int=0)->None:
        print(f"[{pct:3d}%] {msg}")

    # Check BookNLP installation before starting
    if args.reader == 'booknlp' and not args.booknlp_dir:
        ok, msg = check_booknlp_installation()
        if not ok:
            print(f"Error: {msg}")
            sys.exit(1)
        print("✓ BookNLP installation verified.\n")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Get text file
    if args.booknlp_dir:
        booknlp_dir = os.path.abspath(args.booknlp_dir)
        book_id = args.book_id
        if not book_id:
            # Try to detect book_id from files in the directory
            for f in os.listdir(booknlp_dir):
                if f.endswith(".tokens"):
                    book_id = Path(f).stem
                    break
            if not book_id:
                print("Error: Could not determine book_id. Use --book-id.")
                sys.exit(1)
        progress(f"Loading existing BookNLP output for '{book_id}'...", 50)
    else:
        input_file = os.path.abspath(args.input_file)
        if not os.path.exists(input_file):
            print(f"Error: Input file not found: {input_file}")
            sys.exit(1)

        progress(f"Processing: {input_file}", 0)

        # Convert if needed
        txt_file = convert_ebook_to_txt(input_file, output_dir)
        progress(f"Text file: {txt_file}", 5)

    if args.reader == 'llm':
        try:
            booknlp_data = run_llm_reader(txt_file, args.library_root, args.llm_model, args.device, lambda msg, pct: progress(msg, 5 + pct * 3 // 5))
        except RuntimeError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        book_id = booknlp_data['book_id']
        characters = booknlp_data['characters']
        language = booknlp_data['language']
    else:
        if not args.booknlp_dir:
            booknlp_dir = os.path.join(output_dir, "booknlp")
            result = run_booknlp(txt_file, booknlp_dir, args.model, progress, data_root=args.library_root)
            book_id = result["book_id"]
        language = 'eng'

        # Step 2: Load BookNLP data
        booknlp_data = load_booknlp_output(booknlp_dir, book_id)
        progress("BookNLP data loaded.", 65)

        # Step 3: Extract characters
        characters = speaking_characters(booknlp_data, extract_characters(booknlp_data))
    progress(f"Found {len(characters)} characters.", 70)

    # Print character summary
    print("\n--- Characters Found ---")
    for i, char in enumerate(characters):
        gender = char.get("inferred_gender", "unknown")
        age = char.get("inferred_age_category", "unknown")
        name = char.get("normalized_name", f"Character{i}")
        print(f"  {i + 1}. {name} (gender: {gender}, age: {age})")
    print()

    # Step 4: Auto-assign voices from this tool's voice library
    voice_assignments = {}
    progress("Scanning voice library...", 75)
    if args.language != 'auto':
        language = args.language
    voice_library, fallback_library = scan_voices_for(args.library_root, language)
    custom_voices = (
        scan_custom_voices(args.voices_dir) if args.voices_dir else None
    )
    voice_assignments = auto_assign_voices(
        characters, voice_library, custom_voices, fallback_library
    )
    progress(f"Auto-assigned {len(voice_assignments)} voices.", 80)

    print("--- Voice Assignments ---")
    for name, voice in voice_assignments.items():
        print(f"  {name} -> {get_voice_display_name(voice)}")
    print()

    # Generate SML with voice paths that ebook2audiobook accepts directly.
    if "segments" not in booknlp_data and not booknlp_data.get("tokens") and "book_txt" not in booknlp_data:
        print("Error: No token data or book.txt found in BookNLP output. Cannot generate SML.")
        sys.exit(1)

    e2a_sml_path = os.path.join(output_dir, f"{book_id}.e2a.sml.txt")
    portable_assignments = portable_voice_assignments(voice_assignments, args.library_root)
    generate_sml_output(
        booknlp_data, characters, e2a_sml_path, portable_assignments, use_macros=False
    )
    progress(f"E2A-ready SML written to: {e2a_sml_path}", 92)

    progress("Done!", 100)

    print(f"\nE2A-ready SML: {e2a_sml_path}")
    if voice_assignments:
        print(f"\n  Voice assignments are embedded in the SML output.")
        print(f"  Give {e2a_sml_path} to ebook2audiobook for multi-speaker audiobook generation.")
    else:
        print(f"\n  No voices were matched from {args.library_root}.")
        print(f"  Check that voices/{language or 'eng'}/ contains voice files.")


def _launch_gui(args:argparse.Namespace)->None:
    """Launch the web GUI."""
    try:
        import gradio as gr
        from web_gui import APP_CSS, create_app

        app = create_app()
        try:
            app.launch(
                server_name=args.host,
                server_port=args.port,
                share=args.share,
                css=APP_CSS,
            )
        finally:
            # without it a book that is being read keeps the program open until its end
            stop_all()
    except ImportError as e:
        print(f"Error: Could not launch GUI. Make sure gradio is installed: {e}")
        print("  uv pip install gradio")
        sys.exit(1)


if __name__ == "__main__":
    main()
