"""Command-line interface for the LLMLingua-2 Prompt Compression Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from prompt_compressor.engine import (
    DEFAULT_RATE,
    MAX_RATE,
    MIN_RATE,
    PromptCompressionEngine,
)
from prompt_compressor.metrics import format_metrics_report
from prompt_compressor.model_loader import (
    DEFAULT_MODEL_NAME,
    CudaOOMError,
    ModelLoadError,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the prompt compressor CLI."""
    parser = argparse.ArgumentParser(
        prog="prompt-compressor",
        description=(
            "Compress long LLM prompts using Microsoft's LLMLingua-2 "
            "BERT-based token-classification model."
        ),
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input",
        type=str,
        help="Path to a .txt file containing the prompt to compress.",
    )
    input_group.add_argument(
        "--text",
        type=str,
        help="Direct prompt text to compress.",
    )

    parser.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_RATE,
        help=f"Target token retention rate between {MIN_RATE} and {MAX_RATE} (default: {DEFAULT_RATE}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Execution device: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face LLMLingua-2 model name (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save the compressed prompt text.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output structured JSON results instead of readable text.",
    )
    parser.add_argument(
        "--preserve-code",
        action="store_true",
        help="Preserve fenced Markdown code blocks and inline code exactly.",
    )
    parser.add_argument(
        "--protect",
        action="append",
        default=[],
        help="Additional exact phrase, identifier, or technical term to preserve (repeatable).",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint. Returns exit code 0 on success, non-zero on error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        engine = PromptCompressionEngine(
            model_name=args.model,
            device=args.device,
        )

        common_kwargs = {
            "rate": args.rate,
            "preserve_code": bool(args.preserve_code),
            "preserve_urls": True,
            "protected_phrases": args.protect or None,
        }

        if args.input is not None:
            result = engine.compress_file(args.input, **common_kwargs)
        else:
            result = engine.compress(args.text, **common_kwargs)

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(result.compressed_prompt, encoding="utf-8")

        if args.output_json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            print("=" * 72)
            print(f"Model  : {result.model_name}")
            print(f"Device : {result.device}")
            if result.note:
                print(f"Note   : {result.note}")
            print("=" * 72)
            print("ORIGINAL PROMPT:")
            print("-" * 72)
            print(result.original_prompt)
            print("-" * 72)
            print("COMPRESSED PROMPT:")
            print("-" * 72)
            print(result.compressed_prompt)
            print("-" * 72)
            print(format_metrics_report(result.metrics))
            if result.preserved_items_count:
                print(f"Preserved items      : {result.preserved_items_count}")
            if args.output:
                print(f"Saved output to      : {args.output}")
            print("=" * 72)
        return 0

    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (CudaOOMError, ModelLoadError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
