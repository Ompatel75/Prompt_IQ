"""Runnable example demonstrating the Prompt Compression Engine."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly via `python prompt_compressor/main.py` from `logic/`
# or `python main.py` from `logic/prompt_compressor/`.
_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

from prompt_compressor.compressor import PromptCompressor


def main() -> None:
    sample_prompt = (
        "You are an expert distributed systems engineer helping a backend team "
        "diagnose intermittent latency spikes in a high-throughput Python microservice. "
        "Please carefully review the connection pooling configuration, explain why "
        "blocking I/O inside an async event loop causes tail latency degradation, "
        "and provide concrete, production-ready recommendations for observability, "
        "timeouts, retries with exponential backoff, and circuit breaking."
    )

    compressor = PromptCompressor()
    print(f"Using model: {compressor.model_name} on device: {compressor.device}\n")

    for ratio in (0.7, 0.5, 0.3):
        result = compressor.compress(text=sample_prompt, compression_ratio=ratio)
        print("=" * 72)
        print(f"Target Compression Ratio : {result['target_compression_ratio']}")
        print(f"Achieved Ratio           : {result['compression_ratio']}")
        print(
            f"Tokens                   : {result['original_tokens']} -> "
            f"{result['compressed_tokens']} "
            f"({result['reduction_percentage']}% reduced)"
        )
        print(f"Processing Time          : {result['processing_time_seconds']}s")
        print("-" * 72)
        print("Original Text:")
        print(result["original_text"])
        print("-" * 72)
        print("Compressed Text:")
        print(result["compressed_text"])
        print()


if __name__ == "__main__":
    main()
