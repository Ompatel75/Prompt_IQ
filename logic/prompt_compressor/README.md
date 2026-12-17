# Prompt Compression Engine (LLMLingua-Inspired)

A standalone, token-level prompt compression engine written in Python using PyTorch and Hugging Face Transformers (GPT-2 Small).

> **Note:** This is an initial experimental implementation inspired by the LLMLingua paper, not a claim of reproducing the full LLMLingua algorithm. It performs token-level importance scoring and selection rather than generative summarization.

## Project Structure

```text
logic/
    prompt_compressor/
        models/
            language_model.py   # Singleton/cached GPT-2 loader & log-prob inference
        tokenizer/
            tokenization.py     # Hugging Face tokenizer wrapper & token counting
        scoring/
            token_scorer.py     # Token-level surprisal & importance scoring
        compression/
            token_selector.py   # Budget-constrained token selection & structure repair
            compressor.py       # PromptCompressor orchestration & text reconstruction
        utils/
            metrics.py          # Compression statistics & timing
        tests/
            test_compressor.py  # Unit tests
        compressor.py           # Top-level re-export for prompt_compressor.compressor
        main.py                 # Runnable CLI example
        requirements.txt
        README.md
```

## Installation

From the `logic/` directory:

```bash
pip install -r prompt_compressor/requirements.txt
```

## Usage

### Python API

```python
from prompt_compressor.compressor import PromptCompressor

compressor = PromptCompressor()
result = compressor.compress(
    text="Your long prompt goes here...",
    compression_ratio=0.5,
)

print(result["compressed_text"])
print(result["original_tokens"])
print(result["compressed_tokens"])
print(result["compression_ratio"])
```

### Run the Example Script

From `logic/`:

```bash
python prompt_compressor/main.py
```

### Run Unit Tests

From `logic/`:

```bash
pytest prompt_compressor/tests
```

## How Token Scoring and Selection Work

1. **Tokenization (`tokenizer/tokenization.py`)**
   Input text is converted into GPT-2 BPE token IDs and token strings without adding extra special tokens, establishing the original token count.

2. **Token-Level Surprisal Scoring (`models/language_model.py` & `scoring/token_scorer.py`)**
   GPT-2 Small is loaded once (cached per model/device, auto-detecting CUDA or CPU) and run in `torch.inference_mode()`. For each token $t_i$ ($i \ge 1$), the engine computes conditional log-probability $\log P(t_i \mid t_0, \dots, t_{i-1})$ and converts it into surprisal:
   $$S(t_i) = -\log P(t_i \mid t_0, \dots, t_{i-1})$$
   Long prompts exceeding GPT-2's 1024-token context window are scored using an overlapping sliding window.

   Because **less predictable does not automatically mean more semantically important**, raw `surprisal` and `importance_score` are kept separate:
   - The first token ($t_0$) has no prior context, so it receives a neutral baseline importance equal to the sequence mean rather than an artificial zero.
   - Special tokens receive zero importance.
   - Pure whitespace tokens are down-weighted so they do not displace content words.

3. **Token Selection & Structure Preservation (`compression/token_selector.py`)**
   Given a `compression_ratio` in `(0.0, 1.0]`, the selector computes a target token budget (`round(original_tokens * compression_ratio)`), adds gentle structural bonuses for the opening anchor token and sentence-ending punctuation (`.`, `!`, `?`), ranks tokens by priority, and performs an orphan-subword repair pass so mid-word BPE continuations are not kept without their root token. Selected tokens are sorted back into ascending index order.

4. **Text Reconstruction & Metrics (`compression/compressor.py` & `utils/metrics.py`)**
   Selected token IDs are decoded with `clean_up_tokenization_spaces=True`, stray spaces caused by dropped tokens are normalized, and final statistics (`original_tokens`, `compressed_tokens`, `compression_ratio`, `reduction_percentage`, `processing_time_seconds`) are computed from the reconstructed output.
