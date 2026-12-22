# Prompt Compression Engine (LLMLingua-Inspired)

A standalone, token-level prompt compression engine written in Python using PyTorch and Hugging Face Transformers (GPT-2 Small).

> **Disclaimer:** This is an initial experimental implementation inspired by the LLMLingua paper, not a claim of reproducing the full LLMLingua algorithm. It performs token-level importance scoring and selection rather than generative summarization. Leave-one-out and attention-based importance scoring are noted as **future work** and are not implemented here.

## Project Structure

```text
logic/
    prompt_compressor/
        models/
            language_model.py   # Singleton/cached GPT-2 loader & log-prob inference
        tokenizer/
            tokenization.py     # Hugging Face tokenizer wrapper & token counting
        scoring/
            token_protection.py # Protected token & filler-word detection (BPE-aligned)
            token_scorer.py     # Raw surprisal, windowed smoothing & importance scoring
        compression/
            token_selector.py   # Protected-aware selection, filler penalty & subword repair
            sentence_budget.py  # Sentence-level coarse-to-fine budget allocation
            compressor.py       # PromptCompressor orchestration, iterative pass & reconstruction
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

### Basic Usage

```python
from prompt_compressor.compressor import PromptCompressor

compressor = PromptCompressor()
result = compressor.compress(
    text="Your long prompt goes here...",
    compression_ratio=0.5,
)

print(result["compressed_text"])
print(result["original_tokens"], "->", result["compressed_tokens"])
print("Ratio:", result["compression_ratio"])
print("Mode:", result["mode"])
print("Protected kept:", result["protected_token_count"])
print("Iterations run:", result["iterations_run"])
```

### Advanced Parameters

```python
# Compare sentence-aware (default) vs flat global selection
res_sa = compressor.compress(
    text="...",
    compression_ratio=0.5,
    mode="sentence_aware",       # default: allocates per-sentence budgets
)
res_flat = compressor.compress(
    text="...",
    compression_ratio=0.5,
    mode="flat",                 # legacy global token ranking
)

# Toggle windowed/smoothed surprisal scoring (default: True, window_size=3)
res_raw = compressor.compress(
    text="...",
    compression_ratio=0.5,
    use_windowed_scoring=False,  # rank using raw per-token surprisal
)

# Optional iterative refinement pass (default: False)
res_iter = compressor.compress(
    text="...",
    compression_ratio=0.5,
    iterative=True,              # re-tokenize & re-score between progressive passes
    max_iterations=3,            # upper bound on passes (converges early if done)
)
```

### Parameters Reference

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `text` | required | Input prompt string to compress. |
| `compression_ratio` | `0.5` | Target fraction of original tokens to keep, in `(0.0, 1.0]`. |
| `mode` | `"sentence_aware"` | `"sentence_aware"` allocates budgets per sentence; `"flat"` ranks tokens globally. |
| `use_windowed_scoring` | `True` | Smooths each token's raw surprisal over a centered neighbor window before ranking. |
| `window_size` | `3` | Number of tokens in the smoothing window (must be `>= 1`). |
| `iterative` | `False` | Runs progressive compression passes, re-scoring conditional probabilities on the reduced text after each pass. |
| `max_iterations` | `3` | Maximum passes when `iterative=True`. |

### Result Dictionary Keys

- `original_text`, `compressed_text`
- `original_tokens`, `compressed_tokens`
- `compression_ratio` (achieved ratio `compressed_tokens / original_tokens`)
- `target_compression_ratio` (requested ratio)
- `reduction_percentage`
- `processing_time_seconds`
- `mode` (`"sentence_aware"` or `"flat"`)
- `protected_token_count` (number of tokens force-kept in the compressed output)
- `iterations_run` (`1` when non-iterative)

### Run the Example Script

From `logic/`:

```bash
python prompt_compressor/main.py
```

### Run Unit Tests

From `logic/`:

```bash
pytest prompt_compressor/tests -v
```

## How Token Scoring and Selection Work

1. **Tokenization (`tokenizer/tokenization.py`)**
   Input text is converted into GPT-2 BPE token IDs and token strings without adding extra special tokens, establishing the original token count.

2. **Protected Token & Filler Detection (`scoring/token_protection.py`)**
   Because GPT-2 BPE splits identifiers, contractions, numbers, and dates across multiple subwords, detection operates on exact character offsets of the decoded token pieces and maps matches back to a token-aligned boolean mask:
   - **Force-protected tokens** (never dropped regardless of surprisal rank):
     - Negations: `not`, `n't` (and negated contractions), `never`, `no`
     - Numbers, units, percentages, and dates (e.g. `2026-12-22`, `50%`, `250ms`)
     - Named entities / capitalized proper nouns and ALL-CAPS acronyms (lightweight heuristic)
     - Code identifiers: backtick spans, `snake_case`, `camelCase`, `PascalCase`, dotted names, and function calls
     - Essential discourse connectors: `because`, `therefore`, `however`, `but`, `although`, `since`, `unless`
   - **Filler/hedge words** (`very`, `basically`, `just`, `actually`, `really`, `quite`) are flagged and heavily penalized so they are dropped first whenever budget is tight.

3. **Token-Level Surprisal & Windowed Smoothing (`models/language_model.py` & `scoring/token_scorer.py`)**
   GPT-2 Small is loaded once (cached per model/device, auto-detecting CUDA or CPU) and run in `torch.inference_mode()`. For each token $t_i$ ($i \ge 1$), the engine computes surprisal:
   $$S(t_i) = -\log P(t_i \mid t_0, \dots, t_{i-1})$$
   Long prompts exceeding GPT-2's 1024-token context window are scored with an overlapping sliding window. Raw `surprisal` is always preserved on each `TokenScore`. When `use_windowed_scoring=True` (default), each token's score is averaged with a centered window of neighbors (`window_size=3`) before computing `importance_score`, reducing isolated single-token spikes. First token ($t_0$) uses the sequence mean baseline, and pure whitespace/filler tokens are down-weighted.

4. **Sentence-Aware Budget Allocation (`compression/sentence_budget.py`)**
   In **flat** mode, global token ranking can starve an important sentence while leaving noisy fragments in a redundant one. In **sentence-aware** mode (default):
   - Tokens are split into sentences (avoiding false splits inside decimals like `3.14` or dotted names like `os.path`).
   - Each sentence receives a coarse importance score from the mean raw surprisal of its non-filler tokens.
   - High-importance sentences get a larger token budget (compressed less aggressively), while repetitive/low-information sentences get a smaller budget, normalized via water-filling and largest-remainder rounding so the global target token budget is respected.
   - Fine-grained selection (`TokenSelector`) then runs inside each sentence's own budget.

5. **Token Selection & Optional Iterative Pass (`compression/token_selector.py` & `compression/compressor.py`)**
   Protected tokens are force-included first, remaining budget is filled with the highest-priority unprotected tokens (with filler words penalized last), and an orphan-subword repair pass prevents keeping broken BPE tails without dropping protected tokens. When `iterative=True`, compression runs in up to `max_iterations` progressive passes, re-tokenizing and re-scoring the reduced text after each pass so conditional probabilities reflect the remaining context.

6. **Text Reconstruction & Metrics (`compression/compressor.py` & `utils/metrics.py`)**
   Selected token IDs are decoded with `clean_up_tokenization_spaces=False`, stray spacing around punctuation is normalized, and all statistics are computed from the final reconstructed text.

## Future Work

- Leave-one-out and attention-based token importance scoring (not implemented in this version)
- Query-aware compression and dynamic threshold selection
