# Prompt Compression Engine (LLMLingua)

A standalone, coarse-to-fine prompt compression engine implementing the **LLMLingua** framework ([Jiang et al., 2023 — arXiv:2310.05736v2](https://arxiv.org/abs/2310.05736v2)) in Python using PyTorch and Hugging Face Transformers (GPT-2 Small), enhanced with **atomic whole-word preservation** so characters are never removed from inside words.

## Project Structure

```text
logic/
    prompt_compressor/
        models/
            language_model.py     # Singleton GPT-2 loader, segment Eq.(5) log-probs & PPL
        tokenizer/
            tokenization.py       # Hugging Face tokenizer wrapper & token counting
        scoring/
            token_protection.py   # Protected token & filler-word detection (BPE-aligned)
            token_scorer.py       # Surprisal, PPL, windowed smoothing & segment scoring
        compression/
            word_units.py         # Atomic whole-word grouping over BPE subwords
            budget_controller.py  # LLMLingua Algorithm 1 (Eq. 2, Eq. 3, Eq. 6)
            itpc.py               # LLMLingua Algorithm 2 ITPC (Eq. 4-7, dynamic gamma_j)
            token_selector.py     # Whole-word & threshold selection + filler penalty
            sentence_budget.py    # Sentence-level budget allocator (`sentence_aware` mode)
            compressor.py         # PromptCompressor orchestration & safe reconstruction
        utils/
            metrics.py            # Compression statistics & paper metadata
        tests/
            test_compressor.py    # Unit tests
        compressor.py             # Top-level re-export for prompt_compressor.compressor
        main.py                   # Runnable CLI example
        requirements.txt
        README.md
```

## Installation

From the `logic/` directory:

```bash
pip install -r prompt_compressor/requirements.txt
```

## Usage

### Default LLMLingua Mode (Unstructured or Auto-Detected Structured Prompts)

```python
from prompt_compressor.compressor import PromptCompressor

compressor = PromptCompressor()
result = compressor.compress(
    text="Your long prompt goes here...",
    compression_ratio=0.5,  # paper's tau (fraction of tokens retained)
)

print(result["compressed_text"])
print(result["original_tokens"], "->", result["compressed_tokens"])
print("Ratio (tau):", result["compression_ratio"])
print("Mode:", result["mode"])                      # "llmlingua"
print("Protected kept:", result["protected_token_count"])
print("Details:", result["algorithm_details"])      # Budget Controller + ITPC stats
```

### Structured ICL / CoT Prompts (Exact Algorithm 1 + Algorithm 2)

You can pass `instruction`, `demonstrations`, and `question` explicitly — or use headers like `Instruction:`, `Demonstration 1:`, `Q: ...`, `Question:` for automatic parsing:

```python
result = compressor.compress(
    instruction="Follow the given examples and answer the question.",
    demonstrations=[
        "Q: ... step by step ... The answer is 52.",
        "Q: ... step by step ... The answer is 115.",
    ],
    question="Q: Toula bought 3 dozen donuts at $68 per dozen...",
    compression_ratio=0.5,
    granular_control_k=2.0,  # paper Section 5.1 default
    tau_ins=0.85,            # paper Section 5.1 default
    tau_que=0.90,            # paper Section 5.1 default
    segment_size=100,        # paper Section 5.1 default
)
```

### Alternative Modes & Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `text` | `""` | Input prompt text (or omit when passing explicit components). |
| `compression_ratio` | `0.5` | Target retention rate $\tau \in (0.0, 1.0]$. |
| `mode` | `"llmlingua"` | `"llmlingua"` (Algorithm 1 + 2), `"sentence_aware"`, or `"flat"`. |
| `use_windowed_scoring` | `True` | Smooths raw surprisal over a centered neighbor window before ranking. |
| `window_size` | `3` | Size of the smoothing window (`>= 1`). |
| `iterative` | `False` | Extra progressive re-scoring refinement passes. |
| `max_iterations` | `3` | Maximum passes when `iterative=True`. |
| `granular_control_k` | `2.0` | Paper Budget Controller coefficient $k$. |
| `tau_ins` | `0.85` | Default instruction retention rate $\tau_{\text{ins}}$. |
| `tau_que` | `0.90` | Default question retention rate $\tau_{\text{que}}$. |
| `segment_size` | `100` | ITPC segment size (snapped to whole-word boundaries). |

## How It Matches the LLMLingua Paper (+ Whole-Word Integrity Fix)

1. **Algorithm 1 — Budget Controller (`compression/budget_controller.py`)**
   - Splits prompt into $x = (x^{\text{ins}}, x^{\text{dems}}, x^{\text{que}})$ (explicit or auto-parsed).
   - Derives the demonstration compression rate using **Equation (2)**:
     $$\tau_{\text{dems}} = \frac{\tau L - (\tau_{\text{ins}} L_{\text{ins}} + \tau_{\text{que}} L_{\text{que}})}{L_{\text{dems}}}$$
   - Scores each demonstration's perplexity via GPT-2 Small, ranks in descending PPL order, and selects demonstrations up to $k \cdot \tau_{\text{dems}} L_{\text{dems}}$.
   - Reallocates remaining budget to instruction and question via **Equation (3)**:
     $$\Delta\tau = \frac{k \cdot \tau_{\text{dems}} L_{\text{dems}} - \tilde{L}_{\mathcal{D}}}{L_{\text{ins}} + L_{\text{que}}}$$
   - Assigns effective ITPC rates per component (**Equation (6)**), reconciled so the final token count closely tracks $\tau L$.

2. **Algorithm 2 — Iterative Token-level Prompt Compression (`compression/itpc.py`)**
   - Partitions $x'$ into segments $\mathcal{S} = \{s_1, \dots, s_m\}$ (`segment_size=100`, snapped to whole-word boundaries).
   - Estimates each segment's conditional probabilities conditioned on the **already-compressed prefix** $\tilde{s}_{<j}$ (**Equation (5)**):
     $$p(s_{j,i} \mid s_{j,<i}, \tilde{s}_{<j})$$
   - Calculates a dynamic perplexity threshold $\gamma_j$ per segment from its PPL distribution and target rate $\tau_{s_j}$, retaining units satisfying $\text{PPL}(u) > \gamma_j$ (**Equation (7)**).

3. **Atomic Whole-Word Preservation (`compression/word_units.py`)**
   - Standard BPE subword dropping can truncate words mid-word (e.g. `microservice` $\to$ `micro`, `backpropagation` $\to$ `backprop`, `highlighter` $\to$ `highl`, `I/O` $\to$ `I`).
   - All subword tokens belonging to the same word, contraction, hyphenated compound, slash acronym (`I/O`, `CI/CD`), code identifier, currency/unit value (`$10`, `50%`), or backtick span are grouped into an atomic `WordUnit` that is either **kept whole or dropped whole**.
   - Protected tokens (negations, numbers/units/dates, proper nouns/acronyms, code identifiers, discourse connectors) are force-kept, and filler words (`very`, `basically`, `just`, `actually`, `really`, `quite`) are dropped first.
   - Safe reconstruction inserts a space whenever a dropped newline/whitespace token would otherwise glue two adjacent words together (preventing `students?The`).

## Run Example & Tests

From `logic/`:

```bash
python prompt_compressor/main.py
pytest prompt_compressor/tests -v
```

> **Note:** Distribution alignment (Section 4.3 of the paper — instruction-tuning the small LM on target LLM outputs such as Alpaca) is not run locally because this engine uses off-the-shelf pre-trained GPT-2 Small with zero training. Leave-one-out and attention-based scoring are also noted as future work.
