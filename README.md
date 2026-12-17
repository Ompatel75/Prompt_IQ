# Prompt Compandor

A **token-level prompt compression engine** inspired by the [LLMLingua](https://arxiv.org/abs/2310.05736) research paper, paired with a **FastAPI backend** that compresses long prompts locally using **GPT-2 Small** before forwarding them to an AI provider (OpenAI-compatible APIs or Google Gemini).

> **Note:** This is an experimental token-selection engine—not an LLM-based text summarizer. It estimates token predictability locally with GPT-2 Small and selectively drops low-information tokens while preserving original token order and sentence structure.

---

## Why Prompt Compandor?

Long prompts increase LLM latency and token costs. Prompt Compandor reduces prompt length **before** calling an external LLM:
1. **Local Token Scoring:** Uses GPT-2 Small (`gpt2`) on CPU or CUDA to compute token-level surprisal:
   $$S(t_i) = -\log P(t_i \mid t_0, \dots, t_{i-1})$$
2. **Structure-Aware Selection:** Ranks tokens by importance within a configurable `compression_ratio` (e.g., `0.5` = ~50% of tokens), protects the opening anchor token and sentence-ending punctuation, and repairs orphan BPE subwords so words aren't broken mid-token.
3. **Optional AI Forwarding:** Send the compressed prompt directly to OpenAI, any OpenAI-compatible endpoint (Groq, OpenRouter, Ollama), or Google Gemini—or do compression + generation in a single API call.

---

## Project Architecture

```text
Project/
├── backend/                          # FastAPI service layer
│   ├── main.py                       # FastAPI app, lifespan model preload & router registration
│   ├── router/
│   │   ├── comprasor_router.py       # /, /health, /compress endpoints
│   │   └── ai_router.py              # /ai/generate, /ai/compress-and-generate endpoints
│   ├── schema/
│   │   ├── compressor_schema.py      # Pydantic schemas for compression
│   │   └── ai_schema.py              # Pydantic schemas for AI generation
│   └── services/
│       ├── compressor_service.py     # Singleton PromptCompressor loader
│       └── ai_service.py             # HTTP client for OpenAI-compatible & Gemini APIs
├── logic/
│   └── prompt_compressor/            # Standalone Python compression engine
│       ├── models/language_model.py  # Cached GPT-2 loader & sliding-window log-probs
│       ├── tokenizer/tokenization.py # Hugging Face GPT-2 tokenizer wrapper
│       ├── scoring/token_scorer.py   # Token-level surprisal & importance scoring
│       ├── compression/
│       │   ├── token_selector.py     # Budget selection & orphan-subword repair
│       │   └── compressor.py         # PromptCompressor orchestration & reconstruction
│       ├── utils/metrics.py          # Token counts, ratio, reduction %, timing
│       ├── tests/test_compressor.py  # Unit test suite
│       ├── main.py                   # CLI demo script
│       ├── requirements.txt
│       └── README.md                 # Engine-specific documentation
├── .env.example                      # Environment variable template
├── .env                              # Local secrets (ignored by git)
└── .gitignore
```

---

## Getting Started

### 1. Create and activate the virtual environment
From the project root (`Project/`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r logic\prompt_compressor\requirements.txt
pip install fastapi uvicorn
```

### 3. Configure environment variables (optional, for AI forwarding)
Copy `.env.example` to `.env` and add your API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## Usage

### Option A: Standalone Python Engine

```python
import sys
sys.path.insert(0, "logic")

from prompt_compressor.compressor import PromptCompressor

compressor = PromptCompressor()
result = compressor.compress(
    text="Your long prompt goes here...",
    compression_ratio=0.5,
)

print(result["compressed_text"])
print(result["original_tokens"], "->", result["compressed_tokens"])
print("Ratio:", result["compression_ratio"])
```

Or run the built-in CLI example:

```powershell
python logic\prompt_compressor\main.py
```

### Option B: FastAPI Backend Server

Start the API server (preloads GPT-2 Small once at startup):

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --env-file .env --host 127.0.0.1 --port 8000
```

Interactive Swagger docs are available at **http://127.0.0.1:8000/docs**.

#### Available Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API status and navigation links |
| `GET` | `/health` | Active model (`gpt2`) and compute device (`cpu` / `cuda`) |
| `POST` | `/compress` | Compress a prompt and return `compressed_text` + token stats |
| `POST` | `/ai/generate` | Send a prompt (e.g., compressed text) to OpenAI or Gemini |
| `POST` | `/ai/compress-and-generate` | Compress a prompt and forward it to an AI provider in one call |

#### Example Request (`POST /compress`)

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/compress" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"text": "Please carefully explain how distributed caching improves microservice latency and throughput.", "compression_ratio": 0.5}'
```

#### Example Request (`POST /ai/compress-and-generate`)

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ai/compress-and-generate" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"text": "Your long prompt goes here...", "compression_ratio": 0.5, "provider": "openai"}'
```

---

## Running Tests

```powershell
pytest logic\prompt_compressor\tests -v
```

The test suite covers short/long paragraphs, repeated text, technical/programming prompts, `0.3` / `0.5` / `0.7` compression ratios, empty and very short inputs, token order preservation, invalid input handling, and singleton model caching.
