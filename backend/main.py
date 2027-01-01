"""FastAPI application entrypoint and router registration."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.env_loader import load_env_file

# Load local .env before importing/initializing settings that read os.environ.
load_env_file()

from backend.auth import router as auth_router
from backend.db import init_db
from backend.middleware import LenientJSONControlCharMiddleware
from backend.router.ai_router import router as ai_router
from backend.router.comprasor_router import router as compressor_router
from backend.router.file_router import router as file_router
from backend.router.history_router import router as history_router
from backend.services.compressor_service import get_compressor


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize the unified database (auth + documents) and preload compressor."""
    init_db()
    get_compressor()
    yield


app = FastAPI(
    title="Prompt Compandor API",
    description=(
        "Prompt compression, multi-provider AI chat "
        "(OpenAI, Gemini, Claude, Grok/xAI, and Groq), and SQLite-backed JWT authentication."
    ),
    version="0.3.0",
    lifespan=lifespan,
)

_DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def _get_cors_origins() -> list[str]:
    """Read allowed browser origins from CORS_ORIGINS (comma-separated) with local dev defaults."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return list(_DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app.add_middleware(LenientJSONControlCharMiddleware)
# Register CORS outermost so browser preflight OPTIONS requests succeed before body parsing.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)
app.include_router(compressor_router)
app.include_router(ai_router)
app.include_router(file_router)
app.include_router(history_router)
