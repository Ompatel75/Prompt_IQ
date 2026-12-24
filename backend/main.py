"""FastAPI application entrypoint and router registration."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.auth import init_auth_db, router as auth_router
from backend.router.ai_router import router as ai_router
from backend.router.comprasor_router import router as compressor_router
from backend.services.compressor_service import get_compressor


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize auth SQLite DB and preload the prompt compressor on startup."""
    init_auth_db()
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

app.include_router(auth_router)
app.include_router(compressor_router)
app.include_router(ai_router)
