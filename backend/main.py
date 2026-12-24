"""FastAPI application entrypoint and router registration."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.router.ai_router import router as ai_router
from backend.router.comprasor_router import router as compressor_router
from backend.services.compressor_service import get_compressor


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload the prompt compressor once when the FastAPI server starts."""
    get_compressor()
    yield


app = FastAPI(
    title="Prompt Compandor API",
    description=(
        "Prompt compression and multi-provider AI chat API "
        "(OpenAI, Gemini, Claude, Grok/xAI, and Groq)."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(compressor_router)
app.include_router(ai_router)
