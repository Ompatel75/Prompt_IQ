"""Component tests for POST /files/compress using logic/pdf_handler."""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock, patch

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent.parent / "logic")
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from backend.auth.config import reset_auth_settings_cache
from backend.auth.database import init_auth_db
from backend.main import app
from pdf_handler.compressor import SegmentCompressor


class _StubLLMLingua:
    def compress_prompt(
        self,
        prompt: str,
        rate: float = 0.5,
        force_tokens: List[str] | None = None,
    ) -> dict[str, Any]:
        words = prompt.split()
        keep = max(1, round(len(words) * rate))
        return {"compressed_prompt": " ".join(words[:keep])}


def _make_png_bytes(color: tuple[int, int, int] = (25, 130, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "file_upload_auth.db"
    stub_comp = SegmentCompressor(compressor=_StubLLMLingua(), device="cpu")
    mock_text_comp = MagicMock()
    mock_text_comp.model_name = "mock"
    mock_text_comp.device = "cpu"

    env_override = {
        "JWT_SECRET_KEY": "file-upload-test-secret-key-at-least-32-chars-012345",
        "AUTH_DB_PATH": str(db_path),
        "BCRYPT_ROUNDS": "10",
    }
    with patch.dict(os.environ, env_override, clear=False), \
         patch("backend.main.get_compressor", return_value=mock_text_comp), \
         patch("backend.services.file_service.get_segment_compressor", return_value=stub_comp):
        reset_auth_settings_cache()
        init_auth_db(db_path)
        with TestClient(app) as tc:
            yield tc
        reset_auth_settings_cache()


def test_upload_pdf_preserves_code_and_returns_raw_image_base64(client: TestClient) -> None:
    prose = (
        "Distributed backend engineering teams rely on careful observability, tracing, "
        "structured logging, and latency histograms to diagnose unexpected p99 latency "
        "spikes across Kubernetes availability zones during peak traffic windows."
    )
    code_body = "def add(a: int, b: int) -> int:\n    return a + b"
    png_bytes = _make_png_bytes()

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 540, 260), f"{prose}\n\n```python\n{code_body}\n```")
    page.insert_image(fitz.Rect(50, 280, 140, 360), stream=png_bytes)
    pdf_bytes = pdf.tobytes()
    pdf.close()

    res = client.post(
        "/files/compress",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
        data={"compress_rate": "0.5"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["filename"] == "report.pdf"
    assert body["compressed_tokens"] < body["original_tokens"]
    assert body["untouched_code_segments"] == 1
    assert body["untouched_image_segments"] == 1
    assert body["code_blocks"][0]["content"] == code_body
    assert f"```python\n{code_body}\n```" in body["compressed_text"]
    assert len(body["images"]) == 1
    assert body["images"][0]["size_bytes"] > 0
    assert base64.b64decode(body["images"][0]["data_base64"])


def test_upload_markdown_and_pptx(client: TestClient, tmp_path: Path) -> None:
    md_content = (
        "This markdown paragraph introduces the helper function with enough prose "
        "words so that LLMLingua compression actively shortens the explanation.\n\n"
        "```js\n"
        "const greet = (name) => `Hello ${name}`;\n"
        "```\n\n"
        "![Missing Chart](missing_chart.png)\n"
    ).encode("utf-8")

    r_md = client.post(
        "/files/compress",
        files={"file": ("guide.md", md_content, "text/markdown")},
        data={"compress_rate": "0.5"},
    )
    assert r_md.status_code == 200, r_md.text
    md_body = r_md.json()
    assert md_body["untouched_code_segments"] == 1
    assert md_body["untouched_image_segments"] == 1
    assert md_body["images"][0]["resolved"] is False
    assert md_body["images"][0]["placeholder"] == "![Missing Chart](missing_chart.png)"

    img_file = tmp_path / "slide.png"
    img_bytes = _make_png_bytes((200, 80, 40))
    img_file.write_bytes(img_bytes)
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(8), Inches(2))
    tb.text_frame.text = (
        "PowerPoint slide explaining how connection pooling and exponential backoff "
        "stabilize tail latency across distributed backend services under load."
    )
    slide.shapes.add_picture(str(img_file), Inches(0.5), Inches(3), width=Inches(1.5))
    pptx_buf = io.BytesIO()
    prs.save(pptx_buf)

    r_pptx = client.post(
        "/files/compress",
        files={"file": ("deck.pptx", pptx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.presentationml.presentation")},
        data={"compress_rate": "0.5"},
    )
    assert r_pptx.status_code == 200, r_pptx.text
    pptx_body = r_pptx.json()
    assert pptx_body["untouched_image_segments"] == 1
    assert base64.b64decode(pptx_body["images"][0]["data_base64"]) == img_bytes


def test_upload_validation_errors(client: TestClient) -> None:
    # Unsupported extension
    r_ext = client.post(
        "/files/compress",
        files={"file": ("notes.docx", b"binary", "application/octet-stream")},
    )
    assert r_ext.status_code == 400
    assert "Unsupported file extension" in r_ext.json()["detail"]

    # Empty file
    r_empty = client.post(
        "/files/compress",
        files={"file": ("empty.md", b"", "text/markdown")},
    )
    assert r_empty.status_code == 400
    assert "empty" in r_empty.json()["detail"].lower()

    # Invalid compress_rate
    r_rate = client.post(
        "/files/compress",
        files={"file": ("doc.md", b"Some prose text here.", "text/markdown")},
        data={"compress_rate": "0.99"},
    )
    assert r_rate.status_code == 422
