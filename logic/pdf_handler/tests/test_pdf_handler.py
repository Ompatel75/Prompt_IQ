"""Unit and REAL integration tests for logic.pdf_handler (no mocking of PyMuPDF/PPTX/LLMLingua-2 in integration tests)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, List

import fitz
import pytest
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from logic.pdf_handler import ProcessedDocument, Segment, SegmentType, process_file
from logic.pdf_handler.code_detector import split_text_into_segments
from logic.pdf_handler.compressor import SegmentCompressor
from logic.pdf_handler.extractors import REGISTRY, get_extractor


class _StubLLMLingua:
    """Fast deterministic stub ONLY for isolated unit tests of compressor.py."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def compress_prompt(
        self,
        prompt: str,
        rate: float = 0.5,
        force_tokens: List[str] | None = None,
    ) -> dict[str, Any]:
        self.calls.append(prompt)
        words = prompt.split()
        keep = max(1, round(len(words) * rate))
        return {"compressed_prompt": " ".join(words[:keep])}


def _make_png_bytes(width: int = 40, height: int = 40, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    """Create a valid in-memory PNG image for embedding into test PDF/PPTX/MD files."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. code_detector.py unit tests
# ---------------------------------------------------------------------------

def test_fenced_python_code_isolated_between_prose() -> None:
    raw = (
        "Here is an introduction explaining how the helper function works in practice.\n\n"
        "```python\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "```\n\n"
        "After defining the function above, we call it with two integer arguments."
    )
    segs = split_text_into_segments(raw, source="doc.md", start_order=0)
    assert [s.type for s in segs] == [SegmentType.TEXT, SegmentType.CODE, SegmentType.TEXT]
    assert segs[1].language == "python"
    assert segs[1].content == "def add(a: int, b: int) -> int:\n    return a + b"
    assert segs[1].metadata["fenced"] is True
    assert segs[1].metadata["fence"] == "```"
    assert "introduction" in segs[0].content
    assert "two integer arguments" in segs[2].content
    assert [s.order for s in segs] == [0, 1, 2]


def test_tilde_fence_trusted_unconditionally() -> None:
    raw = "Intro text.\n\n~~~customlang\nBEGIN => DO_STUFF\nEND\n~~~\n\nOutro text."
    segs = split_text_into_segments(raw, source="doc.md")
    assert [s.type for s in segs] == [SegmentType.TEXT, SegmentType.CODE, SegmentType.TEXT]
    assert segs[1].language == "customlang"
    assert segs[1].metadata["fence"] == "~~~"
    assert segs[1].content == "BEGIN => DO_STUFF\nEND"


def test_unfenced_python_code_detected_between_prose() -> None:
    raw = (
        "The following example calculates the total cost of items in a shopping cart.\n\n"
        "def calculate_total(items):\n"
        "    total = 0.0\n"
        "    for item in items:\n"
        "        total += item.price * item.qty\n"
        "    return total\n\n"
        "Make sure every item object has valid numeric price and quantity attributes."
    )
    segs = split_text_into_segments(raw, source="guide.pdf#page-1")
    assert [s.type for s in segs] == [SegmentType.TEXT, SegmentType.CODE, SegmentType.TEXT]
    assert segs[1].language == "python"
    assert segs[1].metadata["fenced"] is False
    assert "def calculate_total(items):" in segs[1].content
    assert "return total" in segs[1].content
    assert len(segs[1].metadata["signals"]) >= 2


def test_unfenced_javascript_and_sql_detected() -> None:
    js_raw = (
        "Use this helper to retrieve user records from the backend service.\n\n"
        "function fetchUser(id) {\n"
        "    const url = `/api/users/${id}`;\n"
        "    return fetch(url).then((res) => res.json());\n"
        "}\n\n"
        "Handle network failures gracefully at the call site."
    )
    js_segs = split_text_into_segments(js_raw, source="js.pdf#page-1")
    assert [s.type for s in js_segs] == [SegmentType.TEXT, SegmentType.CODE, SegmentType.TEXT]
    assert js_segs[1].language == "javascript"
    assert len(js_segs[1].metadata["signals"]) >= 2

    sql_raw = (
        "Run the query below to summarize recent orders per customer.\n\n"
        "SELECT u.id, u.email, COUNT(o.id) AS order_count\n"
        "FROM users u\n"
        "JOIN orders o ON o.user_id = u.id\n"
        "WHERE o.created_at >= '2026-01-01'\n"
        "GROUP BY u.id, u.email;\n\n"
        "Verify that an index exists on the orders creation timestamp column."
    )
    sql_segs = split_text_into_segments(sql_raw, source="sql.pdf#page-1")
    assert [s.type for s in sql_segs] == [SegmentType.TEXT, SegmentType.CODE, SegmentType.TEXT]
    assert sql_segs[1].language == "sql"
    assert len(sql_segs[1].metadata["signals"]) >= 2


def test_plain_prose_with_punctuation_not_misclassified_as_code() -> None:
    raw = (
        "Our service handles 1,250 requests per second (with a p99 latency SLA of 180 ms): "
        "during peak hours, engineers monitor CPU usage, memory limits, and database pool size.\n\n"
        "Please keep these operational guardrails in mind (especially before releases): "
        "verify backups, review alerts, and confirm rollback plans are ready."
    )
    segs = split_text_into_segments(raw, source="notes.pdf#page-1")
    assert len(segs) == 2
    assert all(s.type == SegmentType.TEXT for s in segs)


# ---------------------------------------------------------------------------
# 2. compressor.py unit tests (byte-for-byte & object identity guarantees)
# ---------------------------------------------------------------------------

def test_compressor_leaves_code_image_and_table_completely_untouched() -> None:
    raw_img = _make_png_bytes(16, 16, (255, 0, 128))
    orig_text = Segment(
        type=SegmentType.TEXT,
        content=(
            "This is a reasonably long explanatory prose paragraph describing how the "
            "document compression pipeline preserves code blocks and images without "
            "ever touching their bytes or altering technical meaning."
        ),
        order=0,
        source="sample.pdf#page-1",
    )
    orig_code = Segment(
        type=SegmentType.CODE,
        content="def keep_exact(x: int) -> int:\n    return x * 42  # untouched!\n",
        order=1,
        source="sample.pdf#page-1",
        language="python",
        metadata={"fenced": True, "fence": "```"},
    )
    orig_image = Segment(
        type=SegmentType.IMAGE,
        content="",
        order=2,
        source="sample.pdf#page-1",
        image_bytes=raw_img,
        image_format="png",
        metadata={"page": 1},
    )
    orig_table = Segment(
        type=SegmentType.TABLE,
        content="ColA | ColB\n1 | 2",
        order=3,
        source="sample.pdf#page-1",
    )

    stub = _StubLLMLingua()
    comp = SegmentCompressor(compressor=stub, device="cpu")
    result = comp.compress_segments(
        [orig_text, orig_code, orig_image, orig_table],
        compress_rate=0.5,
    )

    assert len(result) == 4
    # Only the TEXT segment should have been passed to LLMLingua.
    assert len(stub.calls) == 1
    assert stub.calls[0] == orig_text.content

    # TEXT metadata tracks original vs compressed tokens.
    assert result[0].metadata["original_tokens"] > result[0].metadata["compressed_tokens"]

    # Non-compressible segments must be the EXACT same objects, byte-for-byte identical.
    assert result[1] is orig_code
    assert result[1].content == "def keep_exact(x: int) -> int:\n    return x * 42  # untouched!\n"
    assert result[2] is orig_image
    assert result[2].image_bytes == raw_img
    assert result[2].image_bytes is orig_image.image_bytes
    assert result[3] is orig_table
    assert result[3].content == "ColA | ColB\n1 | 2"


# ---------------------------------------------------------------------------
# 3. Extractor registry & format-specific tests
# ---------------------------------------------------------------------------

def test_registry_and_unsupported_extension() -> None:
    assert len(REGISTRY) == 3
    assert get_extractor(".pdf").extensions == {".pdf"}
    assert get_extractor("pptx").extensions == {".pptx"}
    assert ".md" in get_extractor(".MD").extensions
    with pytest.raises(ValueError, match="Unsupported file extension"):
        get_extractor(".docx")


def test_markdown_extractor_images_and_fences(tmp_path: Path) -> None:
    img_bytes = _make_png_bytes(20, 20, (0, 200, 100))
    img_file = tmp_path / "diagram.png"
    img_file.write_bytes(img_bytes)

    md_file = tmp_path / "sample.md"
    md_file.write_text(
        "Intro paragraph explaining the architecture in detail with clear context.\n\n"
        "![Architecture Diagram](diagram.png)\n\n"
        "![Missing Diagram](missing.png)\n\n"
        "```markdown\n"
        "![Inside Code](should_stay_code.png)\n"
        "```\n",
        encoding="utf-8",
    )

    doc = process_file(
        md_file,
        compress_rate=0.5,
        compressor=SegmentCompressor(compressor=_StubLLMLingua(), device="cpu"),
    )
    assert len(doc.images) == 2
    assert doc.images[0].image_bytes == img_bytes
    assert doc.images[0].metadata["resolved"] is True
    assert doc.images[1].image_bytes is None
    assert doc.images[1].metadata["resolved"] is False
    assert doc.images[1].content == "![Missing Diagram](missing.png)"

    assert len(doc.code_blocks) == 1
    assert "![Inside Code](should_stay_code.png)" in doc.code_blocks[0].content
    rendered = doc.render_text()
    assert "```markdown\n![Inside Code](should_stay_code.png)\n```" in rendered
    assert "diagram.png" not in rendered


def test_pptx_extractor_text_notes_and_image(tmp_path: Path) -> None:
    img_bytes = _make_png_bytes(32, 32, (240, 140, 20))
    img_file = tmp_path / "chart.png"
    img_file.write_bytes(img_bytes)

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(8), Inches(2))
    tb.text_frame.text = (
        "This slide explains how distributed caching reduces tail latency across "
        "regional Kubernetes clusters during peak traffic windows."
    )
    slide.shapes.add_picture(str(img_file), Inches(0.5), Inches(3.0), width=Inches(1.5))
    notes = slide.notes_slide.notes_text_frame
    notes.text = (
        "```python\n"
        "def cache_key(uid: str) -> str:\n"
        "    return f'user:{uid}'\n"
        "```"
    )

    pptx_path = tmp_path / "deck.pptx"
    prs.save(str(pptx_path))

    doc = process_file(
        pptx_path,
        compress_rate=0.5,
        compressor=SegmentCompressor(compressor=_StubLLMLingua(), device="cpu"),
    )
    assert len(doc.images) == 1
    assert doc.images[0].image_bytes == img_bytes
    assert len(doc.code_blocks) == 1
    assert doc.code_blocks[0].metadata.get("is_speaker_note") is True
    assert "def cache_key(uid: str) -> str:" in doc.render_text()
    assert doc.token_savings_report()["untouched_image_segments"] == 1
    assert doc.token_savings_report()["untouched_code_segments"] == 1


# ---------------------------------------------------------------------------
# 4. REAL end-to-end integration test with real PyMuPDF + REAL LLMLingua-2
# ---------------------------------------------------------------------------

def test_real_pdf_integration_with_llmlingua2(tmp_path: Path) -> None:
    prose = (
        "Distributed backend engineering teams rely heavily on careful observability, "
        "structured logging, distributed tracing, and latency histograms in order to "
        "diagnose unexpected tail latency spikes that occasionally happen inside "
        "high-throughput production Python microservices deployed across multiple "
        "Kubernetes availability zones during heavy customer traffic windows every single day."
    )
    code_body = (
        "def fetch_user_profile(user_id: str) -> dict:\n"
        "    cache_key = f\"profile:{user_id}\"\n"
        "    return load_from_cache_or_db(cache_key)"
    )
    fenced_code = f"```python\n{code_body}\n```"
    png_bytes = _make_png_bytes(60, 40, (30, 144, 255))

    pdf_path = tmp_path / "real_sample.pdf"
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_textbox(
        fitz.Rect(50, 50, 540, 260),
        f"{prose}\n\n{fenced_code}",
        fontsize=11,
    )
    page.insert_image(fitz.Rect(50, 290, 170, 370), stream=png_bytes)
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    # REAL process_file() -> REAL PDFExtractor -> REAL code_detector -> REAL LLMLingua-2!
    doc: ProcessedDocument = process_file(pdf_path, compress_rate=0.5)
    rendered = doc.render_text()
    report = doc.token_savings_report()

    print("\n=== REAL PDF INTEGRATION REPORT ===")
    print(report)
    print("\n=== RENDERED TEXT ===")
    print(rendered)

    assert len(doc.code_blocks) == 1
    assert doc.code_blocks[0].content == code_body
    assert fenced_code in rendered, f"Expected verbatim fenced code in:\n{rendered}"

    assert len(doc.images) == 1
    assert doc.images[0].image_bytes is not None
    assert len(doc.images[0].image_bytes) > 0

    assert report["compressed_tokens"] < report["original_tokens"]
    assert report["untouched_code_segments"] == 1
    assert report["untouched_image_segments"] == 1
