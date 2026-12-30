from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
WHISPER_MODEL = "whisper-large-v3-turbo"

TEXT_EXTENSIONS = {".txt", ".md", ".log", ".json", ".csv", ".tsv"}
PDF_EXTENSIONS = {".pdf"}
WORD_EXTENSIONS = {".docx"}
EXCEL_EXTENSIONS = {".xlsx", ".xlsm"}
PPTX_EXTENSIONS = {".pptx"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".mpeg", ".mpg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

SUPPORTED_UPLOAD_EXTENSIONS = sorted(
    TEXT_EXTENSIONS
    | PDF_EXTENSIONS
    | WORD_EXTENSIONS
    | EXCEL_EXTENSIONS
    | PPTX_EXTENSIONS
    | AUDIO_EXTENSIONS
    | VIDEO_EXTENSIONS
    | IMAGE_EXTENSIONS
)
STREAMLIT_FILE_TYPES = [ext.lstrip(".") for ext in SUPPORTED_UPLOAD_EXTENSIONS]


def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filenames to avoid path traversal and unsafe characters."""
    path = Path(filename)
    ext = path.suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._")
    if not stem:
        stem = "uploaded_file"
    return f"{stem}{ext}"


def _resolve_ffmpeg_exe() -> str | None:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _get_groq_transcription_client() -> OpenAI:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = (
        os.getenv("GROQ_API_KEY")
        or os.getenv("LLM_API_KEY")
        or os.getenv("XAI_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            "Audio/video transcription requires a Groq API key (`GROQ_API_KEY` or `gsk_...` in `.env`)."
        )
    if not api_key.startswith("gsk_") and not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "Audio/video transcription uses Groq Whisper (`whisper-large-v3-turbo`), "
            "which requires a Groq API key starting with `gsk_`."
        )
    base_url = os.getenv("GROQ_BASE_URL") or GROQ_BASE_URL
    return OpenAI(api_key=api_key, base_url=base_url)


def transcribe_audio_bytes(
    data: bytes,
    filename: str = "audio.wav",
    *,
    language: str | None = None,
) -> str:
    """Transcribe audio bytes using Groq Whisper (whisper-large-v3-turbo)."""
    if not data:
        raise ValueError("Audio file is empty.")
    client = _get_groq_transcription_client()
    buffer = io.BytesIO(data)
    buffer.name = sanitize_filename(filename) or "audio.wav"
    kwargs: dict = {
        "model": os.getenv("GROQ_WHISPER_MODEL", WHISPER_MODEL),
        "file": buffer,
        "response_format": "text",
    }
    if language in {"en", "te"}:
        kwargs["language"] = language
    result = client.audio.transcriptions.create(**kwargs)
    transcript = result if isinstance(result, str) else getattr(result, "text", "")
    return transcript.strip()


def extract_text_from_video_bytes(data: bytes, filename: str = "video.mp4") -> str:
    """Extract the audio track from a video using ffmpeg and transcribe via Groq Whisper."""
    ffmpeg_exe = _resolve_ffmpeg_exe()
    if not ffmpeg_exe:
        raise RuntimeError(
            "ffmpeg is required to extract audio from video files. "
            "Install `imageio-ffmpeg` (`uv add imageio-ffmpeg`) or system ffmpeg."
        )

    safe_name = sanitize_filename(filename) or "video.mp4"
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = Path(tmp_dir) / safe_name
        output_audio = Path(tmp_dir) / "extracted_audio.mp3"
        input_path.write_bytes(data)

        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(input_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                str(output_audio),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0 or not output_audio.exists() or output_audio.stat().st_size == 0:
            raise RuntimeError(
                f"Could not extract audio track from `{filename}`. Ensure the video contains an audio stream."
            )
        audio_bytes = output_audio.read_bytes()

    return transcribe_audio_bytes(audio_bytes, filename=f"{Path(safe_name).stem}.mp3")


def _resolve_tesseract_cmd() -> str | None:
    load_dotenv(PROJECT_ROOT / ".env")
    env_cmd = os.getenv("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    for common in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if Path(common).is_file():
            return common
    return None


def describe_ocr_status() -> dict[str, Any]:
    """Return non-secret status for local Tesseract and optional Vision LLM OCR."""
    load_dotenv(PROJECT_ROOT / ".env")
    tess_cmd = _resolve_tesseract_cmd()
    vision_model = os.getenv("VISION_OCR_MODEL")
    vision_key = os.getenv("VISION_OCR_API_KEY") or os.getenv("OPENAI_API_KEY")
    vision_ready = bool(vision_model and vision_key)
    if tess_cmd:
        mode = "tesseract"
        label = "Tesseract OCR (local)"
    elif vision_ready:
        mode = "vision_llm"
        label = f"Vision OCR ({vision_model})"
    else:
        mode = "unavailable"
        label = "Ready (install Tesseract or set VISION_OCR_MODEL)"
    return {
        "tesseract_installed": bool(tess_cmd),
        "vision_ocr_configured": vision_ready,
        "mode": mode,
        "label": label,
    }


def _ocr_image_bytes(image_bytes: bytes, *, lang: str = "eng") -> str:
    """Run OCR on PNG/JPEG bytes using local Tesseract first, then optional Vision LLM."""
    tess_cmd = _resolve_tesseract_cmd()
    if tess_cmd:
        import pytesseract
        from PIL import Image

        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        with Image.open(io.BytesIO(image_bytes)) as img:
            try:
                return pytesseract.image_to_string(img, lang=lang).strip()
            except pytesseract.TesseractError:
                return pytesseract.image_to_string(img, lang="eng").strip()

    load_dotenv(PROJECT_ROOT / ".env")
    vision_model = os.getenv("VISION_OCR_MODEL")
    vision_key = os.getenv("VISION_OCR_API_KEY") or os.getenv("OPENAI_API_KEY")
    if vision_model and vision_key:
        client_kwargs: dict[str, Any] = {"api_key": vision_key}
        if os.getenv("VISION_OCR_BASE_URL"):
            client_kwargs["base_url"] = os.getenv("VISION_OCR_BASE_URL")
        client = OpenAI(**client_kwargs)
        b64 = base64.b64encode(image_bytes).decode("ascii")
        resp = client.chat.completions.create(
            model=vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Transcribe ALL readable text and tables faithfully from this scanned document image. "
                                "Preserve numbers, names, emails, and Telugu/English text accurately. Return only the extracted text."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()

    return ""


def _render_pdf_page_png(pdf_bytes: bytes, page_index: int, *, scale: float = 2.0) -> bytes:
    """Render a single PDF page to PNG bytes using pure-wheel pypdfium2 (no Poppler needed)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_index]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        doc.close()


def extract_text_from_pdf_bytes(
    data: bytes,
    *,
    enable_ocr: bool = True,
    ocr_lang: str = "eng",
) -> str:
    """Extract text page by page from a PDF, falling back to OCR for scanned image-only pages."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    ocr_available = describe_ocr_status()["mode"] != "unavailable"
    scanned_unreadable = 0

    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) >= 20:
            parts.append(f"[Page {idx + 1}]\n{text}")
            continue

        if enable_ocr and ocr_available:
            try:
                png_bytes = _render_pdf_page_png(data, idx)
                ocr_text = _ocr_image_bytes(png_bytes, lang=ocr_lang)
                if ocr_text:
                    parts.append(f"[Page {idx + 1} · OCR]\n{ocr_text}")
                    continue
            except Exception:
                pass

        if text:
            parts.append(f"[Page {idx + 1}]\n{text}")
        else:
            scanned_unreadable += 1

    if not parts and scanned_unreadable > 0:
        raise ValueError(
            f"All {scanned_unreadable} PDF page(s) appear to be scanned images with no text layer. "
            "Install Tesseract OCR (or set `VISION_OCR_MODEL` + `VISION_OCR_API_KEY` in `.env`) to enable automatic OCR."
        )
    return "\n\n".join(parts).strip()


def extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract paragraphs and tables from a Word (.docx) document."""
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(data))
    parts: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)
    for table_idx, table in enumerate(doc.tables, start=1):
        rows: list[str] = []
        for row in table.rows:
            cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            parts.append(f"[Table {table_idx}]\n" + "\n".join(rows))
    return "\n\n".join(parts).strip()


def extract_text_from_excel_bytes(data: bytes) -> str:
    """Extract all worksheets and cell rows from an Excel (.xlsx/.xlsm) workbook."""
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    parts: list[str] = []
    try:
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                values = ["" if v is None else str(v).strip() for v in row]
                if any(values):
                    rows.append("\t".join(values))
            if rows:
                parts.append(f"[Sheet: {sheet_name}]\n" + "\n".join(rows))
    finally:
        workbook.close()
    return "\n\n".join(parts).strip()


def extract_text_from_pptx_bytes(data: bytes) -> str:
    """Extract slide text and tables from a PowerPoint (.pptx) presentation."""
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(data))
    parts: list[str] = []
    for slide_idx, slide in enumerate(presentation.slides, start=1):
        slide_lines: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    slide_lines.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                    if any(cells):
                        slide_lines.append("\t".join(cells))
        if slide_lines:
            parts.append(f"[Slide {slide_idx}]\n" + "\n".join(slide_lines))
    return "\n\n".join(parts).strip()


def extract_text_from_text_bytes(data: bytes, ext: str) -> str:
    """Decode plain text, Markdown, JSON, CSV, or TSV bytes into clean text."""
    raw = data.decode("utf-8", errors="replace").strip()
    if not raw:
        return ""
    if ext == ".json":
        try:
            parsed = json.loads(raw)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return raw
    if ext in {".csv", ".tsv"}:
        delimiter = "\t" if ext == ".tsv" else ","
        reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
        lines = ["\t".join(cell.strip() for cell in row) for row in reader if any(cell.strip() for cell in row)]
        return "\n".join(lines).strip()
    return raw


def extract_text_from_bytes(data: bytes, filename: str) -> tuple[str, str]:
    """Extract text from any supported document, spreadsheet, presentation, audio, or video file.

    Returns ``(extracted_text, file_kind_label)``.
    """
    ext = Path(filename).suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return extract_text_from_text_bytes(data, ext), ext.lstrip(".").upper()
    if ext in PDF_EXTENSIONS:
        return extract_text_from_pdf_bytes(data), "PDF"
    if ext in WORD_EXTENSIONS:
        return extract_text_from_docx_bytes(data), "DOCX"
    if ext in EXCEL_EXTENSIONS:
        return extract_text_from_excel_bytes(data), "Excel"
    if ext in PPTX_EXTENSIONS:
        return extract_text_from_pptx_bytes(data), "PPTX"
    if ext in AUDIO_EXTENSIONS:
        return transcribe_audio_bytes(data, filename=filename), "Audio Transcript"
    if ext in VIDEO_EXTENSIONS:
        return extract_text_from_video_bytes(data, filename=filename), "Video Transcript"
    if ext in IMAGE_EXTENSIONS:
        ocr_text = _ocr_image_bytes(data)
        if not ocr_text:
            raise ValueError(
                f"OCR could not read `{filename}`. Install Tesseract OCR (or configure `VISION_OCR_MODEL` + `VISION_OCR_API_KEY` in `.env`)."
            )
        return ocr_text, "Image OCR"
    raise ValueError(
        f"Unsupported file type `{ext or filename}`. Supported formats: "
        + ", ".join(SUPPORTED_UPLOAD_EXTENSIONS)
    )


def extract_text_from_file(file_path: str | Path) -> tuple[str, str]:
    """Extract text from a local file path."""
    path = Path(file_path)
    return extract_text_from_bytes(path.read_bytes(), path.name)


def save_uploaded_to_knowledge_base(
    data: bytes,
    filename: str,
    data_dir: str | Path | None = None,
) -> tuple[Path, str, str]:
    """Extract text from an uploaded file and persist a clean ``.txt`` file inside ``data/``.

    Returns ``(saved_txt_path, extracted_text, file_kind_label)``.
    """
    target_dir = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    extracted_text, kind = extract_text_from_bytes(data, safe_name)
    if not extracted_text:
        raise ValueError(f"No readable text or speech could be extracted from `{filename}`.")

    if ext == ".txt":
        saved_path = target_dir / safe_name
        saved_path.write_text(extracted_text, encoding="utf-8")
    else:
        stem = Path(safe_name).stem
        out_name = f"{stem}_{ext.lstrip('.')}.txt"
        saved_path = target_dir / out_name
        header = f"{kind} Source: {safe_name}\n{'-' * 40}\n\n"
        saved_path.write_text(header + extracted_text, encoding="utf-8")

    return saved_path, extracted_text, kind


def read_uploaded_file_bytes(uploaded: BinaryIO) -> bytes:
    """Safely read bytes from a Streamlit UploadedFile."""
    uploaded.seek(0)
    return uploaded.read()
