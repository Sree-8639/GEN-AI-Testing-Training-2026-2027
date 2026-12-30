from __future__ import annotations

import asyncio
import concurrent.futures
import re
from functools import lru_cache

# Unicode range for Telugu script (U+0C00–U+0C7F)
_TELUGU_CHAR_RE = re.compile(r"[\u0C00-\u0C7F]")

DEFAULT_EN_VOICE = "en-IN-NeerjaNeural"
DEFAULT_TE_VOICE = "te-IN-ShrutiNeural"

# Common Telugu college/domain terms -> English retrieval keywords
_TELUGU_TO_ENGLISH_HINTS: tuple[tuple[str, str], ...] = (
    ("ఫీజు", "fee fees tuition annual"),
    ("ఫీజులు", "fee fees tuition annual"),
    ("ప్రవేశం", "admission admissions intake seats"),
    ("అడ్మిషన్", "admission admissions intake seats"),
    ("సీట్లు", "intake seats capacity"),
    ("హెచ్‌ఓడీ", "hod head of department"),
    ("అధిపతి", "hod head of department"),
    ("ప్రిన్సిపాల్", "principal rambabu"),
    ("డైరెక్టర్", "technical director checka apparao"),
    ("కళాశాల", "college svec sri vasavi"),
    ("కాలేజీ", "college svec sri vasavi"),
    ("కోర్సు", "program programs courses branch"),
    ("కోర్సులు", "program programs courses branch"),
    ("బ్రాంచ్", "program branch department"),
    ("విభాగం", "department dept hod"),
    ("ప్లేస్‌మెంట్", "placement placements companies"),
    ("ఉద్యోగాలు", "placement placements companies"),
    ("సంప్రదించండి", "contact phone email address"),
    ("ఫోన్", "phone contact number 08818"),
    ("నంబర్", "phone contact number 08818"),
    ("చిరునామా", "address location pedatadepalli tadepalligudem"),
    ("అడ్రస్", "address location pedatadepalli tadepalligudem"),
    ("ఈమెయిల్", "email mail srivasaviengg"),
    ("గుర్తింపు", "accreditation naac nba aicte ugc autonomous"),
    ("పరిశోధన", "research projects funding patents"),
    ("సొసైటీ", "society members educational"),
    ("సభ్యులు", "society members designation"),
    ("సివిల్", "civil engineering"),
    ("మెకానికల్", "mechanical engineering"),
    ("కంప్యూటర్", "computer science cse"),
    ("సీఎస్ఈ", "cse computer science"),
    ("ఈసీఈ", "ece electronics communication"),
    ("ఈఈఈ", "eee electrical electronics"),
    ("ఎంబీఏ", "mba master business administration"),
    ("డిప్లొమా", "diploma polytechnic"),
    ("ఎంటెక్", "m.tech mtech"),
    ("బీటెక్", "b.tech btech"),
    ("ఎప్పుడు", "established 2001 silver jubilee"),
    ("స్థాపించబడింది", "established 2001"),
    ("అధ్యాపకులు", "faculty members phd"),
    ("క్యాంపస్", "campus acres green"),
    ("విద్యార్థులు", "students alumni 30000"),
)


def detect_language(text: str) -> str:
    """Detect whether text primarily uses Telugu script ('te') or English ('en')."""
    if not text:
        return "en"
    telugu_count = len(_TELUGU_CHAR_RE.findall(text))
    if telugu_count >= 2:
        return "te"
    return "en"


def translate_telugu_query_hints(query: str) -> str:
    """Append English retrieval hints when a query contains Telugu college terms."""
    if not _TELUGU_CHAR_RE.search(query):
        return ""
    hints: list[str] = []
    for te_term, en_keywords in _TELUGU_TO_ENGLISH_HINTS:
        if te_term in query:
            hints.append(en_keywords)
    return " ".join(hints)


def clean_text_for_speech(text: str, *, max_chars: int = 1800) -> str:
    """Strip Markdown syntax, URLs, and table pipes so TTS reads naturally."""
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[#*_~`>|]+", " ", cleaned)
    cleaned = re.sub(r"[-=]{3,}", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "."
    return cleaned


async def _synthesize_async(text: str, voice: str) -> bytes:
    import edge_tts

    communicator = edge_tts.Communicate(text=text, voice=voice)
    chunks: list[bytes] = []
    async for chunk in communicator.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def _run_coro_safely(coro) -> bytes:
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result(timeout=45)


@lru_cache(maxsize=24)
def synthesize_speech_cached(cleaned_text: str, voice: str) -> bytes:
    return _run_coro_safely(_synthesize_async(cleaned_text, voice))


def synthesize_speech(
    text: str,
    *,
    language: str = "auto",
    max_chars: int = 1800,
) -> tuple[bytes, str]:
    """Convert assistant text into neural MP3 speech bytes using Edge TTS.

    Returns ``(mp3_bytes, voice_name)``.
    """
    speech_text = clean_text_for_speech(text, max_chars=max_chars)
    if not speech_text:
        raise ValueError("No speakable text found in the message.")

    effective_lang = detect_language(speech_text) if language in {"auto", "bilingual"} else language
    voice = DEFAULT_TE_VOICE if effective_lang == "te" else DEFAULT_EN_VOICE
    audio_bytes = synthesize_speech_cached(speech_text, voice)
    if not audio_bytes:
        raise RuntimeError(f"TTS voice `{voice}` returned empty audio.")
    return audio_bytes, voice
