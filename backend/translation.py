import json
import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

RETRIEVAL_SELECTION_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "retrieval_selection",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "selected_id": {"type": ["string", "null"]},
                "reason": {"type": "string"},
            },
            "required": ["found", "selected_id", "reason"],
            "additionalProperties": False,
        },
    },
}


class TranslationError(RuntimeError):
    """Raised when the Groq translation request cannot produce a translation."""


class TranslationConfigurationError(TranslationError):
    """Raised when English translation is requested without a configured API key."""


class RetrievalSelectionError(RuntimeError):
    """Raised when the Groq retrieval relevance check fails."""


def translate_to_english(text: str) -> str:
    if not re.search(r"[\u0600-\u06FF]", text):
        return text

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise TranslationConfigurationError("GROQ_API_KEY is not configured.")

    try:
        response = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the Urdu text into clear, faithful English. "
                            "Preserve Arabic quotations, names, citations, honorifics, "
                            "and paragraph structure. Do not add commentary."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                "temperature": 0.1,
            },
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise TranslationError("The Groq translation request failed.") from exc

    try:
        translation = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise TranslationError("The Groq response did not contain a translation.") from exc

    if not isinstance(translation, str) or not translation.strip():
        raise TranslationError("The Groq response did not contain a translation.")

    return translation.strip()


def select_best_candidate(
    query: str,
    candidates: list[dict[str, Any]],
    retrieval_query: str | None = None,
    max_chars_per_candidate: int = 900,
) -> dict[str, Any]:
    """
    Pick the single candidate from up to 3 retrieved records that genuinely answers
    the user's query, or return found=False if none is a true match.

    Each candidate dict should contain:
      - "id": str
      - "text": str
      - optional "title": str, "section": str, "source": str
    """
    top_candidates = [c for c in candidates[:3] if c.get("id")]
    if not top_candidates:
        return {
            "found": False,
            "selected_id": None,
            "candidate": None,
            "reason": "No candidate records available.",
        }

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise TranslationConfigurationError("GROQ_API_KEY is not configured.")

    by_id = {str(c["id"]): c for c in top_candidates}
    payload_candidates = [
        {
            "id": str(c["id"]),
            "title": str(c.get("title") or ""),
            "section": str(c.get("section") or ""),
            "source": str(c.get("source") or ""),
            "excerpt": str(c.get("text") or "")[:max_chars_per_candidate],
        }
        for c in top_candidates
    ]

    system_prompt = (
    "You are a careful, accurate relevance judge for an Islamic knowledge retrieval system. "
    "You receive a user's question (which may be in English, Urdu, or Roman Urdu) and up to 3 "
    "candidate database passages (mostly in Urdu).\n\n"
    "Your goal is to balance accuracy and helpfulness:\n"
    "- Select a candidate if it genuinely answers, explains, or directly addresses the core topic "
    "or ruling asked in the user's question—even if the wording, language, or framing differs.\n"
    "- Do NOT reject a good match merely because the passage uses different terminology, omits "
    "minor extra details, or is slightly cut off at the end (as long as the relevant part is present).\n"
    "- Do NOT select a candidate just because it shares 1 or 2 keywords or mentions the general "
    "subject tangentially without answering what the user actually asked.\n"
    "- Only when NONE of the 3 candidates genuinely addresses the user's question, set "
    "'found': false and 'selected_id': null.\n"
    "- When 'found' is true, pick the SINGLE best candidate among the 3 and set 'selected_id' "
    "to its exact 'id' value."
)

    user_content = json.dumps(
        {
            "query": query,
            "retrieval_query": retrieval_query or query,
            "candidates": payload_candidates,
        },
        ensure_ascii=False,
    )

    try:
        response = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0,
                "response_format": RETRIEVAL_SELECTION_SCHEMA,
            },
            timeout=25,
        )
        response.raise_for_status()
        raw_content = response.json()["choices"][0]["message"]["content"]
        parsed = json.loads(raw_content)
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        raise RetrievalSelectionError("The Groq retrieval selection request failed.") from exc

    found = bool(parsed.get("found"))
    selected_id = parsed.get("selected_id")
    reason = str(parsed.get("reason") or "").strip()

    if found and isinstance(selected_id, str) and selected_id in by_id:
        return {
            "found": True,
            "selected_id": selected_id,
            "candidate": by_id[selected_id],
            "reason": reason,
        }

    return {
        "found": False,
        "selected_id": None,
        "candidate": None,
        "reason": reason or "None of the retrieved candidates answered the query.",
    }