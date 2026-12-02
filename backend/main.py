import os
import re
from pathlib import Path

# Fix for Ubuntu SQLite version requirement in ChromaDB
try:
    import sys
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import chromadb
import requests
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from translation import (
    DEFAULT_GROQ_MODEL,
    GROQ_CHAT_COMPLETIONS_URL,
    TranslationConfigurationError,
    TranslationError,
    translate_to_english,
)

load_dotenv()

app = FastAPI(title="Islamic RAG Retrieval API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BACKEND_DIR = Path(__file__).resolve().parent
CHROMA_PATH = str(BACKEND_DIR / "chroma_store")

client = chromadb.PersistentClient(path=CHROMA_PATH)

# Load BAAI/bge-m3 embedding model to match ingestion
embed_fn = SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-m3"
)

# Fetch existing collections
fatwa_collection = client.get_or_create_collection(
    name="binoria_toy_fatawa",
    embedding_function=embed_fn
)
sunnah_collection = client.get_or_create_collection(
    name="sunnah_book",
    embedding_function=embed_fn
)
bahishti_collection = client.get_or_create_collection(
    name="bahishti_zewar",
    embedding_function=embed_fn
)
tasawaff_collection = client.get_or_create_collection(
    name="tasawaff_book",
    embedding_function=embed_fn
)
tazkia_collection = client.get_or_create_collection(
    name="tazkia_collection",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)


class QueryRequest(BaseModel):
    query: str


def is_urdu_query(text: str) -> bool:
    return bool(re.search(r'[\u0600-\u06FF]', text))


def safe_translate_to_english(text: str) -> tuple[str | None, str | None]:
    """Translates Urdu text to English using translation.py without breaking the API."""
    if not text or not text.strip():
        return None, None
    try:
        return translate_to_english(text), None
    except (TranslationConfigurationError, TranslationError) as exc:
        return None, str(exc)


def translate_english_query_to_urdu(query: str) -> str:
    """Translates an English query into Urdu to improve retrieval against Urdu collections."""
    if is_urdu_query(query):
        return query

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return query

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
                            "Translate the user's Islamic or fiqh question into clear Urdu "
                            "for semantic search in an Urdu Islamic database. "
                            "Output only the Urdu translation."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                "temperature": 0.1,
            },
            timeout=30,
        )
        response.raise_for_status()
        translated = response.json()["choices"][0]["message"]["content"]
        if isinstance(translated, str) and translated.strip():
            return translated.strip()
    except Exception:
        pass

    return query


def extract_clean_answer(raw_text: str) -> str:
    """
    Cleans raw snippet for primary display by stripping repetitive
    headers ('سوال:' / 'جواب:') and keeping the main direct ruling or text.
    """
    cleaned = raw_text.strip()

    if "جواب:" in cleaned:
        cleaned = cleaned.split("جواب:", 1)[-1].strip()
    elif "سوال:" in cleaned and "جواب" in cleaned:
        cleaned = cleaned.split("جواب", 1)[-1].strip()

    cleaned = re.sub(r'^[:\s]+', '', cleaned)

    paragraphs = [p.strip() for p in cleaned.split("\n") if p.strip()]

    summary_paragraphs = []
    for p in paragraphs:
        if any(marker in p for marker in ["فتاویٰ", "کتاب الوقف", "رد المحتار", "البحر الرائق"]):
            break
        summary_paragraphs.append(p)

    if summary_paragraphs:
        return "\n\n".join(summary_paragraphs[:2])

    return paragraphs[0] if paragraphs else raw_text


def deduplicate_paragraphs(text: str) -> str:
    if not text:
        return text
    seen = set()
    cleaned_blocks = []
    for block in text.split("\n\n"):
        normalized = " ".join(block.split()).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        cleaned_blocks.append(block.strip())
    return "\n\n".join(cleaned_blocks)


@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "Islamic RAG Retrieval API",
        "fatwa_collection_count": fatwa_collection.count(),
        "sunnah_collection_count": sunnah_collection.count(),
        "bahishti_zewar_count": bahishti_collection.count(),
        "tasawaff_collection_count": tasawaff_collection.count(),
        "tazkia_collection_count": tazkia_collection.count(),
    }


# ----------------------------------------------------
# 1. Fatwa Retrieval Endpoint
# ----------------------------------------------------
DIST_THRESHOLD = 0.45


@app.post("/ask/fatwa")
@app.post("/ask")  # Fallback for backward compatibility
async def ask_fatwa(request: QueryRequest):
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    is_urdu = is_urdu_query(user_query)
    retrieval_query = user_query if is_urdu else translate_english_query_to_urdu(user_query)

    try:
        query_embeddings = embed_fn([retrieval_query])
        search_results = fatwa_collection.query(
            query_embeddings=query_embeddings,
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fatwa Search Error: {str(e)}")

    docs = search_results["documents"][0] if search_results.get("documents") else []
    metas = search_results["metadatas"][0] if search_results.get("metadatas") else []
    dists = search_results["distances"][0] if search_results.get("distances") else []

    dist = float(dists[0]) if dists else None
    print(f"[FATWA] query={retrieval_query!r} | top_dist={dist} | threshold={DIST_THRESHOLD}")

    urdu_fallback = "مطلوبہ مسئلہ فراہم کردہ فتاویٰ کے ریکارڈ میں دستیاب نہیں ہے۔"
    english_fallback = "The ruling is not available in the verified records."

    valid_sources = []
    if docs and dist is not None and metas:
        doc = docs[0]
        meta = metas[0]

        if dist <= DIST_THRESHOLD:
            retrieved_question = meta.get("question", "")
            reference_data = {
                "fatwa_number": meta.get("fatwa_number") or meta.get("id"),
                "title": retrieved_question,
                "category": meta.get("category"),
                "sub_category": meta.get("sub_category"),
                "url": meta.get("url"),
                "distance": round(dist, 4),
                "snippet": doc,
            }
            cleaned_reference = {k: v for k, v in reference_data.items() if v is not None}
            valid_sources.append(cleaned_reference)

    if not valid_sources:
        return {
            "answer": urdu_fallback if is_urdu else english_fallback,
            "english_translation": english_fallback,
            "sources": [],
        }

    primary_clean_answer = deduplicate_paragraphs(extract_clean_answer(valid_sources[0]["snippet"]))
    english_answer, warning = safe_translate_to_english(primary_clean_answer)

    payload = {
        "answer": primary_clean_answer,
        "english_translation": deduplicate_paragraphs(english_answer) if english_answer else "",
        "sources": valid_sources,
    }
    if warning:
        payload["translation_warning"] = warning

    return payload


# ----------------------------------------------------
# 2. Sunnah Retrieval Endpoint
# ----------------------------------------------------
@app.post("/ask/sunnah")
async def ask_sunnah(request: QueryRequest):
    user_query = request.query.strip().lower()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    target_section = None
    if any(k in user_query for k in ["پانی", "پینے", "پینے کا"]):
        target_section = "پانی پینے کی سنتیں"
    elif any(k in user_query for k in ["کھانا", "کھانے", "دسترخوان"]):
        target_section = "کھانے کی چند سنتیں"
    elif any(k in user_query for k in ["غسل", "نہانا"]):
        target_section = "غسل کرنے کا مسنون طریقہ"
    elif any(k in user_query for k in ["وضو", "وضو کی"]):
        target_section = "وضو کی سنتیں"
    elif any(k in user_query for k in ["سونا", "سونے", "بستر", "سونے کی"]):
        target_section = "سونے کی سنتیں"
    elif any(k in user_query for k in ["فرائض نماز", "نماز کے فرائض", "نماز کا طریقہ", "نماز کیسے پڑھیں", "نماز"]):
        target_section = "فرائض نماز"
    elif any(k in user_query for k in ["رکوع", "رکوع میں"]):
        target_section = "رکوع کی آٹھ سنتیں"
    elif any(k in user_query for k in ["سجدہ", "سجدے", "سجدہ کی"]):
        target_section = "سجدہ کی بارہ سنتیں"
    elif any(k in user_query for k in ["قیام", "قیام میں"]):
        target_section = "قیام میں گیارہ (۱۱) سنتیں"
    elif any(k in user_query for k in ["قراءت", "قرأت"]):
        target_section = "قراءت کی سات سنتیں"
    elif any(k in user_query for k in ["قعدہ", "بیٹھنے"]):
        target_section = "قعدہ کی تیرہ سنتیں"
    elif any(k in user_query for k in ["اذان", "اقامت"]):
        target_section = "اذان و اقامت کی سنتیں"
    elif any(k in user_query for k in ["نماز کی سنتیں", "نماز کی"]):
        target_section = "نماز کی (۵۱) سنتیں"
    elif any(k in user_query for k in ["گھر میں داخل", "گھر سے نکل", "گھر"]):
        target_section = "گھر میں داخل ہونے کی دعا"
    elif any(k in user_query for k in ["مسجد", "مسجد میں"]):
        target_section = "مسجد میں داخل ہونے کی سنتیں"
    elif any(k in user_query for k in ["سفر", "مسافر"]):
        target_section = "سفر کی سنتیں"
    elif any(k in user_query for k in ["جمعہ", "جمعہ کے دن"]):
        target_section = "جمعہ کی سنتیں"
    elif any(k in user_query for k in ["لباس", "پہننے", "کپڑے"]):
        target_section = "لباس کی سنتیں"
    elif any(k in user_query for k in ["مسواک", "دانت"]):
        target_section = "مسواک کی سنتیں"
    elif any(k in user_query for k in ["بیماری", "علاج", "عیادت", "بیمار"]):
        target_section = "بیماری، علاج اور عیادت کی سنتیں"
    elif any(k in user_query for k in ["نکاح", "شادی", "منگنی"]):
        target_section = "نکاح کی سنتیں"
    elif any(k in user_query for k in ["ولیمہ", "ولیمے"]):
        target_section = "ولیمہ"
    elif any(k in user_query for k in ["بچہ", "ولادت", "عقیقہ", "نام رکھنا"]):
        target_section = "بچہ ہونے کے وقت کی سنتیں"
    elif any(k in user_query for k in ["موت", "جنازہ", "دفن", "میت"]):
        target_section = "موت اور اس کے بعد کی سنتیں"
    elif any(k in user_query for k in ["معاشرت", "سلام", "آپس میں"]):
        target_section = "معاشرت کی چند سنتیں"
    elif any(k in user_query for k in ["وساوس", "وسوسہ", "دل میں خیال"]):
        target_section = "وساوس کے وقت کی سنت"
    elif any(k in user_query for k in ["استخارہ"]):
        target_section = "صلوٰۃ استخارہ"
    elif any(k in user_query for k in ["حاجت"]):
        target_section = "صلوٰۃ حاجت"

    # --- English Keyword / Intent Mapping ---
    elif any(k in user_query for k in ["water", "drink", "drinking"]):
        target_section = "پانی پینے کی سنتیں"
    elif any(k in user_query for k in ["eat", "food", "dining", "meal"]):
        target_section = "کھانے کی چند سنتیں"
    elif any(k in user_query for k in ["bath", "shower", "ghusl"]):
        target_section = "غسل کرنے کا مسنون طریقہ"
    elif any(k in user_query for k in ["wudu", "ablution"]):
        target_section = "وضو کی سنتیں"
    elif any(k in user_query for k in ["sleep", "bed", "sleeping", "night"]):
        target_section = "سونے کی سنتیں"
    elif any(k in user_query for k in ["namaz", "prayer", "salah", "faraiz", "obligatory"]):
        target_section = "فرائض نماز"
    elif any(k in user_query for k in ["ruku", "bowing"]):
        target_section = "رکوع کی آٹھ سنتیں"
    elif any(k in user_query for k in ["sujood", "sajdah", "prostration"]):
        target_section = "سجدہ کی بارہ سنتیں"
    elif any(k in user_query for k in ["miswak", "teeth", "tooth"]):
        target_section = "مسواک کی سنتیں"
    elif any(k in user_query for k in ["marriage", "nikah", "wedding"]):
        target_section = "نکاح کی سنتیں"
    elif any(k in user_query for k in ["valimah", "reception"]):
        target_section = "ولیمہ"
    elif any(k in user_query for k in ["sick", "illness", "disease", "hospital", "visiting"]):
        target_section = "بیماری، علاج اور عیادت کی سنتیں"
    elif any(k in user_query for k in ["travel", "journey", "trip"]):
        target_section = "سفر کی سنتیں"
    elif any(k in user_query for k in ["friday", "jummah"]):
        target_section = "جمعہ کی سنتیں"
    elif any(k in user_query for k in ["clothes", "dress", "clothing", "wear"]):
        target_section = "لباس کی سنتیں"

    primary_snippet = ""
    valid_sources = []

    if target_section:
        try:
            exact_res = sunnah_collection.get(
                where={"section": target_section},
                include=["documents", "metadatas"]
            )
            if exact_res and exact_res.get("documents"):
                primary_snippet = exact_res["documents"][0]
                valid_sources.append({
                    "section": target_section,
                    "book_title": "پیارے نبی ﷺ کی پیاری سنتیں",
                    "source": None,
                    "distance": 0.0000,
                    "snippet": primary_snippet
                })
        except Exception:
            pass

    if not valid_sources:
        try:
            retrieval_query = user_query if is_urdu_query(user_query) else translate_english_query_to_urdu(user_query)
            query_embeddings = embed_fn([retrieval_query])
            search_results = sunnah_collection.query(
                query_embeddings=query_embeddings,
                n_results=1,
                include=["documents", "metadatas", "distances"]
            )
            docs = search_results["documents"][0] if search_results.get("documents") else []
            metas = search_results["metadatas"][0] if search_results.get("metadatas") else []
            dists = search_results["distances"][0] if search_results.get("distances") else []

            if docs:
                primary_snippet = docs[0]
                valid_sources.append({
                    "section": metas[0].get("section", "عام"),
                    "book_title": metas[0].get("book_title", "پیارے نبی ﷺ کی پیاری سنتیں"),
                    "source": metas[0].get("source"),
                    "distance": round(float(dists[0]), 4),
                    "snippet": docs[0]
                })
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Sunnah Search Error: {str(e)}")

    if not valid_sources:
        not_found_msg = "مطلوبہ سنت یا دعاؤں کا مضمون اس کتاب میں نہیں ملا۔"
        english_not_found, warning = safe_translate_to_english(not_found_msg)
        payload = {
            "answer": not_found_msg,
            "english_translation": english_not_found,
            "sources": []
        }
        if warning:
            payload["translation_warning"] = warning
        return payload

    english_answer, warning = safe_translate_to_english(primary_snippet)
    payload = {
        "answer": primary_snippet,
        "english_translation": english_answer,
        "sources": valid_sources
    }
    if warning:
        payload["translation_warning"] = warning

    return payload


# ----------------------------------------------------
# 3. Bahishti Zewar Retrieval Endpoint
# ----------------------------------------------------
BOOK_DIST_THRESHOLD = 0.55


@app.post("/ask/bahishti-zewar")
async def ask_bahishti_zewar(request: QueryRequest):
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    is_urdu = is_urdu_query(user_query)
    retrieval_query = user_query if is_urdu else translate_english_query_to_urdu(user_query)

    try:
        query_embeddings = embed_fn([retrieval_query])
        search_results = bahishti_collection.query(
            query_embeddings=query_embeddings,
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bahishti Zewar Search Error: {str(e)}")

    docs = search_results["documents"][0] if search_results.get("documents") else []
    metas = search_results["metadatas"][0] if search_results.get("metadatas") else []
    dists = search_results["distances"][0] if search_results.get("distances") else []

    dist = float(dists[0]) if dists else None
    print(f"[BAHSIHTI] query={retrieval_query!r} | top_dist={dist} | threshold={BOOK_DIST_THRESHOLD}")

    urdu_fallback = "مطلوبہ موضوع بہشتی زیور کے ریکارڈ میں دستیاب نہیں ہے۔"
    english_fallback = "The topic is not available in the Bahishti Zewar records."

    valid_sources = []
    if docs and dist is not None and metas and dist <= BOOK_DIST_THRESHOLD:
        meta = metas[0]
        reference_data = {
            "book_title": meta.get("book_title", "بہشتی زیور"),
            "author": meta.get("author", "حکیم الامت مجدد ملت مولانا اشرف علی تھانوی نور اللہ مرقدہ"),
            "heading": meta.get("heading"),
            "chunk_id": meta.get("chunk_id"),
            "paragraph_ids": meta.get("paragraph_ids"),
            "distance": round(dist, 4),
            "snippet": docs[0],
        }
        valid_sources.append({k: v for k, v in reference_data.items() if v is not None})

    if not valid_sources:
        return {
            "answer": urdu_fallback if is_urdu else english_fallback,
            "english_translation": english_fallback,
            "sources": [],
        }

    primary_clean_answer = deduplicate_paragraphs(extract_clean_answer(valid_sources[0]["snippet"]))
    english_answer, warning = safe_translate_to_english(primary_clean_answer)

    payload = {
        "answer": primary_clean_answer,
        "english_translation": deduplicate_paragraphs(english_answer) if english_answer else "",
        "sources": valid_sources,
    }
    if warning:
        payload["translation_warning"] = warning

    return payload


# ----------------------------------------------------
# 4. Tasawwuf Book Retrieval Endpoint
# ----------------------------------------------------
@app.post("/ask/tasawaff")
async def ask_tasawaff(request: QueryRequest):
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    is_urdu = is_urdu_query(user_query)
    retrieval_query = user_query if is_urdu else translate_english_query_to_urdu(user_query)

    try:
        query_embeddings = embed_fn([retrieval_query])
        search_results = tasawaff_collection.query(
            query_embeddings=query_embeddings,
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tasawwuf Search Error: {str(e)}")

    docs = search_results["documents"][0] if search_results.get("documents") else []
    metas = search_results["metadatas"][0] if search_results.get("metadatas") else []
    dists = search_results["distances"][0] if search_results.get("distances") else []

    dist = float(dists[0]) if dists else None
    print(f"[TASAWWAFF] query={retrieval_query!r} | top_dist={dist} | threshold={BOOK_DIST_THRESHOLD}")

    urdu_fallback = "مطلوبہ موضوع تصوف کے ریکارڈ میں دستیاب نہیں ہے۔"
    english_fallback = "The topic is not available in the Tasawwuf records."

    matched_doc = None
    valid_sources = []
    if docs and dist is not None and metas and dist <= BOOK_DIST_THRESHOLD:
        meta = metas[0]
        matched_doc = docs[0]
        book_name = (
            meta.get("book_title")
            or meta.get("book_name")
            or "راہِ سلوک کے آداب اور حقوقِ شیخ"
        )
        author_name = (
            meta.get("author")
            or "حضرت مولانا شاہ حکیم محمد اختر صاحب رحمۃ اللہ علیہ"
        )
        reference_data = {
            "book_title": book_name,
            "author": author_name,
        }
        valid_sources.append({k: v for k, v in reference_data.items() if v})

    if not valid_sources or not matched_doc:
        return {
            "answer": urdu_fallback if is_urdu else english_fallback,
            "english_translation": english_fallback,
            "sources": [],
        }

    primary_clean_answer = deduplicate_paragraphs(extract_clean_answer(matched_doc))
    english_answer, warning = safe_translate_to_english(primary_clean_answer)

    payload = {
        "answer": primary_clean_answer,
        "english_translation": deduplicate_paragraphs(english_answer) if english_answer else "",
        "sources": valid_sources,
    }
    if warning:
        payload["translation_warning"] = warning

    return payload


# ----------------------------------------------------
# 5. Tazkia data Retrieval Endpoint
# ----------------------------------------------------
@app.post("/ask/tazkia")
async def ask_tazkia(request: QueryRequest):
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    is_urdu = is_urdu_query(user_query)
<<<<<<< HEAD
    retrieval_query = (
        user_query if is_urdu else translate_english_query_to_urdu(user_query)
    )
=======
    retrieval_query = user_query if is_urdu else translate_english_query_to_urdu(user_query)
>>>>>>> origin/main

    try:
        query_embeddings = embed_fn([retrieval_query])
        search_results = tazkia_collection.query(
            query_embeddings=query_embeddings,
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tazkia Search Error: {str(e)}")

    docs = search_results["documents"][0] if search_results.get("documents") else []
    metadatas = search_results["metadatas"][0] if search_results.get("metadatas") else []
    distances = search_results["distances"][0] if search_results.get("distances") else []

    top_dist = float(distances[0]) if distances else None
    print(f"[TAZKIA] query={retrieval_query!r} | top_dist={top_dist} | threshold={BOOK_DIST_THRESHOLD}")

    sources = []
    for document, metadata, distance in zip(docs, metadatas, distances):
        dist_val = float(distance)
        if dist_val > BOOK_DIST_THRESHOLD:
            continue
        sources.append(
            {
                "document_id": metadata.get("document_id"),
                "title": metadata.get("title"),
                "section": metadata.get("section"),
                "topic": metadata.get("topic"),
                "source": metadata.get("source"),
                "language": metadata.get("language"),
                "chunk_id": metadata.get("chunk_id"),
                "possibly_truncated": metadata.get("possibly_truncated", False),
                "distance": round(dist_val, 4),
                "snippet": document,
            }
        )

    if not sources:
<<<<<<< HEAD
        not_found = (
            "متعلقہ مضمون فراہم کردہ تزکیہ مواد میں دستیاب نہیں۔"
            if is_urdu
            else "No relevant passage was found in the Tazkia dataset."
        )
        english_translation, warning = safe_translate_to_english(not_found)
        payload = {
            "answer": not_found,
            "english_translation": english_translation or not_found,
=======
        urdu_fallback = "متعلقہ مضمون فراہم کردہ تزکیہ مواد میں دستیاب نہیں۔"
        english_fallback = "No relevant passage was found in the Tazkia dataset."
        return {
            "answer": urdu_fallback if is_urdu else english_fallback,
            "english_translation": english_fallback,
>>>>>>> origin/main
            "sources": [],
        }

    answer = deduplicate_paragraphs(extract_clean_answer(sources[0]["snippet"]))
    if is_urdu_query(answer):
        english_answer, warning = safe_translate_to_english(answer)
        english_answer = deduplicate_paragraphs(english_answer) if english_answer else ""
    else:
        english_answer, warning = answer, None

    payload = {
        "answer": answer,
        "english_translation": english_answer,
        "sources": sources,
    }
    if warning:
        payload["translation_warning"] = warning
    return payload


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)