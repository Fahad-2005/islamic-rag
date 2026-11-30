import gc
import json
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

JSON_PATH = PROJECT_ROOT / "data" / "tasawaff_data.json"
CHROMA_PATH = str(SCRIPT_DIR / "chroma_store")

COLLECTION_NAME = "tasawaff_book"
BATCH_SIZE = 4

BOOK_TITLE = "راہِ سلوک کے آداب اور حقوقِ شیخ"
AUTHOR = "حضرت مولانا شاہ حکیم محمد اختر صاحب رحمۃ اللہ علیہ"


def main():
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"JSON not found at: {JSON_PATH}")

    with open(JSON_PATH, mode="r", encoding="utf-8") as f:
        records = json.load(f)

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    embed_fn = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])

    ids, docs, metas = [], [], []
    for idx, item in enumerate(records, start=1):
        rec_num = item.get("id", idx)
        rec_id = f"tsw_{rec_num}"
        if rec_id in existing_ids:
            continue

        chapter = str(item.get("chapter") or "").strip()
        section = str(item.get("section") or "").strip()
        content = str(item.get("content") or "").strip()
        if not section or not content:
            continue

        doc_text = (
            f"کتاب: {BOOK_TITLE}\n"
            f"مصنف: {AUTHOR}\n"
            f"باب: {chapter}\n"
            f"عنوان: {section}\n"
            f"{content}"
        )

        ids.append(rec_id)
        docs.append(doc_text)
        metas.append({
            "book_title": BOOK_TITLE,
            "author": AUTHOR,
            "chapter": chapter,
            "section": section,
            "record_id": str(rec_num),
        })

    total = len(ids)
    print(f"Found {total} new records to add into '{COLLECTION_NAME}'...")

    for i in range(0, total, BATCH_SIZE):
        collection.add(
            ids=ids[i : i + BATCH_SIZE],
            documents=docs[i : i + BATCH_SIZE],
            metadatas=metas[i : i + BATCH_SIZE],
        )
        if (i // BATCH_SIZE) % 5 == 0 or i + BATCH_SIZE >= total:
            print(f"Indexed {min(i + BATCH_SIZE, total)} / {total}")
        gc.collect()

    print(f"Done. '{COLLECTION_NAME}' total count: {collection.count()}")


if __name__ == "__main__":
    main()