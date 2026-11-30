import csv
import gc
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

CSV_PATH = PROJECT_ROOT / "data" / "final_chunks_updated.csv"
CHROMA_PATH = str(SCRIPT_DIR / "chroma_store")

COLLECTION_NAME = "bahishti_zewar"
BATCH_SIZE = 4

BOOK_TITLE = "بہشتی زیور"
AUTHOR = "حکیم الامت مجدد ملت مولانا اشرف علی تھانوی نور اللہ مرقدہ"


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found at: {CSV_PATH}")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    embed_fn = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])

    ids, docs, metas = [], [], []
    with open(CSV_PATH, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            chunk_val = str(row.get("chunk_id") or idx).strip()
            rec_id = f"bz_{chunk_val}"
            if rec_id in existing_ids:
                continue

            heading = (row.get("heading") or "").strip()
            body = (row.get("text") or "").strip()
            if not heading or not body:
                continue

            doc_text = (
                f"کتاب: {BOOK_TITLE}\n"
                f"مصنف: {AUTHOR}\n"
                f"عنوان: {heading}\n"
                f"{body}"
            )

            ids.append(rec_id)
            docs.append(doc_text)
            metas.append({
                "book_title": BOOK_TITLE,
                "author": AUTHOR,
                "heading": heading,
                "chunk_id": chunk_val,
                "paragraph_ids": str(row.get("paragraph_ids") or "").strip(),
            })

    total = len(ids)
    print(f"Found {total} new records to add into '{COLLECTION_NAME}'...")

    for i in range(0, total, BATCH_SIZE):
        collection.add(
            ids=ids[i : i + BATCH_SIZE],
            documents=docs[i : i + BATCH_SIZE],
            metadatas=metas[i : i + BATCH_SIZE],
        )
        if (i // BATCH_SIZE) % 10 == 0 or i + BATCH_SIZE >= total:
            print(f"Indexed {min(i + BATCH_SIZE, total)} / {total}")
        gc.collect()

    print(f"Done. '{COLLECTION_NAME}' total count: {collection.count()}")


if __name__ == "__main__":
    main()
