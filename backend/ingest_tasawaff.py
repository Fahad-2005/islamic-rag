import json
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
CHROMA_PATH = BASE_DIR / "chroma_store"
COLLECTION_NAME = "tasawaff_book"

SALOOK_BOOK_NAME = "سلوکِ سلیمانی"
SALOOK_AUTHOR = "Maulana Muhammad Ashraf Khan Sulemani"


def format_reference(metadata: dict) -> dict:
    """Return only book name and author name."""
    return {
        "book_name": (metadata.get("book_name") or "").strip(),
        "author": (metadata.get("author") or "").strip(),
    }


def load_tasawaff_data(path: Path):
    if not path.exists():
        return [], [], []
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)

    ids, documents, metadatas = [], [], []
    for idx, item in enumerate(items):
        text = (item.get("text") or "").strip()
        if not text:
            continue
        rec_id = f"tasawaff_{item.get('id', idx)}"
        book_name = (
            item.get("book_name")
            or item.get("book_title")
            or item.get("book")
            or ""
        ).strip()
        author = (item.get("author") or "").strip()

        ids.append(rec_id)
        documents.append(text)
        metadatas.append({
            "category": "tasawaff",
            "book_name": book_name,
            "author": author,
        })
    return ids, documents, metadatas


def load_final_chunks(path: Path):
    if not path.exists():
        return [], [], []
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)

    ids, documents, metadatas = [], [], []
    for idx, item in enumerate(items):
        text = (item.get("text") or "").strip()
        if not text:
            continue
        chunk_num = item.get("chunk_id", idx)
        rec_id = f"salook_{chunk_num}"
        book_name = (
            item.get("book_name")
            or item.get("book_title")
            or SALOOK_BOOK_NAME
        ).strip()

        ids.append(rec_id)
        documents.append(text)
        metadatas.append({
            "category": "tasawaff",
            "book_name": book_name,
            "author": SALOOK_AUTHOR,
        })
    return ids, documents, metadatas


def ingest_tasawaff():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    all_ids, all_docs, all_metas = [], [], []

    for loader, file_path in [
        (load_tasawaff_data, DATA_DIR / "tasawaff_data.json"),
        (load_final_chunks, DATA_DIR / "final_chunks.json"),
    ]:
        ids, docs, metas = loader(file_path)
        all_ids.extend(ids)
        all_docs.extend(docs)
        all_metas.extend(metas)

    if not all_ids:
        print("No Tasawaff records found to ingest.")
        return

    collection.upsert(ids=all_ids, documents=all_docs, metadatas=all_metas)
    print(f"Upserted {len(all_ids)} chunks into '{COLLECTION_NAME}'. Total count: {collection.count()}")


if __name__ == "__main__":
    ingest_tasawaff()