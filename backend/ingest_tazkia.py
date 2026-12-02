import argparse
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DEFAULT_CSV_PATH = DATA_DIR / "Tazkia_Data.xlsx - Sheet1.csv"
CHROMA_PATH = BASE_DIR / "chroma_store"
COLLECTION_NAME = "tazkia_collection"
EMBEDDING_MODEL = "BAAI/bge-m3"
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 75
BATCH_SIZE = 64
SOURCE_NAME = "Tazkia_Data.xlsx - Sheet1.csv"
EXCEL_CELL_LIMIT = 32767


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


@dataclass(frozen=True)
class TazkiaDocument:
    row_number: int
    title: str
    content: str
    possibly_truncated: bool


@dataclass(frozen=True)
class TazkiaChunk:
    id: str
    document: str
    metadata: dict[str, str | bool]


def normalize_text(text: str) -> str:
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    normalized_lines = []
    previous_blank = False
    for line in lines:
        if not line:
            if normalized_lines and not previous_blank:
                normalized_lines.append("")
            previous_blank = True
            continue
        normalized_lines.append(line)
        previous_blank = False
    return "\n".join(normalized_lines).strip()


def load_documents(csv_path: Path) -> tuple[list[TazkiaDocument], int]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"title", "content"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError("Tazkia CSV must contain 'title' and 'content' columns.")

        documents = []
        seen_records = set()
        duplicates = 0
        for row_number, row in enumerate(reader, start=1):
            raw_title = row.get("title") or ""
            raw_content = row.get("content") or ""
            title = normalize_text(raw_title)
            content = normalize_text(raw_content)
            if not title or not content:
                raise ValueError(f"Tazkia CSV row {row_number} has a missing title or content.")

            fingerprint = (title, content)
            if fingerprint in seen_records:
                duplicates += 1
                continue
            seen_records.add(fingerprint)
            documents.append(
                TazkiaDocument(
                    row_number=row_number,
                    title=title,
                    content=content,
                    possibly_truncated=len(raw_content.strip()) >= EXCEL_CELL_LIMIT - 1,
                )
            )
    return documents, duplicates


def token_count(text: str, tokenizer: Tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def document_identity(record: TazkiaDocument) -> tuple[str, str]:
    identity_hash = hashlib.sha256(
        f"{record.row_number}\0{record.title}".encode("utf-8")
    ).hexdigest()[:16]
    return f"tazkia_doc_{identity_hash}", identity_hash


def is_heading(
    line: str,
    document_title: str,
    following_lines: list[str],
) -> bool:
    if line == document_title:
        return True
    if (
        len(line) > 90
        or re.search(r"[۔؟?!]$", line)
        or re.match(r"^(سوال|جواب|مسئلہ|مسئله|حديث|حدیث)\b", line)
    ):
        return False
    if re.search(r"[،,:;]", line):
        return False
    return any(len(candidate) > max(60, len(line) * 2) for candidate in following_lines[:3])


def split_long_line(line: str, tokenizer: Tokenizer, max_tokens: int) -> list[str]:
    if token_count(line, tokenizer) <= max_tokens:
        return [line]

    sentences = re.split(r"(?<=[۔؟.!?])\s+", line)
    if len(sentences) == 1:
        return [line]
    return [sentence for sentence in sentences if sentence]


def _trailing_overlap(
    units: list[tuple[str, str]],
    tokenizer: Tokenizer,
    overlap_tokens: int,
) -> list[tuple[str, str]]:
    overlap = []
    count = 0
    for unit in reversed(units):
        unit_tokens = token_count(unit[0], tokenizer)
        if count + unit_tokens > overlap_tokens:
            break
        overlap.insert(0, unit)
        count += unit_tokens
    return overlap


def chunk_document(
    record: TazkiaDocument,
    tokenizer: Tokenizer,
    chunk_size_tokens: int = CHUNK_SIZE_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[TazkiaChunk]:
    document_id, identity_hash = document_identity(record)
    current_heading = record.title
    units: list[tuple[str, str]] = []
    lines = [line for line in record.content.splitlines() if line]

    for index, line in enumerate(lines):
        if is_heading(line, record.title, lines[index + 1:]):
            current_heading = line
            continue
        units.extend(
            (unit, current_heading)
            for unit in split_long_line(line, tokenizer, chunk_size_tokens)
        )
    if not units:
        units.append((record.content, current_heading))

    chunks = []
    pending: list[tuple[str, str]] = []
    pending_tokens = 0

    def save_chunk(section_units: list[tuple[str, str]]) -> None:
        section = section_units[0][1]
        context = [record.title]
        if section and section != record.title:
            context.append(section)
        body = []
        current_section = section
        for text, unit_section in section_units:
            if unit_section != current_section:
                body.append(unit_section)
                current_section = unit_section
            body.append(text)
        document_text = "\n".join(context + body)
        chunk_number = len(chunks) + 1
        chunk_id = f"tazkia_{identity_hash}_{chunk_number:04d}"
        chunks.append(
            TazkiaChunk(
                id=chunk_id,
                document=document_text,
                metadata={
                    "document_id": document_id,
                    "title": record.title,
                    "section": section,
                    "topic": section,
                    "source": SOURCE_NAME,
                    "language": "ur",
                    "chunk_id": chunk_id,
                    "possibly_truncated": record.possibly_truncated,
                },
            )
        )

    for unit in units:
        unit_tokens = token_count(unit[0], tokenizer)
        if pending and pending_tokens + unit_tokens > chunk_size_tokens:
            save_chunk(pending)
            pending = _trailing_overlap(pending, tokenizer, overlap_tokens)
            pending_tokens = sum(token_count(part[0], tokenizer) for part in pending)
        pending.append(unit)
        pending_tokens += unit_tokens
    if pending:
        save_chunk(pending)
    return chunks


def load_tokenizer() -> Tokenizer:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=True)


def run_tazkia_ingestion(csv_path: Path = DEFAULT_CSV_PATH) -> int:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Tazkia CSV not found: {csv_path}")

    records, duplicate_count = load_documents(csv_path)
    tokenizer = load_tokenizer()
    chunks_by_document = {}
    for record in records:
        document_id, _ = document_identity(record)
        chunks_by_document[document_id] = chunk_document(record, tokenizer)

    print(
        f"Prepared {len(records)} documents and "
        f"{sum(len(chunks) for chunks in chunks_by_document.values())} chunks; "
        f"skipped {duplicate_count} duplicate rows."
    )
    truncated_count = sum(record.possibly_truncated for record in records)
    if truncated_count:
        print(
            f"Warning: {truncated_count} records are at the Excel cell-length limit "
            "and may already be truncated in the CSV."
        )

    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    for document_id, chunks in chunks_by_document.items():
        current = collection.get(where={"document_id": document_id}, include=[])
        existing_ids = set(current["ids"])
        desired_ids = {chunk.id for chunk in chunks}

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.document for chunk in batch],
                metadatas=[chunk.metadata for chunk in batch],
            )

        stale_ids = existing_ids - desired_ids
        if stale_ids:
            collection.delete(ids=sorted(stale_ids))

    print(f"Tazkia ingestion complete. Collection now contains {collection.count()} chunks.")
    return sum(len(chunks) for chunks in chunks_by_document.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the Tazkia Urdu dataset into ChromaDB.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Path to the Tazkia CSV.")
    args = parser.parse_args()
    run_tazkia_ingestion(args.csv)


if __name__ == "__main__":
    main()
