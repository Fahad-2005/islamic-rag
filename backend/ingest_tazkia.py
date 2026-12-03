import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DEFAULT_JSON_PATH = DATA_DIR / "tazkia_data.json"
CHROMA_PATH = BASE_DIR / "chroma_store"
COLLECTION_NAME = "tazkia_collection"
EMBEDDING_MODEL = "BAAI/bge-m3"
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 75
BATCH_SIZE = 16
EXCEL_CELL_LIMIT = 32767


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...
    def decode(self, token_ids: list[int], skip_special_tokens: bool = ...) -> str: ...


@dataclass(frozen=True)
class TazkiaDocument:
    row_number: int
    title: str
    content: str
    source_url: str
    possibly_truncated: bool


@dataclass(frozen=True)
class TazkiaChunk:
    id: str
    document: str
    metadata: dict[str, str | bool | int]


def normalize_text(text: str) -> str:
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    normalized_lines: list[str] = []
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


def load_documents(json_path: Path) -> tuple[list[TazkiaDocument], int]:
    with json_path.open("r", encoding="utf-8-sig") as json_file:
        rows = json.load(json_file)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Tazkia JSON must be a non-empty array of records.")

    documents: list[TazkiaDocument] = []
    seen_records: set[tuple[str, str, str]] = set()
    duplicates = 0

    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Tazkia JSON record {row_number} must be an object.")

        raw_title = row.get("title")
        raw_content = row.get("content")
        raw_source_url = row.get("source")
        if not all(isinstance(value, str) for value in (raw_title, raw_content, raw_source_url)):
            raise ValueError(
                f"Tazkia JSON record {row_number} must contain string fields "
                "'title', 'content', and 'source'."
            )

        title = normalize_text(raw_title)
        content = normalize_text(raw_content)
        source_url = raw_source_url.strip()
        parsed_url = urlparse(source_url)

        if not title or not content:
            raise ValueError(
                f"Tazkia JSON record {row_number} has a missing title or content."
            )
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(
                f"Tazkia JSON record {row_number} has an invalid source URL."
            )

        ends_with_ellipsis = content.endswith("...") or content.endswith("…")
        hit_excel_limit = len(raw_content.strip()) >= EXCEL_CELL_LIMIT - 1
        default_truncated = hit_excel_limit or ends_with_ellipsis

        possibly_truncated = row.get("possibly_truncated", default_truncated)
        if not isinstance(possibly_truncated, bool):
            raise ValueError(
                f"Tazkia JSON record {row_number} has an invalid possibly_truncated value."
            )
        if ends_with_ellipsis:
            possibly_truncated = True

        fingerprint = (title, content, source_url)
        if fingerprint in seen_records:
            duplicates += 1
            continue
        seen_records.add(fingerprint)

        documents.append(
            TazkiaDocument(
                row_number=row_number,
                title=title,
                content=content,
                source_url=source_url,
                possibly_truncated=possibly_truncated,
            )
        )

    return documents, duplicates


def token_count(text: str, tokenizer: Tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def document_identity(record: TazkiaDocument) -> tuple[str, str]:
    identity_hash = hashlib.sha256(
        f"{record.title}\0{record.source_url}\0{record.row_number}".encode("utf-8")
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
        len(line) > 80
        or re.search(r"[۔؟?!]$", line)
        or re.match(r"^(سوال|جواب|مسئلہ|مسئله|حديث|حدیث)\b", line)
        or re.search(r"\b(سوال|جواب|مسئلہ|مسئله)\s*[۔.]", line)
    ):
        return False
    if re.search(r"[،,;]", line):
        return False
    return any(len(candidate) > max(50, int(len(line) * 1.8)) for candidate in following_lines[:3])


def split_by_token_window(line: str, tokenizer: Tokenizer, max_tokens: int) -> list[str]:
    token_ids = tokenizer.encode(line, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [line]

    pieces: list[str] = []
    for start in range(0, len(token_ids), max_tokens):
        window_ids = token_ids[start : start + max_tokens]
        piece = normalize_text(tokenizer.decode(window_ids, skip_special_tokens=True))
        if piece:
            pieces.append(piece)
    return pieces or [line]


def split_long_line(line: str, tokenizer: Tokenizer, max_tokens: int) -> list[str]:
    if token_count(line, tokenizer) <= max_tokens:
        return [line]

    sentences = [s.strip() for s in re.split(r"(?<=[۔؟.!?])\s+", line) if s.strip()]
    if len(sentences) <= 1:
        return split_by_token_window(line, tokenizer, max_tokens)

    units: list[str] = []
    for sentence in sentences:
        if token_count(sentence, tokenizer) > max_tokens:
            units.extend(split_by_token_window(sentence, tokenizer, max_tokens))
        else:
            units.append(sentence)
    return units


def _trailing_overlap(
    units: list[tuple[str, str]],
    tokenizer: Tokenizer,
    overlap_tokens: int,
) -> list[tuple[str, str]]:
    overlap: list[tuple[str, str]] = []
    count = 0
    for unit in reversed(units):
        unit_tokens = token_count(unit[0], tokenizer)
        if unit_tokens > overlap_tokens and not overlap:
            break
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
        if is_heading(line, record.title, lines[index + 1 :]):
            current_heading = line
            continue
        units.extend(
            (unit, current_heading)
            for unit in split_long_line(line, tokenizer, chunk_size_tokens)
        )

    if not units:
        units.append((record.content, current_heading))

    chunks: list[TazkiaChunk] = []
    pending: list[tuple[str, str]] = []
    pending_tokens = 0

    def save_chunk(section_units: list[tuple[str, str]]) -> None:
        section = section_units[0][1]
        context = [record.title]
        if section and section != record.title:
            context.append(section)

        body: list[str] = []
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
                    "row_number": record.row_number,
                    "title": record.title,
                    "section": section,
                    "topic": section,
                    "source": record.source_url,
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

    try:
        return AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=False)


def run_tazkia_ingestion(json_path: Path = DEFAULT_JSON_PATH) -> int:
    if not json_path.is_file():
        raise FileNotFoundError(f"Tazkia JSON not found: {json_path}")

    records, duplicate_count = load_documents(json_path)
    tokenizer = load_tokenizer()

    chunks_by_document: dict[str, list[TazkiaChunk]] = {}
    for record in records:
        document_id, _ = document_identity(record)
        chunks_by_document[document_id] = chunk_document(record, tokenizer)

    total_chunks = sum(len(chunks) for chunks in chunks_by_document.values())
    print(
        f"Prepared {len(records)} documents and {total_chunks} chunks; "
        f"skipped {duplicate_count} duplicate rows."
    )

    truncated_count = sum(record.possibly_truncated for record in records)
    if truncated_count:
        print(
            f"Warning: {truncated_count} records are flagged as possibly_truncated "
            "(at Excel cell limit or ending with ellipsis)."
        )

    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids_by_document: dict[str, set[str]] = {}
    desired_ids_by_document: dict[str, set[str]] = {}
    all_chunks: list[TazkiaChunk] = []

    for document_id, chunks in chunks_by_document.items():
        current = collection.get(where={"document_id": document_id}, include=[])
        existing_ids_by_document[document_id] = set(current["ids"])
        desired_ids_by_document[document_id] = {chunk.id for chunk in chunks}
        all_chunks.extend(chunks)

    for start in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[start : start + BATCH_SIZE]
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            documents=[chunk.document for chunk in batch],
            metadatas=[chunk.metadata for chunk in batch],
        )
        print(
            f"Upserted {min(start + len(batch), len(all_chunks))}/{len(all_chunks)} chunks.",
            flush=True,
        )

    for document_id, existing_ids in existing_ids_by_document.items():
        desired_ids = desired_ids_by_document[document_id]
        stale_ids = existing_ids - desired_ids
        if stale_ids:
            collection.delete(ids=sorted(stale_ids))

    print(f"Tazkia ingestion complete. Collection now contains {collection.count()} chunks.")
    return total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the Tazkia Urdu dataset into ChromaDB.")
    parser.add_argument(
        "--json",
        type=Path,
        default=DEFAULT_JSON_PATH,
        help="Path to the Tazkia JSON file (e.g., data/tazkia_chunks.json or data/tazkia_data.json).",
    )
    args = parser.parse_args()
    run_tazkia_ingestion(args.json)


if __name__ == "__main__":
    main()