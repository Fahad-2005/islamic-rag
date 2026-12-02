import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ingest_tazkia import (
    DEFAULT_CSV_PATH,
    TazkiaDocument,
    chunk_document,
    load_documents,
    normalize_text,
    run_tazkia_ingestion,
)


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


class FakeCollection:
    def __init__(self):
        self.records = {}

    def get(self, where, include):
        document_id = where["document_id"]
        return {
            "ids": [
                chunk_id
                for chunk_id, record in self.records.items()
                if record["metadata"]["document_id"] == document_id
            ]
        }

    def upsert(self, ids, documents, metadatas):
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            self.records[chunk_id] = {"document": document, "metadata": metadata}

    def delete(self, ids):
        for chunk_id in ids:
            self.records.pop(chunk_id, None)

    def count(self):
        return len(self.records)


class TazkiaIngestionTests(unittest.TestCase):
    def test_normalize_text_preserves_urdu_and_removes_extra_whitespace(self):
        self.assertEqual(
            normalize_text("\ufeff  اردو   متن \r\n\n\nعربی متن  "),
            "اردو متن\n\nعربی متن",
        )

    def test_chunks_retain_document_title_and_section_with_overlap(self):
        record = TazkiaDocument(
            row_number=1,
            title="اصل عنوان",
            content="باب اول\n" + " ".join(f"لفظ{i}۔" for i in range(1, 21)),
            possibly_truncated=False,
        )

        chunks = chunk_document(
            record,
            WordTokenizer(),
            chunk_size_tokens=5,
            overlap_tokens=2,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.document.startswith("اصل عنوان\nباب اول\n") for chunk in chunks))
        self.assertTrue(all(chunk.metadata["title"] == "اصل عنوان" for chunk in chunks))
        self.assertTrue(all(chunk.metadata["section"] == "باب اول" for chunk in chunks))
        self.assertEqual(chunks[0].document.splitlines()[-2:], ["لفظ4۔", "لفظ5۔"])
        self.assertEqual(chunks[1].document.splitlines()[2:4], ["لفظ4۔", "لفظ5۔"])
        self.assertEqual(chunks[0].id, chunks[0].metadata["chunk_id"])

    def test_same_title_in_different_rows_has_distinct_document_ids(self):
        first = TazkiaDocument(1, "عنوان", "مضمون", False)
        second = TazkiaDocument(2, "عنوان", "مضمون مختلف", False)

        first_chunk = chunk_document(first, WordTokenizer())[0]
        second_chunk = chunk_document(second, WordTokenizer())[0]

        self.assertNotEqual(
            first_chunk.metadata["document_id"],
            second_chunk.metadata["document_id"],
        )

    def test_loads_supplied_dataset_without_missing_or_duplicate_rows(self):
        records, duplicates = load_documents(Path(DEFAULT_CSV_PATH))

        self.assertEqual(len(records), 27)
        self.assertEqual(duplicates, 0)
        self.assertTrue(all(record.title and record.content for record in records))
        self.assertTrue(any(record.possibly_truncated for record in records))

    def test_reingestion_upserts_existing_chunk_ids(self):
        record = TazkiaDocument(1, "عنوان", "مضمون", False)
        collection = FakeCollection()
        client = type(
            "FakeClient",
            (),
            {"get_or_create_collection": lambda self, **kwargs: collection},
        )()

        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "dataset.csv"
            csv_path.write_text("title,content\nعنوان,مضمون\n", encoding="utf-8")
            with (
                patch("ingest_tazkia.load_documents", return_value=([record], 0)),
                patch("ingest_tazkia.load_tokenizer", return_value=WordTokenizer()),
                patch("ingest_tazkia.SentenceTransformerEmbeddingFunction"),
                patch("ingest_tazkia.chromadb.PersistentClient", return_value=client),
            ):
                run_tazkia_ingestion(csv_path)
                first_ids = set(collection.records)
                run_tazkia_ingestion(csv_path)

        self.assertEqual(set(collection.records), first_ids)
        self.assertEqual(collection.count(), len(first_ids))


if __name__ == "__main__":
    unittest.main()
