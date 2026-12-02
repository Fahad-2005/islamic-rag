import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ingest_tazkia import (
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
        self.upsert_batches = []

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
        self.upsert_batches.append(ids)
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
            source_url="https://tazkia.example/article",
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
        self.assertTrue(
            all(
                chunk.metadata["source"] == "https://tazkia.example/article"
                for chunk in chunks
            )
        )
        self.assertEqual(chunks[0].document.splitlines()[-2:], ["لفظ4۔", "لفظ5۔"])
        self.assertEqual(chunks[1].document.splitlines()[2:4], ["لفظ4۔", "لفظ5۔"])
        self.assertEqual(chunks[0].id, chunks[0].metadata["chunk_id"])

    def test_same_title_in_different_rows_has_distinct_document_ids(self):
        first = TazkiaDocument(
            1, "عنوان", "مضمون", "https://tazkia.example/article", False
        )
        second = TazkiaDocument(
            2, "عنوان", "مضمون مختلف", "https://tazkia.example/article", False
        )

        first_chunk = chunk_document(first, WordTokenizer())[0]
        second_chunk = chunk_document(second, WordTokenizer())[0]

        self.assertNotEqual(
            first_chunk.metadata["document_id"],
            second_chunk.metadata["document_id"],
        )

    def test_loads_json_records_and_skips_exact_duplicates(self):
        rows = [
            {
                "title": "عنوان",
                "content": "اصل اردو متن",
                "source": "https://tazkia.example/article",
            },
            {
                "title": "عنوان",
                "content": "اصل اردو متن",
                "source": "https://tazkia.example/article",
            },
        ]
        with TemporaryDirectory() as directory:
            json_path = Path(directory) / "dataset.json"
            json_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            records, duplicates = load_documents(json_path)

        self.assertEqual(len(records), 1)
        self.assertEqual(duplicates, 1)
        self.assertEqual(records[0].title, "عنوان")
        self.assertEqual(records[0].content, "اصل اردو متن")
        self.assertEqual(records[0].source_url, "https://tazkia.example/article")

    def test_json_requires_a_valid_source_url(self):
        rows = [{"title": "عنوان", "content": "متن", "source": "not-a-url"}]
        with TemporaryDirectory() as directory:
            json_path = Path(directory) / "dataset.json"
            json_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "invalid source URL"):
                load_documents(json_path)

    def test_reingestion_upserts_existing_chunk_ids(self):
        record = TazkiaDocument(
            1, "عنوان", "مضمون", "https://tazkia.example/article", False
        )
        collection = FakeCollection()
        client = type(
            "FakeClient",
            (),
            {"get_or_create_collection": lambda self, **kwargs: collection},
        )()

        with TemporaryDirectory() as directory:
            json_path = Path(directory) / "dataset.json"
            json_path.write_text(
                json.dumps(
                    [
                        {
                            "title": "عنوان",
                            "content": "مضمون",
                            "source": "https://tazkia.example/article",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with (
                patch("ingest_tazkia.load_documents", return_value=([record], 0)),
                patch("ingest_tazkia.load_tokenizer", return_value=WordTokenizer()),
                patch("ingest_tazkia.SentenceTransformerEmbeddingFunction"),
                patch("ingest_tazkia.chromadb.PersistentClient", return_value=client),
            ):
                run_tazkia_ingestion(json_path)
                first_ids = set(collection.records)
                run_tazkia_ingestion(json_path)

        self.assertEqual(set(collection.records), first_ids)
        self.assertEqual(collection.count(), len(first_ids))

    def test_ingestion_batches_chunks_across_documents(self):
        records = [
            TazkiaDocument(
                row_number=1,
                title="عنوان اول",
                content="مضمون اول",
                source_url="https://tazkia.example/one",
                possibly_truncated=False,
            ),
            TazkiaDocument(
                row_number=2,
                title="عنوان دوم",
                content="مضمون دوم",
                source_url="https://tazkia.example/two",
                possibly_truncated=False,
            ),
        ]
        collection = FakeCollection()
        client = type(
            "FakeClient",
            (),
            {"get_or_create_collection": lambda self, **kwargs: collection},
        )()

        with TemporaryDirectory() as directory:
            json_path = Path(directory) / "dataset.json"
            json_path.write_text("[]", encoding="utf-8")
            with (
                patch("ingest_tazkia.load_documents", return_value=(records, 0)),
                patch("ingest_tazkia.load_tokenizer", return_value=WordTokenizer()),
                patch("ingest_tazkia.SentenceTransformerEmbeddingFunction"),
                patch("ingest_tazkia.chromadb.PersistentClient", return_value=client),
            ):
                run_tazkia_ingestion(json_path)

        self.assertEqual(len(collection.upsert_batches), 1)
        self.assertEqual(collection.count(), 2)


if __name__ == "__main__":
    unittest.main()
