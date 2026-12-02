import asyncio
import importlib
import sys
import unittest
from unittest.mock import patch


class FakeEmbeddingFunction:
    def __init__(self):
        self.queries = []

    def __call__(self, texts):
        self.queries.extend(texts)
        return [[0.1, 0.2] for _ in texts]


class FakeCollection:
    def __init__(self):
        self.query_arguments = None

    def query(self, **kwargs):
        self.query_arguments = kwargs
        return {
            "documents": [["اصل اردو اقتباس"]],
            "metadatas": [[
                {
                    "document_id": "tazkia_doc_123",
                    "title": "اصل عنوان",
                    "section": "اصل سرخی",
                    "topic": "اصل سرخی",
                    "source": "https://tazkia.example/article",
                    "language": "ur",
                    "chunk_id": "tazkia_123_0001",
                    "possibly_truncated": False,
                }
            ]],
            "distances": [[0.12]],
        }


class FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def get_or_create_collection(self, **kwargs):
        return self.collection


class TazkiaApiTests(unittest.TestCase):
    def setUp(self):
        self.embedding_function = FakeEmbeddingFunction()
        self.collection = FakeCollection()
        fake_client = FakeClient(self.collection)
        sys.modules.pop("main", None)
        with (
            patch(
                "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction",
                return_value=self.embedding_function,
            ),
            patch("chromadb.PersistentClient", return_value=fake_client),
        ):
            self.main = importlib.import_module("main")

    def test_urdu_and_english_queries_retrieve_source_metadata(self):
        queries = ["نماز کے فرائض کیا ہیں؟", "What are the obligations of prayer?"]
        translated_english_query = "نماز کے فرائض کیا ہیں"

        for query in queries:
            with (
                patch.object(
                    self.main,
                    "safe_translate_to_english",
                    return_value=(None, None),
                ),
                patch.object(
                    self.main,
                    "translate_english_query_to_urdu",
                    return_value=translated_english_query,
                ) as translate_query,
            ):
                response = asyncio.run(
                    self.main.ask_tazkia(self.main.QueryRequest(query=query))
                )

            is_urdu = self.main.is_urdu_query(query)
            expected_query = query if is_urdu else translated_english_query
            self.assertEqual(self.embedding_function.queries[-1], expected_query)
            if is_urdu:
                translate_query.assert_not_called()
            else:
                translate_query.assert_called_once_with(query)
            self.assertEqual(response["sources"][0]["title"], "اصل عنوان")
            self.assertEqual(response["sources"][0]["section"], "اصل سرخی")
            self.assertEqual(
                response["sources"][0]["source"],
                "https://tazkia.example/article",
            )
            self.assertEqual(
                self.collection.query_arguments["n_results"],
                3,
            )

    def test_empty_query_is_rejected(self):
        with self.assertRaises(self.main.HTTPException) as error:
            asyncio.run(
                self.main.ask_tazkia(self.main.QueryRequest(query="   "))
            )

        self.assertEqual(error.exception.status_code, 400)

    def test_health_response_includes_tazkia_chunk_count(self):
        self.collection.count = lambda: 5

        response = self.main.health_check()

        self.assertEqual(response["tazkia_collection_count"], 5)


if __name__ == "__main__":
    unittest.main()
