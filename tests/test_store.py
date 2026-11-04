"""Tests for the vector store. No network, no model downloads."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.embedders import HashingEmbedder  # noqa: E402
from rag.store import VectorStore, cosine  # noqa: E402
from rag.types import Chunk  # noqa: E402


def chunk(text, source="doc.md", index=0):
    return Chunk(text=text, source=source, index=index)


class CosineTests(unittest.TestCase):

    def test_identical_vectors_score_one(self):
        self.assertAlmostEqual(cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0, places=6)

    def test_orthogonal_vectors_score_zero(self):
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0, places=6)

    def test_zero_vector_scores_zero(self):
        self.assertEqual(cosine([0.0, 0.0], [1.0, 1.0]), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cosine([1.0, 2.0], [1.0])


class VectorStoreTests(unittest.TestCase):

    def setUp(self):
        self.embedder = HashingEmbedder(dim=256)
        self.store = VectorStore()
        texts = [
            "Telescope bookings are free for students.",
            "The dome closes at 23:00 on open nights.",
            "Lightning alerts last thirty minutes.",
        ]
        self.store.add([chunk(t, index=i) for i, t in enumerate(texts)], self.embedder.embed(texts))

    def test_search_returns_best_match_first(self):
        results = self.store.search(self.embedder.embed(["student telescope bookings"])[0], top_k=3)
        self.assertTrue(results)
        self.assertLessEqual(len(results), 3)
        self.assertIn("bookings", results[0].text)
        scores = [item.score for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_negative_similarity_is_dropped_by_default(self):
        # A chunk whose vector opposes the query scores -1 and must not reach the context block, since the default floor is 0.0.
        store = VectorStore()
        store.add([chunk("opposite"), chunk("aligned")], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        results = store.search([1.0, 0.0, 0.0], top_k=5)
        self.assertEqual([item.text for item in results], ["aligned"])

    def test_a_floor_of_zero_keeps_zero_scoring_chunks(self):
        # Documented behaviour: the floor is inclusive, so an orthogonal chunk (score 0.0) still comes back.
        store = VectorStore()
        store.add([chunk("orthogonal")], [[0.0, 1.0, 0.0]])
        results = store.search([1.0, 0.0, 0.0], top_k=5)
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0].score, 0.0, places=6)

    def test_top_k_is_respected(self):
        results = self.store.search(self.embedder.embed(["dome"])[0], top_k=1)
        self.assertEqual(len(results), 1)

    def test_min_score_filters_results(self):
        results = self.store.search(
            self.embedder.embed(["completely unrelated words"])[0],
            top_k=3,
            min_score=0.9,
        )
        self.assertEqual(results, [])

    def test_nothing_indexed_returns_nothing(self):
        self.assertEqual(VectorStore().search(self.embedder.embed(["anything"])[0]), [])

    def test_dimension_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.store.add([chunk("new text")], [[0.0] * 99])

    def test_count_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.store.add([chunk("a"), chunk("b")], self.embedder.embed(["only one"]))

    def test_invalid_top_k_raises(self):
        with self.assertRaises(ValueError):
            self.store.search(self.embedder.embed(["dome"])[0], top_k=0)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.json")
            self.store.save(path)
            reloaded = VectorStore.load(path)

            self.assertEqual(len(reloaded), len(self.store))
            self.assertEqual(reloaded.dim, self.store.dim)

            query = self.embedder.embed(["student telescope bookings"])[0]
            before = self.store.search(query, top_k=2)
            after = reloaded.search(query, top_k=2)
            self.assertEqual([r.text for r in before], [r.text for r in after])
            self.assertAlmostEqual(before[0].score, after[0].score, places=6)

    def test_clear_empties_the_store(self):
        self.store.clear()
        self.assertEqual(len(self.store), 0)
        self.assertIsNone(self.store.dim)

    def test_remove_source_drops_only_that_source(self):
        self.store.add([chunk("second doc", source="other.md", index=0)],
                       self.embedder.embed(["second doc"]))
        removed = self.store.remove_source("doc.md")
        self.assertEqual(removed, 3)
        self.assertEqual(len(self.store), 1)
        self.assertEqual(self.store.chunks[0].source, "other.md")

    def test_remove_source_with_no_match_removes_nothing(self):
        before = len(self.store)
        removed = self.store.remove_source("nope.md")
        self.assertEqual(removed, 0)
        self.assertEqual(len(self.store), before)

    def test_save_leaves_no_temp_file_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.json")
            self.store.save(path)
            names = os.listdir(tmp)
            self.assertEqual(names, ["index.json"])

    def test_save_is_atomic_on_a_failing_encode(self):
        # A payload that json cannot serialise must not leave a half written
        # file at the destination path, since that would look like a valid
        # but truncated index the next time something tries to load it.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.json")
            store = VectorStore()
            store.add([chunk("bad")], [[0.0, 1.0]])
            store._vectors[0] = [object()]  # not json serialisable
            with self.assertRaises(TypeError):
                store.save(path)
            self.assertEqual(os.listdir(tmp), [])

    def test_stats(self):
        store = VectorStore()
        c1 = Chunk(text="a" * 100, source="s1", index=0, start=0, metadata={})
        c2 = Chunk(text="b" * 200, source="s2", index=0, start=0, metadata={})
        store.add([c1, c2], [[0.1]*3, [0.2]*3])
        stats = store.stats()
        self.assertEqual(stats["source_count"], 2)
        self.assertEqual(stats["chunk_count"], 2)
        self.assertEqual(stats["avg_chunk_length"], 150.0)
        self.assertEqual(stats["embedding_dimension"], 3)


class LoadValidationTests(unittest.TestCase):

    # A damaged index file must fail with the path in the message, not a
    # KeyError or TypeError from somewhere inside the loader.

    def _write(self, tmp, payload):
        path = os.path.join(tmp, "index.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(payload)
        return path

    def test_truncated_json_names_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, '{"version": 1, "entries": [')
            with self.assertRaises(ValueError) as caught:
                VectorStore.load(path)
            self.assertIn(path, str(caught.exception))

    def test_json_array_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "[1, 2, 3]")
            with self.assertRaises(ValueError) as caught:
                VectorStore.load(path)
            self.assertIn("list", str(caught.exception))

    def test_non_list_entries_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, '{"version": 1, "dim": 2, "entries": {"a": 1}}')
            with self.assertRaises(ValueError) as caught:
                VectorStore.load(path)
            self.assertIn("entries", str(caught.exception))

    def test_entry_missing_a_field_reports_its_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                "version": 1,
                "dim": 2,
                "entries": [
                    {"text": "ok", "source": "a.md", "index": 0, "vector": [1.0, 0.0]},
                    {"text": "broken", "source": "b.md", "vector": [1.0, 0.0]},
                ],
            }
            path = self._write(tmp, json.dumps(payload))
            with self.assertRaises(ValueError) as caught:
                VectorStore.load(path)
            message = str(caught.exception)
            self.assertIn("entry 1", message)
            self.assertIn("index", message)


if __name__ == "__main__":
    unittest.main()