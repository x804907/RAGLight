import os
import unittest
from unittest.mock import patch
from langchain_core.documents import Document

from raglight.rag.context_optimizer import ContextOptimizer, optimize_context


class TestContextOptimizerDeduplication(unittest.TestCase):
    def test_exact_duplicate_removal(self):
        optimizer = ContextOptimizer(enable=True)
        docs = [
            Document(page_content="This is chunk 1.", metadata={"source": "doc1"}),
            Document(page_content="This is chunk 1.", metadata={"source": "doc1"}),
            Document(page_content="This is chunk 2.", metadata={"source": "doc2"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].page_content, "This is chunk 1.")
        self.assertEqual(result[1].page_content, "This is chunk 2.")

    def test_exact_duplicate_with_different_sources(self):
        optimizer = ContextOptimizer(enable=True)
        docs = [
            Document(page_content="Same content.", metadata={"source": "doc1"}),
            Document(page_content="Same content.", metadata={"source": "doc2"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 1)

    def test_near_duplicate_removal(self):
        optimizer = ContextOptimizer(enable=True)
        content1 = "This is a very long content that will be considered almost identical. " * 10
        content2 = content1 + " minor difference"
        docs = [
            Document(page_content=content1, metadata={"source": "doc1"}),
            Document(page_content=content2, metadata={"source": "doc1"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 1)

    def test_no_duplicates_unchanged(self):
        optimizer = ContextOptimizer(enable=True)
        docs = [
            Document(page_content="Unique content 1.", metadata={"source": "doc1"}),
            Document(page_content="Unique content 2.", metadata={"source": "doc2"}),
            Document(page_content="Unique content 3.", metadata={"source": "doc3"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 3)

    def test_empty_list(self):
        optimizer = ContextOptimizer(enable=True)
        result = optimizer.optimize([])
        self.assertEqual(result, [])

    def test_single_document(self):
        optimizer = ContextOptimizer(enable=True)
        doc = Document(page_content="Single chunk.", metadata={"source": "doc1"})
        result = optimizer.optimize([doc])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].page_content, "Single chunk.")


class TestContextOptimizerAdjacentMerge(unittest.TestCase):
    def test_adjacent_chunks_from_same_source_with_overlap(self):
        optimizer = ContextOptimizer(enable=True)
        overlap_text = "This is the overlapping part that connects the two chunks."
        chunk1 = f"First part of the document. {overlap_text}"
        chunk2 = f"{overlap_text} Second part of the document."
        docs = [
            Document(page_content=chunk1, metadata={"source": "doc1"}),
            Document(page_content=chunk2, metadata={"source": "doc1"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 1)
        self.assertIn("First part", result[0].page_content)
        self.assertIn("Second part", result[0].page_content)
        self.assertEqual(result[0].page_content.count(overlap_text), 1)

    def test_no_merge_different_sources(self):
        optimizer = ContextOptimizer(enable=True)
        overlap_text = "This is the overlapping text."
        docs = [
            Document(page_content=f"Chunk 1. {overlap_text}", metadata={"source": "doc1"}),
            Document(page_content=f"{overlap_text} Chunk 2.", metadata={"source": "doc2"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 2)

    def test_no_merge_small_overlap(self):
        optimizer = ContextOptimizer(enable=True)
        small_overlap = "short"
        docs = [
            Document(page_content=f"Chunk 1 ends with {small_overlap}", metadata={"source": "doc1"}),
            Document(page_content=f"{small_overlap} Chunk 2 starts", metadata={"source": "doc1"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 2)

    def test_merge_preserves_metadata(self):
        optimizer = ContextOptimizer(enable=True)
        overlap_text = "x" * 100
        docs = [
            Document(page_content=f"Part1. {overlap_text}", metadata={"source": "doc1", "extra": "value1"}),
            Document(page_content=f"{overlap_text} Part2.", metadata={"source": "doc1", "extra": "value2"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].metadata["source"], "doc1")


class TestContextOptimizerSorting(unittest.TestCase):
    def test_same_source_chunks_grouped_together(self):
        optimizer = ContextOptimizer(enable=True)
        docs = [
            Document(page_content="doc1 chunk1", metadata={"source": "doc1"}),
            Document(page_content="doc2 chunk1", metadata={"source": "doc2"}),
            Document(page_content="doc1 chunk2", metadata={"source": "doc1"}),
        ]
        result = optimizer.optimize(docs)
        sources = [doc.metadata["source"] for doc in result]
        self.assertTrue(sources == ["doc1", "doc1", "doc2"] or sources == ["doc2", "doc1", "doc1"])

    def test_sorting_stability_preserves_original_order_for_same_priority(self):
        optimizer = ContextOptimizer(enable=True)
        docs = [
            Document(page_content="A", metadata={"source": "doc1"}),
            Document(page_content="B", metadata={"source": "doc1"}),
            Document(page_content="C", metadata={"source": "doc1"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(result[0].page_content, "A")
        self.assertEqual(result[1].page_content, "B")
        self.assertEqual(result[2].page_content, "C")

    def test_different_sources_sorted_by_earliest_appearance(self):
        optimizer = ContextOptimizer(enable=True)
        docs = [
            Document(page_content="docA first", metadata={"source": "docA"}),
            Document(page_content="docB first", metadata={"source": "docB"}),
            Document(page_content="docA second", metadata={"source": "docA"}),
        ]
        result = optimizer.optimize(docs)
        self.assertEqual(result[0].metadata["source"], "docA")
        self.assertEqual(result[1].metadata["source"], "docA")
        self.assertEqual(result[2].metadata["source"], "docB")


class TestContextOptimizerToggle(unittest.TestCase):
    def test_optimizer_disabled_by_default(self):
        optimizer = ContextOptimizer()
        self.assertFalse(optimizer.is_enabled)

    def test_optimizer_enabled_with_env_var(self):
        with patch.dict(os.environ, {"RAGLIGHT_CONTEXT_OPTIMIZE": "1"}):
            optimizer = ContextOptimizer()
            self.assertTrue(optimizer.is_enabled)

    def test_optimizer_disabled_with_env_var_0(self):
        with patch.dict(os.environ, {"RAGLIGHT_CONTEXT_OPTIMIZE": "0"}):
            optimizer = ContextOptimizer()
            self.assertFalse(optimizer.is_enabled)

    def test_disabled_optimizer_returns_unchanged(self):
        docs = [
            Document(page_content="Same", metadata={"source": "doc1"}),
            Document(page_content="Same", metadata={"source": "doc2"}),
        ]
        optimizer = ContextOptimizer(enable=False)
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 2)

    def test_enabled_optimizer_removes_duplicates(self):
        docs = [
            Document(page_content="Same", metadata={"source": "doc1"}),
            Document(page_content="Same", metadata={"source": "doc2"}),
        ]
        optimizer = ContextOptimizer(enable=True)
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 1)

    def test_optimize_context_function_with_enable_true(self):
        docs = [
            Document(page_content="Dup", metadata={"source": "doc1"}),
            Document(page_content="Dup", metadata={"source": "doc2"}),
        ]
        result = optimize_context(docs, enable=True)
        self.assertEqual(len(result), 1)

    def test_optimize_context_function_with_enable_false(self):
        docs = [
            Document(page_content="Dup", metadata={"source": "doc1"}),
            Document(page_content="Dup", metadata={"source": "doc2"}),
        ]
        result = optimize_context(docs, enable=False)
        self.assertEqual(len(result), 2)


class TestContextOptimizerErrorHandling(unittest.TestCase):
    def test_exception_falls_back_to_original(self):
        from raglight.rag.context_optimizer import ContextOptimizer
        
        class FaultyOptimizer(ContextOptimizer):
            def _deduplicate(self, chunks):
                raise RuntimeError("Simulated error")
        
        docs = [
            Document(page_content="Chunk 1", metadata={"source": "doc1"}),
            Document(page_content="Chunk 2", metadata={"source": "doc2"}),
        ]
        optimizer = FaultyOptimizer(enable=True)
        result = optimizer.optimize(docs)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].page_content, "Chunk 1")
        self.assertEqual(result[1].page_content, "Chunk 2")

    def test_none_documents_handling(self):
        optimizer = ContextOptimizer(enable=True)
        with self.assertRaises(TypeError):
            optimizer.optimize(None)


if __name__ == "__main__":
    unittest.main()
