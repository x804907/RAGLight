"""
Incremental indexing tests using mocks/stubs for offline verification.

These tests don't require:
- A running vector database
- An embeddings model
- Network connectivity

They verify the behavior of the incremental indexing logic itself.
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, Mock, patch, call

from langchain_core.documents import Document


def create_test_file(path: str, content: str) -> None:
    """Create a test file with the given content."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


class TestIncrementalManifest(unittest.TestCase):
    """Tests for IncrementalManifest without external dependencies."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.collection_name = "test_collection"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_manifest_creates_correct_path(self):
        """Test that manifest creates the correct file path."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        expected_path = os.path.join(
            self.temp_dir, f"manifest_{self.collection_name}.json"
        )
        self.assertEqual(str(manifest.manifest_path), expected_path)

    def test_manifest_starts_empty(self):
        """Test that a new manifest starts with no records."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        self.assertEqual(len(manifest.records), 0)
        self.assertFalse(manifest.is_dirty())

    def test_update_record_adds_record(self):
        """Test that update_record adds a record to the manifest."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        manifest.update_record(test_file, ["chunk1", "chunk2"], ["class1"])

        self.assertEqual(len(manifest.records), 1)
        self.assertIn(test_file, manifest.records)
        self.assertEqual(manifest.records[test_file].chunk_ids, ["chunk1", "chunk2"])
        self.assertEqual(manifest.records[test_file].class_chunk_ids, ["class1"])
        self.assertTrue(manifest.is_dirty())

    def test_save_and_load_manifest(self):
        """Test that manifest can be saved and loaded correctly."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest1 = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        manifest1.update_record(test_file, ["chunk1"], ["class1"])
        manifest1.save()

        self.assertFalse(manifest1.is_dirty())

        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)

        self.assertEqual(len(manifest2.records), 1)
        self.assertIn(test_file, manifest2.records)
        self.assertEqual(manifest2.records[test_file].chunk_ids, ["chunk1"])

    def test_remove_record_removes_record(self):
        """Test that remove_record removes a record from the manifest."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        manifest.update_record(test_file, ["chunk1"], [])
        self.assertEqual(len(manifest.records), 1)

        removed = manifest.remove_record(test_file)

        self.assertIsNotNone(removed)
        self.assertEqual(len(manifest.records), 0)
        self.assertTrue(manifest.is_dirty())

    def test_plan_ingestion_detects_new_file(self):
        """Test that plan_ingestion correctly identifies new files."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        plan = manifest.plan_ingestion([test_file])

        self.assertEqual(len(plan.files_to_add), 1)
        self.assertIn(test_file, plan.files_to_add)
        self.assertEqual(len(plan.files_unchanged), 0)

    def test_plan_ingestion_detects_unchanged_file(self):
        """Test that plan_ingestion correctly identifies unchanged files."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        manifest.update_record(test_file, ["chunk1"], [])
        manifest.save()

        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        plan = manifest2.plan_ingestion([test_file])

        self.assertEqual(len(plan.files_unchanged), 1)
        self.assertIn(test_file, plan.files_unchanged)
        self.assertEqual(len(plan.files_to_add), 0)

    def test_plan_ingestion_detects_updated_file(self):
        """Test that plan_ingestion correctly identifies updated files."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "content v1")

        manifest.update_record(test_file, ["chunk1"], [])
        manifest.save()

        time.sleep(0.01)
        create_test_file(test_file, "content v2")

        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        plan = manifest2.plan_ingestion([test_file])

        self.assertEqual(len(plan.files_to_update), 1)
        self.assertIn(test_file, plan.files_to_update)

    def test_plan_ingestion_detects_deleted_file(self):
        """Test that plan_ingestion correctly identifies deleted files."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        manifest.update_record(test_file, ["chunk1"], [])

        plan = manifest.plan_ingestion([])

        self.assertEqual(len(plan.files_to_delete), 1)
        self.assertIn(test_file, plan.files_to_delete)

    def test_atomic_save_creates_backup(self):
        """Test that saving creates a backup of the previous version."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        manifest.update_record(test_file, ["chunk1"], [])
        manifest.save()

        backup_path = str(manifest.manifest_path) + manifest.BACKUP_SUFFIX
        self.assertFalse(os.path.exists(backup_path))

        manifest.update_record(test_file, ["chunk2"], [])
        manifest.save()

        self.assertTrue(os.path.exists(backup_path))

    def test_context_manager_saves_on_success(self):
        """Test that the context manager saves on successful exit."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        with manifest:
            manifest.update_record(test_file, ["chunk1"], [])
            self.assertTrue(manifest.is_dirty())

        self.assertFalse(manifest.is_dirty())

        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        self.assertEqual(len(manifest2.records), 1)

    def test_context_manager_does_not_save_on_exception(self):
        """Test that the context manager does NOT save when an exception occurs."""
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "test content")

        try:
            with manifest:
                manifest.update_record(test_file, ["chunk1"], [])
                raise ValueError("Test exception")
        except ValueError:
            pass

        self.assertTrue(manifest.is_dirty())

        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        self.assertEqual(len(manifest2.records), 0)


class TestIncrementalIndexer(unittest.TestCase):
    """Tests for IncrementalIndexer using mocks."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_dir)
        self.collection_name = "test_collection"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_mock_vector_store(
        self,
    ) -> Tuple[MagicMock, Dict[str, List[Document]]]:
        """
        Create a mock vector store that tracks documents by source.

        Returns:
            Tuple of (mock_vector_store, documents_by_source dictionary)
        """
        documents_by_source: Dict[str, List[Document]] = {}

        mock_vs = MagicMock()
        mock_vs.custom_processors = {}
        mock_vs.persist_directory = self.temp_dir
        mock_vs.collection_name = self.collection_name

        def _list_files(data_path: str, ignore_folders: List[str]) -> List[str]:
            files = []
            for root, _, filenames in os.walk(data_path):
                for filename in filenames:
                    files.append(os.path.join(root, filename))
            return files

        mock_vs._list_files_to_process = _list_files

        def _flatten_metadata(docs: List[Document]) -> List[Document]:
            return docs

        mock_vs._flatten_metadata = _flatten_metadata

        def _add_documents(docs: List[Document]) -> List[str]:
            for doc in docs:
                source = doc.metadata.get("source", "unknown")
                if source not in documents_by_source:
                    documents_by_source[source] = []
                documents_by_source[source].append(doc)
            return [f"id_{i}" for i in range(len(docs))]

        mock_vs.add_documents = _add_documents
        mock_vs.add_class_documents = Mock(return_value=[])

        def _delete_by_source(source: str) -> int:
            if source in documents_by_source:
                count = len(documents_by_source[source])
                del documents_by_source[source]
                return count
            return 0

        mock_vs.delete_documents_by_source = _delete_by_source
        mock_vs.delete_class_documents_by_source = Mock(return_value=0)

        return mock_vs, documents_by_source

    def _create_mock_factory(self) -> MagicMock:
        """Create a mock document processor factory."""
        mock_factory = MagicMock()

        def _get_processor(file_path: str) -> Optional[MagicMock]:
            if file_path.endswith(".txt"):
                mock_processor = MagicMock()

                def _process(
                    fp: str, chunk_size: int, chunk_overlap: int
                ) -> Dict[str, List[Document]]:
                    with open(fp, "r", encoding="utf-8") as f:
                        content = f.read()
                    doc = Document(page_content=content, metadata={"source": fp})
                    return {"chunks": [doc], "classes": []}

                mock_processor.process = _process
                return mock_processor
            return None

        mock_factory.get_processor = _get_processor
        return mock_factory

    def test_first_ingestion_adds_all_files(self):
        """Test: First ingestion adds all files and creates manifest."""
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        mock_vs, docs_by_source = self._create_mock_vector_store()
        mock_factory = self._create_mock_factory()

        create_test_file(os.path.join(self.data_dir, "file1.txt"), "Content of file 1")
        create_test_file(os.path.join(self.data_dir, "file2.txt"), "Content of file 2")

        indexer = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result = indexer.run_incremental(self.data_dir, [])

        self.assertEqual(result.files_added, 2)
        self.assertEqual(result.files_updated, 0)
        self.assertEqual(result.files_deleted, 0)
        self.assertEqual(result.files_unchanged, 0)
        self.assertTrue(result.used_incremental)

        self.assertEqual(len(docs_by_source), 2)

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        self.assertEqual(len(manifest.records), 2)

    def test_second_ingestion_unchanged_files_skips_processing(self):
        """Test: Second ingestion with unchanged files skips processing."""
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        mock_vs, docs_by_source = self._create_mock_vector_store()
        mock_factory = self._create_mock_factory()

        file1_path = os.path.join(self.data_dir, "file1.txt")
        create_test_file(file1_path, "Content of file 1")

        indexer1 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result1 = indexer1.run_incremental(self.data_dir, [])
        self.assertEqual(result1.files_added, 1)

        mock_vs.add_documents.reset_mock()
        mock_vs.delete_documents_by_source.reset_mock()

        indexer2 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result2 = indexer2.run_incremental(self.data_dir, [])

        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 0)
        self.assertEqual(result2.files_deleted, 0)
        self.assertEqual(result2.files_unchanged, 1)

        mock_vs.add_documents.assert_not_called()
        mock_vs.delete_documents_by_source.assert_not_called()

    def test_update_file_only_processes_that_file(self):
        """Test: Updating one file only processes that file."""
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer

        mock_vs, docs_by_source = self._create_mock_vector_store()
        mock_factory = self._create_mock_factory()

        file1_path = os.path.join(self.data_dir, "file1.txt")
        file2_path = os.path.join(self.data_dir, "file2.txt")
        create_test_file(file1_path, "Content of file 1")
        create_test_file(file2_path, "Content of file 2")

        indexer1 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result1 = indexer1.run_incremental(self.data_dir, [])
        self.assertEqual(result1.files_added, 2)

        mock_vs.add_documents.reset_mock()
        mock_vs.delete_documents_by_source.reset_mock()

        time.sleep(0.01)
        create_test_file(file1_path, "UPDATED content of file 1")

        indexer2 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result2 = indexer2.run_incremental(self.data_dir, [])

        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 1)
        self.assertEqual(result2.files_deleted, 0)
        self.assertEqual(result2.files_unchanged, 1)

        mock_vs.delete_documents_by_source.assert_called_once_with(file1_path)

        self.assertEqual(mock_vs.add_documents.call_count, 1)

    def test_delete_file_removes_from_index(self):
        """Test: Deleting a file removes it from the index."""
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        mock_vs, docs_by_source = self._create_mock_vector_store()
        mock_factory = self._create_mock_factory()

        file1_path = os.path.join(self.data_dir, "file1.txt")
        file2_path = os.path.join(self.data_dir, "file2.txt")
        create_test_file(file1_path, "Content of file 1")
        create_test_file(file2_path, "Content of file 2")

        indexer1 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result1 = indexer1.run_incremental(self.data_dir, [])
        self.assertEqual(result1.files_added, 2)
        self.assertEqual(len(docs_by_source), 2)

        mock_vs.add_documents.reset_mock()

        os.remove(file1_path)

        indexer2 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        result2 = indexer2.run_incremental(self.data_dir, [])

        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 0)
        self.assertEqual(result2.files_deleted, 1)
        self.assertEqual(result2.files_unchanged, 1)

        mock_vs.delete_documents_by_source.assert_called_once_with(file1_path)

        self.assertEqual(len(docs_by_source), 1)
        self.assertNotIn(file1_path, docs_by_source)
        self.assertIn(file2_path, docs_by_source)

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        self.assertEqual(len(manifest.records), 1)
        self.assertNotIn(file1_path, manifest.records)
        self.assertIn(file2_path, manifest.records)

    def test_exception_during_processing_does_not_corrupt_manifest(self):
        """Test: Exception during processing does not corrupt the manifest."""
        from raglight.vectorstore.incremental_indexer import (
            IncrementalIndexer,
            IncrementalIndexingError,
        )
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        mock_vs, docs_by_source = self._create_mock_vector_store()

        def _failing_add_documents(docs: List[Document]) -> List[str]:
            raise ValueError("Simulated embedding API failure")

        mock_vs.add_documents = _failing_add_documents

        mock_factory = self._create_mock_factory()

        create_test_file(os.path.join(self.data_dir, "file1.txt"), "Content of file 1")

        indexer = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.temp_dir,
            collection_name=self.collection_name,
            factory=mock_factory,
        )

        with self.assertRaises(IncrementalIndexingError):
            indexer.run_incremental(self.data_dir, [])

        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        self.assertEqual(len(manifest.records), 0)


class TestVectorStoreIngestionFallback(unittest.TestCase):
    """Tests for VectorStore ingestion with fallback behavior."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("raglight.vectorstore.vector_store.IncrementalIndexer")
    def test_ingest_falls_back_to_full_on_incremental_error(
        self, mock_indexer_class
    ):
        """Test: Ingest falls back to full reindex when incremental fails."""
        from raglight.vectorstore.vector_store import VectorStore

        mock_indexer = MagicMock()
        mock_indexer.can_run_incremental.return_value = True
        mock_indexer.run_incremental.side_effect = Exception(
            "Simulated incremental failure"
        )
        mock_indexer_class.return_value = mock_indexer

        create_test_file(os.path.join(self.data_dir, "file1.txt"), "test content")

        mock_embeddings = MagicMock()

        class TestVectorStore(VectorStore):
            def _semantic_search(
                self, question, k, filter, collection_name=None
            ) -> List[Document]:
                return []

            def add_documents(self, documents) -> List[str]:
                return [f"id_{i}" for i in range(len(documents))]

            def add_class_documents(self, documents) -> List[str]:
                return []

            def similarity_search_class(
                self, question, k=5, filter=None
            ) -> List[Document]:
                return []

            def get_available_collections(self) -> List[str]:
                return []

            def delete_documents_by_source(self, source) -> int:
                return 0

            def delete_class_documents_by_source(self, source) -> int:
                return 0

            def get_documents_by_source(self, source) -> List[Document]:
                return []

        store = TestVectorStore(
            persist_directory=self.temp_dir,
            embeddings_model=mock_embeddings,
        )
        store.collection_name = "test"

        result = store.ingest(data_path=self.data_dir, incremental=True)

        self.assertFalse(result.used_incremental)
        self.assertIsNotNone(result.fallback_reason)
        self.assertIn("incremental", result.fallback_reason.lower())

    def test_ingest_with_incremental_false_does_full_reindex(self):
        """Test: ingest(incremental=False) always does full reindex."""
        from raglight.vectorstore.vector_store import VectorStore

        create_test_file(os.path.join(self.data_dir, "file1.txt"), "test content")

        mock_embeddings = MagicMock()

        class TestVectorStore(VectorStore):
            def _semantic_search(
                self, question, k, filter, collection_name=None
            ) -> List[Document]:
                return []

            def add_documents(self, documents) -> List[str]:
                return [f"id_{i}" for i in range(len(documents))]

            def add_class_documents(self, documents) -> List[str]:
                return []

            def similarity_search_class(
                self, question, k=5, filter=None
            ) -> List[Document]:
                return []

            def get_available_collections(self) -> List[str]:
                return []

            def delete_documents_by_source(self, source) -> int:
                return 0

            def delete_class_documents_by_source(self, source) -> int:
                return 0

            def get_documents_by_source(self, source) -> List[Document]:
                return []

        store = TestVectorStore(
            persist_directory=self.temp_dir,
            embeddings_model=mock_embeddings,
        )
        store.collection_name = "test"

        result = store.ingest(data_path=self.data_dir, incremental=False)

        self.assertFalse(result.used_incremental)


class TestBM25IndexUpdates(unittest.TestCase):
    """Tests for BM25 index add/remove operations."""

    def test_add_documents_adds_to_corpus(self):
        """Test: add_documents adds texts to the BM25 corpus."""
        from raglight.vectorstore.bm25_index import BM25Index

        bm25 = BM25Index()
        self.assertEqual(len(bm25.corpus), 0)

        bm25.add_documents(["Hello world", "This is a test"])

        self.assertEqual(len(bm25.corpus), 2)
        self.assertIn("Hello world", bm25.corpus)
        self.assertIn("This is a test", bm25.corpus)

    def test_remove_documents_removes_from_corpus(self):
        """Test: remove_documents removes texts from the BM25 corpus."""
        from raglight.vectorstore.bm25_index import BM25Index

        bm25 = BM25Index()
        bm25.add_documents(["Hello world", "This is a test", "Another document"])

        self.assertEqual(len(bm25.corpus), 3)

        bm25.remove_documents(["Hello world"])

        self.assertEqual(len(bm25.corpus), 2)
        self.assertNotIn("Hello world", bm25.corpus)
        self.assertIn("This is a test", bm25.corpus)

    def test_clear_removes_all_documents(self):
        """Test: clear removes all documents from the index."""
        from raglight.vectorstore.bm25_index import BM25Index

        bm25 = BM25Index()
        bm25.add_documents(["Hello world", "This is a test"])

        self.assertEqual(len(bm25.corpus), 2)

        bm25.clear()

        self.assertEqual(len(bm25.corpus), 0)
        self.assertIsNone(bm25._bm25)


if __name__ == "__main__":
    unittest.main()
