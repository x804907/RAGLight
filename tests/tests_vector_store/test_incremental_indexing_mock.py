"""
Incremental indexing tests using mocks/stubs for offline verification.

These tests verify:
1. First full build creates complete manifest
2. Second run with unchanged files skips processing/embedding
3. Modifying one file only processes that one file
4. Deleting a file removes it from index and manifest
5. Failure triggers fallback to full reindex with consistent state
6. Call counts are verified to ensure no redundant processing
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from unittest.mock import MagicMock, Mock, patch, call

from langchain_core.documents import Document


def create_test_file(path: str, content: str) -> None:
    """Create a test file with the given content."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


class TestFileProcessingErrorBubbling(unittest.TestCase):
    """Test that _process_file does NOT swallow exceptions."""

    def test_process_file_raises_exception_on_failure(self):
        """
        Test: _process_file should raise FileProcessingError on failure,
        not return empty lists silently.
        """
        from raglight.vectorstore.vector_store import VectorStore, FileProcessingError
        from raglight.document_processing.document_processor_factory import (
            DocumentProcessorFactory,
        )

        mock_factory = MagicMock()
        mock_processor = MagicMock()
        mock_factory.get_processor.return_value = mock_processor
        mock_processor.process.side_effect = ValueError("Simulated processing error")

        def mock_flatten(docs):
            return docs

        with self.assertRaises(FileProcessingError) as context:
            VectorStore._process_file(
                "/some/path/file.txt", mock_factory, mock_flatten
            )

        self.assertIn("Simulated processing error", str(context.exception))
        mock_processor.process.assert_called_once()

    def test_process_file_returns_empty_when_no_processor(self):
        """
        Test: _process_file returns empty lists when no processor is available.
        This is NOT an error - it just means the file type is not supported.
        """
        from raglight.vectorstore.vector_store import VectorStore

        mock_factory = MagicMock()
        mock_factory.get_processor.return_value = None

        def mock_flatten(docs):
            return docs

        chunks, classes = VectorStore._process_file(
            "/some/path/unknown.xyz", mock_factory, mock_flatten
        )

        self.assertEqual(chunks, [])
        self.assertEqual(classes, [])


class TestFullReindexClearsOldData(unittest.TestCase):
    """Test that full reindexing clears all old data first."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persist_dir = os.path.join(self.temp_dir, "persist")
        self.data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_dir)
        os.makedirs(self.persist_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_clear_all_indexes_calls_all_clear_methods(self):
        """
        Test: _clear_all_indexes calls all the necessary clear methods.
        """
        from raglight.vectorstore.vector_store import VectorStore
        from raglight.embeddings.embeddings_model import EmbeddingsModel

        mock_embeddings = MagicMock(spec=EmbeddingsModel)

        class TestVectorStore(VectorStore):
            def _semantic_search(self, question, k, filter, collection_name=None):
                return []

            def add_documents(self, documents):
                return []

            def add_class_documents(self, documents):
                return []

            def similarity_search_class(self, question, k=5, filter=None):
                return []

            def get_available_collections(self):
                return []

            def delete_documents_by_source(self, source):
                return 0

            def delete_class_documents_by_source(self, source):
                return 0

            def get_documents_by_source(self, source):
                return []

            def _clear_collection(self):
                pass

            def _clear_class_collection(self):
                pass

        store = TestVectorStore(
            persist_directory=self.persist_dir,
            embeddings_model=mock_embeddings,
        )
        store.collection_name = "test_collection"

        store._clear_collection = MagicMock()
        store._clear_class_collection = MagicMock()
        store._clear_bm25 = MagicMock()

        mock_indexer = MagicMock()
        mock_manifest = MagicMock()
        mock_indexer.get_manifest.return_value = mock_manifest
        store._get_incremental_indexer = MagicMock(return_value=mock_indexer)

        store._clear_all_indexes()

        store._clear_collection.assert_called_once()
        store._clear_class_collection.assert_called_once()
        store._clear_bm25.assert_called_once()
        mock_manifest.clear.assert_called_once()

    def test_ingest_full_calls_clear_all_indexes(self):
        """
        Test: _ingest_full calls _clear_all_indexes at the beginning.
        """
        from raglight.vectorstore.vector_store import VectorStore, FileProcessingError
        from raglight.embeddings.embeddings_model import EmbeddingsModel

        mock_embeddings = MagicMock(spec=EmbeddingsModel)

        create_test_file(os.path.join(self.data_dir, "test.txt"), "test content")

        class TestVectorStore(VectorStore):
            def _semantic_search(self, question, k, filter, collection_name=None):
                return []

            def add_documents(self, documents):
                return [f"id_{i}" for i in range(len(documents))]

            def add_class_documents(self, documents):
                return []

            def similarity_search_class(self, question, k=5, filter=None):
                return []

            def get_available_collections(self):
                return []

            def delete_documents_by_source(self, source):
                return 0

            def delete_class_documents_by_source(self, source):
                return 0

            def get_documents_by_source(self, source):
                return []

            def _clear_collection(self):
                pass

            def _clear_class_collection(self):
                pass

        store = TestVectorStore(
            persist_directory=self.persist_dir,
            embeddings_model=mock_embeddings,
        )
        store.collection_name = "test_collection"

        store._clear_all_indexes = MagicMock()

        with patch.object(
            store, "_process_file"
        ) as mock_process, patch.object(
            store, "add_documents"
        ) as mock_add_docs:
            mock_process.return_value = ([Document(page_content="chunk")], [])
            mock_add_docs.return_value = ["id_1"]

            result = store._ingest_full(self.data_dir, [])

            store._clear_all_indexes.assert_called_once()

            self.assertEqual(result.files_added, 1)
            self.assertFalse(result.used_incremental)


class TestIncrementalIndexer(unittest.TestCase):
    """Tests for IncrementalIndexer with strict call verification."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persist_dir = os.path.join(self.temp_dir, "persist")
        self.data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_dir)
        os.makedirs(self.persist_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_mock_vector_store(self) -> MagicMock:
        """Create a mock vector store with tracking."""
        mock_vs = MagicMock()
        mock_vs.custom_processors = {}
        mock_vs.persist_directory = self.persist_dir

        def _list_files(data_path, ignore_folders):
            files = []
            for root, _, filenames in os.walk(data_path):
                for filename in filenames:
                    files.append(os.path.join(root, filename))
            return files

        mock_vs._list_files_to_process = _list_files
        mock_vs._flatten_metadata = lambda x: x
        mock_vs._process_file = MagicMock()
        mock_vs.add_documents = MagicMock()
        mock_vs.add_class_documents = MagicMock()
        mock_vs.delete_documents_by_source = MagicMock()
        mock_vs.delete_class_documents_by_source = MagicMock()

        return mock_vs

    def test_first_ingestion_processes_all_files(self):
        """
        Test: First ingestion processes all files and creates manifest.

        Verifies:
        - All files are processed
        - add_documents is called for each file's chunks
        - Manifest is created with all file records
        """
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.document_processing.document_processor_factory import (
            DocumentProcessorFactory,
        )
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        file1 = os.path.join(self.data_dir, "file1.txt")
        file2 = os.path.join(self.data_dir, "file2.txt")
        create_test_file(file1, "Content of file 1")
        create_test_file(file2, "Content of file 2")

        mock_vs = self._create_mock_vector_store()

        def _process_file_side_effect(file_path, factory, flatten):
            doc = Document(page_content=f"Chunk from {file_path}")
            return [doc], []

        mock_vs._process_file.side_effect = _process_file_side_effect
        mock_vs.add_documents.return_value = ["chunk_id_1"]
        mock_vs.add_class_documents.return_value = []

        factory = DocumentProcessorFactory()

        indexer = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result = indexer.run_incremental(self.data_dir, [])

        self.assertEqual(result.files_added, 2)
        self.assertEqual(result.files_updated, 0)
        self.assertEqual(result.files_deleted, 0)
        self.assertEqual(result.files_unchanged, 0)
        self.assertTrue(result.used_incremental)

        self.assertEqual(mock_vs._process_file.call_count, 2)
        self.assertEqual(mock_vs.add_documents.call_count, 2)

        manifest = IncrementalManifest(self.persist_dir, "test")
        self.assertEqual(len(manifest.records), 2)
        self.assertIn(file1, manifest.records)
        self.assertIn(file2, manifest.records)

    def test_second_ingestion_unchanged_files_skips_processing(self):
        """
        Test: Second ingestion with unchanged files skips processing entirely.

        Verifies:
        - _process_file is NOT called for unchanged files
        - add_documents is NOT called
        - Manifest remains unchanged
        """
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.document_processing.document_processor_factory import (
            DocumentProcessorFactory,
        )
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        file1 = os.path.join(self.data_dir, "file1.txt")
        create_test_file(file1, "Content of file 1")

        mock_vs = self._create_mock_vector_store()

        def _process_file_side_effect(file_path, factory, flatten):
            doc = Document(page_content=f"Chunk from {file_path}")
            return [doc], []

        mock_vs._process_file.side_effect = _process_file_side_effect
        mock_vs.add_documents.return_value = ["chunk_id_1"]

        factory = DocumentProcessorFactory()

        indexer1 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result1 = indexer1.run_incremental(self.data_dir, [])
        self.assertEqual(result1.files_added, 1)
        first_process_count = mock_vs._process_file.call_count
        first_add_count = mock_vs.add_documents.call_count

        mock_vs._process_file.reset_mock()
        mock_vs.add_documents.reset_mock()
        mock_vs.delete_documents_by_source.reset_mock()

        indexer2 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result2 = indexer2.run_incremental(self.data_dir, [])

        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 0)
        self.assertEqual(result2.files_deleted, 0)
        self.assertEqual(result2.files_unchanged, 1)

        mock_vs._process_file.assert_not_called()
        mock_vs.add_documents.assert_not_called()
        mock_vs.delete_documents_by_source.assert_not_called()

        manifest = IncrementalManifest(self.persist_dir, "test")
        self.assertEqual(len(manifest.records), 1)

    def test_modify_one_file_only_processes_that_file(self):
        """
        Test: Modifying one file only processes that one file.

        Verifies:
        - Only the modified file is processed (1 call to _process_file)
        - Old version is deleted first (delete_documents_by_source)
        - add_documents is called for the new version
        - Unchanged files are NOT processed
        """
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.document_processing.document_processor_factory import (
            DocumentProcessorFactory,
        )
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        file1 = os.path.join(self.data_dir, "file1.txt")
        file2 = os.path.join(self.data_dir, "file2.txt")
        create_test_file(file1, "Content of file 1")
        create_test_file(file2, "Content of file 2")

        mock_vs = self._create_mock_vector_store()

        def _process_file_side_effect(file_path, factory, flatten):
            doc = Document(page_content=f"Chunk from {file_path}")
            return [doc], []

        mock_vs._process_file.side_effect = _process_file_side_effect
        mock_vs.add_documents.return_value = ["chunk_id_1"]

        factory = DocumentProcessorFactory()

        indexer1 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result1 = indexer1.run_incremental(self.data_dir, [])
        self.assertEqual(result1.files_added, 2)

        mock_vs._process_file.reset_mock()
        mock_vs.add_documents.reset_mock()
        mock_vs.delete_documents_by_source.reset_mock()

        time.sleep(0.01)
        create_test_file(file1, "MODIFIED content of file 1")

        indexer2 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result2 = indexer2.run_incremental(self.data_dir, [])

        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 1)
        self.assertEqual(result2.files_deleted, 0)
        self.assertEqual(result2.files_unchanged, 1)

        self.assertEqual(mock_vs._process_file.call_count, 1)

        mock_vs.delete_documents_by_source.assert_called_once_with(file1)

        self.assertEqual(mock_vs.add_documents.call_count, 1)

    def test_delete_file_removes_from_index_and_manifest(self):
        """
        Test: Deleting a file removes it from index and manifest.

        Verifies:
        - delete_documents_by_source is called for the deleted file
        - Manifest no longer contains the deleted file
        - Unchanged files remain in manifest
        """
        from raglight.vectorstore.incremental_indexer import IncrementalIndexer
        from raglight.document_processing.document_processor_factory import (
            DocumentProcessorFactory,
        )
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        file1 = os.path.join(self.data_dir, "file1.txt")
        file2 = os.path.join(self.data_dir, "file2.txt")
        create_test_file(file1, "Content of file 1")
        create_test_file(file2, "Content of file 2")

        mock_vs = self._create_mock_vector_store()

        def _process_file_side_effect(file_path, factory, flatten):
            doc = Document(page_content=f"Chunk from {file_path}")
            return [doc], []

        mock_vs._process_file.side_effect = _process_file_side_effect
        mock_vs.add_documents.return_value = ["chunk_id_1"]

        factory = DocumentProcessorFactory()

        indexer1 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result1 = indexer1.run_incremental(self.data_dir, [])
        self.assertEqual(result1.files_added, 2)

        manifest_before = IncrementalManifest(self.persist_dir, "test")
        self.assertEqual(len(manifest_before.records), 2)

        mock_vs._process_file.reset_mock()
        mock_vs.add_documents.reset_mock()
        mock_vs.delete_documents_by_source.reset_mock()

        os.remove(file1)

        indexer2 = IncrementalIndexer(
            vector_store=mock_vs,
            persist_directory=self.persist_dir,
            collection_name="test",
            factory=factory,
        )

        result2 = indexer2.run_incremental(self.data_dir, [])

        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 0)
        self.assertEqual(result2.files_deleted, 1)
        self.assertEqual(result2.files_unchanged, 1)

        mock_vs.delete_documents_by_source.assert_called_once_with(file1)

        mock_vs._process_file.assert_not_called()
        mock_vs.add_documents.assert_not_called()

        manifest_after = IncrementalManifest(self.persist_dir, "test")
        self.assertEqual(len(manifest_after.records), 1)
        self.assertNotIn(file1, manifest_after.records)
        self.assertIn(file2, manifest_after.records)


class TestFallbackBehavior(unittest.TestCase):
    """Test fallback behavior when incremental indexing fails."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persist_dir = os.path.join(self.temp_dir, "persist")
        self.data_dir = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_dir)
        os.makedirs(self.persist_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_incremental_failure_triggers_full_reindex(self):
        """
        Test: When incremental indexing fails, it falls back to full reindex.

        Verifies:
        - Incremental error is caught
        - _ingest_full is called
        - Result has used_incremental=False
        - Result has fallback_reason set
        """
        from raglight.vectorstore.vector_store import (
            VectorStore,
            FileProcessingError,
            IncrementalIndexingError,
        )
        from raglight.embeddings.embeddings_model import EmbeddingsModel

        create_test_file(os.path.join(self.data_dir, "test.txt"), "test content")

        mock_embeddings = MagicMock(spec=EmbeddingsModel)

        class TestVectorStore(VectorStore):
            def _semantic_search(self, question, k, filter, collection_name=None):
                return []

            def add_documents(self, documents):
                return [f"id_{i}" for i in range(len(documents))]

            def add_class_documents(self, documents):
                return []

            def similarity_search_class(self, question, k=5, filter=None):
                return []

            def get_available_collections(self):
                return []

            def delete_documents_by_source(self, source):
                return 0

            def delete_class_documents_by_source(self, source):
                return 0

            def get_documents_by_source(self, source):
                return []

            def _clear_collection(self):
                pass

            def _clear_class_collection(self):
                pass

        store = TestVectorStore(
            persist_directory=self.persist_dir,
            embeddings_model=mock_embeddings,
        )
        store.collection_name = "test_collection"

        mock_indexer = MagicMock()
        mock_indexer.can_run_incremental.return_value = True
        mock_indexer.run_incremental.side_effect = IncrementalIndexingError(
            "Simulated incremental failure"
        )
        store._get_incremental_indexer = MagicMock(return_value=mock_indexer)

        store._ingest_full = MagicMock()
        full_result = MagicMock()
        full_result.files_added = 1
        full_result.files_updated = 0
        full_result.files_deleted = 0
        full_result.files_unchanged = 0
        full_result.used_incremental = False
        full_result.fallback_reason = None
        store._ingest_full.return_value = full_result

        with patch.object(store, "_process_file") as mock_process:
            mock_process.return_value = ([Document(page_content="chunk")], [])

            result = store.ingest(data_path=self.data_dir, incremental=True)

            mock_indexer.run_incremental.assert_called_once()

            store._ingest_full.assert_called_once()

            self.assertFalse(result.used_incremental)
            self.assertIsNotNone(result.fallback_reason)
            self.assertIn("incremental", result.fallback_reason.lower())

    def test_full_reindex_clears_manifest(self):
        """
        Test: Full reindex clears and rebuilds the manifest.

        Verifies:
        - manifest.clear() is called
        - manifest is rebuilt with all file records
        """
        from raglight.vectorstore.vector_store import VectorStore, FileProcessingError
        from raglight.embeddings.embeddings_model import EmbeddingsModel
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        create_test_file(os.path.join(self.data_dir, "file1.txt"), "content 1")
        create_test_file(os.path.join(self.data_dir, "file2.txt"), "content 2")

        mock_embeddings = MagicMock(spec=EmbeddingsModel)

        class TestVectorStore(VectorStore):
            def _semantic_search(self, question, k, filter, collection_name=None):
                return []

            def add_documents(self, documents):
                return [f"id_{i}" for i in range(len(documents))]

            def add_class_documents(self, documents):
                return []

            def similarity_search_class(self, question, k=5, filter=None):
                return []

            def get_available_collections(self):
                return []

            def delete_documents_by_source(self, source):
                return 0

            def delete_class_documents_by_source(self, source):
                return 0

            def get_documents_by_source(self, source):
                return []

            def _clear_collection(self):
                pass

            def _clear_class_collection(self):
                pass

        store = TestVectorStore(
            persist_directory=self.persist_dir,
            embeddings_model=mock_embeddings,
        )
        store.collection_name = "test_collection"

        with patch.object(store, "_process_file") as mock_process:
            mock_process.return_value = ([Document(page_content="chunk")], [])

            result = store.ingest(data_path=self.data_dir, incremental=False)

            self.assertFalse(result.used_incremental)
            self.assertEqual(result.files_added, 2)

            manifest = IncrementalManifest(self.persist_dir, "test_collection")
            self.assertEqual(len(manifest.records), 2)


class TestManifestAtomicSave(unittest.TestCase):
    """Test manifest atomic save and recovery."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_context_manager_saves_on_success(self):
        """
        Test: Manifest context manager saves on successful exit.
        """
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, "test")

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "content")

        with manifest:
            manifest.update_record(test_file, ["chunk1"], [])
            self.assertTrue(manifest.is_dirty())

        self.assertFalse(manifest.is_dirty())

        manifest2 = IncrementalManifest(self.temp_dir, "test")
        self.assertEqual(len(manifest2.records), 1)

    def test_context_manager_does_not_save_on_exception(self):
        """
        Test: Manifest context manager does NOT save when exception occurs.

        This ensures partial state is not persisted.
        """
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, "test")

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "content")

        try:
            with manifest:
                manifest.update_record(test_file, ["chunk1"], [])
                self.assertTrue(manifest.is_dirty())
                raise ValueError("Test exception")
        except ValueError:
            pass

        self.assertTrue(manifest.is_dirty())

        manifest2 = IncrementalManifest(self.temp_dir, "test")
        self.assertEqual(len(manifest2.records), 0)

    def test_backup_is_created(self):
        """
        Test: A backup file is created when saving.
        """
        from raglight.vectorstore.incremental_manifest import IncrementalManifest

        manifest = IncrementalManifest(self.temp_dir, "test")

        test_file = os.path.join(self.temp_dir, "test.txt")
        create_test_file(test_file, "content")

        manifest.update_record(test_file, ["chunk1"], [])
        manifest.save()

        manifest.update_record(test_file, ["chunk2"], [])
        manifest.save()

        backup_path = str(manifest.manifest_path) + manifest.BACKUP_SUFFIX
        self.assertTrue(os.path.exists(backup_path))


if __name__ == "__main__":
    unittest.main()
