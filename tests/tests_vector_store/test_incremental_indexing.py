import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from raglight.vectorstore.chroma import ChromaVS
from raglight.vectorstore.incremental_manifest import (
    FileRecord,
    IncrementalManifest,
    IngestionPlan,
)
from raglight.embeddings.huggingface_embeddings import HuggingfaceEmbeddingsModel
from ..test_config import TestsConfig


class TestIncrementalManifest(unittest.TestCase):
    """Tests for the IncrementalManifest class."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.collection_name = "test_manifest"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_manifest_creation_and_save(self):
        """Test creating and saving a manifest."""
        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        
        self.assertEqual(len(manifest.records), 0)
        
        test_file = os.path.join(self.temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")
        
        manifest.update_record(test_file, ["chunk1", "chunk2"], ["class1"])
        
        self.assertEqual(len(manifest.records), 1)
        self.assertIn(test_file, manifest.records)
        self.assertEqual(manifest.records[test_file].chunk_ids, ["chunk1", "chunk2"])
        
        manifest.save()
        
        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        self.assertEqual(len(manifest2.records), 1)
        self.assertIn(test_file, manifest2.records)

    def test_file_hash_computation(self):
        """Test that file hash changes when content changes."""
        test_file = os.path.join(self.temp_dir, "test.txt")
        
        with open(test_file, "w") as f:
            f.write("content v1")
        
        hash1 = IncrementalManifest.compute_file_hash(test_file)
        
        time.sleep(0.01)
        with open(test_file, "w") as f:
            f.write("content v2")
        
        hash2 = IncrementalManifest.compute_file_hash(test_file)
        
        self.assertNotEqual(hash1, hash2)

    def test_plan_ingestion_new_file(self):
        """Test planning ingestion with a new file."""
        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        
        test_file = os.path.join(self.temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")
        
        plan = manifest.plan_ingestion([test_file])
        
        self.assertEqual(len(plan.files_to_add), 1)
        self.assertIn(test_file, plan.files_to_add)
        self.assertEqual(len(plan.files_unchanged), 0)
        self.assertEqual(len(plan.files_to_delete), 0)

    def test_plan_ingestion_unchanged_file(self):
        """Test planning ingestion with an unchanged file."""
        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        
        test_file = os.path.join(self.temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")
        
        manifest.update_record(test_file, ["chunk1"], [])
        manifest.save()
        
        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        plan = manifest2.plan_ingestion([test_file])
        
        self.assertEqual(len(plan.files_unchanged), 1)
        self.assertIn(test_file, plan.files_unchanged)
        self.assertEqual(len(plan.files_to_add), 0)

    def test_plan_ingestion_updated_file(self):
        """Test planning ingestion with an updated file."""
        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        
        test_file = os.path.join(self.temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("content v1")
        
        manifest.update_record(test_file, ["chunk1"], [])
        manifest.save()
        
        time.sleep(0.01)
        with open(test_file, "w") as f:
            f.write("content v2")
        
        manifest2 = IncrementalManifest(self.temp_dir, self.collection_name)
        plan = manifest2.plan_ingestion([test_file])
        
        self.assertEqual(len(plan.files_to_update), 1)
        self.assertIn(test_file, plan.files_to_update)

    def test_plan_ingestion_deleted_file(self):
        """Test planning ingestion with a deleted file."""
        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        
        test_file = os.path.join(self.temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")
        
        manifest.update_record(test_file, ["chunk1"], [])
        
        plan = manifest.plan_ingestion([])
        
        self.assertEqual(len(plan.files_to_delete), 1)
        self.assertIn(test_file, plan.files_to_delete)

    def test_remove_record(self):
        """Test removing a record from manifest."""
        manifest = IncrementalManifest(self.temp_dir, self.collection_name)
        
        test_file = os.path.join(self.temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")
        
        manifest.update_record(test_file, ["chunk1"], [])
        self.assertEqual(len(manifest.records), 1)
        
        removed = manifest.remove_record(test_file)
        self.assertIsNotNone(removed)
        self.assertEqual(removed.chunk_ids, ["chunk1"])
        self.assertEqual(len(manifest.records), 0)


class TestIncrementalIngestion(unittest.TestCase):
    """Tests for incremental ingestion with ChromaVS."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persist_directory = os.path.join(self.temp_dir, "chromadb")
        self.data_path = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_path)
        
        self.collection_name = "test_incremental"
        self.embeddings = HuggingfaceEmbeddingsModel(TestsConfig.HUGGINGFACE_EMBEDDINGS)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_test_file(self, filename: str, content: str) -> str:
        """Helper to create a test file."""
        file_path = os.path.join(self.data_path, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return file_path

    def test_first_full_ingestion(self):
        """Test: First full build."""
        self._create_test_file("doc1.txt", "This is the first test document. " * 20)
        self._create_test_file("doc2.txt", "This is the second test document. " * 20)
        
        store = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result = store.ingest(data_path=self.data_path)
        
        self.assertEqual(result.files_added, 2)
        self.assertEqual(result.files_updated, 0)
        self.assertEqual(result.files_deleted, 0)
        self.assertTrue(result.used_incremental)
        
        manifest_path = os.path.join(self.persist_directory, f"manifest_{self.collection_name}.json")
        self.assertTrue(os.path.exists(manifest_path))

    def test_second_ingestion_no_changes(self):
        """Test: Second ingestion with no changes - should not re-embed."""
        self._create_test_file("doc1.txt", "This is the first test document. " * 20)
        
        store1 = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result1 = store1.ingest(data_path=self.data_path)
        self.assertEqual(result1.files_added, 1)
        
        store2 = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result2 = store2.ingest(data_path=self.data_path)
        
        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 0)
        self.assertEqual(result2.files_deleted, 0)
        self.assertEqual(result2.files_unchanged, 1)
        self.assertTrue(result2.used_incremental)

    def test_modify_one_file_only_update_it(self):
        """Test: Modify one file - only that file should be updated."""
        doc1_path = self._create_test_file("doc1.txt", "Original content for doc1. " * 20)
        self._create_test_file("doc2.txt", "Content for doc2. " * 20)
        
        store1 = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result1 = store1.ingest(data_path=self.data_path)
        self.assertEqual(result1.files_added, 2)
        
        time.sleep(0.1)
        with open(doc1_path, "w", encoding="utf-8") as f:
            f.write("MODIFIED content for doc1. This is new content. " * 20)
        
        store2 = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result2 = store2.ingest(data_path=self.data_path)
        
        self.assertEqual(result2.files_added, 0)
        self.assertEqual(result2.files_updated, 1)
        self.assertEqual(result2.files_unchanged, 1)
        self.assertEqual(result2.files_deleted, 0)

    def test_delete_file_removes_from_index(self):
        """Test: Delete a file - it should be removed from the index."""
        doc1_path = self._create_test_file("doc1.txt", "Content for doc1. " * 20)
        self._create_test_file("doc2.txt", "Content for doc2. " * 20)
        
        store1 = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result1 = store1.ingest(data_path=self.data_path)
        self.assertEqual(result1.files_added, 2)
        
        docs_before = store1.get_documents_by_source(doc1_path)
        self.assertGreater(len(docs_before), 0)
        
        os.remove(doc1_path)
        
        store2 = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result2 = store2.ingest(data_path=self.data_path)
        
        self.assertEqual(result2.files_deleted, 1)
        self.assertEqual(result2.files_unchanged, 1)
        
        docs_after = store2.get_documents_by_source(doc1_path)
        self.assertEqual(len(docs_after), 0)

    def test_non_incremental_ingestion(self):
        """Test: Explicitly disable incremental indexing."""
        self._create_test_file("doc1.txt", "Content for doc1. " * 20)
        
        store = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        result = store.ingest(data_path=self.data_path, incremental=False)
        
        self.assertFalse(result.used_incremental)
        self.assertEqual(result.files_added, 1)


class TestDeleteBySource(unittest.TestCase):
    """Tests for delete_documents_by_source functionality."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persist_directory = os.path.join(self.temp_dir, "chromadb")
        self.data_path = os.path.join(self.temp_dir, "data")
        os.makedirs(self.data_path)
        
        self.collection_name = "test_delete"
        self.embeddings = HuggingfaceEmbeddingsModel(TestsConfig.HUGGINGFACE_EMBEDDINGS)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_delete_documents_by_source(self):
        """Test deleting documents by source."""
        from langchain_core.documents import Document
        
        store = ChromaVS(
            embeddings_model=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        
        doc1 = Document(page_content="Content from file1.txt", metadata={"source": "file1.txt"})
        doc2 = Document(page_content="More content from file1.txt", metadata={"source": "file1.txt"})
        doc3 = Document(page_content="Content from file2.txt", metadata={"source": "file2.txt"})
        
        store.add_documents([doc1, doc2, doc3])
        
        docs_before = store.get_documents_by_source("file1.txt")
        self.assertEqual(len(docs_before), 2)
        
        deleted_count = store.delete_documents_by_source("file1.txt")
        
        self.assertEqual(deleted_count, 2)
        
        docs_after = store.get_documents_by_source("file1.txt")
        self.assertEqual(len(docs_after), 0)
        
        docs_file2 = store.get_documents_by_source("file2.txt")
        self.assertEqual(len(docs_file2), 1)


if __name__ == "__main__":
    unittest.main()
