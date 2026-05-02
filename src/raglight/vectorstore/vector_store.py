from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Dict, Optional, Tuple, Set
import os
import logging
from langchain_core.documents import Document
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import uuid

from ..document_processing.document_processor import DocumentProcessor
from ..document_processing.document_processor_factory import DocumentProcessorFactory
from ..embeddings.embeddings_model import EmbeddingsModel
from ..config.settings import Settings
from .bm25_index import BM25Index
from .incremental_indexer import (
    IncrementalIndexer,
    IncrementalIndexerResult,
    IncrementalIndexingError,
)
from .incremental_manifest import IngestionPlan


logger = logging.getLogger(__name__)


class FileProcessingError(Exception):
    """Raised when a file fails to process."""
    pass


@dataclass
class IngestionResult:
    """Result of an ingestion operation."""

    files_added: int = 0
    files_updated: int = 0
    files_deleted: int = 0
    files_unchanged: int = 0
    used_incremental: bool = True
    fallback_reason: Optional[str] = None
    plan: Optional[IngestionPlan] = None

    @classmethod
    def from_indexer_result(
        cls, result: IncrementalIndexerResult
    ) -> IngestionResult:
        return cls(
            files_added=result.files_added,
            files_updated=result.files_updated,
            files_deleted=result.files_deleted,
            files_unchanged=result.files_unchanged,
            used_incremental=result.used_incremental,
            fallback_reason=result.fallback_reason,
            plan=result.plan,
        )


class VectorStore(ABC):
    """
    Abstract base class for vector store implementations.

    This class provides a shared ingestion pipeline, BM25/hybrid search logic,
    and defines the abstract methods that concrete implementations must provide.
    """

    def __init__(
        self,
        persist_directory: str,
        embeddings_model: EmbeddingsModel,
        custom_processors: Optional[Dict[str, DocumentProcessor]] = None,
        search_type: str = "semantic",
        alpha: float = 0.5,
    ) -> None:
        self.embeddings_model: EmbeddingsModel = embeddings_model
        self.persist_directory: str = persist_directory
        self.vector_store: Any = None
        self.vector_store_classes: Any = None
        self.custom_processors: Dict[str, DocumentProcessor] = custom_processors or {}
        self.search_type = search_type
        self.alpha = alpha
        self._bm25 = BM25Index()
        self._incremental_indexer: Optional[IncrementalIndexer] = None

    def _get_incremental_indexer(self) -> Optional[IncrementalIndexer]:
        """Get or create the incremental indexer."""
        if self._incremental_indexer is not None:
            return self._incremental_indexer

        collection_name = getattr(self, "collection_name", None)
        if not collection_name or not self.persist_directory:
            return None

        factory = DocumentProcessorFactory(custom_processors=self.custom_processors)

        try:
            self._incremental_indexer = IncrementalIndexer(
                vector_store=self,
                persist_directory=self.persist_directory,
                collection_name=collection_name,
                factory=factory,
            )
            return self._incremental_indexer
        except Exception as e:
            logger.warning(f"Failed to create incremental indexer: {e}")
            return None

    # ------------------------------------------------------------------
    # Abstract methods for collection-level operations
    # ------------------------------------------------------------------

    @abstractmethod
    def _clear_collection(self) -> None:
        """
        Clear all documents from the main collection.

        This is called during full reindexing to ensure no old data remains.
        """
        pass

    @abstractmethod
    def _clear_class_collection(self) -> None:
        """
        Clear all documents from the class collection.

        This is called during full reindexing to ensure no old data remains.
        """
        pass

    # ------------------------------------------------------------------
    # BM25 / hybrid helpers (shared across all backends)
    # ------------------------------------------------------------------

    def _bm25_path(self) -> Optional[Path]:
        collection_name = getattr(self, "collection_name", None)
        if not self.persist_directory or not collection_name:
            return None
        return Path(self.persist_directory) / f"bm25_{collection_name}.json"

    def _update_bm25(self, documents: List[Document]) -> None:
        texts = [doc.page_content for doc in documents]
        self._bm25.add_documents(texts)
        bm25_path = self._bm25_path()
        if bm25_path:
            self._bm25.save(bm25_path)

    def _remove_from_bm25(self, documents: List[Document]) -> None:
        """Remove documents from BM25 index."""
        texts = [doc.page_content for doc in documents]
        self._bm25.remove_documents(texts)
        bm25_path = self._bm25_path()
        if bm25_path:
            self._bm25.save(bm25_path)

    def _clear_bm25(self) -> None:
        """Clear all documents from BM25 index."""
        self._bm25.clear()
        bm25_path = self._bm25_path()
        if bm25_path and bm25_path.exists():
            try:
                bm25_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete BM25 file: {e}")

    def _bm25_search(self, question: str, k: int) -> List[Document]:
        results = self._bm25.search(question, k)
        docs = []
        for idx, _score in results:
            if idx < len(self._bm25.corpus):
                docs.append(Document(page_content=self._bm25.corpus[idx]))
        return docs

    def _rrf(
        self, ranked_lists: List[List[Document]], k_rrf: int = 60
    ) -> List[Document]:
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked):
                key = doc.page_content[:100]
                scores[key] = scores.get(key, 0) + 1 / (k_rrf + rank + 1)
                doc_map[key] = doc
        sorted_keys = sorted(scores, key=scores.__getitem__, reverse=True)
        return [doc_map[k] for k in sorted_keys]

    def _hybrid_search(
        self, question: str, k: int, filter: Optional[Dict[str, Any]]
    ) -> List[Document]:
        fetch_k = k * 2
        semantic_docs = self._semantic_search(question, fetch_k, filter)
        bm25_docs = self._bm25_search(question, fetch_k)
        return self._rrf([semantic_docs, bm25_docs])[:k]

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    @abstractmethod
    def _semantic_search(
        self,
        question: str,
        k: int,
        filter: Optional[Dict[str, Any]],
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        """Backend-specific dense vector search."""
        pass

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.

        Returns:
            List of document IDs that were added.
        """
        pass

    @abstractmethod
    def add_class_documents(self, documents: List[Document]) -> List[str]:
        """
        Add class documents to the vector store.

        Returns:
            List of document IDs that were added.
        """
        pass

    @abstractmethod
    def similarity_search_class(
        self, question: str, k: int = 5, filter: Dict[str, str] = None
    ) -> List[Document]:
        pass

    @abstractmethod
    def get_available_collections(self) -> List[str]:
        pass

    @abstractmethod
    def delete_documents_by_source(self, source: str) -> int:
        """
        Delete all documents from the vector store where metadata.source == source.

        Args:
            source: The source file path to match.

        Returns:
            Number of documents deleted.
        """
        pass

    @abstractmethod
    def delete_class_documents_by_source(self, source: str) -> int:
        """
        Delete all class documents from the vector store where metadata.source == source.

        Args:
            source: The source file path to match.

        Returns:
            Number of documents deleted.
        """
        pass

    @abstractmethod
    def get_documents_by_source(self, source: str) -> List[Document]:
        """
        Get all documents from the vector store where metadata.source == source.

        Args:
            source: The source file path to match.

        Returns:
            List of matching documents.
        """
        pass

    # ------------------------------------------------------------------
    # Shared similarity_search with search_type routing
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        question: str,
        k: int = 5,
        filter: Optional[Dict[str, str]] = None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        if self.search_type == "bm25":
            return self._bm25_search(question, k)
        elif self.search_type == "hybrid":
            return self._hybrid_search(question, k, filter)
        return self._semantic_search(question, k, filter, collection_name)

    # ------------------------------------------------------------------
    # Ingestion pipeline (shared)
    # ------------------------------------------------------------------

    @staticmethod
    def _process_file(
        file_path: str, factory: DocumentProcessorFactory, flatten_metadata
    ) -> Tuple[List[Document], List[Document]]:
        """
        Process a single file into chunks.

        IMPORTANT: This method does NOT swallow exceptions. If processing fails,
        the exception will bubble up to be handled by the caller.

        Args:
            file_path: Path to the file to process.
            factory: Document processor factory.
            flatten_metadata: Function to flatten metadata.

        Returns:
            Tuple of (chunks, class_documents)

        Raises:
            FileProcessingError: If the file fails to process.
        """
        processor = factory.get_processor(file_path)
        if not processor:
            return [], []
        try:
            processed_docs = processor.process(
                file_path, chunk_size=2500, chunk_overlap=250
            )
            chunks = flatten_metadata(processed_docs.get("chunks", []))
            classes = flatten_metadata(processed_docs.get("classes", []))
            return chunks, classes
        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            raise FileProcessingError(f"Failed to process {file_path}: {e}") from e

    def _list_files_to_process(
        self, data_path: str, ignore_folders: List[str]
    ) -> List[str]:
        """List all files that should be processed for ingestion."""
        factory = DocumentProcessorFactory(custom_processors=self.custom_processors)
        files_to_process = []

        for root, dirs, files in os.walk(data_path, topdown=True):
            dirs[:] = [
                d
                for d in dirs
                if not self._should_ignore(os.path.join(root, d), ignore_folders)
            ]
            for file in files:
                file_path = os.path.join(root, file)
                processor = factory.get_processor(file_path)
                if processor:
                    files_to_process.append(file_path)

        return files_to_process

    def _clear_all_indexes(self) -> None:
        """
        Clear ALL indexes before full reindexing.

        This ensures no old data remains:
        - Clear main vector collection
        - Clear class vector collection
        - Clear BM25 index
        - Clear manifest
        """
        logger.info("Clearing all indexes for full reindexing...")

        try:
            self._clear_collection()
            logger.info("Cleared main collection")
        except Exception as e:
            logger.warning(f"Failed to clear main collection: {e}")

        try:
            self._clear_class_collection()
            logger.info("Cleared class collection")
        except Exception as e:
            logger.warning(f"Failed to clear class collection: {e}")

        try:
            self._clear_bm25()
            logger.info("Cleared BM25 index")
        except Exception as e:
            logger.warning(f"Failed to clear BM25: {e}")

        indexer = self._get_incremental_indexer()
        if indexer:
            manifest = indexer.get_manifest()
            if manifest:
                try:
                    manifest.clear()
                    logger.info("Cleared manifest")
                except Exception as e:
                    logger.warning(f"Failed to clear manifest: {e}")

    def _ingest_full(
        self,
        data_path: str,
        ignore_folders: List[str],
    ) -> IngestionResult:
        """
        Perform a full (non-incremental) ingestion.

        IMPORTANT: This method:
        1. First clears ALL old indexes (vector collections, BM25, manifest)
        2. Processes all files fresh
        3. Rebuilds the manifest with complete records for all files

        This is the fallback when incremental indexing fails or is disabled.

        Args:
            data_path: Path to directory containing documents.
            ignore_folders: List of folders to ignore.

        Returns:
            IngestionResult with statistics.

        Raises:
            FileProcessingError: If any file fails to process (unless partial_ok is set).
        """
        logger.info("Performing full ingestion...")

        self._clear_all_indexes()

        factory = DocumentProcessorFactory(custom_processors=self.custom_processors)
        files_to_process = self._list_files_to_process(data_path, ignore_folders)

        logger.info(f"Found {len(files_to_process)} files to process")

        indexer = self._get_incremental_indexer()
        manifest = indexer.get_manifest() if indexer else None

        processed_count = 0
        failed_count = 0
        first_error: Optional[Exception] = None

        for file_path in files_to_process:
            try:
                chunks, classes = self._process_file(
                    file_path, factory, self._flatten_metadata
                )

                chunk_ids: List[str] = []
                class_chunk_ids: List[str] = []

                if chunks:
                    chunk_ids = self.add_documents(chunks)
                if classes:
                    class_chunk_ids = self.add_class_documents(classes)

                if manifest:
                    manifest.update_record(
                        file_path=file_path,
                        chunk_ids=chunk_ids,
                        class_chunk_ids=class_chunk_ids,
                    )

                processed_count += 1
                logger.info(f"Processed: {file_path}")

            except FileProcessingError as e:
                failed_count += 1
                if first_error is None:
                    first_error = e
                logger.error(f"Failed to process {file_path}: {e}")

                if manifest:
                    manifest.update_record(
                        file_path=file_path,
                        chunk_ids=[],
                        class_chunk_ids=[],
                        error_message=str(e),
                    )

        if manifest:
            try:
                manifest.mark_full_index_completed()
                manifest.save()
            except Exception as e:
                logger.error(f"Failed to save manifest after full ingestion: {e}")

        if first_error is not None:
            logger.warning(
                f"Full ingestion completed with {failed_count} failures. "
                f"First error: {first_error}"
            )

        logger.info(
            f"Full ingestion completed: {processed_count} files processed, "
            f"{failed_count} failed"
        )

        result = IngestionResult(
            files_added=processed_count,
            files_updated=0,
            files_deleted=0,
            files_unchanged=0,
            used_incremental=False,
        )

        return result

    def ingest(
        self,
        data_path: str,
        ignore_folders: List[str] = None,
        incremental: bool = True,
    ) -> IngestionResult:
        """
        Ingest documents from a directory.

        Args:
            data_path: Path to directory containing documents to ingest.
            ignore_folders: List of folder names to ignore.
            incremental: Whether to use incremental indexing (default: True).
                If True, only processes changed files since last ingestion.
                If False, performs full reindexing (clears all old data first).

        Returns:
            IngestionResult with statistics about the ingestion.
        """
        if not os.path.isdir(data_path):
            logger.error(f"Provided data_path '{data_path}' is not a valid directory.")
            return IngestionResult()

        if ignore_folders is None:
            ignore_folders = Settings.DEFAULT_IGNORE_FOLDERS

        logger.info(f"Starting ingestion from '{data_path}'...")

        if not incremental:
            logger.info("Incremental indexing disabled, performing full reindex")
            return self._ingest_full(data_path, ignore_folders)

        indexer = self._get_incremental_indexer()
        if indexer is None or not indexer.can_run_incremental():
            logger.warning(
                "Incremental indexing not available, falling back to full ingestion"
            )
            result = self._ingest_full(data_path, ignore_folders)
            result.fallback_reason = "Incremental indexing not available"
            return result

        try:
            indexer_result = indexer.run_incremental(data_path, ignore_folders)
            return IngestionResult.from_indexer_result(indexer_result)

        except IncrementalIndexingError as e:
            fallback_reason = f"Incremental indexing failed: {e}"
            logger.warning(
                f"{fallback_reason}\nFalling back to full reindexing..."
            )

            try:
                result = self._ingest_full(data_path, ignore_folders)
                result.fallback_reason = fallback_reason
                result.used_incremental = False
                return result
            except Exception as full_e:
                logger.error(f"Full ingestion also failed: {full_e}")
                raise

        except Exception as e:
            fallback_reason = f"Unexpected error during incremental indexing: {e}"
            logger.warning(
                f"{fallback_reason}\nFalling back to full reindexing..."
            )

            try:
                result = self._ingest_full(data_path, ignore_folders)
                result.fallback_reason = fallback_reason
                result.used_incremental = False
                return result
            except Exception as full_e:
                logger.error(f"Full ingestion also failed: {full_e}")
                raise

    def _flatten_metadata(self, documents: List[Document]) -> List[Document]:
        cloned_documents = copy.deepcopy(documents)
        for doc in cloned_documents:
            for key, value in doc.metadata.items():
                if not isinstance(value, (str, int, float, bool)):
                    doc.metadata[key] = str(value)
        return cloned_documents

    def _should_ignore(self, path: str, ignore_folders: List[str]) -> bool:
        normalized_path = os.path.normpath(path)
        return any(
            folder in normalized_path.split(os.sep) for folder in ignore_folders
        )

    # ------------------------------------------------------------------
    # Incremental indexing helpers (for CLI/API access)
    # ------------------------------------------------------------------

    def get_indexed_files(self) -> List[str]:
        """Get a list of all files currently in the index."""
        indexer = self._get_incremental_indexer()
        if indexer:
            return indexer.get_indexed_files()
        return []

    def get_file_status(self, file_path: str) -> Optional[dict]:
        """Get the indexing status of a specific file."""
        indexer = self._get_incremental_indexer()
        if indexer:
            return indexer.get_file_status(file_path)
        return None

    def supports_incremental(self) -> bool:
        """Check if incremental indexing is supported."""
        indexer = self._get_incremental_indexer()
        return indexer is not None and indexer.can_run_incremental()
