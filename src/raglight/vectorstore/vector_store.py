from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Dict, Optional, Tuple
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
from .incremental_manifest import IncrementalManifest, IngestionPlan


@dataclass
class IngestionResult:
    """Result of an ingestion operation."""
    files_added: int = 0
    files_updated: int = 0
    files_deleted: int = 0
    files_unchanged: int = 0
    used_incremental: bool = True
    fallback_reason: Optional[str] = None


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
        self._manifest: Optional[IncrementalManifest] = None

    def _get_manifest(self) -> Optional[IncrementalManifest]:
        """Get or create the manifest for incremental indexing."""
        if self._manifest is not None:
            return self._manifest
        
        collection_name = getattr(self, "collection_name", None)
        if not collection_name or not self.persist_directory:
            return None
        
        try:
            self._manifest = IncrementalManifest(
                persist_directory=self.persist_directory,
                collection_name=collection_name,
            )
            return self._manifest
        except Exception as e:
            logging.warning(f"⚠️ Failed to create manifest: {e}")
            return None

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
    ):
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
            logging.warning(f"⚠️ Error processing {file_path}: {e}")
            return [], []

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

    def _ingest_full(
        self,
        data_path: str,
        ignore_folders: List[str],
    ) -> IngestionResult:
        """
        Perform a full (non-incremental) ingestion.
        
        This is the fallback when incremental indexing fails or is disabled.
        """
        logging.info("🔄 Performing full ingestion...")
        
        factory = DocumentProcessorFactory(custom_processors=self.custom_processors)
        files_to_process = self._list_files_to_process(data_path, ignore_folders)
        
        logging.info(f"⏳ Found {len(files_to_process)} files to process")
        
        processed_count = 0
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(
                    self._process_file, file_path, factory, self._flatten_metadata
                )
                for file_path in files_to_process
            ]

            for future in as_completed(futures):
                try:
                    chunks, classes = future.result()
                    if chunks:
                        self.add_documents(chunks)
                        processed_count += 1
                    if classes:
                        self.add_class_documents(classes)
                except Exception as e:
                    logging.warning(f"⚠️ Future raised an exception: {e}")

        manifest = self._get_manifest()
        if manifest:
            manifest.mark_full_index_completed()
            manifest.save()

        logging.info(f"🎉 Full ingestion completed: {processed_count} files processed")
        return IngestionResult(
            files_added=processed_count,
            files_updated=0,
            files_deleted=0,
            files_unchanged=0,
            used_incremental=False,
        )

    def _ingest_incremental(
        self,
        data_path: str,
        ignore_folders: List[str],
    ) -> IngestionResult:
        """
        Perform incremental ingestion.
        
        Only processes files that have been added, modified, or deleted since last ingestion.
        """
        manifest = self._get_manifest()
        if not manifest:
            raise ValueError("Manifest not available for incremental indexing")

        factory = DocumentProcessorFactory(custom_processors=self.custom_processors)
        current_files = self._list_files_to_process(data_path, ignore_folders)

        plan = manifest.plan_ingestion(current_files)
        result = IngestionResult()

        files_to_delete = plan.files_to_delete
        files_to_process = plan.files_to_add + plan.files_to_update

        result.files_unchanged = len(plan.files_unchanged)
        result.files_deleted = len(files_to_delete)

        if files_to_delete:
            logging.info(f"🗑️ Removing {len(files_to_delete)} deleted files from index...")
            for file_path in files_to_delete:
                record = manifest.remove_record(file_path)
                if record:
                    try:
                        deleted_count = self.delete_documents_by_source(file_path)
                        deleted_class_count = self.delete_class_documents_by_source(file_path)
                        logging.info(
                            f"  -> Removed {deleted_count} chunks and {deleted_class_count} class chunks for: {file_path}"
                        )
                    except Exception as e:
                        logging.warning(
                            f"⚠️ Failed to delete documents for {file_path}: {e}"
                        )

        if files_to_process:
            logging.info(
                f"⏳ Processing {len(files_to_process)} files "
                f"({len(plan.files_to_add)} new, {len(plan.files_to_update)} updated)..."
            )

            with ThreadPoolExecutor(max_workers=4) as executor:
                future_to_file = {
                    executor.submit(
                        self._process_file, file_path, factory, self._flatten_metadata
                    ): file_path
                    for file_path in files_to_process
                }

                for future in as_completed(future_to_file):
                    file_path = future_to_file[future]
                    try:
                        chunks, classes = future.result()
                        
                        if file_path in plan.files_to_update:
                            try:
                                self.delete_documents_by_source(file_path)
                                self.delete_class_documents_by_source(file_path)
                            except Exception as e:
                                logging.warning(
                                    f"⚠️ Failed to remove old version of {file_path}: {e}"
                                )

                        chunk_ids = []
                        class_chunk_ids = []

                        if chunks:
                            chunk_ids = self.add_documents(chunks)
                        if classes:
                            class_chunk_ids = self.add_class_documents(classes)

                        manifest.update_record(
                            file_path=file_path,
                            chunk_ids=chunk_ids,
                            class_chunk_ids=class_chunk_ids,
                        )

                        if file_path in plan.files_to_add:
                            result.files_added += 1
                        else:
                            result.files_updated += 1

                        logging.info(f"✅ Processed: {file_path}")

                    except Exception as e:
                        logging.error(f"❌ Failed to process {file_path}: {e}")
                        raise

        manifest.save()

        logging.info(
            f"🎉 Incremental ingestion completed: "
            f"{result.files_added} added, {result.files_updated} updated, "
            f"{result.files_deleted} deleted, {result.files_unchanged} unchanged"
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
                If False, performs full reindexing.
        
        Returns:
            IngestionResult with statistics about the ingestion.
        """
        if not os.path.isdir(data_path):
            logging.error(f"Provided data_path '{data_path}' is not a valid directory.")
            return IngestionResult()

        if ignore_folders is None:
            ignore_folders = Settings.DEFAULT_IGNORE_FOLDERS

        logging.info(f"⏳ Starting ingestion from '{data_path}'...")

        if not incremental:
            return self._ingest_full(data_path, ignore_folders)

        try:
            result = self._ingest_incremental(data_path, ignore_folders)
            result.used_incremental = True
            return result
        except Exception as e:
            fallback_reason = f"Incremental indexing failed: {e}"
            logging.warning(
                f"⚠️ {fallback_reason}\n"
                f"   Falling back to full reindexing..."
            )

            try:
                result = self._ingest_full(data_path, ignore_folders)
                result.fallback_reason = fallback_reason
                result.used_incremental = False
                return result
            except Exception as full_e:
                logging.error(f"❌ Full ingestion also failed: {full_e}")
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
        return any(folder in normalized_path.split(os.sep) for folder in ignore_folders)
