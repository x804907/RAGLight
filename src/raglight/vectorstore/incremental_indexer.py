from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Protocol, Tuple

from .incremental_manifest import (
    IncrementalManifest,
    IngestionPlan,
    ManifestError,
)

logger = logging.getLogger(__name__)


class VectorStoreProtocol(Protocol):
    """Protocol defining the interface required for incremental indexing."""

    def _list_files_to_process(
        self, data_path: str, ignore_folders: List[str]
    ) -> List[str]:
        ...

    def _process_file(
        self,
        file_path: str,
        factory: Any,
        flatten_metadata: Callable,
    ) -> Tuple[List[Any], List[Any]]:
        ...

    def _flatten_metadata(self, documents: List[Any]) -> List[Any]:
        ...

    def add_documents(self, documents: List[Any]) -> List[str]:
        ...

    def add_class_documents(self, documents: List[Any]) -> List[str]:
        ...

    def delete_documents_by_source(self, source: str) -> int:
        ...

    def delete_class_documents_by_source(self, source: str) -> int:
        ...


@dataclass
class IncrementalIndexerResult:
    """Result of an incremental indexing operation."""

    files_added: int = 0
    files_updated: int = 0
    files_deleted: int = 0
    files_unchanged: int = 0
    used_incremental: bool = True
    fallback_reason: Optional[str] = None
    plan: Optional[IngestionPlan] = None

    def has_changes(self) -> bool:
        return (
            self.files_added > 0
            or self.files_updated > 0
            or self.files_deleted > 0
        )


class IncrementalIndexingError(Exception):
    """Base exception for incremental indexing errors."""

    pass


class IncrementalIndexer:
    """
    Handles incremental indexing logic separately from the vector store.

    This class encapsulates:
    - Manifest management
    - Change detection
    - Incremental update logic
    - Fallback to full reindex on failure
    """

    def __init__(
        self,
        vector_store: VectorStoreProtocol,
        persist_directory: str,
        collection_name: str,
        factory: Any,
    ) -> None:
        self.vector_store = vector_store
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.factory = factory
        self._manifest: Optional[IncrementalManifest] = None

    def _get_manifest(self) -> Optional[IncrementalManifest]:
        """Get or create the manifest."""
        if self._manifest is not None:
            return self._manifest

        if not self.persist_directory or not self.collection_name:
            logger.warning(
                "Cannot use incremental indexing: persist_directory or collection_name not set"
            )
            return None

        try:
            self._manifest = IncrementalManifest(
                persist_directory=self.persist_directory,
                collection_name=self.collection_name,
            )
            return self._manifest
        except Exception as e:
            logger.warning(f"Failed to create manifest: {e}")
            return None

    def _delete_file_from_index(self, file_path: str) -> None:
        """Delete all chunks for a file from the vector store."""
        try:
            deleted_chunks = self.vector_store.delete_documents_by_source(file_path)
            deleted_classes = self.vector_store.delete_class_documents_by_source(
                file_path
            )
            logger.info(
                f"Deleted {deleted_chunks} chunks and {deleted_classes} class chunks for: {file_path}"
            )
        except Exception as e:
            logger.error(f"Failed to delete documents for {file_path}: {e}")
            raise IncrementalIndexingError(
                f"Failed to delete documents for {file_path}: {e}"
            ) from e

    def _process_and_add_file(self, file_path: str) -> Tuple[List[str], List[str]]:
        """
        Process a single file and add its chunks to the index.

        Returns:
            Tuple of (chunk_ids, class_chunk_ids)
        """
        try:
            chunks, classes = self.vector_store._process_file(
                file_path,
                self.factory,
                self.vector_store._flatten_metadata,
            )

            chunk_ids: List[str] = []
            class_chunk_ids: List[str] = []

            if chunks:
                chunk_ids = self.vector_store.add_documents(chunks)
                logger.info(f"Added {len(chunk_ids)} chunks for: {file_path}")

            if classes:
                class_chunk_ids = self.vector_store.add_class_documents(classes)
                logger.info(f"Added {len(class_chunk_ids)} class chunks for: {file_path}")

            return chunk_ids, class_chunk_ids

        except Exception as e:
            logger.error(f"Failed to process file {file_path}: {e}")
            raise IncrementalIndexingError(
                f"Failed to process file {file_path}: {e}"
            ) from e

    def _execute_incremental(
        self,
        data_path: str,
        ignore_folders: List[str],
        manifest: IncrementalManifest,
    ) -> IncrementalIndexerResult:
        """
        Execute the incremental indexing plan.

        This is the core incremental logic that:
        1. Deletes chunks for removed files
        2. Updates chunks for modified files (delete old, add new)
        3. Adds chunks for new files
        4. Updates the manifest after each successful operation
        """
        from ..document_processing.document_processor_factory import (
            DocumentProcessorFactory,
        )

        factory = DocumentProcessorFactory(
            custom_processors=getattr(self.vector_store, "custom_processors", {})
        )

        current_files = self.vector_store._list_files_to_process(
            data_path, ignore_folders
        )

        plan = manifest.plan_ingestion(current_files)
        result = IncrementalIndexerResult(plan=plan)

        if not plan.has_work():
            logger.info("No changes detected, skipping incremental update")
            result.files_unchanged = len(plan.files_unchanged)
            result.used_incremental = True
            return result

        with manifest:
            if plan.files_to_delete:
                logger.info(
                    f"Removing {len(plan.files_to_delete)} deleted files from index"
                )
                for file_path in plan.files_to_delete:
                    self._delete_file_from_index(file_path)
                    manifest.remove_record(file_path)
                    result.files_deleted += 1

            files_to_process = plan.files_to_add + plan.files_to_update

            if files_to_process:
                logger.info(
                    f"Processing {len(files_to_process)} files "
                    f"({len(plan.files_to_add)} new, {len(plan.files_to_update)} updated)"
                )

                for file_path in files_to_process:
                    if file_path in plan.files_to_update:
                        logger.info(f"Updating modified file: {file_path}")
                        self._delete_file_from_index(file_path)

                    chunk_ids, class_chunk_ids = self._process_and_add_file(file_path)

                    manifest.update_record(
                        file_path=file_path,
                        chunk_ids=chunk_ids,
                        class_chunk_ids=class_chunk_ids,
                    )

                    if file_path in plan.files_to_add:
                        result.files_added += 1
                    else:
                        result.files_updated += 1

                    logger.info(f"Successfully processed: {file_path}")

            result.files_unchanged = len(plan.files_unchanged)
            result.used_incremental = True

            logger.info(
                f"Incremental indexing completed: "
                f"{result.files_added} added, {result.files_updated} updated, "
                f"{result.files_deleted} deleted, {result.files_unchanged} unchanged"
            )

            return result

    def run_incremental(
        self,
        data_path: str,
        ignore_folders: List[str],
    ) -> IncrementalIndexerResult:
        """
        Run incremental indexing with proper error handling and fallback.

        If incremental indexing fails at any point:
        1. The manifest is NOT saved (context manager handles this)
        2. We log the error
        3. The caller can choose to fall back to full reindex
        """
        manifest = self._get_manifest()
        if manifest is None:
            raise IncrementalIndexingError(
                "Cannot run incremental indexing: manifest not available"
            )

        try:
            return self._execute_incremental(data_path, ignore_folders, manifest)
        except ManifestError as e:
            logger.error(f"Manifest error during incremental indexing: {e}")
            raise IncrementalIndexingError(f"Manifest error: {e}") from e
        except IncrementalIndexingError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error during incremental indexing: {e}")
            raise IncrementalIndexingError(
                f"Unexpected error during incremental indexing: {e}"
            ) from e

    def can_run_incremental(self) -> bool:
        """Check if incremental indexing is possible."""
        return self._get_manifest() is not None

    def get_manifest(self) -> Optional[IncrementalManifest]:
        """Get the underlying manifest instance."""
        return self._get_manifest()

    def get_indexed_files(self) -> List[str]:
        """Get a list of all files currently in the index."""
        manifest = self._get_manifest()
        if manifest:
            return manifest.get_all_file_paths()
        return []

    def get_file_status(self, file_path: str) -> Optional[dict]:
        """Get the indexing status of a specific file."""
        manifest = self._get_manifest()
        if manifest:
            record = manifest.get_record(file_path)
            if record:
                return {
                    "file_path": record.file_path,
                    "modified_time": record.modified_time,
                    "file_size": record.file_size,
                    "chunk_count": len(record.chunk_ids),
                    "class_chunk_count": len(record.class_chunk_ids),
                    "embedding_status": record.embedding_status,
                    "last_indexed": record.last_indexed,
                    "error_message": record.error_message,
                }
        return None
