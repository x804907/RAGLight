from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class ChunkInfo:
    """Information about a single chunk."""

    chunk_id: str
    content_hash: str = ""
    start_index: int = 0
    end_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ChunkInfo:
        return cls(
            chunk_id=data["chunk_id"],
            content_hash=data.get("content_hash", ""),
            start_index=data.get("start_index", 0),
            end_index=data.get("end_index", 0),
        )


@dataclass
class FileRecord:
    """Represents a single file's state in the manifest."""

    file_path: str
    modified_time: float
    file_size: int
    file_hash: str
    chunk_infos: List[ChunkInfo] = field(default_factory=list)
    class_chunk_infos: List[ChunkInfo] = field(default_factory=list)
    embedding_status: str = "completed"
    last_indexed: float = 0.0
    error_message: Optional[str] = None

    @property
    def chunk_ids(self) -> List[str]:
        return [c.chunk_id for c in self.chunk_infos]

    @property
    def class_chunk_ids(self) -> List[str]:
        return [c.chunk_id for c in self.class_chunk_infos]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["chunk_ids"] = self.chunk_ids
        data["class_chunk_ids"] = self.class_chunk_ids
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FileRecord:
        chunk_infos = []
        if "chunk_infos" in data:
            chunk_infos = [ChunkInfo.from_dict(c) for c in data["chunk_infos"]]
        elif "chunk_ids" in data:
            chunk_infos = [ChunkInfo(chunk_id=cid) for cid in data["chunk_ids"]]

        class_chunk_infos = []
        if "class_chunk_infos" in data:
            class_chunk_infos = [
                ChunkInfo.from_dict(c) for c in data["class_chunk_infos"]
            ]
        elif "class_chunk_ids" in data:
            class_chunk_infos = [
                ChunkInfo(chunk_id=cid) for cid in data["class_chunk_ids"]
            ]

        return cls(
            file_path=data["file_path"],
            modified_time=data["modified_time"],
            file_size=data["file_size"],
            file_hash=data["file_hash"],
            chunk_infos=chunk_infos,
            class_chunk_infos=class_chunk_infos,
            embedding_status=data.get("embedding_status", "completed"),
            last_indexed=data.get("last_indexed", 0.0),
            error_message=data.get("error_message"),
        )


@dataclass
class IngestionPlan:
    """Result of comparing current files with manifest."""

    files_to_add: List[str] = field(default_factory=list)
    files_to_update: List[str] = field(default_factory=list)
    files_to_delete: List[str] = field(default_factory=list)
    files_unchanged: List[str] = field(default_factory=list)

    def has_work(self) -> bool:
        return (
            len(self.files_to_add) > 0
            or len(self.files_to_update) > 0
            or len(self.files_to_delete) > 0
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ManifestError(Exception):
    """Base exception for manifest-related errors."""

    pass


class ManifestCorruptedError(ManifestError):
    """Raised when the manifest file is corrupted."""

    pass


class IncrementalManifest:
    """
    Manages the incremental indexing manifest file with robust error handling.

    The manifest tracks:
    - File metadata (path, mtime, size, hash)
    - Chunk IDs associated with each file
    - Embedding status and error information

    Features:
    - Atomic saves using temp files
    - Backup of previous version
    - Corruption detection and recovery
    """

    MANIFEST_VERSION = "1.1"
    BACKUP_SUFFIX = ".backup"

    def __init__(self, persist_directory: str, collection_name: str) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.manifest_path = self._get_manifest_path()
        self.backup_path = Path(str(self.manifest_path) + self.BACKUP_SUFFIX)
        self.records: Dict[str, FileRecord] = {}
        self.version: str = self.MANIFEST_VERSION
        self.last_full_index: float = 0.0
        self._dirty: bool = False

        self._load()

    def _get_manifest_path(self) -> Path:
        """Get the path to the manifest file."""
        if not self.persist_directory:
            raise ValueError("persist_directory is required for incremental manifest")
        return Path(self.persist_directory) / f"manifest_{self.collection_name}.json"

    def _load(self) -> None:
        """Load manifest from disk, with corruption recovery."""
        if not self.manifest_path.exists():
            logger.info(f"No existing manifest found at {self.manifest_path}")
            return

        load_paths = [self.manifest_path]
        if self.backup_path.exists():
            load_paths.append(self.backup_path)

        last_error: Optional[Exception] = None
        for path in load_paths:
            try:
                self._load_from_path(path)
                if path == self.backup_path:
                    logger.warning(
                        f"Loaded from backup {self.backup_path} because primary manifest was corrupted"
                    )
                return
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                last_error = e
                logger.warning(f"Failed to load manifest from {path}: {e}")
                continue
            except Exception as e:
                last_error = e
                logger.error(f"Unexpected error loading manifest from {path}: {e}")
                continue

        logger.warning(
            f"All manifest files corrupted or unreadable. Starting with empty manifest. Error: {last_error}"
        )
        self.records = {}

    def _load_from_path(self, path: Path) -> None:
        """Load manifest from a specific file path."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ManifestCorruptedError(f"Manifest is not a dictionary: {type(data)}")

        self.version = data.get("version", self.MANIFEST_VERSION)
        self.last_full_index = data.get("last_full_index", 0.0)

        records_data = data.get("records", {})
        if not isinstance(records_data, dict):
            raise ManifestCorruptedError(
                f"Manifest 'records' is not a dictionary: {type(records_data)}"
            )

        new_records: Dict[str, FileRecord] = {}
        for file_path, record_data in records_data.items():
            if not isinstance(record_data, dict):
                logger.warning(
                    f"Skipping invalid record for {file_path}: not a dictionary"
                )
                continue
            try:
                new_records[file_path] = FileRecord.from_dict(record_data)
            except (KeyError, TypeError) as e:
                logger.warning(
                    f"Skipping corrupted record for {file_path}: {e}"
                )
                continue

        self.records = new_records
        self._dirty = False
        logger.info(
            f"Loaded manifest with {len(self.records)} file records from {path}"
        )

    def _save_atomic(self) -> None:
        """
        Save manifest atomically using temp file + rename.

        Also creates a backup of the previous version.
        """
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": self.version,
            "last_full_index": self.last_full_index,
            "records": {
                file_path: record.to_dict()
                for file_path, record in self.records.items()
            },
        }

        fd, temp_path = tempfile.mkstemp(
            dir=self.manifest_path.parent,
            prefix=".manifest_tmp_",
            suffix=".json",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            if self.manifest_path.exists():
                if self.backup_path.exists():
                    self.backup_path.unlink()
                shutil.copy2(self.manifest_path, self.backup_path)

            os.replace(temp_path, self.manifest_path)
            self._dirty = False
            logger.info(f"Manifest saved to {self.manifest_path}")

        except Exception:
            if os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass
            raise

    def save(self) -> None:
        """Save manifest to disk with error handling."""
        try:
            self._save_atomic()
        except Exception as e:
            logger.error(f"Failed to save manifest: {e}")
            raise ManifestError(f"Failed to save manifest: {e}") from e

    def mark_dirty(self) -> None:
        """Mark the manifest as needing to be saved."""
        self._dirty = True

    def is_dirty(self) -> bool:
        """Check if the manifest has unsaved changes."""
        return self._dirty

    @staticmethod
    def compute_file_hash(file_path: str) -> str:
        """Compute a hash of the file content for change detection."""
        hasher = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception as e:
            logger.warning(f"Failed to compute hash for {file_path}: {e}")
            return ""

    @staticmethod
    def get_file_info(file_path: str) -> Optional[Dict[str, Any]]:
        """Get file metadata: mtime, size, and hash."""
        if not os.path.exists(file_path):
            return None

        try:
            stat = os.stat(file_path)
            return {
                "modified_time": stat.st_mtime,
                "file_size": stat.st_size,
                "file_hash": IncrementalManifest.compute_file_hash(file_path),
            }
        except Exception as e:
            logger.warning(f"Failed to get file info for {file_path}: {e}")
            return None

    def _file_has_changed(self, file_path: str, current_info: Dict[str, Any]) -> bool:
        """Check if a file has changed since last indexing."""
        if file_path not in self.records:
            return True

        record = self.records[file_path]

        if current_info["modified_time"] != record.modified_time:
            logger.debug(f"File {file_path} changed: mtime differs")
            return True
        if current_info["file_size"] != record.file_size:
            logger.debug(f"File {file_path} changed: size differs")
            return True
        if current_info["file_hash"] != record.file_hash:
            logger.debug(f"File {file_path} changed: hash differs")
            return True

        return False

    def plan_ingestion(
        self, current_files: List[str]
    ) -> IngestionPlan:
        """
        Compare current files with manifest to determine what needs to be done.

        Args:
            current_files: List of file paths currently in the data directory

        Returns:
            IngestionPlan with files to add, update, delete, and unchanged
        """
        plan = IngestionPlan()

        current_files_set = set(current_files)
        manifest_files_set = set(self.records.keys())

        files_to_add = current_files_set - manifest_files_set
        files_to_delete = manifest_files_set - current_files_set
        existing_files = current_files_set & manifest_files_set

        plan.files_to_delete = list(files_to_delete)

        for file_path in files_to_add:
            info = self.get_file_info(file_path)
            if info:
                plan.files_to_add.append(file_path)
            else:
                logger.warning(
                    f"Skipping file that cannot be accessed: {file_path}"
                )

        for file_path in existing_files:
            info = self.get_file_info(file_path)
            if not info:
                plan.files_to_delete.append(file_path)
                logger.warning(
                    f"Previously indexed file no longer accessible, marking for deletion: {file_path}"
                )
                continue

            if self._file_has_changed(file_path, info):
                plan.files_to_update.append(file_path)
            else:
                plan.files_unchanged.append(file_path)

        logger.info(
            f"Ingestion plan: "
            f"{len(plan.files_to_add)} new, "
            f"{len(plan.files_to_update)} updated, "
            f"{len(plan.files_to_delete)} deleted, "
            f"{len(plan.files_unchanged)} unchanged"
        )

        return plan

    def update_record(
        self,
        file_path: str,
        chunk_ids: List[str],
        class_chunk_ids: List[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """
        Update or add a file record in the manifest.

        Args:
            file_path: Path to the file
            chunk_ids: List of chunk IDs for this file
            class_chunk_ids: List of class chunk IDs
            error_message: Error message if indexing failed
        """
        info = self.get_file_info(file_path)
        if not info:
            logger.warning(f"Cannot update record for missing file: {file_path}")
            if error_message:
                if file_path in self.records:
                    self.records[file_path].error_message = error_message
                    self.records[file_path].embedding_status = "failed"
                    self._dirty = True
            return

        chunk_infos = [ChunkInfo(chunk_id=cid) for cid in chunk_ids]
        class_chunk_infos = (
            [ChunkInfo(chunk_id=cid) for cid in (class_chunk_ids or [])]
        )

        record = FileRecord(
            file_path=file_path,
            modified_time=info["modified_time"],
            file_size=info["file_size"],
            file_hash=info["file_hash"],
            chunk_infos=chunk_infos,
            class_chunk_infos=class_chunk_infos,
            embedding_status="failed" if error_message else "completed",
            last_indexed=time.time(),
            error_message=error_message,
        )

        self.records[file_path] = record
        self._dirty = True
        logger.debug(f"Updated manifest record for: {file_path}")

    def remove_record(self, file_path: str) -> Optional[FileRecord]:
        """Remove a file record from the manifest and return it."""
        if file_path in self.records:
            record = self.records.pop(file_path)
            self._dirty = True
            logger.debug(f"Removed manifest record for: {file_path}")
            return record
        return None

    def get_record(self, file_path: str) -> Optional[FileRecord]:
        """Get a record by file path."""
        return self.records.get(file_path)

    def get_all_chunk_ids(self) -> Set[str]:
        """Get all chunk IDs from all records (for cleanup verification)."""
        all_ids = set()
        for record in self.records.values():
            all_ids.update(record.chunk_ids)
            all_ids.update(record.class_chunk_ids)
        return all_ids

    def get_all_file_paths(self) -> List[str]:
        """Get all file paths in the manifest."""
        return list(self.records.keys())

    def clear(self) -> None:
        """Clear all records (for full reindex)."""
        self.records = {}
        self.last_full_index = 0.0
        self._dirty = True
        logger.info("Manifest cleared for full reindex")

    def mark_full_index_completed(self) -> None:
        """Mark that a full index has been completed."""
        self.last_full_index = time.time()
        self._dirty = True

    def get_failed_records(self) -> List[FileRecord]:
        """Get all records with failed embedding status."""
        return [
            r for r in self.records.values() if r.embedding_status == "failed"
        ]

    def __enter__(self) -> IncrementalManifest:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """
        Context manager exit.

        If there was an exception and the manifest is dirty, do NOT save.
        Only save on successful exit.
        """
        if exc_type is None and self._dirty:
            try:
                self.save()
            except Exception as e:
                logger.error(f"Failed to save manifest on context exit: {e}")
        elif exc_type is not None and self._dirty:
            logger.warning(
                f"Not saving manifest due to exception: {exc_type.__name__}: {exc_val}"
            )
        return False
