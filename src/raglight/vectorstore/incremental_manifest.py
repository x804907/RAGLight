from __future__ import annotations
import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set


@dataclass
class FileRecord:
    """Represents a single file's state in the manifest."""

    file_path: str
    modified_time: float
    file_size: int
    file_hash: str
    chunk_ids: List[str] = field(default_factory=list)
    class_chunk_ids: List[str] = field(default_factory=list)
    embedding_status: str = "completed"
    last_indexed: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> FileRecord:
        return cls(
            file_path=data["file_path"],
            modified_time=data["modified_time"],
            file_size=data["file_size"],
            file_hash=data["file_hash"],
            chunk_ids=data.get("chunk_ids", []),
            class_chunk_ids=data.get("class_chunk_ids", []),
            embedding_status=data.get("embedding_status", "completed"),
            last_indexed=data.get("last_indexed", 0.0),
        )


@dataclass
class IngestionPlan:
    """Result of comparing current files with manifest."""

    files_to_add: List[str] = field(default_factory=list)
    files_to_update: List[str] = field(default_factory=list)
    files_to_delete: List[str] = field(default_factory=list)
    files_unchanged: List[str] = field(default_factory=list)


class IncrementalManifest:
    """
    Manages the incremental indexing manifest file.
    
    The manifest tracks:
    - File metadata (path, mtime, size, hash)
    - Chunk IDs associated with each file
    - Embedding status
    
    This allows for incremental updates instead of full reindexing.
    """

    MANIFEST_VERSION = "1.0"

    def __init__(self, persist_directory: str, collection_name: str) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.manifest_path = self._get_manifest_path()
        self.records: Dict[str, FileRecord] = {}
        self.version: str = self.MANIFEST_VERSION
        self.last_full_index: float = 0.0

        self._load()

    def _get_manifest_path(self) -> Path:
        """Get the path to the manifest file."""
        if not self.persist_directory:
            raise ValueError("persist_directory is required for incremental manifest")
        return Path(self.persist_directory) / f"manifest_{self.collection_name}.json"

    def _load(self) -> None:
        """Load manifest from disk if it exists."""
        if not self.manifest_path.exists():
            logging.info(f"📄 No existing manifest found at {self.manifest_path}")
            return

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.version = data.get("version", self.MANIFEST_VERSION)
            self.last_full_index = data.get("last_full_index", 0.0)

            records_data = data.get("records", {})
            for file_path, record_data in records_data.items():
                self.records[file_path] = FileRecord.from_dict(record_data)

            logging.info(
                f"📄 Loaded manifest with {len(self.records)} file records from {self.manifest_path}"
            )
        except Exception as e:
            logging.warning(
                f"⚠️ Failed to load manifest from {self.manifest_path}: {e}. "
                f"Will start with empty manifest."
            )
            self.records = {}

    def save(self) -> None:
        """Save manifest to disk."""
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "version": self.version,
                "last_full_index": self.last_full_index,
                "records": {
                    file_path: record.to_dict()
                    for file_path, record in self.records.items()
                },
            }

            with open(self.manifest_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            logging.info(f"📄 Manifest saved to {self.manifest_path}")
        except Exception as e:
            logging.error(f"❌ Failed to save manifest to {self.manifest_path}: {e}")
            raise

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
            logging.warning(f"⚠️ Failed to compute hash for {file_path}: {e}")
            return ""

    @staticmethod
    def get_file_info(file_path: str) -> Optional[Dict]:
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
            logging.warning(f"⚠️ Failed to get file info for {file_path}: {e}")
            return None

    def _file_has_changed(self, file_path: str, current_info: Dict) -> bool:
        """Check if a file has changed since last indexing."""
        if file_path not in self.records:
            return True

        record = self.records[file_path]

        if current_info["modified_time"] != record.modified_time:
            return True
        if current_info["file_size"] != record.file_size:
            return True
        if current_info["file_hash"] != record.file_hash:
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

        for file_path in existing_files:
            info = self.get_file_info(file_path)
            if not info:
                plan.files_to_delete.append(file_path)
                continue

            if self._file_has_changed(file_path, info):
                plan.files_to_update.append(file_path)
            else:
                plan.files_unchanged.append(file_path)

        logging.info(
            f"📊 Ingestion plan: "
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
    ) -> None:
        """Update or add a file record in the manifest."""
        info = self.get_file_info(file_path)
        if not info:
            logging.warning(f"⚠️ Cannot update record for missing file: {file_path}")
            return

        record = FileRecord(
            file_path=file_path,
            modified_time=info["modified_time"],
            file_size=info["file_size"],
            file_hash=info["file_hash"],
            chunk_ids=chunk_ids,
            class_chunk_ids=class_chunk_ids or [],
            embedding_status="completed",
            last_indexed=os.path.getmtime(file_path) if os.path.exists(file_path) else 0.0,
        )

        self.records[file_path] = record
        logging.debug(f"📝 Updated manifest record for: {file_path}")

    def remove_record(self, file_path: str) -> Optional[FileRecord]:
        """Remove a file record from the manifest and return it."""
        if file_path in self.records:
            record = self.records.pop(file_path)
            logging.debug(f"🗑️ Removed manifest record for: {file_path}")
            return record
        return None

    def get_all_chunk_ids(self) -> Set[str]:
        """Get all chunk IDs from all records (for cleanup verification)."""
        all_ids = set()
        for record in self.records.values():
            all_ids.update(record.chunk_ids)
            all_ids.update(record.class_chunk_ids)
        return all_ids

    def clear(self) -> None:
        """Clear all records (for full reindex)."""
        self.records = {}
        self.last_full_index = 0.0
        logging.info("📄 Manifest cleared for full reindex")

    def mark_full_index_completed(self) -> None:
        """Mark that a full index has been completed."""
        import time
        self.last_full_index = time.time()
