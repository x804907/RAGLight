from __future__ import annotations

import difflib
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class ChunkInfo:
    doc: Document
    original_index: int
    similarity_score: float = 0.0

    @property
    def source(self) -> str:
        return self.doc.metadata.get("source", "")

    @property
    def content(self) -> str:
        return self.doc.page_content

    @property
    def content_hash(self) -> str:
        return self.content.strip()

    def content_similarity(self, other: "ChunkInfo") -> float:
        if not self.content or not other.content:
            return 0.0
        return difflib.SequenceMatcher(None, self.content, other.content).ratio()


class ContextOptimizer:
    DUPLICATE_THRESHOLD = 0.95
    HIGH_SIMILARITY_THRESHOLD = 0.85
    ADJACENT_OVERLAP_MIN_CHARS = 50

    def __init__(self, enable: Optional[bool] = None):
        if enable is None:
            enable = os.environ.get("RAGLIGHT_CONTEXT_OPTIMIZE", "0") == "1"
        self._enable = enable

    @property
    def is_enabled(self) -> bool:
        return self._enable

    def optimize(self, documents: List[Document]) -> List[Document]:
        if not self._enable:
            return documents

        if not documents:
            return []

        try:
            chunks = [
                ChunkInfo(doc=doc, original_index=i, similarity_score=len(documents) - i)
                for i, doc in enumerate(documents)
            ]

            chunks = self._deduplicate(chunks)

            chunks = self._merge_adjacent(chunks)

            chunks = self._sort_chunks(chunks)

            return [chunk.doc for chunk in chunks]

        except Exception as e:
            logger.warning(f"Context optimization failed, falling back to original: {e}")
            return documents

    def _deduplicate(self, chunks: List[ChunkInfo]) -> List[ChunkInfo]:
        if not chunks:
            return []

        seen_hashes: Dict[str, ChunkInfo] = {}
        result: List[ChunkInfo] = []

        for chunk in chunks:
            content_hash = chunk.content_hash

            if content_hash in seen_hashes:
                logger.debug(f"Removing exact duplicate chunk from source: {chunk.source}")
                continue

            is_duplicate = False
            for seen_hash, seen_chunk in list(seen_hashes.items()):
                similarity = chunk.content_similarity(seen_chunk)
                if similarity >= self.DUPLICATE_THRESHOLD:
                    logger.debug(
                        f"Removing near-duplicate chunk (similarity={similarity:.2f}) "
                        f"from source: {chunk.source}"
                    )
                    is_duplicate = True
                    break

            if not is_duplicate:
                seen_hashes[content_hash] = chunk
                result.append(chunk)

        return result

    def _merge_adjacent(self, chunks: List[ChunkInfo]) -> List[ChunkInfo]:
        if len(chunks) < 2:
            return chunks

        source_groups: Dict[str, List[ChunkInfo]] = {}
        for chunk in chunks:
            source = chunk.source
            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append(chunk)

        result: List[ChunkInfo] = []

        for source, source_chunks in source_groups.items():
            if len(source_chunks) < 2:
                result.extend(source_chunks)
                continue

            merged: List[ChunkInfo] = []
            i = 0
            while i < len(source_chunks):
                current = source_chunks[i]

                if i + 1 < len(source_chunks):
                    next_chunk = source_chunks[i + 1]
                    overlap = self._find_overlap(current.content, next_chunk.content)

                    if overlap:
                        merged_content = current.content + next_chunk.content[len(overlap) :]
                        merged_doc = Document(
                            page_content=merged_content,
                            metadata={**current.doc.metadata},
                        )
                        merged_chunk = ChunkInfo(
                            doc=merged_doc,
                            original_index=min(current.original_index, next_chunk.original_index),
                            similarity_score=max(current.similarity_score, next_chunk.similarity_score),
                        )
                        logger.debug(
                            f"Merged adjacent chunks from source: {source}, "
                            f"overlap length: {len(overlap)}"
                        )
                        merged.append(merged_chunk)
                        i += 2
                        continue

                merged.append(current)
                i += 1

            result.extend(merged)

        return result

    def _find_overlap(self, text1: str, text2: str) -> Optional[str]:
        if not text1 or not text2:
            return None

        min_overlap = self.ADJACENT_OVERLAP_MIN_CHARS
        max_check = min(len(text1), len(text2), 500)

        for overlap_len in range(max_check, min_overlap - 1, -1):
            suffix = text1[-overlap_len:]
            prefix = text2[:overlap_len]
            if suffix == prefix:
                return suffix

        return None

    def _sort_chunks(self, chunks: List[ChunkInfo]) -> List[ChunkInfo]:
        if not chunks:
            return []

        source_groups: Dict[str, List[ChunkInfo]] = {}
        for chunk in chunks:
            source = chunk.source
            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append(chunk)

        source_scores: Dict[str, float] = {}
        for source, source_chunks in source_groups.items():
            max_score = max(chunk.similarity_score for chunk in source_chunks)
            min_original_index = min(chunk.original_index for chunk in source_chunks)
            source_scores[source] = (max_score, -min_original_index)

        sorted_sources = sorted(
            source_scores.keys(),
            key=lambda s: source_scores[s],
            reverse=True,
        )

        result: List[ChunkInfo] = []
        for source in sorted_sources:
            source_chunks = source_groups[source]
            source_chunks_sorted = sorted(
                source_chunks,
                key=lambda c: (c.original_index, -c.similarity_score),
            )
            result.extend(source_chunks_sorted)

        return result


def optimize_context(documents: List[Document], enable: Optional[bool] = None) -> List[Document]:
    optimizer = ContextOptimizer(enable=enable)
    return optimizer.optimize(documents)
