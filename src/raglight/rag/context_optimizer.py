from __future__ import annotations

import difflib
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SCORE_KEY_RERANK = "_rerank_score"
SCORE_KEY_RETRIEVAL = "_retrieval_score"
SOURCE_KEY = "source"
UNKNOWN_SOURCE = "_unknown_"


@dataclass
class ChunkInfo:
    doc: Document
    original_index: int
    score: float
    score_source: str

    @property
    def source(self) -> str:
        s = self.doc.metadata.get(SOURCE_KEY, "")
        return s if s else UNKNOWN_SOURCE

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
    SCORE_SOURCE_RERANK = "rerank"
    SCORE_SOURCE_RETRIEVAL = "retrieval"
    SCORE_SOURCE_RETRIEVAL_ORDER = "retrieval_order"

    SCORE_PRIORITY = {
        SCORE_SOURCE_RERANK: 3,
        SCORE_SOURCE_RETRIEVAL: 2,
        SCORE_SOURCE_RETRIEVAL_ORDER: 1,
    }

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
            chunks = self._build_chunks_with_scores(documents)

            if logger.isEnabledFor(logging.DEBUG):
                score_types = {}
                for chunk in chunks:
                    score_types[chunk.score_source] = score_types.get(chunk.score_source, 0) + 1
                logger.debug(f"Chunk scores: {score_types}")

            chunks = self._deduplicate(chunks)

            chunks = self._merge_adjacent(chunks)

            chunks = self._sort_chunks(chunks)

            return [chunk.doc for chunk in chunks]

        except Exception as e:
            logger.warning(
                f"Context optimization failed, falling back to original. Error: {e}",
                exc_info=True,
            )
            return documents

    def _build_chunks_with_scores(self, documents: List[Document]) -> List[ChunkInfo]:
        chunks: List[ChunkInfo] = []
        doc_count = len(documents)

        for i, doc in enumerate(documents):
            rerank_score = doc.metadata.get(SCORE_KEY_RERANK)
            retrieval_score = doc.metadata.get(SCORE_KEY_RETRIEVAL)

            if rerank_score is not None and isinstance(rerank_score, (int, float)):
                score = float(rerank_score)
                score_source = self.SCORE_SOURCE_RERANK
            elif retrieval_score is not None and isinstance(retrieval_score, (int, float)):
                score = float(retrieval_score)
                score_source = self.SCORE_SOURCE_RETRIEVAL
            else:
                score = float(doc_count - i)
                score_source = self.SCORE_SOURCE_RETRIEVAL_ORDER

            chunks.append(
                ChunkInfo(
                    doc=doc,
                    original_index=i,
                    score=score,
                    score_source=score_source,
                )
            )

        return chunks

    def _deduplicate(self, chunks: List[ChunkInfo]) -> List[ChunkInfo]:
        if not chunks:
            return []

        sorted_by_score = sorted(chunks, key=lambda c: c.score, reverse=True)

        seen_hashes: Dict[str, ChunkInfo] = {}
        kept: List[ChunkInfo] = []

        for chunk in sorted_by_score:
            content_hash = chunk.content_hash

            if content_hash in seen_hashes:
                existing = seen_hashes[content_hash]
                logger.debug(
                    f"Removing exact duplicate: "
                    f"source={chunk.source}, existing_source={existing.source}"
                )
                continue

            is_duplicate = False
            for seen_hash, seen_chunk in list(seen_hashes.items()):
                similarity = chunk.content_similarity(seen_chunk)
                if similarity >= self.DUPLICATE_THRESHOLD:
                    logger.debug(
                        f"Removing near-duplicate (similarity={similarity:.2f}): "
                        f"source={chunk.source}, score={chunk.score:.4f}, "
                        f"kept_source={seen_chunk.source}, kept_score={seen_chunk.score:.4f}"
                    )
                    is_duplicate = True
                    break

            if not is_duplicate:
                seen_hashes[content_hash] = chunk
                kept.append(chunk)

        result = sorted(kept, key=lambda c: c.original_index)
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

        for source in source_groups:
            source_groups[source].sort(key=lambda c: c.original_index)

        result: List[ChunkInfo] = []

        for source, source_chunks in source_groups.items():
            if len(source_chunks) < 2:
                result.extend(source_chunks)
                continue

            if source == UNKNOWN_SOURCE:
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
                        merged_content = current.content + next_chunk.content[len(overlap):]

                        merged_metadata = dict(current.doc.metadata)
                        for key, value in next_chunk.doc.metadata.items():
                            if key not in merged_metadata:
                                merged_metadata[key] = value

                        merged_metadata["_merged"] = True
                        merged_metadata["_merged_from_indices"] = [
                            current.original_index,
                            next_chunk.original_index,
                        ]

                        merged_doc = Document(
                            page_content=merged_content,
                            metadata=merged_metadata,
                        )

                        merged_chunk = ChunkInfo(
                            doc=merged_doc,
                            original_index=min(current.original_index, next_chunk.original_index),
                            score=max(current.score, next_chunk.score),
                            score_source=(
                                current.score_source
                                if current.score >= next_chunk.score
                                else next_chunk.score_source
                            ),
                        )

                        logger.debug(
                            f"Merged adjacent chunks: source={source}, "
                            f"overlap_len={len(overlap)}, "
                            f"indices=[{current.original_index}, {next_chunk.original_index}]"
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

        source_metrics: Dict[str, Tuple[float, float, float, float, int]] = {}
        for source, source_chunks in source_groups.items():
            max_score = max(chunk.score for chunk in source_chunks)
            avg_score = sum(chunk.score for chunk in source_chunks) / len(source_chunks)
            min_original_index = min(chunk.original_index for chunk in source_chunks)

            max_score_priority = max(
                self.SCORE_PRIORITY.get(c.score_source, 0) for c in source_chunks
            )

            has_rerank_score = any(
                c.score_source == self.SCORE_SOURCE_RERANK for c in source_chunks
            )
            has_retrieval_score = any(
                c.score_source == self.SCORE_SOURCE_RETRIEVAL for c in source_chunks
            )

            source_metrics[source] = (
                float(has_rerank_score),
                float(has_retrieval_score),
                max_score_priority,
                max_score,
                avg_score,
                -min_original_index,
            )

        sorted_sources = sorted(
            source_metrics.keys(),
            key=lambda s: source_metrics[s],
            reverse=True,
        )

        result: List[ChunkInfo] = []
        for source in sorted_sources:
            source_chunks = source_groups[source]
            source_chunks_sorted = sorted(
                source_chunks,
                key=lambda c: (
                    -self.SCORE_PRIORITY.get(c.score_source, 0),
                    -c.score,
                    c.original_index,
                ),
            )
            result.extend(source_chunks_sorted)

        if logger.isEnabledFor(logging.DEBUG):
            order_info = [
                f"{c.source}#{c.original_index}(score={c.score:.4f},src={c.score_source})"
                for c in result
            ]
            logger.debug(f"Final chunk order: {order_info}")

        return result


def optimize_context(documents: List[Document], enable: Optional[bool] = None) -> List[Document]:
    optimizer = ContextOptimizer(enable=enable)
    return optimizer.optimize(documents)
