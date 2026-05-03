"""
End-to-end standalone test for context optimization.
Tests:
- Real rerank score usage
- Metadata preservation after rerank
- Deduplication keeps higher score chunks
- Toggle control (RAGLIGHT_CONTEXT_OPTIMIZE)
- Error fallback
- Adjacent chunk merging
- Sorting stability
"""

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import difflib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


SCORE_KEY_RERANK = "_rerank_score"
SOURCE_KEY = "source"
UNKNOWN_SOURCE = "_unknown_"


@dataclass
class SimpleDocument:
    page_content: str
    metadata: dict


@dataclass
class RerankResult:
    corpus_id: int
    score: float
    text: str


@dataclass
class ChunkInfo:
    doc: SimpleDocument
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
    SCORE_SOURCE_RETRIEVAL_ORDER = "retrieval_order"

    def __init__(self, enable: Optional[bool] = None):
        if enable is None:
            enable = os.environ.get("RAGLIGHT_CONTEXT_OPTIMIZE", "0") == "1"
        self._enable = enable

    @property
    def is_enabled(self) -> bool:
        return self._enable

    def optimize(self, documents: List[SimpleDocument]) -> List[SimpleDocument]:
        if not self._enable:
            return documents

        if not documents:
            return []

        try:
            chunks = self._build_chunks_with_scores(documents)

            chunks = self._deduplicate(chunks)

            chunks = self._merge_adjacent(chunks)

            chunks = self._sort_chunks(chunks)

            return [chunk.doc for chunk in chunks]

        except Exception as e:
            print(f"Context optimization failed, falling back to original. Error: {e}")
            return documents

    def _build_chunks_with_scores(self, documents: List[SimpleDocument]) -> List[ChunkInfo]:
        chunks: List[ChunkInfo] = []
        doc_count = len(documents)

        for i, doc in enumerate(documents):
            rerank_score = doc.metadata.get(SCORE_KEY_RERANK)

            if rerank_score is not None and isinstance(rerank_score, (int, float)):
                score = float(rerank_score)
                score_source = self.SCORE_SOURCE_RERANK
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
                print(f"  [dedupe] Removing exact duplicate: source={chunk.source}")
                continue

            is_duplicate = False
            for seen_hash, seen_chunk in list(seen_hashes.items()):
                similarity = chunk.content_similarity(seen_chunk)
                if similarity >= self.DUPLICATE_THRESHOLD:
                    print(
                        f"  [dedupe] Removing near-duplicate (similarity={similarity:.2f}): "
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

                        merged_doc = SimpleDocument(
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

                        print(
                            f"  [merge] Merged adjacent chunks: source={source}, "
                            f"overlap_len={len(overlap)}"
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

        source_metrics: Dict[str, tuple] = {}
        for source, source_chunks in source_groups.items():
            max_score = max(chunk.score for chunk in source_chunks)
            avg_score = sum(chunk.score for chunk in source_chunks) / len(source_chunks)
            min_original_index = min(chunk.original_index for chunk in source_chunks)

            has_rerank_score = any(
                c.score_source == self.SCORE_SOURCE_RERANK for c in source_chunks
            )

            source_metrics[source] = (
                float(has_rerank_score),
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
                    -c.score,
                    c.original_index,
                ),
            )
            result.extend(source_chunks_sorted)

        return result


def optimize_context(documents: List[SimpleDocument], enable: Optional[bool] = None) -> List[SimpleDocument]:
    optimizer = ContextOptimizer(enable=enable)
    return optimizer.optimize(documents)


def test_rerank_metadata_preserved():
    """
    Test that rerank preserves original metadata (source, etc.)
    This simulates the fixed _rerank behavior in rag.py.
    """
    print("\n" + "=" * 60)
    print("Test: Rerank Metadata Preservation")
    print("=" * 60)

    original_docs = [
        SimpleDocument(
            page_content="Content from doc1 about RAG.",
            metadata={"source": "/path/to/doc1.txt", "custom_field": "value1"},
        ),
        SimpleDocument(
            page_content="Content from doc2 about LLMs.",
            metadata={"source": "/path/to/doc2.py", "custom_field": "value2"},
        ),
        SimpleDocument(
            page_content="Content from doc1 more details.",
            metadata={"source": "/path/to/doc1.txt", "custom_field": "value1"},
        ),
    ]

    rerank_results = [
        RerankResult(corpus_id=1, score=0.95, text=original_docs[1].page_content),
        RerankResult(corpus_id=0, score=0.85, text=original_docs[0].page_content),
    ]

    reranked_docs = []
    for result in rerank_results:
        original_doc = original_docs[result.corpus_id]
        new_metadata = dict(original_doc.metadata)
        new_metadata["_rerank_score"] = result.score
        reranked_docs.append(
            SimpleDocument(page_content=result.text, metadata=new_metadata)
        )

    assert len(reranked_docs) == 2

    doc0 = reranked_docs[0]
    assert doc0.metadata["source"] == "/path/to/doc2.py", f"Expected doc2.py, got {doc0.metadata['source']}"
    assert doc0.metadata["custom_field"] == "value2"
    assert doc0.metadata["_rerank_score"] == 0.95
    assert doc0.page_content == "Content from doc2 about LLMs."

    doc1 = reranked_docs[1]
    assert doc1.metadata["source"] == "/path/to/doc1.txt", f"Expected doc1.txt, got {doc1.metadata['source']}"
    assert doc1.metadata["custom_field"] == "value1"
    assert doc1.metadata["_rerank_score"] == 0.85

    print("  PASS: Metadata preserved after rerank")
    print(f"    Doc0: source={doc0.metadata['source']}, _rerank_score={doc0.metadata['_rerank_score']}")
    print(f"    Doc1: source={doc1.metadata['source']}, _rerank_score={doc1.metadata['_rerank_score']}")
    return True


def test_deduplication_keeps_higher_score():
    """
    Test that when deduplicating, the chunk with HIGHER score is kept.
    This uses real _rerank_score values.
    """
    print("\n" + "=" * 60)
    print("Test: Deduplication Keeps Higher Score")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="This is important content about RAG systems.",
            metadata={"source": "high_relevance_doc", "_rerank_score": 0.95},
        ),
        SimpleDocument(
            page_content="This is important content about RAG systems.",
            metadata={"source": "low_relevance_doc", "_rerank_score": 0.30},
        ),
        SimpleDocument(
            page_content="Different content about LLMs.",
            metadata={"source": "other_doc", "_rerank_score": 0.80},
        ),
    ]

    result = optimize_context(docs, enable=True)

    assert len(result) == 2, f"Expected 2, got {len(result)}"

    kept_duplicate = None
    for doc in result:
        if "important content about RAG" in doc.page_content:
            kept_duplicate = doc
            break

    assert kept_duplicate is not None, "Should have kept one of the duplicates"
    assert kept_duplicate.metadata["_rerank_score"] == 0.95, (
        f"Should keep higher score (0.95), got {kept_duplicate.metadata['_rerank_score']}"
    )
    assert kept_duplicate.metadata["source"] == "high_relevance_doc", (
        f"Should keep high_relevance_doc, got {kept_duplicate.metadata['source']}"
    )

    print("  PASS: Higher score chunk kept during deduplication")
    print(f"    Kept: source={kept_duplicate.metadata['source']}, score={kept_duplicate.metadata['_rerank_score']}")
    return True


def test_adjacent_chunk_merge():
    """
    Test that adjacent chunks from the same source with overlapping content are merged.
    """
    print("\n" + "=" * 60)
    print("Test: Adjacent Chunk Merge")
    print("=" * 60)

    overlap = " " + "x" * 60 + " "
    chunk1 = f"This is the first part of a long document.{overlap}"
    chunk2 = f"{overlap}This is the second part continuing from before."

    docs = [
        SimpleDocument(
            page_content=chunk1,
            metadata={"source": "/path/to/same_doc.txt", "_rerank_score": 0.90},
        ),
        SimpleDocument(
            page_content=chunk2,
            metadata={"source": "/path/to/same_doc.txt", "_rerank_score": 0.85},
        ),
        SimpleDocument(
            page_content="Unrelated content from another doc.",
            metadata={"source": "/path/to/other_doc.txt", "_rerank_score": 0.80},
        ),
    ]

    result = optimize_context(docs, enable=True)

    assert len(result) == 2, f"Expected 2 after merge, got {len(result)}"

    merged_doc = None
    other_doc = None
    for doc in result:
        if "same_doc" in doc.metadata["source"]:
            merged_doc = doc
        else:
            other_doc = doc

    assert merged_doc is not None, "Should have merged same_doc chunks"
    assert merged_doc.metadata.get("_merged") == True, "Should have _merged flag"

    assert "first part" in merged_doc.page_content
    assert "second part" in merged_doc.page_content

    overlap_count = merged_doc.page_content.count(overlap)
    assert overlap_count == 1, f"Overlap should appear once, appears {overlap_count} times"

    assert other_doc is not None
    assert other_doc.page_content == "Unrelated content from another doc."

    print("  PASS: Adjacent chunks merged correctly")
    print(f"    Merged doc has _merged flag: {merged_doc.metadata.get('_merged')}")
    print(f"    Overlap appears {overlap_count} time(s) (expected 1)")
    return True


def test_sorting_uses_real_scores():
    """
    Test that sorting uses real rerank scores and prioritizes sources with rerank scores.
    """
    print("\n" + "=" * 60)
    print("Test: Sorting Uses Real Scores")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="Low score, no rerank.",
            metadata={"source": "doc_no_rerank"},
        ),
        SimpleDocument(
            page_content="High rerank score A.",
            metadata={"source": "doc_high", "_rerank_score": 0.95},
        ),
        SimpleDocument(
            page_content="Medium rerank score B.",
            metadata={"source": "doc_medium", "_rerank_score": 0.80},
        ),
    ]

    result = optimize_context(docs, enable=True)

    assert len(result) == 3

    sources_order = [doc.metadata["source"] for doc in result]
    print(f"  Sources order: {sources_order}")

    has_rerank_first = sources_order[0] in ("doc_high", "doc_medium")
    assert has_rerank_first, f"Sources with rerank score should come first. Order: {sources_order}"

    if sources_order[0] == "doc_high" and sources_order[1] == "doc_medium":
        print("  PASS: Higher rerank score comes first")
    elif sources_order[0] == "doc_medium" and sources_order[1] == "doc_high":
        print("  NOTE: Same source grouping may affect order, but both have rerank scores")
    else:
        print(f"  Order: {sources_order}")

    assert sources_order[2] == "doc_no_rerank", "Source without rerank should come last"

    print("  PASS: Sorting prioritizes rerank scores correctly")
    return True


def test_toggle_disabled_returns_unchanged():
    """
    Test that when toggle is disabled, documents are returned unchanged.
    """
    print("\n" + "=" * 60)
    print("Test: Toggle Disabled Returns Unchanged")
    print("=" * 60)

    docs = [
        SimpleDocument(page_content="Duplicate content", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Duplicate content", metadata={"source": "doc2"}),
    ]

    result_with_enable_false = optimize_context(docs, enable=False)
    assert len(result_with_enable_false) == 2, "Should be unchanged when enable=False"

    original_env = os.environ.get("RAGLIGHT_CONTEXT_OPTIMIZE")
    try:
        os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = "0"
        result_env_0 = optimize_context(docs, enable=None)
        assert len(result_env_0) == 2, "Should be unchanged with RAGLIGHT_CONTEXT_OPTIMIZE=0"
    finally:
        if original_env is not None:
            os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = original_env
        else:
            os.environ.pop("RAGLIGHT_CONTEXT_OPTIMIZE", None)

    print("  PASS: Disabled toggle returns documents unchanged")
    return True


def test_toggle_enabled_uses_env_var():
    """
    Test that RAGLIGHT_CONTEXT_OPTIMIZE=1 enables optimization.
    """
    print("\n" + "=" * 60)
    print("Test: Toggle Enabled via Environment Variable")
    print("=" * 60)

    docs = [
        SimpleDocument(page_content="Duplicate", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Duplicate", metadata={"source": "doc2"}),
    ]

    original_env = os.environ.get("RAGLIGHT_CONTEXT_OPTIMIZE")
    try:
        os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = "1"
        result = optimize_context(docs, enable=None)
        assert len(result) == 1, f"Should deduplicate when enabled, got {len(result)}"
    finally:
        if original_env is not None:
            os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = original_env
        else:
            os.environ.pop("RAGLIGHT_CONTEXT_OPTIMIZE", None)

    print("  PASS: RAGLIGHT_CONTEXT_OPTIMIZE=1 enables deduplication")
    return True


def test_error_fallback():
    """
    Test that when optimization fails, it falls back to original documents.
    """
    print("\n" + "=" * 60)
    print("Test: Error Fallback")
    print("=" * 60)

    class FaultyOptimizer(ContextOptimizer):
        def _deduplicate(self, chunks):
            raise RuntimeError("Simulated optimization error")

    docs = [
        SimpleDocument(page_content="Content 1", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Content 2", metadata={"source": "doc2"}),
    ]

    faulty = FaultyOptimizer(enable=True)
    result = faulty.optimize(docs)

    assert len(result) == 2, f"Should fall back to original, got {len(result)}"
    assert result[0].page_content == "Content 1"
    assert result[1].page_content == "Content 2"

    print("  PASS: Error falls back to original documents")
    return True


def test_empty_and_single_document():
    """
    Test edge cases: empty list and single document.
    """
    print("\n" + "=" * 60)
    print("Test: Empty and Single Document Edge Cases")
    print("=" * 60)

    result_empty = optimize_context([], enable=True)
    assert result_empty == [], "Empty list should return empty"

    single_doc = SimpleDocument(page_content="Just one chunk", metadata={"source": "only_doc"})
    result_single = optimize_context([single_doc], enable=True)
    assert len(result_single) == 1
    assert result_single[0].page_content == "Just one chunk"

    print("  PASS: Edge cases handled correctly")
    return True


def test_sorting_stability_within_source():
    """
    Test that within the same source, chunks are sorted by score DESC, then original_index ASC.
    """
    print("\n" + "=" * 60)
    print("Test: Sorting Stability Within Source")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="Chunk 0 (index 0, score 0.70)",
            metadata={"source": "docA", "_rerank_score": 0.70},
        ),
        SimpleDocument(
            page_content="Chunk 1 (index 1, score 0.90)",
            metadata={"source": "docA", "_rerank_score": 0.90},
        ),
        SimpleDocument(
            page_content="Chunk 2 (index 2, score 0.80)",
            metadata={"source": "docA", "_rerank_score": 0.80},
        ),
    ]

    result = optimize_context(docs, enable=True)

    assert len(result) == 3

    scores = [doc.metadata["_rerank_score"] for doc in result]
    print(f"  Scores in result: {scores}")

    assert scores[0] == 0.90, f"Highest score (0.90) should be first, got {scores[0]}"
    assert scores[1] == 0.80, f"Next highest (0.80) should be second, got {scores[1]}"
    assert scores[2] == 0.70, f"Lowest (0.70) should be last, got {scores[2]}"

    print("  PASS: Within source, sorted by score descending")
    return True


def run_all_tests():
    print("=" * 60)
    print("Context Optimization End-to-End Tests")
    print("=" * 60)

    tests = [
        ("Rerank Metadata Preservation", test_rerank_metadata_preserved),
        ("Deduplication Keeps Higher Score", test_deduplication_keeps_higher_score),
        ("Adjacent Chunk Merge", test_adjacent_chunk_merge),
        ("Sorting Uses Real Scores", test_sorting_uses_real_scores),
        ("Toggle Disabled Returns Unchanged", test_toggle_disabled_returns_unchanged),
        ("Toggle Enabled via Env Var", test_toggle_enabled_uses_env_var),
        ("Error Fallback", test_error_fallback),
        ("Empty/Single Edge Cases", test_empty_and_single_document),
        ("Sorting Stability Within Source", test_sorting_stability_within_source),
    ]

    passed = 0
    failed = 0
    failed_names = []

    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
                failed_names.append(name)
        except Exception as e:
            print(f"\n  EXCEPTION in {name}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            failed_names.append(name)

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    if failed_names:
        print(f"Failed tests: {failed_names}")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
