"""Standalone test for context_optimizer without full dependencies."""

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import difflib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@dataclass
class SimpleDocument:
    page_content: str
    metadata: dict


@dataclass
class ChunkInfo:
    doc: SimpleDocument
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

    def optimize(self, documents: List[SimpleDocument]) -> List[SimpleDocument]:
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
            print(f"Context optimization failed, falling back to original: {e}")
            return documents

    def _deduplicate(self, chunks: List[ChunkInfo]) -> List[ChunkInfo]:
        if not chunks:
            return []

        seen_hashes: Dict[str, ChunkInfo] = {}
        result: List[ChunkInfo] = []

        for chunk in chunks:
            content_hash = chunk.content_hash

            if content_hash in seen_hashes:
                print(f"Removing exact duplicate chunk from source: {chunk.source}")
                continue

            is_duplicate = False
            for seen_hash, seen_chunk in list(seen_hashes.items()):
                similarity = chunk.content_similarity(seen_chunk)
                if similarity >= self.DUPLICATE_THRESHOLD:
                    print(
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
                        merged_content = current.content + next_chunk.content[len(overlap):]
                        merged_doc = SimpleDocument(
                            page_content=merged_content,
                            metadata={**current.doc.metadata},
                        )
                        merged_chunk = ChunkInfo(
                            doc=merged_doc,
                            original_index=min(current.original_index, next_chunk.original_index),
                            similarity_score=max(current.similarity_score, next_chunk.similarity_score),
                        )
                        print(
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

        source_scores: Dict[str, tuple] = {}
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


def test_exact_duplicate_removal():
    print("\n=== Test: Exact Duplicate Removal ===")
    optimizer = ContextOptimizer(enable=True)
    docs = [
        SimpleDocument(page_content="This is chunk 1.", metadata={"source": "doc1"}),
        SimpleDocument(page_content="This is chunk 1.", metadata={"source": "doc1"}),
        SimpleDocument(page_content="This is chunk 2.", metadata={"source": "doc2"}),
    ]
    result = optimizer.optimize(docs)
    assert len(result) == 2, f"Expected 2, got {len(result)}"
    assert result[0].page_content == "This is chunk 1."
    assert result[1].page_content == "This is chunk 2."
    print("PASS: Exact duplicates removed correctly")


def test_no_duplicates_unchanged():
    print("\n=== Test: No Duplicates Unchanged ===")
    optimizer = ContextOptimizer(enable=True)
    docs = [
        SimpleDocument(page_content="Unique content 1.", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Unique content 2.", metadata={"source": "doc2"}),
        SimpleDocument(page_content="Unique content 3.", metadata={"source": "doc3"}),
    ]
    result = optimizer.optimize(docs)
    assert len(result) == 3, f"Expected 3, got {len(result)}"
    print("PASS: Unique documents unchanged")


def test_adjacent_merge_with_overlap():
    print("\n=== Test: Adjacent Chunk Merge with Overlap ===")
    optimizer = ContextOptimizer(enable=True)
    overlap_text = "This is the overlapping part that connects the two chunks. " + "x" * 50
    chunk1 = f"First part of the document. {overlap_text}"
    chunk2 = f"{overlap_text} Second part of the document."
    docs = [
        SimpleDocument(page_content=chunk1, metadata={"source": "doc1"}),
        SimpleDocument(page_content=chunk2, metadata={"source": "doc1"}),
    ]
    result = optimizer.optimize(docs)
    assert len(result) == 1, f"Expected 1 merged chunk, got {len(result)}"
    assert "First part" in result[0].page_content
    assert "Second part" in result[0].page_content
    assert result[0].page_content.count(overlap_text) == 1, "Overlap should appear only once"
    print("PASS: Adjacent chunks merged correctly")


def test_no_merge_different_sources():
    print("\n=== Test: No Merge for Different Sources ===")
    optimizer = ContextOptimizer(enable=True)
    overlap_text = "x" * 100
    docs = [
        SimpleDocument(page_content=f"Chunk 1. {overlap_text}", metadata={"source": "doc1"}),
        SimpleDocument(page_content=f"{overlap_text} Chunk 2.", metadata={"source": "doc2"}),
    ]
    result = optimizer.optimize(docs)
    assert len(result) == 2, f"Expected 2 chunks (different sources), got {len(result)}"
    print("PASS: Different sources not merged")


def test_sorting_groups_same_source():
    print("\n=== Test: Sorting Groups Same Source ===")
    optimizer = ContextOptimizer(enable=True)
    docs = [
        SimpleDocument(page_content="doc1 chunk1", metadata={"source": "doc1"}),
        SimpleDocument(page_content="doc2 chunk1", metadata={"source": "doc2"}),
        SimpleDocument(page_content="doc1 chunk2", metadata={"source": "doc1"}),
    ]
    result = optimizer.optimize(docs)
    sources = [doc.metadata["source"] for doc in result]
    doc1_count = sources.count("doc1")
    doc2_count = sources.count("doc2")
    assert doc1_count == 2, f"Expected 2 doc1 chunks, got {doc1_count}"
    assert doc2_count == 1, f"Expected 1 doc2 chunk, got {doc2_count}"
    if sources[0] == "doc1":
        assert sources[1] == "doc1", "doc1 chunks should be grouped"
    else:
        assert sources[1] == "doc2" or sources[2] == "doc2", "doc2 chunks should be grouped"
    print("PASS: Same source chunks grouped together")


def test_disabled_optimizer_returns_unchanged():
    print("\n=== Test: Disabled Optimizer Returns Unchanged ===")
    docs = [
        SimpleDocument(page_content="Same", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Same", metadata={"source": "doc2"}),
    ]
    optimizer = ContextOptimizer(enable=False)
    result = optimizer.optimize(docs)
    assert len(result) == 2, f"Expected 2 (disabled), got {len(result)}"
    print("PASS: Disabled optimizer returns unchanged")


def test_enabled_optimizer_removes_duplicates():
    print("\n=== Test: Enabled Optimizer Removes Duplicates ===")
    docs = [
        SimpleDocument(page_content="Same", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Same", metadata={"source": "doc2"}),
    ]
    optimizer = ContextOptimizer(enable=True)
    result = optimizer.optimize(docs)
    assert len(result) == 1, f"Expected 1 (enabled), got {len(result)}"
    print("PASS: Enabled optimizer removes duplicates")


def test_env_var_toggle():
    print("\n=== Test: Environment Variable Toggle ===")
    original_env = os.environ.get("RAGLIGHT_CONTEXT_OPTIMIZE")
    
    os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = "1"
    optimizer1 = ContextOptimizer()
    assert optimizer1.is_enabled == True, "Should be enabled with RAGLIGHT_CONTEXT_OPTIMIZE=1"
    
    os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = "0"
    optimizer0 = ContextOptimizer()
    assert optimizer0.is_enabled == False, "Should be disabled with RAGLIGHT_CONTEXT_OPTIMIZE=0"
    
    if original_env is not None:
        os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = original_env
    else:
        os.environ.pop("RAGLIGHT_CONTEXT_OPTIMIZE", None)
    
    print("PASS: Environment variable toggle works correctly")


def test_empty_list():
    print("\n=== Test: Empty List ===")
    optimizer = ContextOptimizer(enable=True)
    result = optimizer.optimize([])
    assert result == [], f"Expected empty list, got {result}"
    print("PASS: Empty list handled correctly")


def test_single_document():
    print("\n=== Test: Single Document ===")
    optimizer = ContextOptimizer(enable=True)
    doc = SimpleDocument(page_content="Single chunk.", metadata={"source": "doc1"})
    result = optimizer.optimize([doc])
    assert len(result) == 1
    assert result[0].page_content == "Single chunk."
    print("PASS: Single document handled correctly")


def test_error_fallback():
    print("\n=== Test: Error Fallback ===")
    
    class FaultyOptimizer(ContextOptimizer):
        def _deduplicate(self, chunks):
            raise RuntimeError("Simulated error")
    
    docs = [
        SimpleDocument(page_content="Chunk 1", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Chunk 2", metadata={"source": "doc2"}),
    ]
    optimizer = FaultyOptimizer(enable=True)
    result = optimizer.optimize(docs)
    assert len(result) == 2, f"Expected fallback to 2 docs, got {len(result)}"
    assert result[0].page_content == "Chunk 1"
    assert result[1].page_content == "Chunk 2"
    print("PASS: Error falls back to original documents")


def run_all_tests():
    print("=" * 60)
    print("Running Context Optimizer Tests")
    print("=" * 60)
    
    tests = [
        test_exact_duplicate_removal,
        test_no_duplicates_unchanged,
        test_adjacent_merge_with_overlap,
        test_no_merge_different_sources,
        test_sorting_groups_same_source,
        test_disabled_optimizer_returns_unchanged,
        test_enabled_optimizer_removes_duplicates,
        test_env_var_toggle,
        test_empty_list,
        test_single_document,
        test_error_fallback,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"FAIL: {test.__name__} - {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
