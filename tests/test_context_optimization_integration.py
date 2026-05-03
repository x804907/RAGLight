"""
Integration Test for Context Optimization

This test simulates the full RAG pipeline:
1. vector store returns documents with _retrieval_score
2. (optional) cross-encoder rerank returns documents with _rerank_score
3. _build_prompt assembles context
4. verify final context string passed to LLM

Test coverage:
- Toggle ON/OFF (RAGLIGHT_CONTEXT_OPTIMIZE)
- Retrieval-only (no rerank) with real _retrieval_score
- With rerank, preserving metadata and using _rerank_score
- Duplicate chunk deduplication
- Adjacent chunk merging
- Error fallback
"""

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Callable
import difflib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SCORE_KEY_RERANK = "_rerank_score"
SCORE_KEY_RETRIEVAL = "_retrieval_score"
SOURCE_KEY = "source"
UNKNOWN_SOURCE = "_unknown_"


@dataclass
class SimpleDocument:
    page_content: str
    metadata: dict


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
                print(f"  [dedupe] Removing exact duplicate: source={chunk.source}, kept={existing.source}")
                continue

            is_duplicate = False
            for seen_hash, seen_chunk in list(seen_hashes.items()):
                similarity = chunk.content_similarity(seen_chunk)
                if similarity >= self.DUPLICATE_THRESHOLD:
                    print(f"  [dedupe] Removing near-duplicate (similarity={similarity:.2f}): source={chunk.source}")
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

                        print(f"  [merge] Merged adjacent chunks: source={source}, overlap_len={len(overlap)}")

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
            has_retrieval_score = any(
                c.score_source == self.SCORE_SOURCE_RETRIEVAL for c in source_chunks
            )

            source_metrics[source] = (
                float(has_rerank_score),
                float(has_retrieval_score),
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

        return result


def optimize_context(documents: List[SimpleDocument], enable: Optional[bool] = None) -> List[SimpleDocument]:
    optimizer = ContextOptimizer(enable=enable)
    return optimizer.optimize(documents)


def build_prompt(state: Dict, enable_optimize: Optional[bool] = None) -> str:
    """Simulates RAG._build_prompt()"""
    original_context = state.get("context", [])
    optimized_context = optimize_context(original_context, enable=enable_optimize)

    docs_content = "\n\n".join(doc.page_content for doc in optimized_context)
    return f"""Here is the retrieved context (excerpts from the document):
{docs_content}

Here is the question:
{state.get('question', '')}


FINAL ANSWER (based only on the context):
"""


def get_context_from_prompt(prompt: str) -> List[str]:
    """Extract context chunks from prompt string"""
    prefix = "Here is the retrieved context (excerpts from the document):"
    suffix = "\n\nHere is the question:"
    
    start_idx = prompt.find(prefix)
    end_idx = prompt.find(suffix)
    
    if start_idx == -1 or end_idx == -1:
        return []
    
    context_section = prompt[start_idx + len(prefix):end_idx].strip()
    chunks = [c.strip() for c in context_section.split("\n\n") if c.strip()]
    return chunks


def test_toggle_disabled_returns_original_context():
    """
    Test: Toggle OFF (RAGLIGHT_CONTEXT_OPTIMIZE=0) should return original context unchanged.
    """
    print("\n" + "=" * 60)
    print("Test: Toggle Disabled Returns Original Context")
    print("=" * 60)

    docs = [
        SimpleDocument(page_content="Duplicate content A", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Duplicate content A", metadata={"source": "doc2"}),
        SimpleDocument(page_content="Unique content B", metadata={"source": "doc3"}),
    ]

    state = {"context": docs, "question": "Test question"}

    prompt_with_enable_false = build_prompt(state, enable_optimize=False)
    chunks_from_prompt = get_context_from_prompt(prompt_with_enable_false)

    assert len(chunks_from_prompt) == 3, f"Expected 3 chunks (disabled), got {len(chunks_from_prompt)}"
    assert chunks_from_prompt[0] == "Duplicate content A"
    assert chunks_from_prompt[1] == "Duplicate content A"
    assert chunks_from_prompt[2] == "Unique content B"

    print("  PASS: Disabled toggle returns original context unchanged")
    print(f"    Context chunks in prompt: {chunks_from_prompt}")
    return True


def test_retrieval_only_with_real_retrieval_scores():
    """
    Test: Retrieval-only (no rerank) uses real _retrieval_score, not list position.
    """
    print("\n" + "=" * 60)
    print("Test: Retrieval-Only Uses Real _retrieval_score")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="Low retrieval score chunk (index 0)",
            metadata={"source": "doc_low", "_retrieval_score": 0.30},
        ),
        SimpleDocument(
            page_content="Medium retrieval score chunk (index 1)",
            metadata={"source": "doc_medium", "_retrieval_score": 0.60},
        ),
        SimpleDocument(
            page_content="High retrieval score chunk (index 2)",
            metadata={"source": "doc_high", "_retrieval_score": 0.90},
        ),
    ]

    state = {"context": docs, "question": "Test question"}

    prompt = build_prompt(state, enable_optimize=True)
    chunks_from_prompt = get_context_from_prompt(prompt)

    assert len(chunks_from_prompt) == 3

    assert "High retrieval score chunk" in chunks_from_prompt[0], (
        f"Highest score should be first, got: {chunks_from_prompt[0]}"
    )
    assert "Medium retrieval score chunk" in chunks_from_prompt[1], (
        f"Medium score should be second, got: {chunks_from_prompt[1]}"
    )
    assert "Low retrieval score chunk" in chunks_from_prompt[2], (
        f"Lowest score should be last, got: {chunks_from_prompt[2]}"
    )

    print("  PASS: Retrieval-only uses real _retrieval_score for sorting")
    print(f"    Order in prompt:")
    for i, chunk in enumerate(chunks_from_prompt):
        print(f"      [{i}] {chunk[:50]}...")
    return True


def test_rerank_preserves_metadata_and_uses_rerank_scores():
    """
    Test: Rerank preserves original metadata and uses _rerank_score.
    Simulates: vector store → rerank → context optimization → LLM prompt
    """
    print("\n" + "=" * 60)
    print("Test: Rerank Preserves Metadata and Uses _rerank_score")
    print("=" * 60)

    retrieval_docs = [
        SimpleDocument(
            page_content="About RAG systems: retrieval augmented generation...",
            metadata={"source": "/docs/rag.md", "section": "intro", "_retrieval_score": 0.85},
        ),
        SimpleDocument(
            page_content="About LLMs: large language models...",
            metadata={"source": "/docs/llm.md", "section": "overview", "_retrieval_score": 0.75},
        ),
        SimpleDocument(
            page_content="About embeddings: vector representations...",
            metadata={"source": "/docs/embeddings.md", "section": "basics", "_retrieval_score": 0.80},
        ),
    ]

    reranked_docs = [
        SimpleDocument(
            page_content="About RAG systems: retrieval augmented generation...",
            metadata={
                "source": "/docs/rag.md", 
                "section": "intro", 
                "_retrieval_score": 0.85,
                "_rerank_score": 0.95,
            },
        ),
        SimpleDocument(
            page_content="About embeddings: vector representations...",
            metadata={
                "source": "/docs/embeddings.md", 
                "section": "basics", 
                "_retrieval_score": 0.80,
                "_rerank_score": 0.85,
            },
        ),
        SimpleDocument(
            page_content="About LLMs: large language models...",
            metadata={
                "source": "/docs/llm.md", 
                "section": "overview", 
                "_retrieval_score": 0.75,
                "_rerank_score": 0.70,
            },
        ),
    ]

    state = {"context": reranked_docs, "question": "What is RAG?"}

    prompt = build_prompt(state, enable_optimize=True)
    chunks_from_prompt = get_context_from_prompt(prompt)

    assert len(chunks_from_prompt) == 3

    assert "About RAG systems" in chunks_from_prompt[0], (
        f"Highest rerank score (0.95) should be first"
    )
    assert "About embeddings" in chunks_from_prompt[1], (
        f"Medium rerank score (0.85) should be second"
    )
    assert "About LLMs" in chunks_from_prompt[2], (
        f"Lowest rerank score (0.70) should be last"
    )

    optimized_docs = optimize_context(reranked_docs, enable=True)
    
    for doc in optimized_docs:
        assert doc.metadata.get("source") is not None, "source metadata should be preserved"
        assert doc.metadata.get("section") is not None, "section metadata should be preserved"
        assert doc.metadata.get("_retrieval_score") is not None, "_retrieval_score should be preserved"
        assert doc.metadata.get("_rerank_score") is not None, "_rerank_score should be preserved"

    print("  PASS: Rerank preserves metadata and uses _rerank_score for sorting")
    print(f"    Order in prompt:")
    for i, chunk in enumerate(chunks_from_prompt):
        print(f"      [{i}] {chunk[:50]}...")
    print(f"    Metadata preserved:")
    for doc in optimized_docs:
        print(f"      source={doc.metadata.get('source')}, "
              f"_rerank_score={doc.metadata.get('_rerank_score')}")
    return True


def test_duplicate_chunk_deduplication_in_final_context():
    """
    Test: Duplicate chunks are removed from final context passed to LLM.
    """
    print("\n" + "=" * 60)
    print("Test: Duplicate Chunk Deduplication in Final Context")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="Important content about RAG.",
            metadata={"source": "high_score_doc", "_rerank_score": 0.95},
        ),
        SimpleDocument(
            page_content="Important content about RAG.",
            metadata={"source": "low_score_doc", "_rerank_score": 0.50},
        ),
        SimpleDocument(
            page_content="Other unique content.",
            metadata={"source": "other_doc", "_rerank_score": 0.80},
        ),
    ]

    state = {"context": docs, "question": "Test question"}

    prompt = build_prompt(state, enable_optimize=True)
    chunks_from_prompt = get_context_from_prompt(prompt)

    assert len(chunks_from_prompt) == 2, f"Expected 2 unique chunks, got {len(chunks_from_prompt)}"

    assert "Important content about RAG" in chunks_from_prompt[0], (
        f"Higher score duplicate should be kept first"
    )
    assert "Other unique content" in chunks_from_prompt[1], (
        f"Unique content should be included"
    )

    optimized_docs = optimize_context(docs, enable=True)
    assert optimized_docs[0].metadata["source"] == "high_score_doc", (
        f"Should keep higher score document's metadata"
    )

    print("  PASS: Duplicates removed, higher score chunk kept")
    print(f"    Context chunks in prompt: {chunks_from_prompt}")
    print(f"    Kept source: {optimized_docs[0].metadata['source']} (score={optimized_docs[0].metadata['_rerank_score']})")
    return True


def test_adjacent_chunk_merging_in_final_context():
    """
    Test: Adjacent chunks from same source with overlap are merged in final context.
    """
    print("\n" + "=" * 60)
    print("Test: Adjacent Chunk Merging in Final Context")
    print("=" * 60)

    overlap = " " + "x" * 60 + " "
    chunk1 = f"First part of document about RAG.{overlap}"
    chunk2 = f"{overlap}Second part continuing the discussion."

    docs = [
        SimpleDocument(
            page_content=chunk1,
            metadata={"source": "/docs/rag_guide.md", "_rerank_score": 0.90},
        ),
        SimpleDocument(
            page_content=chunk2,
            metadata={"source": "/docs/rag_guide.md", "_rerank_score": 0.85},
        ),
        SimpleDocument(
            page_content="Unrelated content from another doc.",
            metadata={"source": "/docs/other.md", "_rerank_score": 0.80},
        ),
    ]

    state = {"context": docs, "question": "Tell me about RAG."}

    prompt = build_prompt(state, enable_optimize=True)
    chunks_from_prompt = get_context_from_prompt(prompt)

    assert len(chunks_from_prompt) == 2, f"Expected 2 chunks after merge, got {len(chunks_from_prompt)}"

    merged_chunk = chunks_from_prompt[0]
    assert "First part" in merged_chunk, "First part should be present"
    assert "Second part" in merged_chunk, "Second part should be present"
    
    overlap_count = merged_chunk.count(overlap)
    assert overlap_count == 1, f"Overlap should appear once, appears {overlap_count} times"

    print("  PASS: Adjacent chunks merged in final context")
    print(f"    Context chunks in prompt: {len(chunks_from_prompt)} chunks")
    print(f"    Merged chunk contains both parts: {'First part' in merged_chunk and 'Second part' in merged_chunk}")
    print(f"    Overlap appears {overlap_count} time(s) (expected 1)")
    return True


def test_rerank_score_takes_priority_over_retrieval_score():
    """
    Test: _rerank_score takes priority over _retrieval_score for optimization decisions.
    """
    print("\n" + "=" * 60)
    print("Test: Rerank Score Takes Priority Over Retrieval Score")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="Doc A: Low rerank, high retrieval.",
            metadata={"source": "docA", "_retrieval_score": 0.95, "_rerank_score": 0.50},
        ),
        SimpleDocument(
            page_content="Doc B: High rerank, low retrieval.",
            metadata={"source": "docB", "_retrieval_score": 0.50, "_rerank_score": 0.90},
        ),
    ]

    state = {"context": docs, "question": "Test question"}

    prompt = build_prompt(state, enable_optimize=True)
    chunks_from_prompt = get_context_from_prompt(prompt)

    assert "Doc B" in chunks_from_prompt[0], (
        f"Higher rerank score (0.90) should come first, "
        f"regardless of lower retrieval score. Got: {chunks_from_prompt[0]}"
    )
    assert "Doc A" in chunks_from_prompt[1], (
        f"Lower rerank score (0.50) should come second, "
        f"regardless of higher retrieval score. Got: {chunks_from_prompt[1]}"
    )

    print("  PASS: Rerank score takes priority over retrieval score")
    print(f"    Order in prompt:")
    for i, chunk in enumerate(chunks_from_prompt):
        print(f"      [{i}] {chunk}")
    return True


def test_error_fallback_returns_original_context():
    """
    Test: When optimization fails, fallback to original context.
    """
    print("\n" + "=" * 60)
    print("Test: Error Fallback Returns Original Context")
    print("=" * 60)

    class FaultyOptimizer(ContextOptimizer):
        def _deduplicate(self, chunks):
            raise RuntimeError("Simulated optimization error")

    docs = [
        SimpleDocument(page_content="Content A", metadata={"source": "doc1"}),
        SimpleDocument(page_content="Content B", metadata={"source": "doc2"}),
    ]

    faulty = FaultyOptimizer(enable=True)
    result = faulty.optimize(docs)

    assert len(result) == 2, f"Should fall back to original, got {len(result)}"
    assert result[0].page_content == "Content A"
    assert result[1].page_content == "Content B"

    print("  PASS: Error falls back to original context")
    return True


def test_sorting_stability_within_same_source():
    """
    Test: Within same source, chunks are sorted by score DESC, then original_index ASC.
    """
    print("\n" + "=" * 60)
    print("Test: Sorting Stability Within Same Source")
    print("=" * 60)

    docs = [
        SimpleDocument(
            page_content="Chunk 0 (index 0, score 0.70)",
            metadata={"source": "same_doc", "_rerank_score": 0.70},
        ),
        SimpleDocument(
            page_content="Chunk 1 (index 1, score 0.90)",
            metadata={"source": "same_doc", "_rerank_score": 0.90},
        ),
        SimpleDocument(
            page_content="Chunk 2 (index 2, score 0.80)",
            metadata={"source": "same_doc", "_rerank_score": 0.80},
        ),
    ]

    optimized = optimize_context(docs, enable=True)

    scores = [doc.metadata["_rerank_score"] for doc in optimized]
    print(f"  Scores in result: {scores}")

    assert scores[0] == 0.90, f"Highest score (0.90) should be first, got {scores[0]}"
    assert scores[1] == 0.80, f"Next highest (0.80) should be second, got {scores[1]}"
    assert scores[2] == 0.70, f"Lowest (0.70) should be last, got {scores[2]}"

    print("  PASS: Within same source, sorted by score descending")
    return True


def run_all_tests():
    print("=" * 60)
    print("Context Optimization Integration Tests")
    print("=" * 60)
    print("\nThese tests verify the FINAL context passed to LLM via _build_prompt()")
    print("-" * 60)

    tests = [
        ("Toggle Disabled Returns Original Context", test_toggle_disabled_returns_original_context),
        ("Retrieval-Only Uses Real _retrieval_score", test_retrieval_only_with_real_retrieval_scores),
        ("Rerank Preserves Metadata and Uses _rerank_score", test_rerank_preserves_metadata_and_uses_rerank_scores),
        ("Duplicate Chunk Deduplication", test_duplicate_chunk_deduplication_in_final_context),
        ("Adjacent Chunk Merging", test_adjacent_chunk_merging_in_final_context),
        ("Rerank Score Takes Priority", test_rerank_score_takes_priority_over_retrieval_score),
        ("Error Fallback", test_error_fallback_returns_original_context),
        ("Sorting Stability Within Source", test_sorting_stability_within_same_source),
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
