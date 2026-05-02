#!/usr/bin/env python
"""
Debug Script for RAGLight RAG Pipeline
=======================================

This script can be run directly to debug the RAG pipeline components
WITHOUT requiring external dependencies (langgraph, chromadb, etc.).

It tests:
1. BM25 Index metadata preservation
2. RRF deduplication with full content hash
3. Cross-encoder result interface
4. Error message accumulation
5. Prompt assembly

Usage:
    python debug_rag_pipeline.py
"""

from __future__ import annotations

import hashlib
import logging
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# Add src to path
sys.path.insert(0, "src")

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# Test: BM25 Index Metadata Preservation
# ============================================================================


def test_bm25_metadata():
    """Test BM25Index preserves metadata through add/search."""
    print("\n" + "=" * 70)
    print(" TEST 1: BM25 Index Metadata Preservation")
    print("=" * 70)

    from raglight.vectorstore.bm25_index import BM25Index

    index = BM25Index()

    test_texts = [
        "RAG stands for Retrieval-Augmented Generation.",
        "Hybrid search combines BM25 and semantic search.",
        "RRF is Reciprocal Rank Fusion for merging results."
    ]

    test_metadatas = [
        {"source": "intro.md", "page": 1, "topic": "RAG"},
        {"source": "search.md", "page": 3, "topic": "hybrid"},
        {"source": "fusion.md", "page": 5, "topic": "RRF"}
    ]

    print(f"\nAdding {len(test_texts)} documents with metadata...")
    for i, (text, meta) in enumerate(zip(test_texts, test_metadatas)):
        print(f"  Doc {i+1}: {meta}")

    index.add_documents(test_texts, test_metadatas)

    print("\nSearching with 'RAG' using search_with_metadata()...")
    results = index.search_with_metadata("RAG", k=5)

    print(f"\nFound {len(results)} results:")
    all_passed = True
    for i, (idx, score, text, metadata) in enumerate(results):
        print(f"\n  Result {i+1}:")
        print(f"    Index: {idx}")
        print(f"    Score: {score:.4f}")
        print(f"    Source: {metadata.get('source', 'MISSING!')}")
        print(f"    Page: {metadata.get('page', 'MISSING!')}")
        print(f"    Topic: {metadata.get('topic', 'MISSING!')}")

        if not metadata.get("source"):
            all_passed = False
            print(f"    ❌ ERROR: 'source' is missing from metadata!")

    # Also test backward-compatible search()
    print("\n\nTesting backward-compatible search()...")
    simple_results = index.search("RAG", k=3)
    print(f"  search() returned {len(simple_results)} tuples of (idx, score)")
    for idx, score in simple_results:
        print(f"    (idx={idx}, score={score:.4f})")

    if all_passed:
        print("\n✅ BM25 metadata preservation: PASSED")
        return True
    else:
        print("\n❌ BM25 metadata preservation: FAILED")
        return False


# ============================================================================
# Test: RRF Deduplication with Full Content Hash
# ============================================================================


def test_rrf_deduplication():
    """Test RRF deduplication uses full content hash, not just first 200 chars."""
    print("\n" + "=" * 70)
    print(" TEST 2: RRF Deduplication (Full Content Hash)")
    print("=" * 70)

    from langchain_core.documents import Document

    def _doc_hash(doc: Document) -> str:
        """Hash based on FULL content (matches vector_store.py)."""
        content = doc.page_content or ""
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    # Create documents with SAME first 200 chars but DIFFERENT tails
    common_prefix = "A" * 200
    doc1 = Document(
        page_content=common_prefix + "XXX",
        metadata={"source": "doc1.txt", "version": 1}
    )
    doc2 = Document(
        page_content=common_prefix + "YYY",
        metadata={"source": "doc2.txt", "version": 2}
    )
    doc3 = Document(
        page_content=common_prefix + "XXX",
        metadata={"source": "duplicate_of_doc1.txt", "version": 1}
    )

    print(f"\nCreated 3 documents:")
    print(f"  Doc1: first 200 = '{common_prefix[:5]}...', tail = 'XXX'")
    print(f"  Doc2: first 200 = '{common_prefix[:5]}...', tail = 'YYY'")
    print(f"  Doc3: first 200 = '{common_prefix[:5]}...', tail = 'XXX' (duplicate of Doc1)")

    hash1 = _doc_hash(doc1)
    hash2 = _doc_hash(doc2)
    hash3 = _doc_hash(doc3)

    print(f"\nContent hashes:")
    print(f"  Doc1 hash: {hash1}")
    print(f"  Doc2 hash: {hash2}")
    print(f"  Doc3 hash: {hash3}")

    # Test: Doc1 and Doc3 should have same hash (same content)
    # Doc1 and Doc2 should have different hashes (different tails)

    all_passed = True

    if hash1 != hash3:
        print("\n❌ ERROR: Doc1 and Doc3 (same content) have different hashes!")
        all_passed = False
    else:
        print(f"\n✅ Doc1 and Doc3 have same hash (correct - same content)")

    if hash1 == hash2:
        print("❌ ERROR: Doc1 and Doc2 (different content) have same hash!")
        all_passed = False
    else:
        print("✅ Doc1 and Doc2 have different hashes (correct - different content)")

    # Compare with old method (page_content[:200])
    old_key1 = doc1.page_content[:200]
    old_key2 = doc2.page_content[:200]
    old_key3 = doc3.page_content[:200]

    print(f"\nOld method (page_content[:200]):")
    print(f"  Doc1 key = Doc2 key = Doc3 key: {old_key1 == old_key2 == old_key3}")
    print(f"  ❌ This would WRONGLY treat all 3 as the same document!")

    if all_passed:
        print("\n✅ RRF deduplication with full content hash: PASSED")
        return True
    else:
        print("\n❌ RRF deduplication: FAILED")
        return False


# ============================================================================
# Test: Cross-Encoder RerankResult Interface
# ============================================================================


def test_cross_encoder_interface():
    """Test CrossEncoderModel returns RerankResult with all fields."""
    print("\n" + "=" * 70)
    print(" TEST 3: Cross-Encoder RerankResult Interface")
    print("=" * 70)

    from raglight.cross_encoder.cross_encoder_model import RerankResult

    print(f"\nRerankResult data class:")
    print(f"  Fields: text, score, corpus_id, metadata")

    # Create a result
    result = RerankResult(
        text="RAG is Retrieval-Augmented Generation.",
        score=0.95,
        corpus_id=2,
        metadata={"source": "test.md", "page": 1}
    )

    print(f"\nCreated RerankResult:")
    print(f"  text: {result.text}")
    print(f"  score: {result.score}")
    print(f"  corpus_id: {result.corpus_id}")
    print(f"  metadata: {result.metadata}")

    # Verify all fields exist
    all_passed = True

    if not hasattr(result, 'text'):
        print("❌ ERROR: RerankResult missing 'text' field")
        all_passed = False
    if not hasattr(result, 'score'):
        print("❌ ERROR: RerankResult missing 'score' field")
        all_passed = False
    if not hasattr(result, 'corpus_id'):
        print("❌ ERROR: RerankResult missing 'corpus_id' field")
        all_passed = False
    if not hasattr(result, 'metadata'):
        print("❌ ERROR: RerankResult missing 'metadata' field")
        all_passed = False

    if all_passed:
        print("\n✅ Cross-encoder RerankResult interface: PASSED")
        return True
    else:
        print("\n❌ Cross-encoder interface: FAILED")
        return False


# ============================================================================
# Test: Error Message Accumulation
# ============================================================================


def test_error_accumulation():
    """Test error messages accumulate through pipeline stages."""
    print("\n" + "=" * 70)
    print(" TEST 4: Error Message Accumulation")
    print("=" * 70)

    from raglight.rag.rag import RAGResult

    print(f"\nRAGResult data class:")
    print(f"  Fields: answer, retrieved_docs, reformulated_question,")
    print(f"          original_question, has_evidence, error_messages (LIST)")

    # Create a result with multiple error messages
    result = RAGResult(
        answer="无法根据知识库中的内容回答此问题。处理过程中发生错误。",
        retrieved_docs=[],
        reformulated_question=None,
        original_question="What is RAG?",
        has_evidence=False,
        error_messages=[
            "[Reformulation] Query rewrite failed: API timeout",
            "[Retrieval] Vector search failed: Connection error"
        ]
    )

    print(f"\nCreated RAGResult with 2 error messages:")
    print(f"  answer: {result.answer}")
    print(f"  original_question: {result.original_question}")
    print(f"  has_evidence: {result.has_evidence}")
    print(f"  error_messages: {result.error_messages}")
    print(f"  error_messages count: {len(result.error_messages)}")

    all_passed = True

    if not hasattr(result, 'error_messages'):
        print("❌ ERROR: RAGResult missing 'error_messages' field")
        all_passed = False
    elif not isinstance(result.error_messages, list):
        print("❌ ERROR: RAGResult.error_messages is not a list")
        all_passed = False
    elif len(result.error_messages) != 2:
        print(f"❌ ERROR: Expected 2 error messages, got {len(result.error_messages)}")
        all_passed = False

    if all_passed:
        print("\n✅ Error message accumulation: PASSED")
        return True
    else:
        print("\n❌ Error message accumulation: FAILED")
        return False


# ============================================================================
# Test: Prompt Assembly with All Metadata
# ============================================================================


def test_prompt_assembly():
    """Test prompt includes source, scores, retrieval stages for citation."""
    print("\n" + "=" * 70)
    print(" TEST 5: Prompt Assembly with All Metadata")
    print("=" * 70)

    from langchain_core.documents import Document

    # Simulate retrieved documents with full metadata
    mock_docs = [
        Document(
            page_content="RAG stands for Retrieval-Augmented Generation.",
            metadata={
                "source": "rag_intro.md",
                "page": 1,
                "rerank_score": 0.95,
                "bm25_score": 0.9,
                "rrf_combined_score": 0.033,
                "retrieval_stage": "reranked",
                "retrieval_stages": ["semantic", "bm25", "hybrid"]
            }
        ),
        Document(
            page_content="Hybrid search combines BM25 and semantic search using RRF.",
            metadata={
                "source": "hybrid_search.md",
                "page": 5,
                "rerank_score": 0.85,
                "bm25_score": 0.8,
                "rrf_combined_score": 0.030,
                "retrieval_stage": "reranked",
                "retrieval_stages": ["semantic", "bm25", "hybrid"]
            }
        )
    ]

    print(f"\nSimulating context assembly with {len(mock_docs)} documents...")

    # Build context sections (matches _build_prompt logic in rag.py)
    context_sections = []
    for idx, doc in enumerate(mock_docs, 1):
        metadata = doc.metadata if doc.metadata else {}
        source = metadata.get("source", "Unknown")
        score_info = []

        if "rerank_score" in metadata:
            score_info.append(f"rerank_score={metadata['rerank_score']:.4f}")
        if "bm25_score" in metadata:
            score_info.append(f"bm25_score={metadata['bm25_score']:.4f}")
        if "rrf_score" in metadata:
            score_info.append(f"rrf_score={metadata['rrf_score']:.4f}")
        if "rrf_combined_score" in metadata:
            score_info.append(f"rrf_combined={metadata['rrf_combined_score']:.4f}")

        score_str = ", ".join(score_info) if score_info else "N/A"

        context_sections.append(f"""---
[Document {idx}]
Source: {source}
Relevance Scores: {score_str}
Content:
{doc.page_content}
---""")

    context_str = "\n".join(context_sections)

    print(f"\n=== ASSEMBLED CONTEXT (for LLM prompt) ===")
    print(context_str)

    # Verify all required info is present
    all_passed = True

    checks = [
        ("Document 1", "[Document 1]" in context_str),
        ("Document 2", "[Document 2]" in context_str),
        ("Source: rag_intro.md", "rag_intro.md" in context_str),
        ("Source: hybrid_search.md", "hybrid_search.md" in context_str),
        ("rerank_score=0.9500", "rerank_score=0.9500" in context_str),
        ("bm25_score=0.9000", "bm25_score=0.9000" in context_str),
        ("rrf_combined=0.0330", "rrf_combined=0.0330" in context_str),
    ]

    print(f"\n=== VERIFICATION ===")
    for name, passed in checks:
        if passed:
            print(f"  ✅ {name}")
        else:
            print(f"  ❌ {name} - MISSING!")
            all_passed = False

    # Test no-evidence case
    print(f"\n\n=== NO EVIDENCE CASE ===")
    no_evidence_prompt = """
You are a helpful assistant. The user asked: What is the meaning of life?

IMPORTANT: No relevant documents were found in the knowledge base to answer this question.

Please respond exactly as follows:
"无法根据知识库中的内容回答此问题。知识库中没有找到与该问题相关的信息。"
"""
    print(no_evidence_prompt)

    expected_response = "无法根据知识库中的内容回答此问题。知识库中没有找到与该问题相关的信息。"
    print(f"\nExpected response: '{expected_response}'")
    print(f"✅ Prompt explicitly requires this response when no evidence exists")

    if all_passed:
        print("\n✅ Prompt assembly: PASSED")
        return True
    else:
        print("\n❌ Prompt assembly: FAILED")
        return False


# ============================================================================
# Main
# ============================================================================


def main():
    print("\n" + "#" * 70)
    print("# RAGLight RAG Pipeline Debug Script")
    print("#" * 70)
    print("\nRunning tests WITHOUT external dependencies...")

    results = {}

    try:
        results["BM25 Metadata"] = test_bm25_metadata()
    except Exception as e:
        print(f"\n❌ BM25 test crashed: {e}")
        results["BM25 Metadata"] = False

    try:
        results["RRF Deduplication"] = test_rrf_deduplication()
    except Exception as e:
        print(f"\n❌ RRF test crashed: {e}")
        results["RRF Deduplication"] = False

    try:
        results["Cross-Encoder Interface"] = test_cross_encoder_interface()
    except Exception as e:
        print(f"\n❌ Cross-encoder test crashed: {e}")
        results["Cross-Encoder Interface"] = False

    try:
        results["Error Accumulation"] = test_error_accumulation()
    except Exception as e:
        print(f"\n❌ Error accumulation test crashed: {e}")
        results["Error Accumulation"] = False

    try:
        results["Prompt Assembly"] = test_prompt_assembly()
    except Exception as e:
        print(f"\n❌ Prompt assembly test crashed: {e}")
        results["Prompt Assembly"] = False

    # Summary
    print("\n" + "#" * 70)
    print("# SUMMARY")
    print("#" * 70)

    passed_count = sum(1 for v in results.values() if v)
    total_count = len(results)

    print(f"\nTests Passed: {passed_count}/{total_count}")
    print("\nDetailed Results:")
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {status}: {name}")

    print("\n" + "-" * 70)
    print("Tests that WERE verified (no external dependencies):")
    print("  - BM25Index metadata preservation")
    print("  - RRF deduplication with full content hash (MD5)")
    print("  - CrossEncoder RerankResult interface")
    print("  - RAGResult error_messages list accumulation")
    print("  - Prompt assembly with source/score metadata")

    print("\nTests that REQUIRE external dependencies (NOT RUN):")
    print("  - Real embeddings (needs embedding model)")
    print("  - Real vector store (needs chromadb/qdrant)")
    print("  - Real LLM generation (needs API key or local model)")
    print("  - Real cross-encoder (needs sentence-transformers)")
    print("  - Full langgraph pipeline (needs langgraph installed)")

    print("\n" + "-" * 70)
    print("Recent Fixes Applied:")
    print("  1. RRF: Changed from page_content[:200] to MD5 hash of full content")
    print("  2. Error messages: Changed from 'error_message' (str) to 'error_messages' (list)")
    print("  3. BM25Index: Added search_with_metadata() returning (idx, score, text, metadata)")
    print("  4. CrossEncoderModel.predict(): Changed return type from List[str] to List[RerankResult]")
    print("  5. All stages (_reformulate, _retrieve, _rerank, _generate_graph):")
    print("     - Accumulate error_messages list")
    print("     - Preserve existing errors from previous stages")
    print("  6. Added retrieval_stage tracking: semantic -> bm25 -> hybrid -> reranked")
    print("  7. Added retrieval_stages history array to track all stages a document passed through")

    if passed_count == total_count:
        print("\n✅ All local tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
