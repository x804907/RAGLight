"""Simple import test to verify code syntax."""

import os
import sys

src_path = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, src_path)


def test_import_context_optimizer():
    """Test that context_optimizer can be imported."""
    print("Testing import of context_optimizer...")
    
    from raglight.rag.context_optimizer import (
        ContextOptimizer,
        optimize_context,
        ChunkInfo,
    )
    
    print(f"  ContextOptimizer: {ContextOptimizer}")
    print(f"  optimize_context: {optimize_context}")
    print(f"  ChunkInfo: {ChunkInfo}")
    print("  PASS: context_optimizer imports successfully")
    return True


def test_import_rag_module():
    """Test that rag module imports without error."""
    print("\nTesting import of rag module...")
    
    from raglight.rag import rag, builder
    
    print(f"  rag module: {rag}")
    print(f"  builder module: {builder}")
    print("  PASS: rag module imports successfully")
    return True


def test_context_optimizer_basic_functionality():
    """Test basic functionality with simple mocks."""
    print("\nTesting basic ContextOptimizer functionality...")
    
    from raglight.rag.context_optimizer import ContextOptimizer
    
    class MockDocument:
        def __init__(self, page_content, metadata):
            self.page_content = page_content
            self.metadata = metadata
    
    optimizer_enabled = ContextOptimizer(enable=True)
    optimizer_disabled = ContextOptimizer(enable=False)
    
    docs = [
        MockDocument("Content A", {"source": "doc1"}),
        MockDocument("Content A", {"source": "doc2"}),
    ]
    
    result_enabled = optimizer_enabled.optimize(docs)
    assert len(result_enabled) == 1, f"Expected 1, got {len(result_enabled)}"
    print("  PASS: Enabled optimizer removes duplicates")
    
    result_disabled = optimizer_disabled.optimize(docs)
    assert len(result_disabled) == 2, f"Expected 2, got {len(result_disabled)}"
    print("  PASS: Disabled optimizer returns unchanged")
    
    return True


def test_env_var_control():
    """Test environment variable control."""
    print("\nTesting environment variable control...")
    
    from raglight.rag.context_optimizer import ContextOptimizer
    
    original = os.environ.get("RAGLIGHT_CONTEXT_OPTIMIZE")
    
    os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = "1"
    opt1 = ContextOptimizer()
    assert opt1.is_enabled == True
    print("  PASS: RAGLIGHT_CONTEXT_OPTIMIZE=1 enables optimization")
    
    os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = "0"
    opt0 = ContextOptimizer()
    assert opt0.is_enabled == False
    print("  PASS: RAGLIGHT_CONTEXT_OPTIMIZE=0 disables optimization")
    
    if original is not None:
        os.environ["RAGLIGHT_CONTEXT_OPTIMIZE"] = original
    else:
        os.environ.pop("RAGLIGHT_CONTEXT_OPTIMIZE", None)
    
    return True


def run_all_tests():
    print("=" * 60)
    print("Import and Basic Functionality Tests")
    print("=" * 60)
    
    tests = [
        test_import_context_optimizer,
        test_import_rag_module,
        test_context_optimizer_basic_functionality,
        test_env_var_control,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
