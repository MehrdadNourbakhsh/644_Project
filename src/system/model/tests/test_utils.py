import pytest
from ..utils import log_memory_usage, get_optimal_workers

def test_get_optimal_workers():
    """Test that get_optimal_workers returns the expected configuration."""
    outer_workers, inner_workers = get_optimal_workers()
    assert isinstance(outer_workers, int)
    assert isinstance(inner_workers, int)
    assert outer_workers == 24  # Expected value from the code
    assert inner_workers == 4   # Expected value from the code

def test_log_memory_usage(caplog):
    """Test that log_memory_usage logs memory usage."""
    log_memory_usage()
    assert "Current memory usage:" in caplog.text
    assert "GB" in caplog.text 