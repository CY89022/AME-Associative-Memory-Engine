"""Keep the hash-locked test module unchanged on checkouts without the vector bank."""

import pytest

from ame.longitudinal_v4_unified import DEFAULT_CACHE


def pytest_runtest_setup(item):
    if item.name == "test_real_graph_and_records" and not DEFAULT_CACHE.exists():
        pytest.skip(
            "Requires the original synthetic vector bank, excluded from this release"
        )
