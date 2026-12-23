import os

import pytest

from flashattention_lab.backends import interpreter_requested


def pytest_collection_modifyitems(items):
    here = os.path.dirname(__file__)
    if not interpreter_requested():
        skip = pytest.mark.skip(reason="run with TRITON_INTERPRET=1 on Linux")
        for item in items:
            if str(item.path).startswith(here):
                item.add_marker(skip)
