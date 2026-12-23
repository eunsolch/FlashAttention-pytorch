import os

import pytest


def pytest_collection_modifyitems(items):
    here = os.path.dirname(__file__)
    if os.environ.get("TRITON_INTERPRET") != "1":
        skip = pytest.mark.skip(reason="run with TRITON_INTERPRET=1 on Linux")
        for item in items:
            if str(item.path).startswith(here):
                item.add_marker(skip)
