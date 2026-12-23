import importlib.util
import os

import pytest

from flashattention_lab.backends import interpreter_requested


def pytest_collection_modifyitems(items):
    here = os.path.dirname(__file__)
    reason = None
    if importlib.util.find_spec("triton") is None:
        reason = "Triton is not installed"
    elif interpreter_requested():
        reason = "TRITON_INTERPRET=1 disables compilation"
    if reason:
        for item in items:
            if str(item.path).startswith(here):
                item.add_marker(pytest.mark.skip(reason=reason))
