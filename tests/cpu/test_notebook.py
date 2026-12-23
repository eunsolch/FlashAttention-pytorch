"""The Colab notebook is valid, thin, and stops politely without a GPU."""
import ast
from pathlib import Path

import nbformat
import pytest
import torch

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "flashattention_colab.ipynb"


@pytest.fixture(scope="module")
def notebook():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


def code_cells(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def test_every_code_cell_is_plain_python_without_saved_output(notebook):
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.outputs == [] and cell.execution_count is None


def test_the_notebook_does_not_contain_kernel_code(notebook):
    source = "\n".join(code_cells(notebook))
    assert "triton.jit" not in source and "tl." not in source and "softmax(" not in source


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the path without a GPU")
def test_it_stops_with_instructions_when_there_is_no_gpu(notebook):
    namespace = {}
    cells = code_cells(notebook)
    exec(cells[0], namespace)
    with pytest.raises(SystemExit, match="Change runtime type"):
        exec(cells[1], namespace)
