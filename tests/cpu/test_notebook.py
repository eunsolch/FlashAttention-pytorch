"""The Colab notebook is valid, thin, and stops politely without a GPU."""
import ast
import re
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


def test_links_and_the_notebook_use_the_same_branch(notebook):
    """A badge that opens one branch and a notebook that clones another would test the wrong code."""
    link = r"colab\.research\.google\.com/github/eunsolch/FlashAttention-pytorch/blob/([^/]+)/notebooks/"
    readme = (NOTEBOOK.parents[1] / "README.md").read_text(encoding="utf-8")
    namespace = {}
    exec(code_cells(notebook)[0], namespace)
    found = re.findall(link, readme) + re.findall(link, notebook.cells[0].source)
    assert len(found) == 3 and set(found) == {namespace["REF"]} == {"main"}


def cell_with(notebook, text):
    return next(c for c in code_cells(notebook) if text in c)


class Recorder:
    """Stands in for the notebook's run(): remembers commands and returns chosen exit codes."""

    def __init__(self, **codes):
        self.codes, self.names = codes, []

    def __call__(self, name, *command, **environment):
        self.names.append(name)
        return self.codes.get(name.replace("-", "_").replace(".", "_"), 0)


def diagnostic(notebook, tmp_path, run, **settings):
    namespace = dict(
        RUN_TRITON_3_2=True, RUN_FULL=True, triton_ok=True, capability=(7, 5), WORK=tmp_path, RESULTS=tmp_path / "r",
        PY="python", run=run, outcome={},
    )
    exec(cell_with(notebook, "RUN_TRITON_3_2 and"), {**namespace, **settings})
    return run.names


def test_diagnostic_does_not_run_when_the_older_triton_could_not_be_installed(notebook, tmp_path):
    """Otherwise Colab's own Triton would be measured and shown as Triton 3.2."""
    names = diagnostic(notebook, tmp_path, Recorder(install_triton_3_2=1))
    assert names == ["install-triton-3.2"]
    assert len(diagnostic(notebook, tmp_path, Recorder())) == 3


def test_run_full_false_also_skips_the_diagnostic(notebook, tmp_path):
    assert diagnostic(notebook, tmp_path, Recorder(), RUN_FULL=False) == []


def test_results_from_another_gpu_or_commit_are_not_resumed(notebook, tmp_path):
    namespace = dict(
        PERSIST_TO_DRIVE=False, WORK=tmp_path, SHA="b" * 40, torch=torch, RESUME_ZIP="Tesla-T4-aaaaaaaaaa.zip",
        Path=Path, shutil=None, os=None, subprocess=None, sys=None, REPO=tmp_path,
    )
    import sys

    namespace["sys"] = sys
    with pytest.raises(SystemExit, match="another GPU or commit"):
        exec(cell_with(notebook, "RESUME_ZIP and"), namespace)
