"""Turning a pytest report into the list of methods that must not be benchmarked."""
from benchmarks.gpu_report import summarize

ALL_TRITON = ["fa1_triton", "fa2_triton", "fa1_triton_baseline", "fa1_triton_opt"]
CASE = '<testcase classname="{module}" name="{name}">{body}</testcase>'
FORWARD, OTHER = "tests.gpu.test_triton_forward", "tests.gpu.test_other_backends"


def report(tmp_path, *cases):
    path = tmp_path / "report.xml"
    body = "".join(CASE.format(module=m, name=n, body=b) for m, n, b in cases)
    path.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    return summarize(path)


def test_counts_are_separate_and_nothing_is_excluded_when_all_pass(tmp_path):
    result = report(tmp_path, (FORWARD, "a", ""), (OTHER, "b", ""), (OTHER, "c", '<skipped message="no bf16"/>'))
    assert (result["passed"], result["failed"], result["skipped"]) == (2, 0, 1)
    assert result["exclude"] == [] and result["skip_reasons"] == {"no bf16": 1}


def test_a_forward_failure_excludes_both_triton_methods(tmp_path):
    result = report(tmp_path, (FORWARD, "a", '<failure message="x"/>'), (FORWARD, "b", ""))
    assert result["failed"] == 1 and result["exclude"] == ALL_TRITON


def test_an_experimental_backward_failure_does_not_block_forward_benchmarks(tmp_path):
    result = report(tmp_path, (FORWARD, "a", ""), (OTHER, "test_experimental_triton_backward[16]", '<failure message="x"/>'))
    assert result["failed"] == 1 and result["exclude"] == []


def test_no_evidence_is_not_a_pass(tmp_path):
    """Everything skipped, or a crash before the report was written, must also exclude Triton."""
    assert report(tmp_path, (FORWARD, "a", '<skipped message="no GPU"/>'))["exclude"] == ALL_TRITON
    assert summarize(tmp_path / "missing.xml")["exclude"] == ALL_TRITON


def test_a_wrong_tuning_candidate_only_excludes_the_optimized_method(tmp_path):
    result = report(tmp_path, (FORWARD, "a", ""), (FORWARD, "test_tuning_candidates_are_correct[x]", '<failure message="x"/>'))
    assert result["failed"] == 1 and result["exclude"] == ["fa1_triton_opt"]
