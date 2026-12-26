import pytest

from mnemosyne_hermes.failure_events import summarize
from mnemosyne_hermes.failure_trigger import failure_step

GENERIC = "failure cause fix workaround"


@pytest.mark.parametrize("status", ["ok", "success", "", None, 1, object()])
def test_successful_call_yields_nothing(status):
    assert failure_step(status, "TimeoutError", "command: pytest auth python") == ""


def test_words_about_errors_are_not_a_failure_marker():
    assert failure_step("ok", None, "read: error handler python") == ""
    assert failure_step("ok", None, "command: pytest; exit: 0") == ""


@pytest.mark.parametrize("status", ["error", "failed", " FAILED "])
def test_failed_status_without_evidence(status):
    assert failure_step(status, None, "") == GENERIC


@pytest.mark.parametrize(
    "summary", ["tool; error: unspecified", "command: make; exit: 2", "command; exit: -9"]
)
def test_summary_markers_mean_failure(summary):
    assert failure_step(None, None, summary) == f"{summary}; {GENERIC}"


def test_real_summary_keeps_topics_and_adds_search_terms():
    summary = summarize(
        "terminal",
        {"command": "pytest tests"},
        {"exit_code": 1, "output": "AssertionError", "error": "boom"},
    )
    step = failure_step("ok", None, summary)
    assert step.startswith(summary)
    assert "failure: assertion; test regression" in step
    assert step.endswith(GENERIC)


@pytest.mark.parametrize(
    "error_type, label",
    [
        ("ReadTimeout", "timeout"),
        ("ConnectionTimeoutError", "timeout"),
        ("permission_denied", "permission"),
        ("ModuleNotFoundError", "missing dependency"),
        ("FileNotFoundError", "not found"),
        (ConnectionResetError, "connection"),
        (PermissionError("private detail"), "permission"),
        ("HTTP Too Many Requests", "rate limit"),
        ("ValidationError", "invalid input"),
    ],
)
def test_error_type_is_classified(error_type, label):
    assert failure_step("error", error_type, "").startswith(f"failure: {label}; ")


@pytest.mark.parametrize(
    "error_type",
    ["sk-SECRET123", "/home/someone/key", "CustomerAcmeError", 42, None, {"a": "b"}],
)
def test_unknown_error_type_is_never_echoed(error_type):
    assert failure_step("error", error_type, "") == GENERIC


def test_known_error_type_is_not_echoed_verbatim():
    step = failure_step("error", "AcmeSecretTimeoutError", "")
    assert "timeout" in step and "acme" not in step.lower()


def test_classes_are_merged_without_repeats_and_bounded():
    step = failure_step("error", "TimeoutError", "tool; error: timeout, permission, connection")
    assert "failure: timeout, permission, connection; " in step
    step = failure_step("error", "MemoryError", "tool; error: timeout, permission, connection")
    assert "memory exhaustion" not in step


def test_output_is_bounded_and_non_string_summary_is_ignored():
    assert len(failure_step("error", "TimeoutError", "x" * 5000)) < 500
    assert failure_step("error", None, None) == GENERIC
    assert failure_step("ok", None, {"error": "x"}) == ""
