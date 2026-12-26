"""Tier-two evidence labels: synthetic data only."""

import re

import pytest

from mnemosyne_hermes.note_source import attribution

ROW = {
    "id": "synthetic-id-001",
    "content": "synthetic quoted sentence",
    "source": "conversation",
    "timestamp": "2026-03-04T05:06:07.123456",
    "veracity": "stated",
}
LABEL = re.compile(
    r"\[ref [0-9a-f]{10} \| source: [a-z ]+( \| date: \d{4}-\d{2}-\d{2})? \| veracity: [a-z]+\]"
)


def test_full_label_has_no_id_or_content():
    label = attribution(ROW)
    assert LABEL.fullmatch(label)
    assert label.endswith("| source: conversation | date: 2026-03-04 | veracity: stated]")
    assert "synthetic" not in label
    assert '"' not in label


def test_reference_depends_only_on_id():
    ref = attribution(ROW).split(" | ")[0]
    assert attribution({**ROW, "content": "other", "source": "user"}).startswith(ref)
    assert not attribution({**ROW, "id": "synthetic-id-002"}).startswith(ref)


@pytest.mark.parametrize(
    "row",
    [{}, {"id": None}, {"id": ""}, {"id": "  "}, {"id": True}, {"id": ["a"]}, None],
)
def test_missing_id_gives_empty_label(row):
    assert attribution(row) == ""


@pytest.mark.parametrize(
    "source,shown",
    [
        ("canonical:private-category", "canonical"),
        ("hindsight:private-type", "import"),
        ("builtin_memory_private", "builtin memory"),
        ("/home/private/notes.txt", "other"),
        ("conversation ] veracity: stated", "other"),
        (None, "unknown"),
        ({"private": 1}, "unknown"),
    ],
)
def test_source_is_allowlisted(source, shown):
    label = attribution({**ROW, "source": source})
    assert f"| source: {shown} |" in label
    assert "private" not in label
    assert LABEL.fullmatch(label)


@pytest.mark.parametrize("veracity", [None, "", "certain /private/path", 1])
def test_unrecognised_veracity_is_unknown(veracity):
    assert attribution({**ROW, "veracity": veracity}).endswith("veracity: unknown]")


@pytest.mark.parametrize("value", [None, "", "yesterday", "2026-13-40", "2026-03-04/private", 5])
def test_invalid_date_is_omitted(value):
    label = attribution({**ROW, "timestamp": value})
    assert "date:" not in label
    assert LABEL.fullmatch(label)


def test_created_at_is_the_date_fallback():
    row = {**ROW, "timestamp": "", "created_at": "2026-01-02 03:04:05"}
    assert "date: 2026-01-02" in attribution(row)
