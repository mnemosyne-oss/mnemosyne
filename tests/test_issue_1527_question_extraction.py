"""A question is not an instruction or a preference (#1527)."""

import pytest

from mnemosyne.core.beam import BeamMemory


def _extracted(tmp_path, text):
    beam = BeamMemory(session_id="t", db_path=tmp_path / "m.db")
    beam.remember(text, source="conversation")

    def column(sql):
        return [row[0] for row in beam.conn.execute(sql)]

    return (
        column("SELECT instruction FROM memoria_instructions"),
        column("SELECT preference FROM memoria_preferences"),
    )


@pytest.mark.parametrize(
    "text",
    [
        "Do I need to archive the draft?",
        "do i need to archive the draft?",
        "Why do I never get notifications?",
        "Should I always archive finished drafts?",
        "Do you think I want to archive the old drafts?",
        "Hey, do I need to archive the draft?",
        "And do I need to archive the draft?",
        "Thanks. Do I need to archive the draft? Let me know.",
        "- Do I need to archive the draft?",
        "Muss ich den Entwurf archivieren?",
        "Warum muss ich den Entwurf immer archivieren?",
    ],
)
def test_question_stores_nothing(tmp_path, text):
    assert _extracted(tmp_path, text) == ([], [])


@pytest.mark.parametrize(
    "text",
    [
        "I need to archive the draft.",
        "I need to archive the draft. Can you help?",
        "I need to archive the draft, can you help?",
        "I need to archive the draft but how do I start?",
        "When I deploy I need to archive the draft.",
        "Do not forget that I need to archive the draft.",
    ],
)
def test_statement_is_still_extracted(tmp_path, text):
    instructions, preferences = _extracted(tmp_path, text)

    assert instructions and preferences


def test_german_statement_is_still_extracted(tmp_path):
    instructions, _ = _extracted(tmp_path, "Ich muss den Entwurf immer archivieren.")

    assert instructions


def test_statement_after_a_question_is_still_extracted(tmp_path):
    instructions, preferences = _extracted(
        tmp_path, "Do I need to archive the draft? I need to delete the old copy."
    )

    assert instructions == ["need to delete the old copy"]
    assert preferences == ["I need to delete the old copy"]
