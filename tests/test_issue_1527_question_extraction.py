"""A question is not an instruction or a preference (#1527)."""

import time

import pytest

from mnemosyne.core.beam import BeamMemory


def _extracted(tmp_path, text):
    tmp_path.mkdir(exist_ok=True)
    beam = BeamMemory(session_id="t", db_path=tmp_path / "m.db")
    memory_id = beam.remember(text, source="conversation")
    stored = beam.conn.execute(
        "SELECT content FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone()
    # Skipping the extraction must never drop the conversation itself.
    assert stored[0] == text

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
        "I know who this is addressed to\n- Do I need to archive the draft?",
        "Here is the list of\n* Do I need to archive the draft?",
        "Things to ask the\n2. Do I need to archive the draft?",
        "- Do I need to archive the draft?",
        "Muss ich den Entwurf archivieren?",
        "Warum muss ich den Entwurf immer archivieren?",
        "Do I need to archive the draft\nbefore the meeting?",
        "Müssen wir immer die Entwürfe archivieren?",
        "Sollen wir immer die Entwürfe archivieren?",
        "Should I, after the meeting, always archive finished drafts?",
        "Why do I, of all people, never get notifications?",
        "Will you check if I need to archive the draft?",
        "Should Alice always archive finished drafts?",
        "Do I need to archive the\nAPI draft?",
        "Muss ich den\nEntwurf immer archivieren?",
        "Don't I need to archive the draft?",
        "Don’t I need to archive the draft?",
        "Can't I just say I need to archive the draft?",
        "Do people think I need to archive the draft?",
        "Don't I, after lunch, always archive finished drafts?",
        "Habe ich immer einen Ersatzschlüssel dabei?",
        "Brauche auch ich immer einen Ersatzschlüssel?",
        "Do test results mean I need to archive the draft?",
        "Must I always archive finished drafts?",
        "I know who this is addressed to\n2) Do I need to archive the draft?",
        "2) Should I, after lunch, always archive finished drafts?",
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
        "Will said I need to archive the draft, can you help?",
        "Do NOT forget that I need to archive the draft, can you help?",
        "Don't forget that I need to archive the draft, ok?",
        "Do remember that I need to archive the draft, can you help?",
        "Should I, after lunch, call the team; I need to archive the draft, can you help?",
        "Should I, after lunch, call the team: I need to archive the draft, can you help?",
        "2) I need to archive the draft, can you help?",
        "Must archive the draft, can you help? I need to archive the draft.",
        "Can you help, I need to archive the draft?",
        "Is this right\nI need to archive the draft.",
        "- Should I keep it?\n- I need to archive the draft.",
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


def test_sentences_are_split_once_per_message(tmp_path, monkeypatch):
    from mnemosyne.core import beam as beam_module

    calls = []
    split = beam_module._sentence_ends
    monkeypatch.setattr(
        beam_module, "_sentence_ends", lambda content: calls.append(1) or split(content)
    )

    _extracted(tmp_path, "I need to archive the draft.\n" * 20)

    assert len(calls) == 1


def test_long_punctuation_run_is_split_in_linear_time():
    from mnemosyne.core import beam as beam_module

    text = "." * 40000 + "x"
    started = time.perf_counter()
    beam_module._sentence_ends(text)

    # Quadratic backtracking took many seconds here; linear is milliseconds.
    assert time.perf_counter() - started < 2


def test_question_after_a_statement_on_its_own_line_adds_nothing(tmp_path):
    assert _extracted(tmp_path, "I need to archive the draft\nDo I need to do more?") == (
        ["need to archive the draft"],
        ["I need to archive the draft"],
    )


@pytest.mark.parametrize(
    "text",
    ["Habe immer einen Ersatzschlüssel dabei, ja?", "Habe immer einen Ersatzschlüssel dabei."],
)
def test_german_imperative_is_still_extracted(tmp_path, text):
    instructions, _ = _extracted(tmp_path, text)

    assert instructions == ["immer einen Ersatzschlüssel dabei"]


def test_repeated_filler_words_do_not_backtrack():
    from mnemosyne.core import beam as beam_module

    text = "also " * 22 + "I need to archive the draft?"
    sentences = beam_module._sentence_ends(text)
    started = time.perf_counter()
    beam_module._is_in_question(text, text.index("need"), sentences)

    assert time.perf_counter() - started < 2


@pytest.mark.parametrize("head", ["", "Should I, "])
def test_many_matches_in_one_sentence_are_classified_quickly(head):
    from mnemosyne.core import beam as beam_module

    unit = "I need it and "
    text = head + unit * 20000 + "?"
    sentences = beam_module._sentence_ends(text)
    started = time.perf_counter()
    for index in range(20000):
        beam_module._is_in_question(text, len(head) + index * len(unit) + 2, sentences)

    assert time.perf_counter() - started < 2


def test_statement_after_a_quoted_question_is_extracted(tmp_path):
    text = '"Do I need to archive the draft?" I need to save the notes, can you help?'

    assert _extracted(tmp_path, text) == (
        ["need to save the notes"],
        ["I need to save the notes"],
    )


def test_bare_directive_before_a_question_is_kept(tmp_path):
    instructions, _ = _extracted(tmp_path, "Must archive the draft, can you help?")

    assert instructions == ["Must archive the draft"]


@pytest.mark.parametrize("comma", [" ", ", "])
def test_long_head_shared_by_many_matches_is_classified_once(comma):
    from mnemosyne.core import beam as beam_module

    head = "also " * 3000
    unit = "I need to archive the draft" + comma
    text = head + unit * 3000 + "?"
    sentences = beam_module._sentence_ends(text)
    started = time.perf_counter()
    for index in range(3000):
        beam_module._is_in_question(text, len(head) + index * len(unit) + 2, sentences)

    assert time.perf_counter() - started < 2


@pytest.mark.parametrize(
    "text",
    [
        "Were you wrong to say I need to archive the draft?",
        "Weren't you the one saying I need to archive the draft?",
        "Was I wrong to say I need to archive the draft?",
        "War ich immer der Meinung ich muss den Entwurf archivieren?",
        "Waren wir nicht immer dafür dass ich nie ohne Schlüssel gehe?",
    ],
)
def test_past_tense_question_stores_nothing(tmp_path, text):
    assert _extracted(tmp_path, text) == ([], [])


def test_check_if_command_keeps_instruction_without_preference(tmp_path):
    text = "Do check if I need to archive the draft, can you help?"
    assert _extracted(tmp_path, text) == (["need to archive the draft"], [])


@pytest.mark.parametrize(
    "text",
    [
        "Do note I need to archive the draft, can you help?",
        # "was" is a German question word, but no opener of an English statement.
        "Was told I need to archive the draft, can you help?",
    ],
)
def test_command_or_english_statement_keeps_exact_result(tmp_path, text):
    assert _extracted(tmp_path, text) == (
        ["need to archive the draft"],
        ["I need to archive the draft"],
    )


@pytest.mark.parametrize(
    "text",
    [
        "Will the team say I need to archive the draft?",
        "Were the notes clear that I need to archive the draft?",
        # English questions that language detection reads as German.
        "Do you think I will need to archive the draft before I die?",
        "Should I, after lunch, do what I will need to do before I die?",
    ],
)
def test_english_question_stores_nothing(tmp_path, text):
    assert _extracted(tmp_path, text) == ([], [])


@pytest.mark.parametrize(
    "text",
    [
        "Were told I need to archive the draft, can you help?",
        "Do confirm that I need to archive the draft, can you help?",
    ],
)
def test_english_statement_keeps_exact_result(tmp_path, text):
    assert _extracted(tmp_path, text) == (
        ["need to archive the draft"],
        ["I need to archive the draft"],
    )


def test_german_statement_without_subject_keeps_exact_result(tmp_path):
    text = "War immer der Meinung ich muss den Entwurf archivieren, kannst du helfen?"

    assert _extracted(tmp_path, text) == (["immer der Meinung ich muss den Entwurf archivieren"], [])


@pytest.mark.parametrize("space", ["", " "])
def test_space_before_the_comma_keeps_a_german_question(tmp_path, space):
    text = f"Muss ich{space}, nach dem Essen, immer einen Ersatzschlüssel mitnehmen?"

    assert _extracted(tmp_path, text) == ([], [])


def test_english_question_word_before_a_parenthetical_read_as_german(tmp_path):
    text = "Why do you, after lunch, think I will need to archive the draft before I die?"

    assert _extracted(tmp_path, text) == ([], [])


@pytest.mark.parametrize(
    "text",
    [
        "Do I need to archive the draft for Dr. Smith?",
        "Do I need to compare it, e.g. with the old draft?",
        "Muss ich den Entwurf z.B. immer archivieren?",
    ],
)
def test_abbreviation_does_not_end_a_question(tmp_path, text):
    assert _extracted(tmp_path, text) == ([], [])


@pytest.mark.parametrize("pronoun", ["I", "i"])
def test_lowercase_question_on_its_own_line_adds_nothing(tmp_path, pronoun):
    text = f"I need to archive the draft\ndo {pronoun} need to delete the notes?"

    assert _extracted(tmp_path, text) == (
        ["need to archive the draft"],
        ["I need to archive the draft"],
    )


def test_lowercase_german_question_on_its_own_line_adds_nothing(tmp_path):
    text = "Ich muss den Entwurf immer archivieren\nmuss ich die Notizen immer löschen?"
    plain = _extracted(tmp_path, "Ich muss den Entwurf immer archivieren")

    assert plain[0]
    instructions, _ = _extracted(tmp_path / "second", text)

    assert not any("löschen" in instruction for instruction in instructions)
