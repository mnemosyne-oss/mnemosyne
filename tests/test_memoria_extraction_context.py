"""Regression coverage for the context surrounding MEMORIA matches."""

import pytest

from mnemosyne.core.beam import BeamMemory


@pytest.fixture
def memory(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    bank = BeamMemory(session_id="extraction-context", db_path=tmp_path / "memory.db")
    try:
        yield bank
    finally:
        bank.conn.close()


@pytest.mark.parametrize(
    "content, expected",
    [
        ("We don't need to archive the draft.", []),
        ("We don't need to\tarchive the draft.", []),
        ("We don’t need to archive the draft.", []),
        ("We do not need to archive the draft.", []),
        ("There is no need to archive the draft.", []),
        ("We won't need to archive the draft.", []),
        ("We won’t need to archive the draft.", []),
        ("We no longer need to archive the draft.", []),
        ("We never have to archive it.", []),
        ("We never need to archive the draft.", []),
        ("Never delete the logs.", [("Never delete the logs", 1)]),
        (
            "We never have to archive it but you must publish the final report.",
            [("must publish the final report", 1)],
        ),
        (
            "We never need to archive the draft but never delete the logs.",
            [("never delete the logs", 1)],
        ),
        ("We are no longer required to archive the draft.", []),
        ("We won’t be required to archive the draft.", []),
        ("We will no longer be required to archive the draft.", []),
        ("We no longer\nneed to archive the draft.", []),
        ("We no longer\n\nNeed to archive the draft.", [("Need to archive the draft", 1)]),
        (
            "We won't need to archive the draft but you must publish the final report.",
            [("must publish the final report", 1)],
        ),
        (
            "We won’t need to archive the draft but you must publish the final report.",
            [("must publish the final report", 1)],
        ),
        (
            "We no longer need to archive the draft but you must publish the final report.",
            [("must publish the final report", 1)],
        ),
        (
            "We no longer need to archive the draft but you must not delete the final report.",
            [("must not delete the final report", 1)],
        ),
        ("We are not required to archive the draft.", []),
        ("We aren't required to archive the draft.", []),
        ("We aren’t required to archive the draft.", []),
        ("She isn't required to archive the draft.", []),
        ("She isn’t required to archive the draft.", []),
        ("I wasn't required to archive the draft.", []),
        ("I wasn’t required to archive the draft.", []),
        ("They weren't required to archive the draft.", []),
        ("They weren’t required to archive the draft.", []),
        ("We are required to archive the draft.", [("required to archive the draft", 1)]),
        ("We don't need to always archive the draft.", []),
        ("We need to archive the draft.", [("need to archive the draft", 1)]),
        ("We must not archive the draft.", [("must not archive the draft", 1)]),
        (
            "We don't need to archive the draft. We need to publish the final report.",
            [("need to publish the final report", 1)],
        ),
        (
            "We do not need to archive the draft but must publish the final report.",
            [("must publish the final report", 1)],
        ),
        (
            "We do not need to archive the draft and we need to publish the final report.",
            [("need to publish the final report", 1)],
        ),
        (
            "We are not required to archive the draft yet we are required to publish the final report.",
            [("required to publish the final report", 1)],
        ),
        (
            "We don't need to archive the draft but must not publish the final report.",
            [("must not publish the final report", 1)],
        ),
        ("We don't need to archive the draft and always keep a backup.", []),
        (
            "We don't need to archive the draft but never delete the final report.",
            [("never delete the final report", 1)],
        ),
        (
            "We don't need to archive the draft but the team must publish the final report.",
            [("must publish the final report", 1)],
        ),
        (
            "We don't need to archive the draft but always keep the final report.",
            [("always keep the final report", 1)],
        ),
        (
            "We don't need to archive the draft but Alice must send the report.",
            [("must send the report", 1)],
        ),
        (
            "We don't need to archive the draft yet Alice Meyer needs to send the report.",
            [("needs to send the report", 1)],
        ),
        (
            "We don't need to archive the draft but Alice is required to send the report.",
            [("required to send the report", 1)],
        ),
        ("We don't need to archive the draft but Nobody must send the report.", []),
        ("We don't need to archive the draft but the team never needs to publish the final report.", []),
        ("We don't need to archive the draft but the team not required to publish the report.", []),
        ("We don't need to archive the draft but NOTHING needs to change in the report.", []),
        ("We don't need to archive the draft but NOT EVERYONE needs to send the report.", []),
        ("We don't need to archive the draft but expect Alice to need to send it.", []),
        ("We don't\nneed to archive the draft.", []),
        ("We don’t \r\n\tneed to archive the draft.", []),
        ("We don't.\nNeed to archive the draft.", [("Need to archive the draft", 1)]),
        ("We don't\n\nNeed to archive the draft.", [("Need to archive the draft", 1)]),
        (
            "We don't need to archive the draft but you should never be required to publish the report.",
            [],
        ),
        (
            "You should never be required to archive the draft and you should never delete the logs.",
            [("never delete the logs", 1)],
        ),
        (
            "We won't need to archive the draft but you should never delete the logs.",
            [("never delete the logs", 1)],
        ),
        (
            "We won't need to archive the draft yet they should always keep the logs.",
            [("always keep the logs", 1)],
        ),
        (
            "We won't need to archive the draft but you should delete the logs.",
            [],
        ),
        (
            "We won't need to archive the draft but you should never need to delete the logs.",
            [],
        ),
        (
            "We never need to archive the draft but Alice NEVER needs to publish the report.",
            [],
        ),
        (
            "We don't need to archive the draft but Alice Never needs to publish the report.",
            [],
        ),
        (
            "We don't need to archive the draft but Alice Meyer NOT required to publish the report.",
            [],
        ),
        ("You should never ever need to delete the logs.", []),
        ("You should never ever have to delete the logs.", []),
        ("You should never ever be required to delete the logs.", []),
        ("You should never\never need to delete the logs.", []),
        ("You should never ever\nneed to delete the logs.", []),
        ("You should never be required\nto delete the logs.", []),
        ("You should never be\r\n  required to delete the logs.", []),
        ("You should never ever delete the logs.", [("never ever delete the logs", 1)]),
        (
            "You should never be required\nto archive the draft but never delete the logs.",
            [("never delete the logs", 1)],
        ),
        (
            "You should never ever need to archive the draft but you must publish the report.",
            [("must publish the report", 1)],
        ),
    ],
)
def test_memoria_instruction_preserves_the_scope_of_negation(memory, content, expected):
    memory_id = memory.remember(content)

    rows = memory.conn.execute(
        "SELECT instruction, active FROM memoria_instructions WHERE source_memory_id = ?",
        (memory_id,),
    )
    assert [tuple(row) for row in rows] == expected
    raw = memory.conn.execute(
        "SELECT content FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone()
    assert raw[0] == content


@pytest.mark.parametrize(
    "content, expected",
    [
        ('Morgan said, "I like the blue dashboard layout."', []),
        ("Morgan said, “I like the blue dashboard layout.”", []),
        ("Morgan said, 'I don't like the blue dashboard layout.'", []),
        ("Morgan said, ‘I like the blue dashboard layout.’", []),
        ('Morgan wrote, "\nI like the blue dashboard layout.\n"', []),
        ("Morgan wrote, 'I don't like the blue dashboard layout.\nI love the green dashboard theme.'", []),
        ("Morgan wrote, ‘I don’t like the blue dashboard layout.\nI love the green dashboard theme.’", []),
        (
            "Morgan wrote ‘I like the green dashboard theme.\nI use the old layout’ but I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        ("An unpaired “ is here. I like the blue dashboard layout.", ["I like the blue dashboard layout"]),
        (
            'An unpaired " is here. I like the 6" wide dashboard layout.',
            ['I like the 6" wide dashboard layout'],
        ),
        (
            "An unpaired “ is here. I like the 6” wide dashboard layout.",
            ["I like the 6” wide dashboard layout"],
        ),
        ("I like the blue dashboard layout.", ["I like the blue dashboard layout"]),
        (
            'Morgan said "I like the green dashboard layout" but I like the blue dashboard layout.',
            ["I like the blue dashboard layout"],
        ),
        (
            'I like the "blue dashboard layout".',
            ['I like the "blue dashboard layout"'],
        ),
        (
            "I don't like the blue dashboard layout.",
            ["I don't like the blue dashboard layout"],
        ),
        (
            "In the '90s we used old dashboards. I like the blue dashboard layout. Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        (
            "In the ’90s we used old dashboards. I like the blue dashboard layout. Morgan said ‘hello’.",
            ["I like the blue dashboard layout"],
        ),
        (
            "In the ‘90s we used old dashboards. I like the blue dashboard layout. Morgan said ‘hello’.",
            ["I like the blue dashboard layout"],
        ),
        (
            "In the '90s we used old dashboards. I like the blue dashboard layout. The shelf is 6' long.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said, ‘90s music is timeless. I like the blue dashboard layout.’", []),
        ("Morgan said, '90s music is timeless. I like the blue dashboard layout.'", []),
        ("'90s music is timeless. I like the blue dashboard layout.'", []),
        ("Morgan said '90s music is timeless. I like these old layouts'.", []),
        *(
            pytest.param(
                f"Morgan said {opening}90s music is timeless. I like the blue dashboard layout "
                f"and listen to {apostrophe}em{ending}.{closing}",
                [],
                id=f"em-elision-{style}-{suffix}",
            )
            for style, opening, apostrophe, closing in [
                ("straight", "'", "'", "'"),
                ("curly-left", "‘", "‘", "’"),
                ("curly-right", "‘", "’", "’"),
            ]
            for suffix, ending in [
                ("adverb", " nightly"),
                ("comma", ", especially at night"),
                ("ellipsis", "… especially at night"),
            ]
        ),
        *(
            pytest.param(
                f"Morgan said {opening}90s music is timeless. I like the blue dashboard layout. "
                f"{apostrophe}Em{punctuation} I listen to them nightly.{closing}",
                [],
                id=f"capitalized-em-elision-{style}-{mark}",
            )
            for style, opening, apostrophe, closing in [
                ("straight", "'", "'", "'"),
                ("curly-left", "‘", "‘", "’"),
                ("curly-right", "‘", "’", "’"),
            ]
            for mark, punctuation in [("question-mark", "?"), ("ellipsis", "…"), ("comma", ",")]
        ),
        (
            "Morgan said '90s lyrics are timeless. I like these old layouts. We whispered 'em quietly.'",
            [],
        ),
        (
            "Morgan said ‘90s lyrics are timeless. I like these old layouts. We whispered ‘em quietly.’",
            [],
        ),
        (
            "The crowd shouted '90s slogans. I like the blue dashboard layout. Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        (
            "The crowd shouted ‘90s slogans. I like the blue dashboard layout. Morgan said ‘hello’.",
            ["I like the blue dashboard layout"],
        ),
        (
            "The crowd shouted ’90s slogans. I like the blue dashboard layout. Morgan said ‘hello’.",
            ["I like the blue dashboard layout"],
        ),
        (
            "The crowd shouted '90s slogans. I like the blue dashboard layout. "
            "Morgan said '...I love the old dashboard layout.'",
            ["I like the blue dashboard layout"],
        ),
        (
            "The crowd shouted ‘90s slogans. I like the blue dashboard layout. "
            "Morgan said ‘...I love the old dashboard layout.’",
            ["I like the blue dashboard layout"],
        ),
        (
            "The crowd shouted '90s slogans. I like the blue dashboard layout. "
            "Morgan said 'Em, I love the old dashboard layout.'",
            ["I like the blue dashboard layout"],
        ),
        (
            "The crowd shouted ‘90s slogans. I like the blue dashboard layout. "
            "Morgan said ‘Em, I love the old dashboard layout.’",
            ["I like the blue dashboard layout"],
        ),
        *(
            pytest.param(
                f"Morgan said {opening}90s music is timeless. I like the blue dashboard layout. "
                f"Riley said {opening}Really?{closing}{tail}",
                [],
                id=f"inner-closer-before-{mark}-{style}",
            )
            for style, opening, closing in [("straight", "'", "'"), ("curly", "‘", "’")]
            for mark, tail in [
                ("em-dash", f"—then left.{closing}"),
                ("en-dash", f"–then left.{closing}"),
                ("hyphen", f"-then left.{closing}"),
                ("ellipsis", f"…{closing}"),
                ("double-quote", f'" and left.{closing}'),
            ]
        ),
        *(
            pytest.param(
                f"The crowd shouted {opening}90s slogans. I like the blue dashboard layout. "
                f"Morgan paused…{opening}hello.{closing}{tail}",
                ["I like the blue dashboard layout"],
                id=f"opener-after-ellipsis-{style}-{len(tail)}",
            )
            for style, opening, closing in [("straight", "'", "'"), ("curly", "‘", "’")]
            for tail in ("", " We left.")
        ),
        *(
            pytest.param(
                f"The crowd shouted {opening}90s slogans. I like the blue dashboard layout. "
                f"Morgan whispered {opening}Em{punctuation} I love the old dashboard layout.{closing}",
                ["I like the blue dashboard layout"],
                id=f"whispered-hesitation-{style}-{mark}",
            )
            for style, opening, closing in [("straight", "'", "'"), ("curly", "‘", "’")]
            for mark, punctuation in [
                ("comma", ","),
                ("ellipsis", "…"),
                ("three-dots", "..."),
                ("em-dash", "—"),
                ("spaced-em-dash", " —"),
                ("question-mark", "?"),
            ]
        ),
        *(
            pytest.param(
                f"The crowd shouted {opening}90s slogans. I like the blue dashboard layout. "
                f"Morgan {speech_verb} {opening}Em{punctuation} I love the old dashboard layout.{closing}",
                ["I like the blue dashboard layout"],
                id=f"{speech_verb}-hesitation-{style}-{mark}",
            )
            for speech_verb in ("murmured", "muttered")
            for style, opening, closing in [("straight", "'", "'"), ("curly", "‘", "’")]
            for mark, punctuation in [("comma", ","), ("ellipsis", "…"), ("question-mark", "?")]
        ),
        (
            "The crowd shouted '90s slogans. I like the blue dashboard layout. "
            "Morgan mumbled quietly, 'Em? I love the old dashboard layout.'",
            ["I like the blue dashboard layout"],
        ),
        # A later stray closing mark shows the decade opened a real quotation.
        (
            "Morgan said '90s music is timeless. I like the blue dashboard layout. "
            "Riley murmured 'Em?' and left.'",
            [],
        ),
        (
            "Morgan said ‘90s music is timeless. I like the blue dashboard layout. "
            "Riley murmured ‘Em?’ and left.’",
            [],
        ),
        (
            "Morgan said '90s music is timeless. I like the blue dashboard layout. "
            "Riley said 'hello' and left.'",
            [],
        ),
        (
            "The crowd shouted '90s slogans. I like the blue dashboard layout. "
            "Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan shouted '90s music is timeless. I love the old dashboard layout.'", []),
        ("Morgan shouted ‘90s music is timeless. I love the old dashboard layout.’", []),
        (
            "Morgan shouted '90s music is timeless. I like these old layouts'. "
            "I like the blue dashboard layout. Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan shouted ‘90s music is timeless. I like these old layouts’. "
            "I like the blue dashboard layout. Morgan said ‘hello’.",
            ["I like the blue dashboard layout"],
        ),
        (
            "In the '90s we used old dashboards. I like the blue dashboard layout. That bike is James'.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said, ‘I like my dogs’ food. I love the blue dashboard layout.’", []),
        ("Morgan said, 'I like my dogs' food.\nI love the blue dashboard layout.'", []),
        (
            "Morgan said, ‘The report belongs to the analysts’ but I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said, 'The report belongs to the analysts' but I like the blue dashboard layout. "
            "Morgan added 'I love the old dashboard theme.'",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said ‘hello friends’ but I like the blue dashboard layout. That bike is James’.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said 'hello friends' but I like the blue dashboard layout. That bike is James'.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said ‘That bike is James’ but I like the blue dashboard layout.’", []),
        ("Morgan said 'That bike is James' but I like the blue dashboard layout.'", []),
        ("Morgan said ‘That bike is James’ but I like all these kitchen layouts’.", []),
        ("Morgan said 'That bike is James' but I like all these kitchen layouts'.", []),
        (
            "Morgan said 'hello friends' but I like the blue dashboard layout. The shelf is 6' long.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said 'The shelf is 6' long. I like the blue dashboard layout.'", []),
        (
            "Morgan said '1990' but I like the blue dashboard layout. Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said '1990' long ago. I like the blue dashboard layout. Morgan said 'hello'.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said ‘1990’ long ago. I like the blue dashboard layout. Morgan said ‘hello’.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said ‘The shelf is 6’ long. I like the blue dashboard layout.’", []),
        ('Morgan said "The shelf is 6" wide. I like the blue dashboard layout."', []),
        ("Morgan said “The shelf is 6” wide. I like the blue dashboard layout.”", []),
        (
            'Morgan said "The score was 6" long ago. I like the blue dashboard layout.',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “The score was 6” long ago. I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said "6" across the table. I like the blue dashboard layout.',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “6” across the table. I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan shouted "I rolled a 6" across the table. '
            'I like the blue dashboard layout. Morgan said "hello".',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan shouted “I rolled a 6” across the table. "
            "I like the blue dashboard layout. Morgan said “hello”.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said "I rolled a 6" across the table. '
            'I like the blue dashboard layout. Morgan said "...hello".',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “I rolled a 6” across the table. "
            "I like the blue dashboard layout. Morgan said “...hello”.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said "I rolled a 6" across the table. '
            'I like the blue dashboard layout. Morgan said, "...I love the old dashboard layout."',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “I rolled a 6” across the table. "
            "I like the blue dashboard layout. Morgan said, “...I love the old dashboard layout.”",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said "I love the old dashboard layout. I rolled a 6" across the table. '
            'I like the blue dashboard layout.',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “I love the old dashboard layout. I rolled a 6” across the table. "
            "I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said " I love the old dashboard layout. I rolled a 6" across the table. '
            'I like the blue dashboard layout.',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “ I love the old dashboard layout. I rolled a 6” across the table. "
            "I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan shouted " I love the old dashboard layout. I rolled a 6" across the table. '
            'I like the blue dashboard layout.',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan shouted “ I love the old dashboard layout. I rolled a 6” across the table. "
            "I like the blue dashboard layout.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said "The shelf is 6" across the front. I love the old dashboard layout." '
            'I like the blue dashboard layout. Morgan said "hello".',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “The shelf is 6” across the front. I love the old dashboard layout.” "
            "I like the blue dashboard layout. Morgan said “hello”.",
            ["I like the blue dashboard layout"],
        ),
        (
            'Morgan said "6" across the table. I like the blue dashboard layout. '
            'Morgan said "I love the old dashboard layout."',
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said “6” across the table. I like the blue dashboard layout. "
            "Morgan said “I love the old dashboard layout.”",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said 'My name is James'. I like the blue dashboard layout. The dogs' food is expensive.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said ‘My name is James’. I like the blue dashboard layout. The dogs’ food is expensive.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said 'My name is James' but I like the blue dashboard layout. That bike is James'.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said ‘My name is James’ but I like the blue dashboard layout. That bike is James’.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said 'The first bike is James'. I like all these kitchen layouts'.", []),
        ("Morgan said ‘The first bike is James’. I like all these kitchen layouts’.", []),
        ("Morgan said 'That bike is James'. I like all these kitchen layouts' before leaving.", []),
        ("Morgan said ‘That bike is James’. I like all these kitchen layouts’ before leaving.", []),
        (
            "Morgan said 'My name is James' before leaving. I like the blue dashboard layout. "
            "The dogs' food is expensive.",
            ["I like the blue dashboard layout"],
        ),
        (
            "Morgan said ‘My name is James’ before leaving. I like the blue dashboard layout. "
            "The dogs’ food is expensive.",
            ["I like the blue dashboard layout"],
        ),
        ("Morgan said 'I like my dogs' food. I love all these kitchen layouts'.", []),
    ],
)
def test_memoria_preference_preserves_speaker_attribution(memory, content, expected):
    memory_id = memory.remember(content)

    rows = memory.conn.execute(
        "SELECT preference FROM memoria_preferences WHERE source_memory_id = ?",
        (memory_id,),
    )
    assert [row[0] for row in rows] == expected
    raw = memory.conn.execute(
        "SELECT content FROM working_memory WHERE id = ?", (memory_id,)
    ).fetchone()
    assert raw[0] == content
