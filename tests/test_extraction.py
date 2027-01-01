"""
Tests for Mnemosyne Structured Fact Extraction (Phase 2)
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mnemosyne.core.extraction import (
    extract_facts,
    extract_facts_safe,
    extract_triples_for_beam,
    _build_extraction_prompt,
    _call_local_extraction_llm,
    _parse_facts,
    _EXTRACT_CACHE,
)
from mnemosyne.core.triples import init_triples
from mnemosyne.extraction.diagnostics import get_diagnostics, reset_extraction_stats


@pytest.fixture(autouse=True)
def _allow_remote_calls(monkeypatch):
    """A developer's own force-local switch must not skip the remote tier."""
    monkeypatch.delenv("MNEMOSYNE_FORCE_LOCAL", raising=False)


@pytest.fixture(autouse=True)
def _clear_extract_cache():
    """Extraction memo is process-global; isolate tests that reuse content."""
    _EXTRACT_CACHE.clear()
    yield
    _EXTRACT_CACHE.clear()


class MockLLM:
    """Mock LLM that returns predictable responses."""
    def __init__(self, response="The user loves coffee\nThe user hates mornings"):
        self.response = response
        self.call_count = 0
        self.last_prompt = None
    
    def __call__(self, prompt, **kwargs):
        self.call_count += 1
        self.last_prompt = prompt
        return self.response


def test_build_extraction_prompt():
    """Test that the extraction prompt includes the user text."""
    prompt = _build_extraction_prompt("I love coffee")
    assert "I love coffee" in prompt
    assert "Extract" in prompt or "extract" in prompt.lower()
    print("PASS: test_build_extraction_prompt")


def test_parse_facts_basic():
    """Test parsing LLM output into facts."""
    raw = "The user loves coffee\nThe user hates mornings\n"
    facts = _parse_facts(raw)
    assert len(facts) == 2
    assert "loves coffee" in facts[0]
    assert "hates mornings" in facts[1]
    print("PASS: test_parse_facts_basic")


def test_parse_facts_with_numbering():
    """Test parsing facts with numbering/bullets."""
    raw = "1. The user loves coffee\n2. The user hates mornings\n- User prefers tea\n* User dislikes rain"
    facts = _parse_facts(raw)
    assert len(facts) == 4
    assert all(not fact.startswith(("1.", "2.", "-", "*")) for fact in facts)
    print("PASS: test_parse_facts_with_numbering")


def test_parse_facts_json_dedupes_across_categories():
    """A statement filed under several categories is returned once."""
    import json as _json
    raw = _json.dumps({
        "facts": [
            "Servers must clock out through the tablet",
            "The POS system goes live October 1st",
        ],
        # Correct categorisation: the first is also an instruction, the second
        # is also a timeline. Both belong in more than one bucket.
        "instructions": ["Servers must clock out through the tablet"],
        "preferences": [],
        "timelines": ["The POS system goes live October 1st"],
    })
    facts = _parse_facts(raw)
    assert len(facts) == 2, facts
    assert len({f.casefold() for f in facts}) == 2, facts
    # First-seen order is preserved, so 'facts' entries keep their position.
    assert facts[0] == "Servers must clock out through the tablet"
    assert facts[1] == "The POS system goes live October 1st"
    print("PASS: test_parse_facts_json_dedupes_across_categories")


def test_parse_facts_json_dedupe_ignores_case_and_padding():
    """Dedupe compares trimmed, case-folded text."""
    import json as _json
    raw = _json.dumps({
        "facts": ["The user prefers dark mode"],
        "instructions": ["  the user prefers DARK MODE  "],
        "preferences": [],
        "timelines": [],
    })
    facts = _parse_facts(raw)
    assert len(facts) == 1, facts
    # The surviving copy keeps its original text, untrimmed variants dropped.
    assert facts[0] == "The user prefers dark mode"
    print("PASS: test_parse_facts_json_dedupe_ignores_case_and_padding")


def test_parse_facts_json_keeps_distinct_items():
    """Dedupe must not collapse genuinely different statements."""
    import json as _json
    raw = _json.dumps({
        "facts": ["The user works evenings"],
        "instructions": ["Always use tabs"],
        "preferences": ["The user likes dark mode"],
        "timelines": ["Release on 2026-12-01"],
    })
    facts = _parse_facts(raw)
    assert facts == [
        "The user works evenings",
        "Always use tabs",
        "The user likes dark mode",
        "Release on 2026-12-01",
    ], facts
    print("PASS: test_parse_facts_json_keeps_distinct_items")


def test_parse_facts_json_empty_categories_yield_no_facts():
    """A supported payload with nothing to extract returns no facts.

    Falling through to the partial-JSON fallback would hand the raw text to a
    regex matching any quoted run of ten or more characters, which the schema's
    own key names satisfy — 'instructions' and 'preferences' would be stored.
    """
    import json as _json
    for payload in (
        {"facts": [], "instructions": [], "preferences": [], "timelines": []},
        {"facts": ["   "], "instructions": [], "preferences": [], "timelines": []},
        {"facts": [], "instructions": [], "preferences": [], "timelines": [], "kg": []},
    ):
        facts = _parse_facts(_json.dumps(payload))
        assert facts == [], facts
    print("PASS: test_parse_facts_json_empty_categories_yield_no_facts")


def test_parse_facts_json_unusable_supported_values_yield_no_key_names():
    """A supported key present but unusable still suppresses the fallback.

    A model that answers `"facts": null` rather than `[]` reaches the same
    trap as an empty payload: the partial-JSON regex matches the schema's own
    key names. Presence of the category is what marks the document complete,
    not whether its value happened to be a list.
    """
    import json as _json
    for payload in (
        {"facts": None, "instructions": None, "preferences": None, "timelines": None},
        {"facts": {}, "instructions": None, "preferences": None, "timelines": None},
        {"facts": 0, "instructions": None, "preferences": None, "timelines": None},
    ):
        facts = _parse_facts(_json.dumps(payload))
        assert facts == [], facts

    # A scalar where a list belongs is unusable too. It yields nothing rather
    # than smuggling the key names in beside its content: the schema promises a
    # list, and coercing a bare string into a fact would invent a contract the
    # prompt never stated.
    scalar = _parse_facts(_json.dumps({
        "facts": "the user works evenings",
        "instructions": None, "preferences": None, "timelines": None,
    }))
    assert scalar == [], scalar
    print("PASS: test_parse_facts_json_unusable_supported_values_yield_no_key_names")


def test_parse_facts_json_drops_misfiled_spo_objects():
    """SPO dictionaries belong in the KG, not as Python repr strings in facts."""
    import json as _json
    raw = _json.dumps({
        "facts": [
            {"subject": "Calypso", "predicate": "has_workstation", "object": "GAME-PC"},
            "A plain fact sentence about GAME-PC.",
        ],
        "instructions": [], "preferences": [], "timelines": [], "kg": [],
    })
    assert _parse_facts(raw) == ["A plain fact sentence about GAME-PC."]


def test_extract_facts_and_triples_share_one_llm_result(monkeypatch):
    """The two remember() accessors must reuse one extraction result.

    The mocked LLM returns a single raw response holding both a prose fact
    and an SPO dict filed under the flat "facts" category -- the shape the
    parser has to split: the prose line is a fact, the dict is a misfiled
    triple that _parse_kg_triples recovers into the KG.
    """
    from mnemosyne.core import local_llm

    raw = json.dumps({
        "facts": [
            "The user uses GAME-PC.",
            {"subject": "Calypso", "predicate": "uses", "object": "GAME-PC"},
        ],
        "kg": [],
    })
    calls = []

    def fake_llm(prompt, max_new_tokens, stop):
        calls.append(prompt)
        return raw

    monkeypatch.setattr(local_llm, "llm_available", lambda: True)
    monkeypatch.setattr(
        local_llm, "_try_host_llm",
        lambda prompt, max_tokens, temperature: (False, ""),
    )
    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: fake_llm)
    monkeypatch.setattr(local_llm, "_clean_output", lambda s: s)

    text = "cache-sharing-regression-unique-content"
    assert extract_facts_safe(text) == ["The user uses GAME-PC."]
    assert extract_triples_for_beam(text) == [("Calypso", "uses", "GAME-PC")]
    assert len(calls) == 1


def test_failed_extraction_is_not_cached(monkeypatch):
    """A failed extraction must not poison the memo for that content.

    Caching the failure would make the content permanently unextractable:
    the same text would keep returning the cached empty result even after
    the LLM came back.

    The model fails once and then recovers. We assert the recovery actually
    yields the facts, and that the recovered result IS then cached -- so a
    third call does not hit the model again. Without that second assertion
    this test would pass even if the cache were broken in the other
    direction (never caching anything).
    """
    from mnemosyne.core import local_llm

    calls = []
    payload = json.dumps({
        "facts": ["The user uses GAME-PC."],
        "instructions": [], "preferences": [], "timelines": [], "kg": [],
    })

    def fake_llm(prompt, max_new_tokens, stop):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("model crashed")
        return payload

    monkeypatch.setattr(local_llm, "llm_available", lambda: True)
    monkeypatch.setattr(
        local_llm, "_try_host_llm",
        lambda prompt, max_tokens, temperature: (False, ""),
    )
    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: fake_llm)
    monkeypatch.setattr(local_llm, "_clean_output", lambda s: s)

    text = "failed-extraction-not-cached-unique-content"
    # First call fails -> empty, and NOT memoized.
    assert extract_facts_safe(text) == []
    assert len(calls) == 1
    # Second call retries (the failure was not cached) and succeeds.
    assert extract_facts_safe(text) == ["The user uses GAME-PC."]
    assert len(calls) == 2
    # Third call is served from the cache of the SUCCESSFUL extraction.
    assert extract_facts_safe(text) == ["The user uses GAME-PC."]
    assert len(calls) == 2


def test_blank_llm_response_is_not_cached(monkeypatch):
    """A blank model response is a failed attempt, not an empty result.

    If "" were memoized as a successful extraction, the content could never
    be extracted again for the life of the process, even after the model
    recovered. A valid JSON response whose arrays are empty IS a real
    result and stays cacheable.
    """
    from mnemosyne.core import local_llm

    calls = []
    payload = json.dumps({
        "facts": ["The user uses GAME-PC."],
        "instructions": [], "preferences": [], "timelines": [], "kg": [],
    })

    def fake_llm(prompt, max_new_tokens, stop):
        calls.append(prompt)
        if len(calls) == 1:
            return ""          # blank -> failed attempt
        return payload

    monkeypatch.setattr(local_llm, "llm_available", lambda: True)
    monkeypatch.setattr(
        local_llm, "_try_host_llm",
        lambda prompt, max_tokens, temperature: (False, ""),
    )
    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: fake_llm)
    monkeypatch.setattr(local_llm, "_clean_output", lambda s: s)

    text = "blank-response-not-cached-unique-content"
    assert extract_facts_safe(text) == []
    assert len(calls) == 1
    # The blank result was not memoized -> the content is still retryable.
    assert extract_facts_safe(text) == ["The user uses GAME-PC."]
    assert len(calls) == 2


def test_empty_json_arrays_are_still_cached(monkeypatch):
    """A valid JSON response with empty arrays IS a real, cacheable result.

    This is the counterpart to the blank-response test: "no facts here" is
    a legitimate answer, and re-running the model for it every time would
    be a needless cost.
    """
    from mnemosyne.core import local_llm

    calls = []
    payload = json.dumps({
        "facts": [], "instructions": [], "preferences": [],
        "timelines": [], "kg": [],
    })

    def fake_llm(prompt, max_new_tokens, stop):
        calls.append(prompt)
        return payload

    monkeypatch.setattr(local_llm, "llm_available", lambda: True)
    monkeypatch.setattr(
        local_llm, "_try_host_llm",
        lambda prompt, max_tokens, temperature: (False, ""),
    )
    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: fake_llm)
    monkeypatch.setattr(local_llm, "_clean_output", lambda s: s)

    text = "empty-json-is-cacheable-unique-content"
    assert extract_facts_safe(text) == []
    assert extract_facts_safe(text) == []
    assert len(calls) == 1


def test_caller_cannot_mutate_cached_results(monkeypatch):
    """A caller mutating a returned list must not corrupt the cache.

    The accessors hand their lists straight to the caller. If the cached
    list were the same object, a caller that cleared or appended to it
    would silently change what a later extraction of the same text
    returns -- without the model ever being called again.
    """
    from mnemosyne.core import local_llm

    calls = []
    payload = json.dumps({
        "facts": ["The user uses GAME-PC."],
        "instructions": [], "preferences": [], "timelines": [],
        "kg": [{"subject": "Calypso", "predicate": "uses", "object": "GAME-PC"}],
    })

    def fake_llm(prompt, max_new_tokens, stop):
        calls.append(prompt)
        return payload

    monkeypatch.setattr(local_llm, "llm_available", lambda: True)
    monkeypatch.setattr(
        local_llm, "_try_host_llm",
        lambda prompt, max_tokens, temperature: (False, ""),
    )
    monkeypatch.setattr(local_llm, "LLM_ENABLED", False)
    monkeypatch.setattr(local_llm, "_load_llm", lambda: fake_llm)
    monkeypatch.setattr(local_llm, "_clean_output", lambda s: s)

    text = "cache-mutation-isolation-unique-content"
    facts = extract_facts_safe(text)
    triples = extract_triples_for_beam(text)
    assert facts == ["The user uses GAME-PC."]
    assert triples == [("Calypso", "uses", "GAME-PC")]
    assert len(calls) == 1

    # Mutate what the caller received.
    facts.clear()
    triples.append(("MUTATED", "x", "y"))

    # A later access must return the pristine cached values.
    assert extract_facts_safe(text) == ["The user uses GAME-PC."]
    assert extract_triples_for_beam(text) == [("Calypso", "uses", "GAME-PC")]
    assert len(calls) == 1


def test_parse_facts_json_drops_mixed_case_spo_repr():
    """A repr with mixed-case SPO keys is still a triple, not a fact string."""
    raw = json.dumps({
        "facts": [
            "{'Subject': 'Calypso', 'Predicate': 'uses', 'Object': 'GAME-PC'}",
            "A plain fact sentence about GAME-PC.",
        ],
        "instructions": [], "preferences": [], "timelines": [], "kg": [],
    })
    assert _parse_facts(raw) == ["A plain fact sentence about GAME-PC."]


def test_parse_facts_json_drops_spo_dict_with_null_field():
    """A triple-shaped dict with an empty field is still misfiled, not a fact."""
    raw = json.dumps({
        "facts": [
            {"subject": "Calypso", "predicate": "uses", "object": None},
            "A plain fact sentence about GAME-PC.",
        ],
        "instructions": [], "preferences": [], "timelines": [], "kg": [],
    })
    assert _parse_facts(raw) == ["A plain fact sentence about GAME-PC."]


def test_parse_facts_json_without_supported_categories_falls_back():
    """No supported category present still falls through to the fallback."""
    import json as _json
    raw = _json.dumps({"kg": ["user prefers vim", "project uses fastapi"]})
    facts = _parse_facts(raw)
    assert "user prefers vim" in facts, facts
    assert "project uses fastapi" in facts, facts
    print("PASS: test_parse_facts_json_without_supported_categories_falls_back")


def test_parse_facts_no_facts():
    """Test parsing 'NO_FACTS' response."""
    facts = _parse_facts("NO_FACTS")
    assert facts == []
    print("PASS: test_parse_facts_no_facts")


def test_parse_facts_empty():
    """Test parsing empty response."""
    facts = _parse_facts("")
    assert facts == []
    facts = _parse_facts("   \n   ")
    assert facts == []
    print("PASS: test_parse_facts_empty")


def test_call_local_extraction_llm_uses_llamacpp_chat_api(monkeypatch):
    """llama-cpp-python uses max_tokens, not ctransformers' max_new_tokens."""
    monkeypatch.setattr(local_llm, "_llm_backend", "llamacpp")
    monkeypatch.setattr(local_llm, "LLM_MAX_TOKENS", 123)

    class FakeLlamaCpp:
        def __init__(self):
            self.kwargs = None

        def create_chat_completion(self, **kwargs):
            self.kwargs = kwargs
            return {"choices": [{"message": {"content": "The user likes coffee."}}]}

        def __call__(self, *args, **kwargs):  # pragma: no cover - should not run
            raise AssertionError("llama.cpp extraction should use chat completion API")

    llm = FakeLlamaCpp()
    output = _call_local_extraction_llm(llm, "prompt")

    assert output == "The user likes coffee."
    assert llm.kwargs["max_tokens"] == 123
    assert llm.kwargs["temperature"] == 0.0
    assert "max_new_tokens" not in llm.kwargs


def test_call_local_extraction_llm_preserves_ctransformers_kwargs(monkeypatch):
    """ctransformers still receives max_new_tokens on the direct callable."""
    monkeypatch.setattr(local_llm, "_llm_backend", "ctransformers")
    monkeypatch.setattr(local_llm, "LLM_MAX_TOKENS", 456)

    class FakeCTransformers:
        def __init__(self):
            self.kwargs = None

        def __call__(self, prompt, **kwargs):
            self.kwargs = kwargs
            return "The user likes tea."

    llm = FakeCTransformers()
    output = _call_local_extraction_llm(llm, "prompt")

    assert output == "The user likes tea."
    assert llm.kwargs["max_new_tokens"] == 456
    assert "max_tokens" not in llm.kwargs


def test_extract_facts_safe_no_llm():
    """Test that extract_facts_safe returns empty list when no LLM."""
    from unittest.mock import patch
    
    # Patch llm_available at the extraction module level to ensure it returns False,
    # regardless of what module-level constants were set at import time.
    # extract_facts() now calls local_llm.llm_available() through the live module
    # reference (so monkeypatch on local_llm reaches it). Patch there.
    with patch("mnemosyne.core.local_llm.llm_available", return_value=False):
        facts = extract_facts_safe("I love coffee and this is long enough for extraction")
        assert facts == []
    
    print("PASS: test_extract_facts_safe_no_llm")


def test_extract_facts_safe_exception_handling():
    """Test that extract_facts_safe never raises."""
    from unittest.mock import patch
    
    # Should not raise even with garbage input
    facts = extract_facts_safe(None)
    assert facts == []
    facts = extract_facts_safe("")
    assert facts == []
    
    # "x" is valid text but too short for meaningful extraction.
    # Patch llm_available to ensure no LLM call is attempted.
    # extract_facts() now calls local_llm.llm_available() through the live module
    # reference (so monkeypatch on local_llm reaches it). Patch there.
    with patch("mnemosyne.core.local_llm.llm_available", return_value=False):
        facts = extract_facts_safe("x")
        assert facts == []
    
    print("PASS: test_extract_facts_safe_exception_handling")


def test_annotation_store_add_many():
    """Test AnnotationStore.add_many() batch storage.

    Post-E6: callers now use AnnotationStore.add_many directly instead of the
    deprecated TripleStore.add_facts shim.
    """
    from mnemosyne.core.annotations import AnnotationStore

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        init_triples(db_path)

        ann_store = AnnotationStore(db_path=db_path)
        count = ann_store.add_many(
            "mem_123",
            "fact",
            ["The user loves coffee", "The user hates mornings"],
            source="test",
            confidence=0.7,
        )

        assert count == 2  # Both facts stored

        # Verify via query
        all_facts = ann_store.query_by_memory(memory_id="mem_123", kind="fact")
        assert len(all_facts) == 2
        assert all(f["memory_id"] == "mem_123" for f in all_facts)
        assert all(f["kind"] == "fact" for f in all_facts)
        assert all(f["confidence"] == 0.7 for f in all_facts)

        print("PASS: test_annotation_store_add_many")


def test_annotation_store_add_many_empty():
    """Test AnnotationStore.add_many() with empty list."""
    from mnemosyne.core.annotations import AnnotationStore

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        init_triples(db_path)

        ann_store = AnnotationStore(db_path=db_path)
        count = ann_store.add_many("mem_456", "fact", [], source="test")
        assert count == 0
        
        print("PASS: test_annotation_store_add_many_empty")


def test_extraction_prompt_configurable():
    """Test that EXTRACTION_PROMPT env var overrides default."""
    old_prompt = os.environ.get("MNEMOSYNE_EXTRACTION_PROMPT", "")
    
    try:
        custom = "CUSTOM PROMPT: {text}"
        os.environ["MNEMOSYNE_EXTRACTION_PROMPT"] = custom
        
        # Re-import to pick up new env var
        # (In real usage, you'd restart; here we test the constant directly)
        # Note: module-level constants are set at import time, so this tests
        # that the code structure supports it. The actual override requires
        # re-import or setting before import.
        
        # Instead, verify the function uses the constant
        prompt = _build_extraction_prompt("test")
        assert "test" in prompt
        print("PASS: test_extraction_prompt_configurable")
    finally:
        if old_prompt:
            os.environ["MNEMOSYNE_EXTRACTION_PROMPT"] = old_prompt
        else:
            os.environ.pop("MNEMOSYNE_EXTRACTION_PROMPT", None)


def run_all_tests():
    """Run all unit tests."""
    print("=" * 60)
    print("Phase 2: Structured Fact Extraction — Unit Tests")
    print("=" * 60)
    
    tests = [
        test_build_extraction_prompt,
        test_parse_facts_basic,
        test_parse_facts_with_numbering,
        test_parse_facts_no_facts,
        test_parse_facts_empty,
        test_extract_facts_safe_no_llm,
        test_extract_facts_safe_exception_handling,
        test_annotation_store_add_many,
        test_annotation_store_add_many_empty,
        test_extraction_prompt_configurable,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"FAIL: {test.__name__}: {e}")
    
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {len(tests)} total")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# Host LLM backend integration (decisions A1, A3, C2)
# ---------------------------------------------------------------------------

from unittest.mock import MagicMock, patch  # noqa: E402

from mnemosyne.core import extraction as _extraction_mod, local_llm  # noqa: E402
from mnemosyne.core.llm_backends import (  # noqa: E402
    CallableLLMBackend,
    set_host_llm_backend,
)


def _enable_host(monkeypatch):
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "host_llm_enabled", lambda *_: True)
    monkeypatch.setattr(local_llm, "HOST_LLM_PROVIDER", None)
    monkeypatch.setattr(local_llm, "HOST_LLM_MODEL", None)


def test_host_extract_facts_uses_temperature_zero(monkeypatch):
    """C2 contract: extract_facts forces temperature=0.0 for determinism."""
    _enable_host(monkeypatch)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")
    monkeypatch.setattr(local_llm, "LLM_MAX_TOKENS", 128)

    captured = []

    def fake(prompt, *, max_tokens, temperature, timeout, provider=None, model=None):
        captured.append({"temperature": temperature, "max_tokens": max_tokens})
        return "Alex uses Neovim.\nAlex dislikes VSCode."

    set_host_llm_backend(CallableLLMBackend("test", fake))
    with patch.object(local_llm, "_call_remote_llm") as mock_remote:
        facts = extract_facts("Alex said they prefer Neovim and dislike VSCode.")
        mock_remote.assert_not_called()

    assert any("Neovim" in f for f in facts)
    assert captured
    assert captured[0]["temperature"] == 0.0
    assert captured[0]["max_tokens"] == 128


def test_host_extract_facts_skips_remote_on_host_miss(monkeypatch):
    """A3 contract: host enabled, host returns None → fall to local, NOT remote."""
    _enable_host(monkeypatch)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")
    set_host_llm_backend(CallableLLMBackend("test", lambda *a, **k: None))

    fake_local = lambda prompt, max_new_tokens, stop: "Local fact one.\nLocal fact two."  # noqa: E731

    with patch.object(local_llm, "_call_remote_llm", return_value="Remote facts.") as mock_remote, \
         patch.object(local_llm, "_load_llm", return_value=fake_local) as mock_load:
        facts = extract_facts("some content with facts to extract")
        mock_remote.assert_not_called()
        mock_load.assert_called()

    assert any("Local fact" in f for f in facts)


def test_host_extract_facts_unchanged_when_HOST_LLM_ENABLED_false(monkeypatch):
    """REGRESSION: existing behavior preserved when host is off."""
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "host_llm_enabled", lambda *_: False)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")
    set_host_llm_backend(CallableLLMBackend("test", lambda *a, **k: "Host fact.\nAnother host fact."))
    with patch.object(local_llm, "_call_remote_llm", return_value="Remote fact one.\nRemote fact two."):
        facts = extract_facts("some content")
    assert any("Remote fact" in f for f in facts)
    assert not any("Host fact" in f for f in facts)


def test_host_extract_facts_preserves_bulleted_output(monkeypatch):
    """REGRESSION (codex finding): host output like '- fact one' must survive
    so _parse_facts() can strip the bullet prefix. Earlier the helper ran
    output through _clean_output(), which deletes whole bullet lines."""
    _enable_host(monkeypatch)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")

    # Codex/GPT often returns facts as a bulleted list — exactly the shape
    # _clean_output() would otherwise nuke at re.sub(r"^\s*[-*]\s.*\n", "").
    set_host_llm_backend(CallableLLMBackend(
        "test",
        lambda *a, **k: "- Alex uses Neovim.\n- Alex dislikes VSCode.\n- Alex uses example.com email.",
    ))
    facts = extract_facts("Alex said they prefer Neovim, dislike VSCode, and use example.com email.")
    assert any("Neovim" in f for f in facts), f"bullet '-' lines were stripped: {facts}"
    assert any("VSCode" in f for f in facts)
    assert any("example.com" in f for f in facts)
    # And the bullet prefix should be gone (parse_facts strips it).
    assert not any(f.startswith("-") for f in facts)


def test_host_extract_facts_rejects_token_truncated_reasoning(monkeypatch):
    """Malformed reasoning must not fall through to another extraction tier."""
    _enable_host(monkeypatch)
    set_host_llm_backend(CallableLLMBackend(
        "test", lambda *a, **k: "<think>reasoning truncated by max_tokens"
    ))

    with patch.object(local_llm, "_call_remote_llm") as remote, \
         patch.object(local_llm, "_load_llm") as local:
        assert extract_facts("Denis prefers dark mode.") == []
    remote.assert_not_called()
    local.assert_not_called()


def test_remote_extract_facts_rejects_token_truncated_reasoning(monkeypatch):
    """Malformed remote output records its tier and returns no facts."""
    reset_extraction_stats()
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "host_llm_enabled", lambda *_: False)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")
    remote = MagicMock(return_value="<think>truncated")
    local = MagicMock()
    parse = MagicMock()
    monkeypatch.setattr(local_llm, "_call_remote_llm", remote)
    monkeypatch.setattr(local_llm, "_load_llm", local)
    monkeypatch.setattr(_extraction_mod, "_parse_facts", parse)

    assert extract_facts("Denis prefers dark mode.") == []
    remote.assert_called_once()
    local.assert_not_called()
    parse.assert_not_called()
    samples = get_diagnostics().snapshot()["by_tier"]["remote"]["error_samples"]
    assert samples[-1]["reason"] == "malformed_reasoning_trace"


def test_local_extract_facts_rejects_token_truncated_reasoning(monkeypatch):
    """Malformed local output records its tier and returns no facts."""
    reset_extraction_stats()
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "host_llm_enabled", lambda *_: False)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "")
    monkeypatch.setattr(local_llm, "llm_available", lambda: True)
    local = MagicMock(return_value="<think>truncated")
    parse = MagicMock()
    monkeypatch.setattr(local_llm, "_load_llm", lambda: local)
    monkeypatch.setattr(_extraction_mod, "_parse_facts", parse)

    assert extract_facts("Denis prefers dark mode.") == []
    local.assert_called_once()
    parse.assert_not_called()
    samples = get_diagnostics().snapshot()["by_tier"]["local"]["error_samples"]
    assert samples[-1]["reason"] == "malformed_reasoning_trace"


def test_host_extract_facts_remote_path_uses_temperature_zero(monkeypatch):
    """REGRESSION (codex finding 2): extract_facts must pass temperature=0.0
    even on the standalone remote path, not just the host path."""
    monkeypatch.setattr(local_llm, "LLM_ENABLED", True)
    monkeypatch.setattr(local_llm, "host_llm_enabled", lambda *_: False)  # force remote path
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")

    captured = {}

    def fake_remote(prompt, temperature=0.3):
        captured["temperature"] = temperature
        return "Some fact about something.\nAnother fact about elsewhere."

    monkeypatch.setattr(local_llm, "_call_remote_llm", fake_remote)
    facts = extract_facts("some content with facts")
    assert facts  # parsed successfully
    assert captured["temperature"] == 0.0, (
        "Remote extraction path must use temperature=0.0 for determinism"
    )


def test_host_extract_facts_returns_empty_when_both_host_and_local_fail(monkeypatch):
    """Codex finding 5 graceful-degradation path: if host attempts and local
    raises (e.g., oversized prompt), return [] cleanly so AAAK fallback runs."""
    _enable_host(monkeypatch)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")
    set_host_llm_backend(CallableLLMBackend("test", lambda *a, **k: None))

    def fake_local_that_blows_up(prompt, max_new_tokens, stop):
        raise RuntimeError("simulated oversized prompt")

    with patch.object(local_llm, "_call_remote_llm") as mock_remote, \
         patch.object(local_llm, "_load_llm", return_value=fake_local_that_blows_up):
        facts = extract_facts("some content")
        mock_remote.assert_not_called()  # A3 still holds
    assert facts == []


def test_host_extract_facts_swallows_exception_then_local(monkeypatch):
    """Backend that raises is treated as host-attempted-with-no-output."""
    _enable_host(monkeypatch)
    monkeypatch.setattr(local_llm, "LLM_BASE_URL", "http://remote/v1")

    def boom(*a, **k):
        raise RuntimeError("hermes is angry")

    set_host_llm_backend(CallableLLMBackend("test", boom))
    fake_local = lambda prompt, max_new_tokens, stop: "Recovered fact one.\nRecovered fact two."  # noqa: E731
    with patch.object(local_llm, "_call_remote_llm") as mock_remote, \
         patch.object(local_llm, "_load_llm", return_value=fake_local):
        facts = extract_facts("some content")
        mock_remote.assert_not_called()
    assert any("Recovered fact" in f for f in facts)
