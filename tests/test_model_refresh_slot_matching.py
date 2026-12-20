"""Renamed canonical facts must still pass the sleep supersession gate."""

import pytest

from mnemosyne.core import model_refresh
from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.canonical import CanonicalStore


@pytest.fixture
def card(tmp_path):
    beam = BeamMemory(session_id="aliases", db_path=tmp_path / "mnemo.db")
    store = CanonicalStore(db_path=beam.db_path, conn=beam.conn)

    def propose(name, body, *, strong=False):
        ids = ["wm-a", "wm-b", "wm-c"] if strong else ["wm-a", "wm-b"]
        proposal = {
            "category": "model:user",
            "name": name,
            "body": body,
            "confidence": 0.99 if strong else 0.94,
            "evidence_ids": ids,
            "action": "update",
        }
        metadata = model_refresh.prepare_proposal_metadata(proposal, source_wm_ids=ids)
        pid = beam.remember(
            model_refresh.proposal_to_memory_content(proposal),
            source=model_refresh.PROPOSAL_SOURCE,
            metadata=metadata,
        )
        return model_refresh.maybe_auto_apply_model_refresh_proposal(beam, pid)

    yield store, propose
    beam.conn.close()


def test_renamed_model_refresh_uses_the_existing_live_slot(card):
    store, propose = card
    assert propose("user_name", "necopinus")
    assert not propose("user_name", "different")
    assert not propose("handle", "necopinus", strong=True)
    assert not propose("user_handle", "User handle/name: necopinus.")
    assert not propose("User-Name", "different")
    assert propose("UserName", "revised", strong=True)
    assert propose("handle", "User handle: revised.", strong=True)
    live = store.list("default", "model:user")
    assert [(row["name"], row["body"]) for row in live] == [
        ("user_name", "User handle: revised.")
    ]


def test_short_words_and_unrelated_slots_do_not_block_new_facts(card):
    store, propose = card
    store.remember("default", "model:user", "notifications", "yes")
    store.remember("other", "model:user", "region", "northern hemisphere")
    store.remember("default", "model:workflow", "region", "northern hemisphere")
    store.remember("default", "model:user", "old", "northern hemisphere")
    store.forget("default", "model:user", "old")
    assert propose("replies", "yes")
    assert propose("region_code", "northern hemisphere")


def test_ambiguous_restatement_does_not_replace_an_arbitrary_fact(card):
    store, propose = card
    store.remember("default", "model:user", "home", "north west London")
    store.remember("default", "model:user", "office", "north west Manchester")
    before = store.list("default", "model:user")
    assert not propose("region", "north west", strong=True)
    assert store.list("default", "model:user") == before


def test_normalized_name_takes_precedence_over_body_similarity(card):
    store, propose = card
    store.remember("default", "model:user", "first", "Spanish")
    store.remember("default", "model:user", "ui_language", "English")
    assert propose("UI-Language", "Spanish", strong=True)
    assert store.recall("default", "model:user", "ui_language")["body"] == "Spanish"
