"""Regressions for #1320: deterministic compactness tie-break for canonical ranking.

Covers equal-evidence canonical ties across both ``_canonical_prefetch_rows`` and
``_canonical_recall_rows``:
- Long equal-evidence cards do not displace a compact fact under ``limit=3``.
- Category and name permutations (``aaa`` / ``zzz``) do not alter the tie winner.
- Shorter-irrelevant-card counterexample documents the deliberate compactness
  policy (length is a compactness tie-break, not a claim of semantic relevance).
- Longer-correct-answer control proves stronger lexical evidence still outranks
  a shorter card.
- Equal-length ties resolve deterministically by ``content`` regardless of
  store supply order or ``(category, name)`` ordering.
- Prefetch priority continues to dominate compactness on equal scores.
"""

from __future__ import annotations

import pytest

from mnemosyne.core.canonical import CanonicalStore
from mnemosyne_hermes import (
    _canonical_prefetch_rows,
    _canonical_rank_key,
    _canonical_recall_rows,
)

QUERY = "Where does Alex live"
FILLER = (
    "The synthetic service map records cluster node roles, routing weights, "
    "and platform ownership for each tier of the deployment. "
)
RESIDENCE_BODY = (
    "Alex will live in Springfield. The residence card records the primary "
    "home address, the planned move date, and the household members."
)
SHORTER_UNRELATED_BODY = "Alex maintains the live deployment dashboard."


LONG_CARD_DOMAINS = (
    (
        "a-synthetic-service-map",
        "Ingress gateways route regional traffic across edge clusters, canary pools, "
        "envoy listeners, mesh certificates, and backend upstream health probes. ",
    ),
    (
        "b-synthetic-deploy-notes",
        "Release pipelines validate container digests, bluegreen rollouts, terraform "
        "manifests, migration checkpoints, and artifact promotion approvals. ",
    ),
    (
        "c-synthetic-runtime-topology",
        "Scheduler partitions allocate worker shards, queue consumers, replica leases, "
        "checkpoint storage buckets, and observability metric collectors. ",
    ),
)


def _long_card_body(domain_filler: str = FILLER, target_chars: int = 6000) -> str:
    body = (domain_filler * 8).strip()
    body += " Alex appears as the on-call owner in this synthetic example."
    body += " The card notes that the synthetic platform will live behind the edge router."
    while len(body) < target_chars:
        body += " " + domain_filler.strip()
    return body


@pytest.fixture(autouse=True)
def clear_prefetch_configuration(monkeypatch):
    for key in (
        "MNEMOSYNE_PREFETCH_CANONICAL_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_CANONICAL_EXTRA_GENERIC_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_DISTINCTIVE_TOKENS",
        "MNEMOSYNE_PREFETCH_MIN_QUERY_COVERAGE",
        "MNEMOSYNE_PREFETCH_CANONICAL_RARE_TOKEN_MAX_FREQUENCY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def store(tmp_path):
    result = CanonicalStore(db_path=tmp_path / "canonical.db")
    yield result
    result.conn.close()


class _OrderedStubStore:
    def __init__(self, rows):
        self._rows = list(rows)

    def list(self, owner_id, category=None):
        return [dict(row) for row in self._rows if row.get("owner_id") == owner_id]


def _seed_equal_evidence_fixture(store, *, target_category: str = "identity", target_name: str = "residence"):
    for name, domain_filler in LONG_CARD_DOMAINS:
        store.remember("synthetic-owner", "architecture", name, _long_card_body(domain_filler))
    store.remember("synthetic-owner", target_category, target_name, RESIDENCE_BODY)


@pytest.mark.parametrize("helper", [_canonical_prefetch_rows, _canonical_recall_rows])
def test_compact_fact_survives_limit_against_long_equal_evidence_cards(store, helper):
    _seed_equal_evidence_fixture(store)

    all_rows = helper(store, "synthetic-owner", QUERY, limit=100)
    top_three = helper(store, "synthetic-owner", QUERY, limit=3)

    # Candidate admission is unchanged; only tie order changes.
    assert len(all_rows) == 4
    assert len({(r["score"], r["keyword_score"]) for r in all_rows}) == 1
    assert all_rows[0]["canonical_name"] == "residence"
    assert top_three[0]["canonical_name"] == "residence"
    assert "residence" in [r["canonical_name"] for r in top_three]


@pytest.mark.parametrize("helper", [_canonical_prefetch_rows, _canonical_recall_rows])
@pytest.mark.parametrize(
    ("target_category", "target_name"),
    [
        ("aaa", "name-aaa"),
        ("aaa", "name-zzz"),
        ("zzz", "name-aaa"),
        ("zzz", "name-zzz"),
    ],
)
def test_category_and_name_permutations_do_not_displace_compact_equal_evidence_fact(
    store, helper, target_category, target_name
):
    _seed_equal_evidence_fixture(store, target_category=target_category, target_name=target_name)

    top_three = helper(store, "synthetic-owner", QUERY, limit=3)

    assert top_three[0]["canonical_category"] == target_category
    assert top_three[0]["canonical_name"] == target_name


@pytest.mark.parametrize("helper", [_canonical_prefetch_rows, _canonical_recall_rows])
def test_shorter_irrelevant_card_counterexample_documents_compactness_policy(store, helper):
    """Compactness is an explicit tie-break, not a claim that length establishes relevance."""
    store.remember("synthetic-owner", "identity", "residence", RESIDENCE_BODY)
    store.remember("synthetic-owner", "ops", "zzz-dashboard", SHORTER_UNRELATED_BODY)

    rows = helper(store, "synthetic-owner", QUERY, limit=5)

    assert [r["canonical_name"] for r in rows] == ["zzz-dashboard", "residence"]
    assert rows[0]["score"] == rows[1]["score"]
    assert rows[0]["keyword_score"] == rows[1]["keyword_score"]
    assert len(rows[0]["content"]) < len(rows[1]["content"])


@pytest.mark.parametrize("helper", [_canonical_prefetch_rows, _canonical_recall_rows])
def test_longer_correct_answer_with_stronger_evidence_outranks_shorter_card(store, helper):
    """Stronger lexical evidence must always beat compactness."""
    store.remember("synthetic-owner", "ops", "a-short-dashboard", SHORTER_UNRELATED_BODY)
    longer_answer = (
        "Alex will live in Springfield after the relocation. "
        + (FILLER * 4).strip()
        + " The relocation schedule confirms the Springfield residence."
    )
    store.remember("synthetic-owner", "zzz-identity", "z-residence", longer_answer)

    rows = helper(store, "synthetic-owner", "Where does Alex live in Springfield", limit=5)

    assert [r["canonical_name"] for r in rows] == ["z-residence", "a-short-dashboard"]
    assert len(rows[0]["content"]) > len(rows[1]["content"])
    assert rows[0]["score"] > rows[1]["score"]


@pytest.mark.parametrize("helper", [_canonical_prefetch_rows, _canonical_recall_rows])
def test_equal_length_ties_resolve_deterministically_independent_of_store_and_slot_order(helper):
    body_a = "Alex will live in Boston with roommates."
    body_b = "Alex will live in Denver with roommates."
    assert len(body_a) == len(body_b)

    # Give body_a a lexicographically later (category, name) than body_b so
    # any hidden dependency on category/name ordering would flip the winner.
    row_a = {
        "owner_id": "synthetic-owner",
        "category": "zzz",
        "name": "slot-z",
        "body": body_a,
        "valid_from": "2026-01-01",
        "created_at": "2026-01-01",
    }
    row_b = {
        "owner_id": "synthetic-owner",
        "category": "aaa",
        "name": "slot-a",
        "body": body_b,
        "valid_from": "2026-01-01",
        "created_at": "2026-01-01",
    }

    forward = helper(_OrderedStubStore([row_a, row_b]), "synthetic-owner", QUERY, limit=5)
    reversed_order = helper(_OrderedStubStore([row_b, row_a]), "synthetic-owner", QUERY, limit=5)

    assert [r["content"] for r in forward] == [body_a, body_b]
    assert [r["content"] for r in reversed_order] == [body_a, body_b]


def test_canonical_rank_key_orders_evidence_then_compactness_then_content():
    higher = {
        "score": 0.96,
        "keyword_score": 0.80,
        "content": "z" * 500,
        "canonical_category": "z",
        "canonical_name": "z",
        "_prefetch_canonical_priority": True,
    }
    equal_len_first = {
        "score": 0.90,
        "keyword_score": 0.66,
        "content": "a" * 40,
        "canonical_category": "z",
        "canonical_name": "z",
        "_prefetch_canonical_priority": True,
    }
    equal_len_second = {
        "score": 0.90,
        "keyword_score": 0.66,
        "content": "b" * 40,
        "canonical_category": "a",
        "canonical_name": "a",
        "_prefetch_canonical_priority": True,
    }
    longer = {
        "score": 0.90,
        "keyword_score": 0.66,
        "content": "a" * 400,
        "canonical_category": "a",
        "canonical_name": "a",
        "_prefetch_canonical_priority": True,
    }

    for prefetch in (False, True):
        ordered = sorted(
            [longer, equal_len_second, equal_len_first, higher],
            key=lambda row: _canonical_rank_key(row, prefetch=prefetch),
        )
        assert [(r["content"][0], len(r["content"])) for r in ordered] == [
            ("z", 500),
            ("a", 40),
            ("b", 40),
            ("a", 400),
        ]


def test_prefetch_priority_dominates_compactness_on_equal_score():
    """Prefetch priority must still outrank a shorter non-priority row on equal score."""
    long_priority = {
        "score": 0.90,
        "keyword_score": 0.66,
        "content": "x" * 500,
        "canonical_category": "z",
        "canonical_name": "long-priority",
        "_prefetch_canonical_priority": True,
    }
    short_non_priority = {
        "score": 0.90,
        "keyword_score": 0.66,
        "content": "x" * 40,
        "canonical_category": "a",
        "canonical_name": "short-non-priority",
        "_prefetch_canonical_priority": False,
    }

    ordered_prefetch = sorted(
        [short_non_priority, long_priority],
        key=lambda row: _canonical_rank_key(row, prefetch=True),
    )
    assert [r["canonical_name"] for r in ordered_prefetch] == [
        "long-priority",
        "short-non-priority",
    ]

    ordered_recall = sorted(
        [short_non_priority, long_priority],
        key=lambda row: _canonical_rank_key(row, prefetch=False),
    )
    assert [r["canonical_name"] for r in ordered_recall] == [
        "short-non-priority",
        "long-priority",
    ]
