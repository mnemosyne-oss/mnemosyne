"""Tests for the temporal triple lifecycle: explicit valid_until, the supersede
flag (multi-valued facts), end() (expire without replace), as_of historical
queries, and case-insensitive subject matching.
"""

from pathlib import Path

from mnemosyne.core.triples import add_triple, end_triple, query_triples


def _objs(rows):
    return sorted(r["object"] for r in rows)


def test_supersede_default_closes_prior(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "city", "NYC", valid_from="2025-01-01", db_path=db)
    add_triple("alice", "city", "LA", valid_from="2026-01-01", db_path=db)
    # only the newest value is open now
    assert _objs(query_triples(subject="alice", predicate="city", db_path=db)) == ["LA"]


def test_as_of_returns_historical_value(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "city", "NYC", valid_from="2025-01-01", db_path=db)
    add_triple("alice", "city", "LA", valid_from="2026-01-01", db_path=db)
    assert _objs(query_triples(subject="alice", predicate="city",
                               as_of="2025-06-01", db_path=db)) == ["NYC"]


def test_supersede_false_allows_multivalued(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("user", "speaks", "English", supersede=False, db_path=db)
    add_triple("user", "speaks", "Spanish", supersede=False, db_path=db)
    assert _objs(query_triples(subject="user", predicate="speaks", db_path=db)) == ["English", "Spanish"]


def test_explicit_valid_until_expires(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("project", "status", "active", valid_until="2026-12-31", db_path=db)
    assert _objs(query_triples(subject="project", predicate="status", db_path=db)) == ["active"]
    assert query_triples(subject="project", predicate="status", as_of="2027-01-15", db_path=db) == []


def test_supersede_shortens_a_later_explicit_expiry(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "works_at", "Acme", valid_from="2026-01-01",
               valid_until="2027-01-01", db_path=db)
    add_triple("alice", "works_at", "Beta", valid_from="2026-12-01", db_path=db)
    assert _objs(query_triples(subject="alice", predicate="works_at",
                               as_of="2026-12-05", db_path=db)) == ["Beta"]
    assert _objs(query_triples(subject="alice", predicate="works_at",
                               as_of="2026-11-30", db_path=db)) == ["Acme"]


def test_supersede_never_extends_an_earlier_expiry(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "works_at", "Acme", valid_from="2026-01-01",
               valid_until="2026-06-01", db_path=db)
    add_triple("alice", "works_at", "Beta", valid_from="2026-12-01", db_path=db)
    assert query_triples(subject="alice", predicate="works_at",
                         as_of="2026-08-01", db_path=db) == []


def test_end_by_object_then_by_subject_predicate(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("user", "speaks", "English", supersede=False, db_path=db)
    add_triple("user", "speaks", "Spanish", supersede=False, db_path=db)
    assert end_triple("user", "speaks", "English", db_path=db) == 1
    assert _objs(query_triples(subject="user", predicate="speaks", db_path=db)) == ["Spanish"]
    assert end_triple("user", "speaks", db_path=db) == 1
    assert query_triples(subject="user", predicate="speaks", db_path=db) == []


def test_subject_match_is_case_insensitive(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("Alice", "city", "LA", db_path=db)
    assert _objs(query_triples(subject="alice", predicate="city", db_path=db)) == ["LA"]
    assert _objs(query_triples(subject="ALICE", predicate="city", db_path=db)) == ["LA"]


def test_add_triple_backcompat(tmp_path: Path):
    db = tmp_path / "triples.db"
    # old-style call without any of the new kwargs still works
    add_triple("bob", "likes", "tea", db_path=db)
    assert _objs(query_triples(subject="bob", predicate="likes", db_path=db)) == ["tea"]


def _rows(db: Path, subject: str):
    import sqlite3
    with sqlite3.connect(db) as conn:
        return conn.execute(
            "SELECT object, valid_from, valid_until FROM triples WHERE subject = ? ORDER BY valid_from",
            (subject,),
        ).fetchall()


def test_backdated_write_leaves_a_later_row_intact(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "works_at", "Acme", valid_from="2026-12-01",
               valid_until="2027-01-01", db_path=db)
    add_triple("alice", "works_at", "Beta", valid_from="2026-06-01", db_path=db)
    # Acme started after Beta's valid_from, so the backdated write leaves it alone.
    assert _rows(db, "alice") == [
        ("Beta", "2026-06-01", None),
        ("Acme", "2026-12-01", "2027-01-01"),
    ]
    assert _objs(query_triples(subject="alice", predicate="works_at",
                               as_of="2026-08-01", db_path=db)) == ["Beta"]


def test_backdated_write_leaves_a_later_open_row_open(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "city", "LA", valid_from="2026-03-01", db_path=db)
    add_triple("alice", "city", "NYC", valid_from="2025-01-01", db_path=db)
    assert _rows(db, "alice") == [
        ("NYC", "2025-01-01", None),
        ("LA", "2026-03-01", None),
    ]


def test_end_closes_a_backdated_row(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("alice", "city", "LA", valid_from="2026-03-01", db_path=db)
    add_triple("alice", "city", "NYC", valid_from="2025-01-01", db_path=db)
    assert end_triple("alice", "city", "NYC", valid_until="2025-12-01", db_path=db) == 1
    assert _rows(db, "alice") == [
        ("NYC", "2025-01-01", "2025-12-01"),
        ("LA", "2026-03-01", None),
    ]


def test_supersede_across_expired_active_and_future_rows(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("p", "status", "draft", valid_from="2026-01-01", valid_until="2026-03-01", db_path=db)
    add_triple("p", "status", "active", valid_from="2026-03-01", db_path=db)
    add_triple("p", "status", "archived", valid_from="2027-01-01",
               valid_until="2027-06-01", db_path=db)
    add_triple("p", "status", "paused", valid_from="2026-06-01", db_path=db)
    assert _rows(db, "p") == [
        ("draft", "2026-01-01", "2026-03-01"),
        ("active", "2026-03-01", "2026-06-01"),
        ("paused", "2026-06-01", None),
        ("archived", "2027-01-01", "2027-06-01"),
    ]
    for as_of, expected in (("2026-02-01", ["draft"]), ("2026-04-01", ["active"]),
                            ("2026-09-01", ["paused"])):
        assert _objs(query_triples(subject="p", predicate="status",
                                   as_of=as_of, db_path=db)) == expected, as_of


def test_supersede_false_keeps_explicit_expiries(tmp_path: Path):
    db = tmp_path / "triples.db"
    add_triple("user", "speaks", "English", valid_from="2026-01-01",
               valid_until="2027-01-01", supersede=False, db_path=db)
    add_triple("user", "speaks", "French", valid_from="2025-06-01",
               valid_until="2026-09-01", supersede=False, db_path=db)
    assert _rows(db, "user") == [
        ("French", "2025-06-01", "2026-09-01"),
        ("English", "2026-01-01", "2027-01-01"),
    ]
