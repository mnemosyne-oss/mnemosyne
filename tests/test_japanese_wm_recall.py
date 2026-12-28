"""Tests for Japanese/CJK working-memory recall scoring and gating (#1401)."""

from datetime import datetime
import json

import numpy as np
import pytest

from mnemosyne.core import beam as beam_module
from mnemosyne.core.beam import (
    BeamMemory,
    _cjk_bigram_relevance,
    _lexical_relevance,
    _prepare_lexical_content,
    _prepare_lexical_query,
    _prepared_lexical_relevance,
    _recall_tokens,
    _wm_cjk_bigram_enabled,
    _wm_full_embedding_cosine,
    _wm_sem_gate,
    _wm_vec_weight,
)


def _insert_wm(memory: BeamMemory, mem_id: str, content: str, importance: float = 0.5) -> None:
    now = datetime.now().isoformat()
    memory.conn.execute(
        """
        INSERT INTO working_memory
            (id, session_id, content, source, timestamp, importance, recall_count, scope)
        VALUES (?, ?, ?, 'fact', ?, ?, 0, 'session')
        """,
        (mem_id, memory.session_id, content, now, importance),
    )
    memory.conn.commit()


def test_env_knobs_defaults_and_bounds(monkeypatch):
    monkeypatch.delenv("MNEMOSYNE_WM_VEC_WEIGHT", raising=False)
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.delenv("MNEMOSYNE_WM_CJK_BIGRAM", raising=False)

    assert _wm_vec_weight() == 0.20
    assert _wm_sem_gate() == pytest.approx(beam_module.EM_VEC_ADMIT)
    assert _wm_cjk_bigram_enabled() is False

    monkeypatch.setenv("MNEMOSYNE_WM_VEC_WEIGHT", "0.55")
    monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.95")
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    assert _wm_vec_weight() == 0.55
    assert _wm_sem_gate() == 0.95
    assert _wm_cjk_bigram_enabled() is True

    monkeypatch.setenv("MNEMOSYNE_WM_VEC_WEIGHT", "1.8")
    monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "-0.4")
    assert _wm_vec_weight() == 1.0
    assert _wm_sem_gate() == 0.0

    monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0")
    assert _wm_sem_gate() == 0.0

    for bad in ("not-a-number", "nan", "inf", "-inf"):
        monkeypatch.setenv("MNEMOSYNE_WM_VEC_WEIGHT", bad)
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", bad)
        assert _wm_vec_weight() == 0.20
        assert _wm_sem_gate() == pytest.approx(beam_module.EM_VEC_ADMIT)


def test_cjk_bigram_relevance_suppresses_kana_saturation(monkeypatch):
    nonsense_query = "月面の養蜂場で使う耐火レンガの選定"
    unrelated_note = "昨日の会議で決定した手順を確認して記録を残す"

    # Default (unigram char-set) saturates on shared kana (の/で/を/etc.)
    monkeypatch.delenv("MNEMOSYNE_WM_CJK_BIGRAM", raising=False)
    tokens = _recall_tokens(nonsense_query.lower())
    unigram_score = _lexical_relevance(tokens, unrelated_note, nonsense_query.lower())
    assert unigram_score >= 0.15

    # With CJK bigram enabled, unrelated sentences sharing only kana score ~0
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    bigram_score = _lexical_relevance(tokens, unrelated_note, nonsense_query.lower())
    assert bigram_score == 0.0

    # Related sentence sharing actual domain bigrams scores meaningfully above 0
    related_note = "月面基地で使われる耐火レンガの断熱性能を評価した"
    related_score = _lexical_relevance(tokens, related_note, nonsense_query.lower())
    assert related_score >= 0.15


def test_cjk_bigram_relevance_edge_cases():
    assert _cjk_bigram_relevance("", "テスト") == 0.0
    assert _cjk_bigram_relevance("english", "日本語") == 0.0
    assert _cjk_bigram_relevance("猫", "猫が好き") > 0.0


def test_wm_recall_cjk_bigram_rejects_unrelated_japanese_query(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    memory = BeamMemory(session_id="jp-test", db_path=tmp_path / "jp.db")
    try:
        _insert_wm(
            memory,
            "unrelated-1",
            "昨日の会議で決定した手順を確認して記録を残す",
            importance=0.9,
        )
        hits = memory.recall("月面の養蜂場で使う耐火レンガの選定", top_k=5)
        assert [h["id"] for h in hits] == []
    finally:
        memory.conn.close()


def test_wm_bigram_recall_keeps_relevant_japanese_paraphrase_in_a_long_note(tmp_path, monkeypatch):
    """A query about preventing overlapping runs still finds the longer operations note (#1491)."""
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: False)
    memory = BeamMemory(session_id="jp-length", db_path=tmp_path / "jp-length.db")
    try:
        _insert_wm(
            memory,
            "batch-locking",
            "cronジョブの重複実行対策として、ジョブ開始時にファイルロックを使い排他制御を行う。"
            "ロック取得に失敗した場合は前回の実行が残っているとみなし、そのまま終了してログに警告を出力する。"
            "実行時間が長引くケースに備え、タイムアウトは三十分に設定する。"
            "定義は毎日二時に起動し、同一ホストで複数台が動く場合は対象ホストを限定すること。",
        )
        _insert_wm(
            memory,
            "observatory",
            "天文台の屋上では望遠鏡を南へ向け、月の満ち欠けを観察する。"
            "雲が増えた場合は天候の変化を観測日誌に記し、器材を乾いた棚へ戻す。"
            "訪問者には暗闇に目が慣れるまで足元の照明を弱めてもらう。",
            importance=0.9,
        )
        _insert_wm(
            memory,
            "pottery",
            "陶芸教室では粘土を練り、均一な厚さになるまで手のひらで形を整える。"
            "乾燥した器に釉薬を塗り、窯の温度が十分に下がってから取り出す。"
            "焼き上がった作品は参加者の札を添えて展示棚に並べる。",
            importance=0.9,
        )
        query = "定時実行のバッチが前回の処理と重なって二重に動かないようにするには、どんな方法がありますか？"
        hits = memory.recall(query, top_k=16, _track_recall=False)
        assert [hit["id"] for hit in hits] == ["batch-locking"]
    finally:
        memory.conn.close()


_KATAKANA_COVERAGE_QUERY = "白鳥とオートミールの関連を記録したい"
_KATAKANA_COVERAGE_NOTE = (
    "{}を使った白鳥の観察について記・録をまとめる。"
    "現地の気温や標高、測定器の仕様、担当者の連絡先などは別の資料に整理する。"
    "集合場所までの交通手段と調査終了後の片付けについては事前に共有する。"
)


@pytest.mark.parametrize("prepared", [False, True], ids=["direct", "prepared"])
@pytest.mark.parametrize(
    ("query", "note", "expected_score"),
    [
        # 白鳥 and the complete オートミール match two of the four query terms.
        pytest.param(
            _KATAKANA_COVERAGE_QUERY, _KATAKANA_COVERAGE_NOTE.format("オートミール"),
            0.5, id="complete-term",
        ),
        # オートミールバー is a different term, so use the six shared bigrams.
        pytest.param(
            _KATAKANA_COVERAGE_QUERY, _KATAKANA_COVERAGE_NOTE.format("オートミールバー"),
            6 / 101, id="compound",
        ),
        # The longer note still has only one term match and one of 39 bigrams.
        pytest.param(
            _KATAKANA_COVERAGE_QUERY,
            "白鳥を眺める夕暮れ。湖畔の風が冷たく、遠くで鐘が鳴る。",
            1 / 39, id="single-term",
        ),
        # Punctuation splits 雪山 and 古城 as terms. All seven query bigrams
        # remain, so Jaccard beats the two-out-of-four coverage score.
        pytest.param(
            "白鳥 黒猫 雪山 古城", "白鳥黒猫雪、山古、城跡", 7 / 8, id="jaccard-above-coverage"
        ),
    ],
)
def test_wm_bigram_query_coverage_scores(prepared, query, note, expected_score):
    if prepared:
        prepared_query = _prepare_lexical_query(_recall_tokens(query), query, cjk_bigram=True)
        score = _prepared_lexical_relevance(prepared_query, _prepare_lexical_content(note))
    else:
        score = _cjk_bigram_relevance(query, note)

    assert score == pytest.approx(expected_score)


def test_wm_bigram_query_coverage_does_not_promote_a_short_note_with_generic_overlap():
    query = "来週の作業で使うツールを確認したい"
    other_note = "来週の作業は水曜に開始。担当は未定。"

    assert _cjk_bigram_relevance(query, other_note) < 0.15



@pytest.mark.parametrize(
    ("content", "expected_ids"),
    [
        ("Ag = 은 (silver).", []),
        ("백업 기록을 매일 확인한다.", ["note"]),
    ],
)
def test_wm_recall_cjk_bigram_keeps_hangul_particle_stripping(
    tmp_path, monkeypatch, content, expected_ids,
):
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: False)
    memory = BeamMemory(session_id="ko-test", db_path=tmp_path / "ko.db")
    try:
        _insert_wm(memory, "note", content)
        hits = memory.recall("백업은", top_k=5, _track_recall=False)
        assert [hit["id"] for hit in hits] == expected_ids
    finally:
        memory.conn.close()


def test_wm_recall_sem_gate_admits_zero_lexical_paraphrase(tmp_path, monkeypatch):
    memory = BeamMemory(session_id="jp-sem", db_path=tmp_path / "jp_sem.db")
    try:
        _insert_wm(
            memory,
            "paraphrase-target",
            "サーバ設定の起動コマンドを変更した",
            importance=0.5,
        )
        monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
        monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
        q_vec = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        q_vec[0] = 1.0
        monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: q_vec)
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [{"id": "paraphrase-target", "sim": 0.96}],
        )

        # With semantic gate explicitly disabled, zero-lexical paraphrase is dropped
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0")
        assert memory.recall("完全に別の言い回し", top_k=5) == []

        # Default semantic gate (EM_VEC_ADMIT) admits strong zero-lexical paraphrase (#1500)
        monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
        default_hits = memory.recall("完全に別の言い回し", top_k=5)
        assert [h["id"] for h in default_hits] == ["paraphrase-target"]

        # Equality is inclusive, but a score just below the gate is rejected.
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.9601")
        assert memory.recall("完全に別の言い回し", top_k=5) == []
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.96")
        hits = memory.recall("完全に別の言い回し", top_k=5)
        assert [h["id"] for h in hits] == ["paraphrase-target"]
        assert hits[0]["dense_score"] == pytest.approx(0.96, abs=1e-4)
    finally:
        memory.conn.close()


def test_wm_recall_vec_weight_controls_ranking(tmp_path, monkeypatch):
    memory = BeamMemory(session_id="jp-vec", db_path=tmp_path / "jp_vec.db")
    try:
        _insert_wm(
            memory,
            "high-imp-low-vec",
            "耐火レンガの一般的な記録",
            importance=0.95,
        )
        _insert_wm(
            memory,
            "low-imp-high-vec",
            "耐火レンガの断熱設計メモ",
            importance=0.10,
        )
        monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
        monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
        q_vec = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        q_vec[0] = 1.0
        monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _q: q_vec)
        monkeypatch.setattr(
            beam_module,
            "_wm_vec_search",
            lambda _conn, _emb, **_kw: [
                {"id": "low-imp-high-vec", "sim": 0.98},
                {"id": "high-imp-low-vec", "sim": 0.50},
            ],
        )

        # Default 0.20 weight: importance dominates
        monkeypatch.delenv("MNEMOSYNE_WM_VEC_WEIGHT", raising=False)
        hits_default = memory.recall("耐火レンガ", top_k=5)
        assert [h["id"] for h in hits_default] == ["high-imp-low-vec", "low-imp-high-vec"]

        # A zero weight must produce the same scores as disabling embeddings.
        monkeypatch.setenv("MNEMOSYNE_WM_VEC_WEIGHT", "0")
        with_vectors = memory.recall("耐火レンガ", top_k=5, _track_recall=False)
        with monkeypatch.context() as no_embeddings:
            no_embeddings.setattr(beam_module._embeddings, "available", lambda: False)
            without_vectors = memory.recall("耐火レンガ", top_k=5, _track_recall=False)
        assert [(hit["id"], hit["score"]) for hit in with_vectors] == [
            (hit["id"], hit["score"]) for hit in without_vectors
        ]

        # Higher vector weight (0.70): vector similarity dominates
        monkeypatch.setenv("MNEMOSYNE_WM_VEC_WEIGHT", "0.70")
        hits_weighted = memory.recall("耐火レンガ", top_k=5)
        assert [h["id"] for h in hits_weighted] == ["low-imp-high-vec", "high-imp-low-vec"]
    finally:
        memory.conn.close()


def test_bit_semantic_gate_verifies_bounded_candidates_with_full_embeddings(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setattr(beam_module, "VEC_TYPE", "bit")
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    memory = BeamMemory(session_id="test", db_path=tmp_path / "bit.db")
    try:
        if not beam_module._wm_vec_available(memory.conn):
            pytest.skip("sqlite-vec working table unavailable")
        assert beam_module._effective_vec_type(memory.conn, "vec_working") == "bit"
        query_vector = np.full(beam_module.EMBEDDING_DIM, 0.0001, dtype=np.float32)
        query_vector[0] = 1.0
        near_orthogonal = np.full_like(query_vector, 0.0001)
        near_orthogonal[1] = 1.0
        assert float(np.dot(query_vector, near_orthogonal)) < 0.001

        for memory_id, content, vector in [
            ("target", "印刷機整備は明日実施する。", query_vector),
            ("same-sign-noise", "駅前広場では演奏会が始まった。", near_orthogonal),
            ("bit-only", "深海調査の実験装置は停止した。", query_vector),
        ]:
            _insert_wm(memory, memory_id, content)
            beam_module._store_working_embedding(memory.conn, memory_id, vector.tolist())
        # Invalid full embeddings in memory_embeddings must be rejected by the bit gate.
        invalid_full_embeddings = {
            "bad-json": "{not-json",
            "wrong-dim": json.dumps([1.0, 0.0]),
            "zero-norm": json.dumps([0.0] * beam_module.EMBEDDING_DIM),
            "non-finite": json.dumps([float("nan")] + [0.0] * (beam_module.EMBEDDING_DIM - 1)),
        }
        for bad_id, bad_json in invalid_full_embeddings.items():
            _insert_wm(memory, bad_id, "無関係な作業記録を残す。")
            beam_module._store_working_embedding(memory.conn, bad_id, query_vector.tolist())
            memory.conn.execute(
                "UPDATE memory_embeddings SET embedding_json = ? WHERE memory_id = ?",
                (bad_json, bad_id),
            )
        # Strong matches remain subject to the normal WM eligibility filters.
        for excluded_id in ("expired", "foreign", "conversation", "consolidated"):
            _insert_wm(memory, excluded_id, "印刷機整備は明日実施する。")
            beam_module._store_working_embedding(memory.conn, excluded_id, query_vector.tolist())
        memory.conn.execute("UPDATE working_memory SET valid_until = '2000-01-01' WHERE id = 'expired'")
        memory.conn.execute("UPDATE working_memory SET session_id = 'other' WHERE id = 'foreign'")
        memory.conn.execute("UPDATE working_memory SET source = 'conversation' WHERE id = 'conversation'")
        memory.conn.execute("UPDATE working_memory SET consolidated_at = '2026-01-01' WHERE id = 'consolidated'")
        memory.conn.execute("DELETE FROM memory_embeddings WHERE memory_id = 'bit-only'")
        memory.conn.commit()

        monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
        monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _query: query_vector)
        query = "東北沿岸地図を保管"
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0")
        assert memory.recall(query, _track_recall=False) == []

        monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
        default_hits = memory.recall(query, _track_recall=False)
        assert [hit["id"] for hit in default_hits] == ["target"]

        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.95")
        hits = memory.recall(query, _track_recall=False)
        assert [hit["id"] for hit in hits] == ["target"]
        assert hits[0]["dense_score"] == 1.0  # The legacy ranking score is intact.
    finally:
        memory.conn.close()


def test_wm_full_embedding_cosine_rejects_invalid_vectors():
    query_unit = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
    query_unit[0] = 1.0

    valid = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
    valid[0] = 2.0
    assert _wm_full_embedding_cosine(json.dumps(valid.tolist()), query_unit) == pytest.approx(1.0)

    assert _wm_full_embedding_cosine("{not-json", query_unit) is None
    assert _wm_full_embedding_cosine(json.dumps([1.0, 0.0]), query_unit) is None
    assert _wm_full_embedding_cosine(json.dumps([0.0] * beam_module.EMBEDDING_DIM), query_unit) is None
    assert _wm_full_embedding_cosine(
        json.dumps([float("nan")] + [0.0] * (beam_module.EMBEDDING_DIM - 1)), query_unit
    ) is None
    assert _wm_full_embedding_cosine(
        json.dumps([float("inf")] + [0.0] * (beam_module.EMBEDDING_DIM - 1)), query_unit
    ) is None


@pytest.mark.parametrize("vec_type", ["int8", "float32"])
def test_sqlite_vec_semantic_gate_admission_by_backend(tmp_path, monkeypatch, vec_type):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setattr(beam_module, "VEC_TYPE", vec_type)
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    memory = BeamMemory(session_id="test", db_path=tmp_path / f"{vec_type}.db")
    try:
        if not beam_module._wm_vec_available(memory.conn):
            pytest.skip("sqlite-vec working table unavailable")
        assert beam_module._effective_vec_type(memory.conn, "vec_working") == vec_type
        query_vector = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        query_vector[0] = 1.0
        orthogonal = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        orthogonal[1] = 1.0

        _insert_wm(memory, "target", "印刷機整備は明日実施する。")
        beam_module._store_working_embedding(memory.conn, "target", query_vector.tolist())
        _insert_wm(memory, "noise", "駅前広場では演奏会が始まった。")
        beam_module._store_working_embedding(memory.conn, "noise", orthogonal.tolist())
        memory.conn.commit()

        monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
        monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _query: query_vector)
        query = "東北沿岸地図を保管"
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0")
        assert memory.recall(query, _track_recall=False) == []

        monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
        assert [hit["id"] for hit in memory.recall(query, _track_recall=False)] == ["target"]

        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.95")
        hits = memory.recall(query, _track_recall=False)
        assert [hit["id"] for hit in hits] == ["target"]
    finally:
        memory.conn.close()



def test_int8_semantic_gate_verifies_saturated_legacy_vectors(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setattr(beam_module, "VEC_TYPE", "int8")
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.95")
    memory = BeamMemory(session_id="test", db_path=tmp_path / "int8-legacy.db")
    try:
        if not beam_module._wm_vec_available(memory.conn):
            pytest.skip("sqlite-vec working table unavailable")
        assert beam_module._effective_vec_type(memory.conn, "vec_working") == "int8"
        query_vector = np.resize(
            np.array([3.0, 1.0], dtype=np.float32), beam_module.EMBEDDING_DIM
        )
        clipped = np.full(beam_module.EMBEDDING_DIM, 126, dtype=np.int8).tobytes()
        for memory_id, content, full_vector in (
            ("target", "印刷機整備は明日実施する。", query_vector),
            ("legacy-noise", "駅前広場では演奏会が始まった。", np.ones_like(query_vector)),
        ):
            _insert_wm(memory, memory_id, content)
            beam_module._store_working_embedding(memory.conn, memory_id, full_vector.tolist())
            rowid = memory.conn.execute(
                "SELECT rowid FROM working_memory WHERE id = ?", (memory_id,)
            ).fetchone()[0]
            memory.conn.execute("DELETE FROM vec_working WHERE rowid = ?", (rowid,))
            memory.conn.execute(
                "INSERT INTO vec_working (rowid, embedding) VALUES (?, vec_int8(?))",
                (rowid, clipped),
            )
        memory.conn.commit()

        monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
        monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _query: query_vector)
        ranking = beam_module._wm_vec_search(memory.conn, query_vector)
        assert {hit["id"]: hit["sim"] for hit in ranking} == {"target": 1.0, "legacy-noise": 1.0}
        hits = memory.recall("東北沿岸地図を保管", _track_recall=False)
        assert [hit["id"] for hit in hits] == ["target"]
        assert hits[0]["dense_score"] == 1.0
    finally:
        memory.conn.close()


def test_json_fallback_semantic_gate_admission(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
    monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
    monkeypatch.setattr(beam_module, "_wm_vec_available", lambda _conn: False)
    memory = BeamMemory(session_id="json-fallback", db_path=tmp_path / "json_fallback.db")
    try:
        query_vector = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        query_vector[0] = 1.0
        orthogonal = np.zeros(beam_module.EMBEDDING_DIM, dtype=np.float32)
        orthogonal[1] = 1.0

        _insert_wm(memory, "target", "印刷機整備は明日実施する。")
        beam_module._store_working_embedding(memory.conn, "target", query_vector.tolist())
        _insert_wm(memory, "noise", "駅前広場では演奏会が始まった。")
        beam_module._store_working_embedding(memory.conn, "noise", orthogonal.tolist())
        memory.conn.commit()

        monkeypatch.setattr(beam_module._embeddings, "available", lambda: True)
        monkeypatch.setattr(beam_module._embeddings, "embed_query", lambda _query: query_vector)
        query = "東北沿岸地図を保管"
        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0")
        assert memory.recall(query, _track_recall=False) == []

        monkeypatch.delenv("MNEMOSYNE_WM_SEM_GATE", raising=False)
        assert [hit["id"] for hit in memory.recall(query, _track_recall=False)] == ["target"]

        monkeypatch.setenv("MNEMOSYNE_WM_SEM_GATE", "0.95")
        hits = memory.recall(query, _track_recall=False)
        assert [hit["id"] for hit in hits] == ["target"]
    finally:
        memory.conn.close()


def test_episodic_recall_unchanged_by_wm_cjk_bigram(tmp_path, monkeypatch):
    monkeypatch.setattr(beam_module._embeddings, "available", lambda: False)
    memory = BeamMemory(session_id="ep-cjk", db_path=tmp_path / "ep_cjk.db")
    try:
        ts = datetime.now().isoformat()
        memory.conn.execute(
            "INSERT INTO episodic_memory (id, content, source, timestamp, session_id, importance) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                "ep-beekeeping",
                "月面基地の養蜂場を運営する。採蜜記録と巣箱温度を毎日確認している。",
                "consolidation",
                ts,
                "ep-cjk",
                0.5,
            ),
        )
        memory.conn.commit()

        monkeypatch.delenv("MNEMOSYNE_WM_CJK_BIGRAM", raising=False)
        hits_off = memory.recall("月面 養蜂", top_k=5, _track_recall=False)

        monkeypatch.setenv("MNEMOSYNE_WM_CJK_BIGRAM", "1")
        hits_on = memory.recall("月面 養蜂", top_k=5, _track_recall=False)

        assert [h["id"] for h in hits_off] == ["ep-beekeeping"]
        assert [(h["id"], h["score"]) for h in hits_on] == [
            (h["id"], h["score"]) for h in hits_off
        ]
    finally:
        memory.conn.close()
