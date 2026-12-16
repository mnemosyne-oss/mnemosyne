"""Regression tests for the optional memory browser helpers."""

import sqlite3
from pathlib import Path

import pytest

from mnemosyne.core.banks import BankManager
from mnemosyne.integrations import memory_browser


def test_build_html_renders_css_template_without_format_key_error():
    html = memory_browser._build_html([])

    assert "<style>" in html
    assert ":root {" in html
    assert "No memories found." in html


def test_resolve_db_path_matches_bank_manager_for_default_and_named_banks(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    manager = BankManager(data_dir=tmp_path)

    assert Path(memory_browser._resolve_db_path("default")) == manager.get_bank_db_path("default")
    assert Path(memory_browser._resolve_db_path("work")) == manager.get_bank_db_path("work")


@pytest.mark.parametrize("bank", ["", "../escape", "work/name"])
def test_resolve_db_path_rejects_invalid_bank_names(bank):
    with pytest.raises(ValueError):
        memory_browser._resolve_db_path(bank)


@pytest.mark.parametrize("statement", ["INSERT INTO items VALUES (1)", "CREATE TABLE extra (id INTEGER)"])
def test_existing_database_connection_rejects_writes(tmp_path, statement):
    db_path = tmp_path / "existing.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE items (id INTEGER)")

    conn = memory_browser._get_connection(str(db_path))
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(statement)
    finally:
        conn.close()


def test_missing_database_stats_does_not_create_a_database_file(tmp_path):
    missing_db = tmp_path / "missing.db"

    stats = memory_browser.get_memory_stats(str(missing_db))

    assert "error" in stats
    assert not missing_db.exists()


XSS = '"><img src=x onerror=alert(1)><script>alert(2)</script>'


def test_build_html_escapes_reflected_query():
    html = memory_browser._build_html([], query=XSS)

    assert "<img src=x onerror" not in html
    assert "<script>alert(2)" not in html
    assert 'value="&quot;&gt;&lt;img src=x onerror=alert(1)&gt;' in html


@pytest.mark.parametrize(
    "field, value, expected",
    [
        ("id", 'a"b/<c>', 'href="/detail/a%22b%2F%3Cc%3E"'),
        ("content", '<body>&"\'', '<div class="memory-content">&lt;body&gt;&amp;&quot;&#x27;</div>'),
        ("source", '<origin>&"\'', '<span>source: &lt;origin&gt;&amp;&quot;&#x27;</span>'),
        ("timestamp", '<time>&"\'', '<span>&lt;time&gt;&amp;&quot;&#x27;</span>'),
        ("importance", '<weight>&"\'', '<span>importance: &lt;weight&gt;&amp;&quot;&#x27;</span>'),
        ("tier", 'kind_<tier>&"\'', '<span class="tag">kind &lt;tier&gt;&amp;&quot;&#x27;</span>'),
    ],
)
def test_build_html_escapes_stored_memory_fields(field, value, expected):
    """Each field remains visible in its own escaped rendering context."""
    memory = {
        "id": "safe-id",
        "content": "safe content",
        "source": "safe-source",
        "timestamp": "2026-11-15",
        "importance": 0.5,
        "tier": "working",
    }
    memory[field] = value
    html = memory_browser._build_html([memory], source=str(memory["source"]))

    assert value not in html
    assert expected in html
    if field == "source":
        assert '<option value="&lt;origin&gt;&amp;&quot;&#x27;" selected>' in html


def test_build_html_sets_script_nonce():
    html = memory_browser._build_html([], nonce="abc123")

    assert '<script nonce="abc123">' in html
    assert "onclick=" not in html


@pytest.mark.parametrize(
    "header, expected",
    [
        ("127.0.0.1:8081", "127.0.0.1"),
        ("LOCALHOST:8081", "localhost"),
        ("[::1]:8081", "[::1]"),
        ("evil.example", "evil.example"),
        ("evil.example:80", "evil.example"),
    ],
)
def test_host_name_parsing(header, expected):
    assert memory_browser._host_name(header) == expected


def _client(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    db_path = Path(memory_browser._resolve_db_path("default"))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE working_memory (id TEXT, content TEXT, source TEXT, timestamp TEXT, importance REAL)"
        )
        conn.execute(
            "INSERT INTO working_memory VALUES (?, ?, ?, ?, ?)",
            ("m1", XSS, "web", "2026-11-14T00:00:00", 0.5),
        )
    app = memory_browser.create_app(banks=["default"], default_bank="default")
    return TestClient(app, base_url="http://127.0.0.1:8081")


def test_index_and_detail_escape_and_send_csp(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)

    index = client.get("/", params={"q": XSS})
    assert index.status_code == 200
    assert "<img src=x onerror" not in index.text
    csp = index.headers["content-security-policy"]
    assert "script-src 'nonce-" in csp
    nonce = csp.split("'nonce-", 1)[1].split("'", 1)[0]
    assert f'<script nonce="{nonce}">' in index.text

    second = client.get("/")
    assert second.status_code == 200
    second_nonce = second.headers["content-security-policy"].split("'nonce-", 1)[1].split("'", 1)[0]
    assert second_nonce != nonce
    assert f'<script nonce="{second_nonce}">' in second.text

    detail = client.get("/detail/m1")
    assert detail.status_code == 200
    assert "<img src=x onerror" not in detail.text
    for response in (index, second, detail):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"

    monkeypatch.setattr(memory_browser, "get_memory_detail", lambda *_: {"id": "m1"})
    reflected = client.get("/detail/%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E")
    assert reflected.status_code == 200
    assert "<h2>Memory &lt;img src=x onerror=alert(1)&gt;</h2>" in reflected.text
    assert "<img src=x onerror" not in reflected.text


def test_rejects_non_local_host_header(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)

    response = client.get("/api/search", headers={"host": "attacker.example:8081"})
    assert response.status_code == 403


@pytest.mark.parametrize(
    "configured_host, authority",
    [
        ("127.0.0.1", "127.0.0.1:8081"),
        ("127.0.0.1", "LOCALHOST:8081"),
        ("::1", "[::1]:8081"),
        ("memory.internal", "MEMORY.INTERNAL:8081"),
        ("2001:db8::7", "[2001:db8::7]:8081"),
        ("2001:DB8::7", "[2001:db8::7]:8081"),
    ],
)
def test_cli_host_accepts_allowed_authority_only(
    tmp_path, monkeypatch, configured_host, authority
):
    """CLI bind hosts allow loopback and explicit authorities, rejecting others."""
    import sys
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    # A non-loopback bind now requires a bearer token; the loopback defaults do not.
    token = None if memory_browser.is_loopback_host(configured_host) else "cli-token"
    if token:
        monkeypatch.setenv(memory_browser.TOKEN_ENV_VAR, token)
    auth = {"authorization": f"Bearer {token}"} if token else {}
    with sqlite3.connect(memory_browser._resolve_db_path("default")) as conn:
        conn.execute(
            "CREATE TABLE working_memory (id TEXT, content TEXT, source TEXT, timestamp TEXT, importance REAL)"
        )
        conn.execute(
            "INSERT INTO working_memory VALUES (?, ?, ?, ?, ?)",
            ("ipv6", "IPv6 authority sentinel", "test", "2026-11-15", 0.5),
        )

    captured = {}

    def capture_server(app, **kwargs):
        captured["app"] = app
        captured["host"] = kwargs["host"]

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=capture_server))
    monkeypatch.setattr(sys, "argv", ["mnemosyne-browser", "--host", configured_host])
    with pytest.warns(DeprecationWarning, match="mnemosyne-browser is deprecated"):
        memory_browser.main()

    assert captured["host"] == configured_host
    with TestClient(captured["app"], base_url=f"http://{authority}") as client:
        if token:
            assert client.get("/api/search").status_code == 401
        response = client.get("/api/search", headers=auth)
        assert response.status_code == 200
        assert [row["content"] for row in response.json()["results"]] == [
            "IPv6 authority sentinel",
        ]
        for foreign in ("[2001:db8::8]:8081", "attacker.example:8081"):
            rejected = client.get("/api/search", headers={**auth, "host": foreign})
            assert rejected.status_code == 403
            assert "IPv6 authority sentinel" not in rejected.text


def _token_client(tmp_path, monkeypatch, token="s3cret-token"):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    app = memory_browser.create_app(
        banks=["default"], default_bank="default", token=token,
    )
    return TestClient(app, base_url="http://127.0.0.1:8081")


@pytest.mark.parametrize("present", [
    {},
    {"authorization": "Bearer wrong-token"},
    {"authorization": "Basic czNjcmV0LXRva2Vu"},
])
def test_token_gate_rejects_missing_or_wrong_credentials(tmp_path, monkeypatch, present):
    client = _token_client(tmp_path, monkeypatch)

    for path in ("/", "/api/search", "/api/stats"):
        response = client.get(path, headers=present)
        assert response.status_code == 401, (path, response.status_code)
        assert "WWW-Authenticate" in response.headers
        assert "Bearer" in response.headers["WWW-Authenticate"]


def test_token_gate_accepts_header_and_query_forms(tmp_path, monkeypatch):
    client = _token_client(tmp_path, monkeypatch)

    header = client.get("/api/stats", headers={"authorization": "Bearer s3cret-token"})
    assert header.status_code == 200

    query = client.get("/api/stats", params={"token": "s3cret-token"})
    assert query.status_code == 200

    # A token must not be echoed back into the page or headers.
    page = client.get("/", params={"token": "s3cret-token"})
    assert page.status_code == 200
    assert "s3cret-token" not in page.text


def test_loopback_bind_stays_tokenless(tmp_path, monkeypatch):
    """The default local-only bind keeps working with no token, as before."""
    client = _client(tmp_path, monkeypatch)
    assert client.get("/api/stats").status_code == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "10.0.0.5"])
def test_non_loopback_bind_without_token_refuses_to_start(tmp_path, monkeypatch, host, capsys):
    import sys
    from types import SimpleNamespace

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv(memory_browser.TOKEN_ENV_VAR, raising=False)
    started = {}
    monkeypatch.setitem(
        sys.modules, "uvicorn",
        SimpleNamespace(run=lambda app, **kwargs: started.setdefault("app", app)),
    )
    monkeypatch.setattr(sys, "argv", ["mnemosyne-browser", "--host", host])

    with pytest.warns(DeprecationWarning, match="mnemosyne-browser is deprecated"):
        exit_code = memory_browser.main()

    assert exit_code == 2
    assert "app" not in started
    assert "Refusing to bind" in capsys.readouterr().err


def test_non_loopback_bind_with_env_token_starts_gated(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MNEMOSYNE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv(memory_browser.TOKEN_ENV_VAR, "env-token")
    captured = {}

    def capture_server(app, **kwargs):
        captured["app"] = app

    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=capture_server))
    monkeypatch.setattr(sys, "argv", ["mnemosyne-browser", "--host", "10.0.0.5"])

    with pytest.warns(DeprecationWarning):
        memory_browser.main()

    assert captured["app"] is not None
    with TestClient(captured["app"], base_url="http://10.0.0.5:8081") as client:
        assert client.get("/api/stats").status_code == 401
        ok = client.get("/api/stats", headers={"authorization": "Bearer env-token"})
        assert ok.status_code == 200
