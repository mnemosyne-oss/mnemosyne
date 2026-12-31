# CLI Reference

Every command registered in `mnemosyne/cli.py`. The built-in `mnemosyne --help` covers a subset and omits the aliases, so this is the complete list.

```bash
mnemosyne --help          # note: use the flag, not `mnemosyne help <cmd>`
```

> **Watch out:** `export` and `remember` treat `--help` as a positional argument. `mnemosyne remember --help` stores the literal string `--help` as a memory. Always use `mnemosyne --help`.

---

## Memories

| Command | Usage |
|---|---|
| `store`, `remember` | `store <content> [source] [importance]` |
| `recall`, `search` | `recall <query> [top_k] [--explain] [--json] [--preview]` |
| `update`, `edit` | `update <id> <content> [importance]` |
| `delete`, `forget` | `delete <id>` |
| `stats` | Working and episodic counts, BEAM tier breakdown |
| `sleep`, `consolidate` | `sleep [--force] [--all-sessions] [--dry-run]` |

Human-readable `recall` reads the current full text of selected working/episodic
rows and MEMORIA aggregates, using recall's cross-session setting for stored rows.
`--preview` shows 150 characters and the full character count when available.
Unavailable, changed-prefix or unsupported sources remain labelled recall previews
with unknown full length. `--json` keeps the public backend content cap, including
when combined with `--preview`; `--explain` adds recall diagnostics. These display
reads preserve ranking and cached/public payloads and are not historical snapshots.

The three flags on `sleep` are parsed but undocumented in the built-in help. `--force` skips the age threshold, `--all-sessions` consolidates across inactive sessions, `--dry-run` reports without writing.

## Health and repair

| Command | Usage |
|---|---|
| `diagnose` | `diagnose [--python PATH] [--fix] [--dry-run] [--repair-vec-working]`. PII-safe. `--python` selects the interpreter for runtime checks; `--fix` targets that same interpreter |
| `doctor` | `doctor [--db PATH \| --bank NAME] [--format json\|markdown\|both]`. Bounded, read-only health report |
| `repair` | `repair --report REPORT.json --select working_memory:ID [--apply]`. Applies one narrow doctor-gated fix |
| `verify` | `verify [db_path] [--quick]`. Integrity check |
| `reindex` | `reindex [--db PATH \| --bank NAME] [--model NAME] [--batch-size N] [--dry-run] [--yes] [--no-backup]`. Re-embeds everything and rebuilds the sqlite-vec tables |

`reindex` is the recovery path for a vector dimension mismatch. It is synchronous, backs up first unless told otherwise, and prompts unless `--yes`. Its `--dry-run` option prints a rebuild plan from the existing schema without creating a bank, backfilling vectors, or making a backup. Stop the provider or gateway first. The preview requires an offline, checkpointed database and refuses a nonempty SQLite WAL or rollback journal.

`mnemosyne diagnose --python /path/to/python` runs its runtime, dependency, and capability checks in that exact interpreter. The selected environment must have `mnemosyne-memory` installed; diagnostics use isolated execution, so `PYTHON*` variables and user site-packages do not provide dependencies. Without the option, those checks use the CLI interpreter. Database and integrity checks always use the CLI interpreter. The output includes the runtime-check scope and only the executable basename. If the selected interpreter cannot run Mnemosyne diagnostics, dependency status is unknown and the command does not fall back to the CLI environment. With `--fix`, installations use the selected interpreter's `-m pip`. Each pip installation is limited to 600 seconds; a timeout is reported as a failed repair. A dependency is reported as fixed only after it passes diagnostics again in the selected interpreter.

`--batch-size N` sets the maximum number of source texts embedded per batch for both working and episodic memory (default **64**). For an API endpoint capped at 10 inputs per request, use `mnemosyne reindex --batch-size 8`. Smaller batches do not truncate texts or retry rejected requests. A missing, malformed, zero, or negative value is rejected before target resolution, model setup, database opening, or backup creation, including with `--dry-run`.

For automation, do not treat a non-zero exit from a non-dry-run `mnemosyne reindex` as success: it means the vector rebuild did not complete. A rebuild that did not complete changes nothing: it runs as a single transaction (and holds the database write lock until it commits), so a failed or killed run leaves the previous vectors and format marker in place and the command can simply be run again. Likewise, non-dry-run `mnemosyne diagnose --repair-vec-working` exits non-zero unless the requested repair reaches `repaired`; its `--dry-run` mode reports what it would repair without writing.

`doctor`, `repair`, and `reindex --dry-run` do not create the data directory as a side effect. A normal `reindex` without `--db` or `--bank` creates it. A normal `reindex --db PATH` creates it only when `MNEMOSYNE_DATA_DIR` is set, since `config.yaml` lives there in that case. A missing `--db` file or `--bank` name, or an invalid option, makes `reindex` exit before it creates anything.

## Backup and restore

| Command | Usage |
|---|---|
| `backup` | `backup [output_dir]`. Compressed snapshot of the bank `MNEMOSYNE_BANK` selects |
| `restore` | `restore <backup.db.gz>`. Writes to the bank `MNEMOSYNE_BANK` selects |
| `backups` | `backups [backup_dir]`. List available snapshots |

Backup snapshots contain local memory data, and their `.gz.json` metadata may disclose the absolute source database path in `source_db`. Keep both the snapshot and its metadata private when copying, sharing, or storing them.

`backup` and `restore` use the default bank when `MNEMOSYNE_BANK` is unset. A named bank must already exist: a missing one makes both commands exit before they write anything, including the data directory. `restore` into an existing bank whose `mnemosyne.db` is missing creates that file; `backup` of such a bank exits before it writes anything. `backup` of a named bank without `output_dir`, `reindex --db` and `reindex --bank` back up their target to `<backup dir>/stores/<db stem>-<first 32 hex of the sha256 of the resolved path>/`, and each `.gz.json` file names the source database in `source_db`. `backups`, rotation, the health check and emergency restore read only the backup directory they are given, so they do not list, rotate or pick these snapshots. `backups <store dir>` lists them, and `mnemosyne.dr.recovery.rotate_backups(backup_dir=Path(store_dir))` rotates them. Restore a store outside the data directory with `mnemosyne.dr.recovery.restore_backup(Path(backup), db_path=Path(store))`; on Windows, add `offline=True` to replace an existing WAL-mode store. Emergency restore picks only backups whose `source_db` names the database it restores. Backups without `source_db`, including every backup written before this field existed, stay on disk and are never picked automatically. One can be restored explicitly with `restore <backup.db.gz>` after checking that it belongs to the bank `MNEMOSYNE_BANK` selects, but only when its `.gz.json` metadata sidecar is present: a backup without a sidecar has no recorded checksums, and `restore` refuses it under the checksum-verification contract.

### Restoring a WAL store

Backup and verification open the source read-only. SQLite can leave `-wal` and `-shm` files after the last read-only connection closes, even for an idle store. The default restore and emergency restore refuse these files because their presence alone cannot establish whether readers or writers are still using the database.

Stop **all processes that can open the selected store**, including gateways, readers, workers and scheduled jobs. Keep them stopped until the restore finishes. Then run:

```bash
mnemosyne restore --offline <backup.db.gz>
```

`--offline` requires an existing WAL-mode database. Use ordinary `restore` for a missing database in an existing bank or for a database in rollback-journal mode (not on Windows, see below).

With `--offline`, restore validates the backup and staged database, then uses a bounded SQLite checkpoint to let SQLite remove the sidecars. If SQLite cannot acquire exclusive access or any sidecar remains, restore stops before replacing the target. The option assumes an offline maintenance window throughout the operation, including after the maintenance connection closes. Keep clients stopped even when the checkpoint succeeds.

On Windows, ordinary `restore` and emergency restore write to a new path only, because Windows cannot replace a file that restore itself holds locked. If the database already exists, both refuse and leave it unchanged. To restore somewhere else, run `mnemosyne restore <backup.db.gz>` with `MNEMOSYNE_DATA_DIR` set to a fresh directory and `MNEMOSYNE_BANK` unset, or pass a new `db_path` to `restore_backup`. Emergency restore cannot write to another path, because it picks only backups whose `source_db` is the database it restores, so on Windows it works only when that database file is missing. To replace a WAL-mode database in place, use `--offline`. It does not accept a database in rollback-journal mode, so on Windows restore that backup to a new path.

For manual maintenance with the actual database path, use:

```bash
python - /absolute/path/to/mnemosyne.db <<'PY'
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

db = Path(sys.argv[1]).expanduser().resolve()
with closing(sqlite3.connect(db.as_uri() + "?mode=rw", uri=True, timeout=0)) as conn:
    status = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if status[0] != 0:
        raise SystemExit("Checkpoint busy: keep clients stopped and investigate; do not restore.")
if any(db.with_name(db.name + suffix).exists() for suffix in ("-wal", "-shm")):
    raise SystemExit("Sidecars remain: do not delete them; investigate open clients or cleanup errors.")
print("SQLite maintenance completed. Retry the restore while clients remain stopped.")
PY
```

This is an explicit read-write maintenance operation. A successful checkpoint does **not** prove that all clients have stopped; that is an external precondition. SQLite manages cleanup when the maintenance connection closes. Never manually remove sidecars or use an immutable read to bypass the restore guard. Once maintenance succeeds, retry the original restore command. On Windows, retry with `--offline`. Avoid running another read-only verification against the target between maintenance and restore, because it can recreate the sidecars. See SQLite's [file lifecycle](https://www.sqlite.org/walformat.html#file_lifecycles) and [WAL documentation](https://www.sqlite.org/wal.html).

If maintenance fails because the database itself is corrupt, stop there and keep the original database, WAL and SHM files together. With clients still stopped, restore a backup into a **separate, fresh directory** using an explicit destination:

```python
from pathlib import Path
from mnemosyne.dr.recovery import restore_backup

restore_backup(
    Path("/path/to/backup.db.gz"),
    db_path=Path("/path/to/fresh-recovery-directory/mnemosyne.db"),
)
```

The backup's checksum metadata sidecar must accompany it. This restores the backup's state, not any newer data stranded in the damaged original or its WAL. Verify the restored data before planning a separate offline cutover; the example does not replace the selected bank or switch running clients. Do not move only the original main database file or delete its sidecars to bypass a refusal.

## Import and export

| Command | Usage |
|---|---|
| `export` | `export [--include-sync-events] [file.json]` |
| `import` | `import <file.json>` |
| `import-hindsight` | `import-hindsight <file\|url> [bank]` |

Import is idempotent: annotation collisions are skipped rather than aborting the run, so re-running is safe.

`export` is a portable JSON transfer, not automatically a lossless database snapshot. Its completeness manifest names populated persisted surfaces omitted entirely and exported sections that omit populated fields. `import` restores supported data and reports that partial-state evidence for the source artifact; retain a database backup until a dedicated portability contract covers the missing data. Older exports remain importable but have unknown completeness.

## Banks

| Command | Usage |
|---|---|
| `bank` | `bank list\|create\|delete [name]` |
| `migrate` | `migrate [--bank <name>]`. Adds newer schema tables to an older bank |

`bank list` hides the virtual `default` bank until its database file exists.

## Sync

| Command | Usage |
|---|---|
| `sync-init` | `sync-init --db-path <path> [--claim-existing --yes]`. Prepares a dedicated shared-surface database |
| `sync` | `sync --db-path <path> --remote <url> [--mode push\|pull\|bidirectional]` |
| `sync-serve`, `sync-server` | `sync-serve --db-path <path> [--port 8765] [--host 127.0.0.1] [--api-key\|--api-key-file] [--jwt-secret\|--jwt-secret-file] [--tls-cert --tls-key]` |
| `sync-status` | `sync-status --db-path <path> [--remote <url>] [--json]` |
| `sync-generate-key` | Prints a fresh encryption key |

Both `--remote` and `--db-path` are **required** on `sync`. The subcommands are hyphenated top-level commands, not `sync <subcommand>`; `mnemosyne sync serve` is not a command.

Point `--db-path` at a dedicated shared-surface database, never a private one. See [Mnemosyne Sync](sync/index.md).

## Maintenance

| Command | Usage |
|---|---|
| `hygiene` | `hygiene audit\|status\|clean\|restore`. See [Memory Hygiene](hygiene.md) |
| `profile` | `profile list\|apply\|show\|create`. See [Configuration Profiles](profiles.md) |
| `config` | `config reload\|get\|set\|migrate` |

The built-in help lists only `hygiene audit|clean`; `status` and `restore` exist too.

## Servers

| Command | Usage |
|---|---|
| `mcp` | `mcp [--transport stdio\|sse\|streamable-http\|http] [--host 127.0.0.1] [--port 8080] [--path /mcp] [--json-response] [--env-file FILE] [--bank NAME]`. Starts the MCP server |

stdio is the default transport. `sse` and `streamable-http` are HTTP transports. Either `MNEMOSYNE_MCP_TOKENS` or `MNEMOSYNE_MCP_TOKEN` satisfies their authentication gate; the named-token mapping takes precedence when both are set. `streamable-http` (alias `http`) is the native MCP Streamable HTTP transport: clients POST JSON-RPC straight to `--path` (default `/mcp`) with no separate `/messages` route to proxy. Add `--json-response` to force JSON-only responses instead of the default SSE-upgrade streaming. A non-loopback `streamable-http` bind additionally requires `MNEMOSYNE_MCP_ALLOWED_HOSTS` (see below).

Bearer tokens travel as cleartext HTTP headers. On a non-loopback bind, terminate TLS in front of the server (reverse proxy or a secure tunnel) so the token never crosses the network in the clear.

### Multi-agent tokens (per-agent identity)

`MNEMOSYNE_MCP_TOKENS` accepts a JSON object of named bearer tokens and takes
precedence over the single `MNEMOSYNE_MCP_TOKEN`:

```bash
MNEMOSYNE_MCP_TOKENS='{"hermes-family": "tok1", "hermes-admin": "tok2", "ci": "tok3"}' \
  mnemosyne mcp --transport sse --host 0.0.0.0 --port 8080
```

Every client sends its own token on each request:

```bash
curl -H "Authorization: Bearer tok1" http://127.0.0.1:8080/sse
```

Setting `MNEMOSYNE_MCP_TOKENS` opts the server into multi-agent mode on
**every** host, loopback included: bearer auth with per-agent identity is
enforced even when bound to `127.0.0.1`, where the legacy single-token
contract would run unauthenticated.

In this opt-in multi-agent mode the *name* of the matched token is the
**authoritative** author identity on memories that client creates: a
conflicting client-supplied `author_id` is rejected before any write (an
`author_id` matching the token name, or omitted, is fine), giving per-agent
audit attribution from a single instance. Setting `MNEMOSYNE_MCP_TOKENS` to
an empty or whitespace-only value refuses startup -- on every host,
loopback included -- rather than silently falling back to the single token.
Malformed JSON, non-string
names/secrets (they are never coerced -- `1` or `null` fail instead of
minting predictable credentials), empty mappings, empty names/secrets,
duplicate names (exact JSON duplicates as well as distinct spellings that
collide after surrounding whitespace is stripped, e.g. `agent` and
`" agent "`), and duplicate secrets (two names sharing one token would
make attribution ambiguous) all refuse startup with an actionable error. The
identity is bound to the session at connect time: a later request for the
same session presenting a different valid token is rejected.

Single-token deployments (`MNEMOSYNE_MCP_TOKEN`) are unchanged: the token
still authenticates requests but binds no session-owning principal, and
introduces **no** author identity -- explicit `author_id` arguments and
`MNEMOSYNE_AUTHOR_ID` keep their prior precedence, exactly as before
multi-token support existed.

### Streamable HTTP Host/Origin policy

The Streamable HTTP transport applies a Host/Origin policy on **non-loopback**
binds (DNS-rebinding protection). Loopback binds (`127.0.0.1`, `localhost`,
`::1`) keep the SDK's built-in defaults and ignore these variables.

Streamable HTTP serves the existing local Mnemosyne/SQLite store — no external
database is involved. Binding non-loopback exposes the selected local memory
bank to network clients, so treat the token and the Host/Origin gates below as
the boundary between the local store and the network.

- `MNEMOSYNE_MCP_ALLOWED_HOSTS` — **required** to start a non-loopback server.
  Comma-separated `Host` header values clients will present. Each value is an
  exact name or a `name:*` pattern covering any port. Any request whose `Host`
  is not listed is rejected with HTTP 421.
- `MNEMOSYNE_MCP_ALLOWED_ORIGINS` — **optional**. Comma-separated browser
  `Origin` values to allow. Requests with **no** `Origin` header always pass;
  any `Origin` not listed is rejected with HTTP 403.

**Single value vs. list.** Both variables accept one value or several,
comma-separated (whitespace is trimmed, empty entries ignored):

```bash
# single
export MNEMOSYNE_MCP_ALLOWED_HOSTS="mnemosyne.k.example.com:*"
# list
export MNEMOSYNE_MCP_ALLOWED_HOSTS="mnemosyne.k.example.com:*, mnemosyne.example.org"
export MNEMOSYNE_MCP_ALLOWED_ORIGINS="https://inspector.example.com, https://app.example.com"
```

**SDK / CLI clients** (curl, MCP SDKs, Claude Code, etc.) send no `Origin`
header, so they are unaffected by `MNEMOSYNE_MCP_ALLOWED_ORIGINS`. They only
need their `Host` listed. Include the port wildcard (`name:*`) because clients
and load balancers frequently send `host:port`.

**Browser clients** (e.g. MCP Inspector) send an `Origin` header, so in
addition to a matching `Host` you must add the browser's origin to
`MNEMOSYNE_MCP_ALLOWED_ORIGINS`, otherwise they get HTTP 403. Note the SDK does
**not** support a bare `*` wildcard — list each origin explicitly.

**Reverse proxies.** The `Host` header the server sees is whatever the proxy
forwards (nginx `proxy_set_header Host $host` passes the original hostname).
If multiple public hostnames or ports route to the same server, list each one;
the same applies to `Origin` when browser clients arrive via different hosts.
Bare `*` is never a valid entry.

Example for a deployment behind an nginx ingress on one hostname:

```bash
MNEMOSYNE_MCP_TOKEN=<token> \
MNEMOSYNE_MCP_ALLOWED_HOSTS="mnemosyne.k.example.com:*" \
mnemosyne mcp --transport streamable-http --host 0.0.0.0 --port 8080
```

## Aliases

`remember`=`store`, `search`=`recall`, `edit`=`update`, `forget`=`delete`, `consolidate`=`sleep`, `sync-server`=`sync-serve`.

## See also

- [Getting Started](getting-started.md)
- [API Reference](api-reference.md) for the Python API
- [Generated configuration reference](api/configuration.mdx)
