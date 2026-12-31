# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [SemVer](https://semver.org/) starting from v3.1.2.

## [Unreleased]

### Added
- **Interactive CLI approval path for Hermes pending memory writes (Closes #1565, Refs #944).** Added `hermes mnemosyne pending` (`list [--json]`, `apply <id>... | --all [--bank <bank>]`, `discard <id>... | --all`) across both Hermes providers. Agent-side `mnemosyne_apply_pending` remains hidden and denied while `memory.write_approval` is enabled or unreadable. CLI `apply` and `discard` require interactive TTY `stdin`/`stdout` and `[y/N]` confirmation with no `--yes` bypass flag, refuse in-process agent tool calls, show full untruncated content and written fields with control/format/bidi/Unicode-tag characters visibly escaped, verify each record's SHA-256 digest after claiming, restore the original pending file when discard cleanup fails, preserve recorded `session_scope`/`channel_scope` and explicit `default`/profile `bank_scope` (requiring `--bank` for ambiguous legacy records and binding literal `--bank` names such as `primary` and `none`), align preview `default_scope` with Hermes-then-Core precedence, report malformed counts with a nonzero exit when `--all` finds no valid records, and expand `~` in `HERMES_HOME`. This is a confirmation step, not a security boundary: it stops the agent from approving its own writes through the memory tools, but not an agent that can run shell commands or code as the same user.
- **Linear recall explain identifies working-memory dense candidates (#1394).** When dense search completes, each working-memory trace candidate reports whether it was in the scored dense pool before fusion, even if its public similarity rounds to zero.
- **`mnemosyne_recall` exposes `veracity` and `memory_type` filters (#1476).** `Mnemosyne.recall()` and the module-level `recall()` now forward optional `veracity` and `memory_type` filters and compare non-empty values directly against recorded confidence and content-classification labels on ordinary memories (exact match, without trimming), while MCP `mnemosyne_recall` and both Hermes providers skip blank strings and trim surrounding whitespace before forwarding them, leaving unfiltered calls unchanged. Core enforces both filters before candidate limits in linear FTS and CJK/Cyrillic `LIKE` fallbacks, across episodic fact-annotation matches, and in opt-in `fact_recall()`; enhanced recall advances its cache version to 34 and bypasses cached entries on filtered linear fact-merge calls so expired sources are rechecked. Structured MEMORIA supplements are still returned alongside filtered rows when `veracity` or `memory_type` filters are set, while standalone Hermes omits canonical enrichment on filtered calls. Both Hermes providers check Core's `recall()` and `fact_recall()` signatures and refuse `veracity` or `memory_type` filters with an upgrade error on Core `4.0.0` to `4.2.5` instead of returning unfiltered matches.
- **Off switch for session-end consolidation in Hermes (Refs #1571).** `session_end_consolidation: false` under `memory.mnemosyne` (`MNEMOSYNE_SESSION_END_CONSOLIDATION=false`) skips the `sleep()` run when a session ends and leaves auto-sleep, `mnemosyne_sleep` and the reflection budget alone. On by default. The provider now logs the effective switch and reflection budget with their source, and warns when a `config.yaml` value overrides the environment variable.
- **No-capture contexts for Hermes (Fixes #1594).** `no_capture_contexts` (`MNEMOSYNE_NO_CAPTURE_CONTEXTS`) lists host contexts, such as `cron`, where turns, mirrored built-in memory writes and session-end consolidation are not captured, while recall, prefetch and explicit memory tools work. Listing a context lifts its default skip; `read_only_contexts` wins over it. Unset by default.
- **Read-only memory contexts for Hermes (Refs #1508).** `read_only_contexts` (`MNEMOSYNE_READ_ONLY_CONTEXTS`) lists host contexts, such as `cron`, where recall and prefetch keep working but writes, recall tracking and consolidation are blocked. Unset by default.
- **Leave chosen directories out of fleet bank discovery (Refs #1393).** `MNEMOSYNE_FLEET_EXCLUDE` lists directories under the fleet root that the census and federation handshake skip, so a locked foreign database no longer has to refuse every probe. Empty by default. Entries that hold the root or shared bank are ignored, and both the census report and the probe audit row record what was skipped.
- **Opt out of all MEMORIA regex extraction (Refs #1452).** Set `MNEMOSYNE_DISABLE_MEMORIA_EXTRACTION=1` to skip new MEMORIA regex rows, including opted-in legacy regex KG. Original memories and existing derived rows are kept. `MNEMOSYNE_DISABLE_REGEX_EXTRACTION` continues to disable only instructions and preferences.

- **Opt-in persistent recall provenance logging (`MNEMOSYNE_RECALL_PROVENANCE=1`).** `BeamMemory.recall()` can now append one JSONL line per call to `<db>.recall_provenance.jsonl` next to the database, one file per database so two stores in one directory never share an audit trail. Each line records the query (truncated to 200 chars of raw query text), `top_k`, and the first 20 returned memories with their tier, score, importance and timestamp; no content previews are written, so the audit trail answers "which memories shaped this answer?" without duplicating the store. The file is created with `0600` permissions regardless of umask, rotates at 1 MB into a single `.1` generation (retention is the current file plus one rotated generation, capped at roughly 2 MB), and reads examine at most the last 256 KB of the current generation. The new `mnemosyne/core/recall_provenance.py` also exposes `read_recall_provenance()` for newest-first bounded reads (`limit` is a cap, not a guarantee) and `cleanup_orphaned_provenance()` to remove the audit file once its database is gone (call it at init/upgrade time; it is not wired into recall). The flag is read per call (so it can be toggled without rebuilding `BeamMemory`) and defaults to OFF, keeping the zero-config no-surprise-writes contract. The honest cost when enabled is one small locked append per call: bounded record, per-store locks so different databases never serialize against each other, no fsync, and one `os.write` per record on an O_APPEND fd, which keeps records intact across processes on local Linux filesystems (interleaving can only happen between records, never within one); NFS and network filesystems are not supported. Every failure is swallowed and logged at debug level (fail-open), so a provenance problem never breaks recall. `explain=True` calls are intentionally not logged: the explain trace returned to the caller is already the audit surface for that call. Coverage is the linear recall path: provenance is suppressed only when `recall_enhanced()` takes its enhanced branch (`MNEMOSYNE_ENHANCED_RECALL=1`, which calls `recall()` with `_skip_provenance=True`) and on polyphonic delegation, which returns before the hook; with `MNEMOSYNE_ENHANCED_RECALL` unset, `recall_enhanced()` is a plain passthrough into `recall()` and its calls are logged. This complements the in-process recall diagnostics counters, which count signals per measurement window but do not persist query-to-result mappings.

- **`TripleStore.for_bank(bank)`** returns a `TripleStore` backed by the given bank's own `mnemosyne.db`, the same file the `mnemosyne_triple_add`/`mnemosyne_triple_query` MCP tools already read and write for that bank. Bare `TripleStore()` still defaults to its own standalone `triples.db`, unchanged, so existing callers and the existing `triples.db` are unaffected; `for_bank()` is a new way to get a store that lines up with what a bank's own MCP tools see (#548).

- **`mnemosyne doctor` now reports the vector store's write format, and warns when the stored blobs predate it.** Counting rows cannot see the dense-recall defect that a reindex repairs: blobs quantized without normalization are present, well-formed, correctly sized and fully counted, so `vec_working` and `vec_episodes` both read `complete` while every blob's norm is wrong. A wrong norm inflates raw-L2 distance regardless of direction and clamps stored-blob cosine toward zero, so dense episodic recall returns nothing useful while coverage calls the store healthy. `vector_coverage` gains a `vec_store_format` entry (`normalized`, `legacy_unnormalized`, `no_vectors`, `not_configured` or `unknown`) read from the normalized-format marker on the database's `user_version` rather than from a sample of the data, because a probabilistic verdict is not a retrieval guarantee; an unmarked store is routed conservatively, so recall stays correct, but its dense scores remain unusable until the rows are re-embedded. An unmarked store with rows warns (`vectors.legacy_unnormalized_blobs`) and offers a `reindex-vector-store` repair candidate naming `mnemosyne reindex`; a marked store is silent, and an unmarked store with no vec rows reports its format without warning because it holds no blob that could have been mis-encoded (`vec_facts` is excluded on the same grounds — it is recreated empty by a reindex and still has no writer). Read-only throughout, and a `beam` import that fails degrades the entry to `unknown` rather than to a verdict doctor cannot support.

- **A Hermes plugin-catalog directory, `integrations/hermes-catalog/`.** The catalog installs a directory, not a pip package, and a `plugin.yaml` with nothing loadable beside it installs and does nothing (hermes-agent#113851). The new directory is a thin wrapper: `plugin.yaml` (`name: mnemosyne`, `kind: exclusive`, `requires_hermes: ">=0.21.4"` and the tool list), a `pyproject.toml` whose dependencies (`mnemosyne-hermes`, `mnemosyne-memory[embeddings]`) Hermes installs into its venv and re-applies after every update, and an `__init__.py` that re-exports the package's registration hooks. The PyPI project in `integrations/hermes/` is untouched, per #859. Validated with `hermes plugins validate` at hermes-agent a08dee94, the #113851 merge on Hermes `main` rather than a released version. The `requires_hermes` floor names 0.21.4, the first Hermes release that carries both halves of the catalog path: declared Python dependencies installed and re-applied after `hermes update` (`96e8a23222`, hermes-agent#113851) and memory providers that leave core installed from the catalog automatically (hermes-agent#114569). Both landed on Hermes `main` after the 0.21.3 release (tag v2026.9.14) and are not in it, so a 0.21.3 install would load this plugin without the install path. Hermes refuses to load the plugin when the running version fails this specifier, so the gate fails closed below 0.21.4 by design; bump the floor only to a release that contains both behaviours, and only once that release is published.
- **Multi-token SSE auth with per-agent identity (`MNEMOSYNE_MCP_TOKENS`, issue #761).** The SSE and Streamable HTTP MCP servers accept a JSON object of named bearer tokens; each client authenticates with its own token, and in this opt-in multi-agent mode the matched token's name is the **authoritative** author identity on memories that client creates — a conflicting client-supplied `author_id` is rejected before any write (a matching or omitted `author_id` is fine). Non-string JSON names/secrets fail at startup instead of being coerced. Enables one instance to serve several agents with distinct audit attribution and per-agent token rotation/revocation. The session's identity is bound through the transports' native session ownership: the matched token name is exposed as an authenticated principal, so a request for a session presented with a different valid token is rejected exactly as if the session did not exist (SSE via `SseServerTransport._session_owners`, Streamable HTTP via the stateful session manager's principal check), and the binding is dropped on disconnect. Setting the variable to an empty or whitespace-only value fails at startup on every host (loopback included) instead of silently falling back to the legacy token, as do empty mappings, duplicate names (exact JSON duplicates and names colliding after whitespace normalization), and duplicate secrets; because the variable is evaluated before the loopback bypass, a valid mapping opts into multi-agent mode on every host — bearer auth with per-agent identity is enforced even on loopback. Single-token `MNEMOSYNE_MCP_TOKEN` is unchanged and fully backward compatible: it authenticates requests but binds no session-owning principal and introduces no author identity (explicit `author_id` / `MNEMOSYNE_AUTHOR_ID` keep their prior precedence).

- **The MCP tool surface now declares its per-call `bank` parameter.** `_resolve_bank()` has always read `arguments["bank"]` before falling back to `MNEMOSYNE_MCP_BANK`, so 24 of 29 handlers already routed each call to its own `Mnemosyne(bank=...)` instance rather than the process-global default. Only three schemas said so, which left the capability undiscoverable: a conforming MCP client cannot use a parameter that is not advertised, and a client validating arguments against the published schema may strip it. Every MCP-served tool that routes on it, 25 of the 29 the dispatcher handles, now declares `bank`, so a single MCP server can serve more than one tenant through its documented interface. Nothing about the runtime changed and calls that omit `bank` behave exactly as before.

  The four `mnemosyne_shared_*` tools are deliberately excluded: they operate on the shared surface database, which is one global store, and advertising a tenant bank there would promise an isolation that does not exist. `mnemosyne_validate` keeps its own `bank` parameter, which selects `private` or `surface` rather than a tenant partition; that collision predates this change and is left alone rather than repurposed under a shipped name. The persona, sync and `mnemosyne_triple_end` schemas are Hermes-provider-only and are not served over MCP, so they do not declare a bank either.

- **Hermes runtime-Python discovery (#938).** `mnemosyne-hermes runtime-python --json` reports the validated Python interpreter selected for Hermes, or fails closed when it cannot identify one. `--hermes-home` scopes discovery to that deployment; `--python` explicitly selects an interpreter.

- **`mnemosyne_apply_pending` now replays approved writes by their staged action.** Pending batches stage the complete normalized operation (memory_id, replacement_id, and action-specific fields) and return raw pending IDs (`staged`, forwardable verbatim to `mnemosyne_apply_pending`); action metadata is exposed through the additive `staged_actions` field. On apply, `update` mutates only the supplied fields on the existing row, `forget` deletes, and `invalidate` preserves `replacement_id` chaining — instead of re-running every approved op as a content-based remember. A failed operation never deletes its pending record, so no approved write is silently lost. Both Hermes provider surfaces (`hermes_memory_provider` and `mnemosyne_hermes`).

  Staged records are bound to the Hermes scope they were staged from. Because approval can arrive after `on_session_switch()` has rebound the provider Beam, a record staged in one session could otherwise be committed or applied under whichever session happened to be active at approval time — including `update`/`forget`/`invalidate`, where the mutation is session-scoped SQL. Each pending record now carries the effective Beam `session_id` and `channel_id`; replay restores that scope on the live Beam for the duration of the operation, under the Beam access lock, and reports the switch through `session_redirected_from`/`session_replayed_into` plus a `session_redirected_count`. The redirect is never silent. Records staged by an earlier release (no recorded scope) replay through the active Beam, and a rejected operation still leaves its pending record in place.

  The two provider surfaces now return the same staged response shape, including the `pending_ids`/`count` compatibility aliases the legacy surface has always documented, and replayed `forget`/`invalidate` emit the same audit events as the direct handlers (`source_tool="mnemosyne_apply_pending"`, with `replacement_id` metadata for invalidation). Root-provider tool calls and memory-write callbacks now share that replay lock too, so a concurrent callback cannot write under the replay's temporary staged session/channel; the lock is reentrant so `mnemosyne_apply_pending` can enter scoped replay from normal tool dispatch (#1005).

- **Memory operations now support granular author stamping.** Tool calls can specify `author_id` and `author_type` arguments per-call for precise provenance; batch operations can define a default author for all staged writes; and the consolidation process now persists the author at the row level, inheriting the source attribution only when every source row agrees on the complete `(author_id, author_type)` pair — on any mismatch both fields fall back to the BEAM identity together, so a consolidated summary can never mix halves of two different identities. Complements #923.
- **BEAM initialization status is now available through the additive public Python `BeamInitResult`.** It reports the configured embedding dimension, any dimension mismatch, and immutable stored dimensions for each vector table.
- **Multimodal memory: images, video, audio and documents become recallable memories (RFCs 0002, 0003, 0004).** `BeamMemory.remember_media(ref)` takes a reference to a piece of media, registers it, understands it, and writes what it found back as ordinary memories that hybrid recall already understands, each located in the source. Nothing about text recall changes.

  | Modality | How it is understood | Needs |
  |---|---|---|
  | Image (png, jpg, gif, webp, …) | Vision model via `POST /chat/completions` with an `image_url` part; `caption` and `ocr` moments | `MNEMOSYNE_MODALITY_VISION_MODEL` |
  | Audio (mp3, wav, m4a, flac, ogg, …) | `POST /audio/transcriptions` with `verbose_json`; timed `transcript` moments, at most `max_moments` contiguous windows | `MNEMOSYNE_MODALITY_AUDIO_MODEL` |
  | Video (mp4, mov, webm, mkv, …) | ffmpeg samples up to 8 frames sent to the vision model in one call as timed `shot` moments; the soundtrack goes through the audio path | `ffmpeg` on PATH; `MNEMOSYNE_MODALITY_VIDEO_MODEL` (falls back to the vision model) and optionally the audio model |
  | Document (txt, md, docx, pptx, epub, pdf) | Read locally, no network and no model: text packed into ~1500-character `page` passages with char, slide, chapter or page spans. A PDF page with no text layer is rendered and sent to the image model | Nothing for text formats; the `media` extra for PDF |

  Every path is behind `modality_enabled` and degrades rather than fails: a missing model, a missing ffmpeg or a missing extra registers the asset as `unavailable` with a warning that says which.

  The stack is additive throughout. Two sidecar tables, `media_assets` and `media_moments`, are created `IF NOT EXISTS` by their own store when a bank is opened, so existing databases acquire them with no migration step and no change to any existing table. The only new dependency is optional: `pip install 'mnemosyne-memory[media]'` adds `pypdfium2` and `pillow` for PDFs. Video uses the system `ffmpeg` binary when present.

  It is off unless configured. `modality_enabled` defaults to `false` and every endpoint and model key defaults to empty, so an installation that does not opt in behaves exactly as before. The provider seam is named after the protocol rather than a vendor: `MNEMOSYNE_MODALITY_BASE_URL`, `MNEMOSYNE_MODALITY_API_KEY`, `MNEMOSYNE_MODALITY_VISION_MODEL`, `MNEMOSYNE_MODALITY_VIDEO_MODEL`, `MNEMOSYNE_MODALITY_AUDIO_MODEL` and `MNEMOSYNE_MODALITY_TIMEOUT` point it at any OpenAI-compatible endpoint, and a second backend can be added without inheriting the first one's name.

  `remember_media()` returns a `MediaIngestResult` rather than a bare id, because the ingest path degrades in stages and the caller needs to see which one it landed on: `ok`, `partial`, `unavailable` or `refused`. `unavailable` is a success, not an error. It means the asset was registered and can be described later once a provider is configured.

  Supporting pieces: `ContentResolver` with a `BlobResolver` implementation gives the blob store a reader, so a stored reference can be turned back into bytes; `remember()` accepts an explicit `memory_type` that overrides the content classifier and `dedupe=False` for callers that must write a row per call, both defaulting to current behaviour, with an unrecognized `memory_type` logging a warning and falling back to classification rather than writing a bad value; and `mnemosyne doctor` grows a media orphan check that counts both orphan kinds while treating only one of them as a warning, reporting reference columns only and never user content.
- **Native MCP Streamable HTTP transport for `mnemosyne mcp`.** `--transport streamable-http` (alias `http`) serves the modern MCP `http` transport on a single configurable endpoint (`--path`, default `/mcp`) that handles GET, POST, and DELETE, so clients POST JSON-RPC directly to it with no `/messages` route to proxy. Responses stream via SSE upgrade by default or are JSON-only with `--json-response`. Auth policy matches SSE: loopback binds need no token; non-loopback binds require `MNEMOSYNE_MCP_TOKEN` bearer auth. A non-loopback `streamable-http` bind exposes the selected local SQLite-backed memory bank to network clients and additionally requires `MNEMOSYNE_MCP_ALLOWED_HOSTS`, with `MNEMOSYNE_MCP_ALLOWED_ORIGINS` optionally restricting browser origins. Tracks #598 (this PR: #749); thanks @ekinnee for filing the issue and for the implementation (PR #599) shipped in the same window.

- **`MNEMOSYNE_JOURNAL_MODE` overrides the SQLite journal mode for store connections.** WAL readback on Linux containers over macOS virtiofs intermittently surfaces as `database disk image is malformed` at every open; deployments on such filesystems can now set `MNEMOSYNE_JOURNAL_MODE=delete` (or any sqlite journal mode) and the sync client (it rides the beam connection) and every connection that sets a journal mode (memory, beam, query cache, veracity consolidator) honors it. Only `wal` persists in the database file; every other mode is per-connection and reverts to SQLite's default (`delete`) on reopen, so each connection re-applies the mode rather than relying on persistence. WAL remains the default; the value is trimmed and lower-cased, unset or blank falls back to `wal`, and non-blank invalid values warn and fall back to `wal`. `memory` and `off` remove disk-backed rollback protection and can corrupt the database after a crash.
- **Report-only `mnemosyne migrate --dry-run`.** `migrate_311_tables(db_path, dry_run=True)` opens the bank read-only (`mode=ro` + `PRAGMA query_only=ON`), executes no DDL and commits nothing; the returned report carries `would_add` / `tables_would_add` / `indices_would_add` describing the pending DDL (all zero/empty when the bank does not exist). `mnemosyne migrate --dry-run` prints the pending DDL without writing. The read-only behaviour is proven by fingerprint tests: the ordered `sqlite_master` rows, `PRAGMA user_version`, and the on-disk byte size are identical before and after a dry run, including on a WAL-mode bank with a committed seed write. The existing E6 `migrate(dry_run=)` semantics are unchanged.
- **MCP clients can now retire canonical facts with `mnemosyne_forget_canonical` (#723).** The tool is discoverable and callable by default over MCP; retirement removes the current slot from active recall while preserving it as history.
- **`MNEMOSYNE_MODEL_CACHE_DIR` relocates the local GGUF cache (#708).** The ~656 MB consolidation model was pinned to `~/.hermes/mnemosyne/models`, so the only way off a small home partition was a symlink. The variable is environment-only and read at import, matching `MNEMOSYNE_LLM_REPO` / `MNEMOSYNE_LLM_FILE`; unset or blank keeps the historical path, `~` is expanded, and the value is used for the cached-file lookup, the directory creation and `hf_hub_download` alike. Existing models are never moved, copied or deleted. An explicitly set path is authoritative: when it cannot be created or written to, the local GGUF attempt fails with an error naming both the variable and the selected path rather than silently falling back to the default, which would reinstate the location the user moved away from. The error is logged as well as raised, because the download path degrades to AAAK on any exception and a raised message alone would never reach the user.
- **CLI version reporting (#642).** `mnemosyne --version` / `mnemosyne version` and `mnemosyne-hermes --version` / `mnemosyne-hermes version` report installed distribution versions without initializing Mnemosyne data. `hermes mnemosyne version` now reports both core and Hermes-provider versions.
- **Embedding dimension in doctor diagnostics.** `collect_runtime_diagnostics` (surfaced by `mnemosyne doctor`) now reports the resolved `embeddings_dim` alongside `embeddings_model`, so operators can confirm their `MNEMOSYNE_EMBEDDING_DIM` / model-table resolution without inspecting a traceback. Complements the fail-loud unknown-model resolver (#521); the version bump is deferred to that PR to avoid a duplicate bump.
- **Success-path coverage for the explicit-dimension contract (follow-up to #521).** The unknown-model-plus-explicit-dimension path (the mxbai-via-custom-endpoint scenario) now has end-to-end coverage proving a clean boot through `init_beam()` with `vec0` tables dimensioned at the explicit value, alongside tighter resolver-level assertions. README, the Hermes guide and the configuration reference now carry a privacy note matching the actual routing: a custom (non-OpenRouter) `MNEMOSYNE_EMBEDDING_API_URL` routes to that endpoint directly, while on the OpenRouter URL or its default only an API-shaped model name (`openai/*`, `text-embedding*`) or `MNEMOSYNE_EMBEDDINGS_VIA_API` routes; either way the service receives both memory text and recall query text, so local-embedding profiles are preferred for privacy-sensitive deployments. Credentialed embedding requests now require an `https://` endpoint and refuse to follow redirects (urllib would forward `Authorization` verbatim to the redirect target), so the credential and the embedded text can never travel over cleartext or to a third-party authority; both refusals fail loud instead of degrading to keyword-only recall.

### Changed
- **Wheel-dependent extras are limited to Linux, macOS, and Windows.** On other systems, including FreeBSD, OpenBSD and Android on Python 3.13 and later, the `llm`, `embeddings` and `sync` extras select no packages, and `all` also leaves out `mcp` and `anyio`; request `mnemosyne-memory[mcp]` explicitly where available. Android on Python 3.12 and earlier identifies as Linux, so the extras still select their packages there. Sync backend errors give direct-install guidance on those systems, and the sync docs warn that all syncing clients must use the same encryption backend, because Fernet and PyNaCl payloads are not interchangeable.

### Fixed
- **Restore on Windows refuses an existing database with guidance (Fixes #1600).** The default restore and emergency restore always failed there with `WinError 5`, which the CLI showed only as `restore_failed`, because their own writer lock kept the target open during the rename. They now leave an existing database unchanged and say to restore to a new path or use `--offline`. A database created at the new path while the backup is being staged is refused too, not overwritten.
- **Pending memory writes keep their author (Fixes #1616).** A `remember` staged for approval now records `author_id` and `author_type` at staging time, when the provider resolves an identity, both replay paths store them, and `hermes mnemosyne pending` shows them. `mnemosyne_batch` `remember` operations now also store the author when they write directly, as `mnemosyne_remember` already did. Records staged earlier and rows already stored are unchanged.
- **Pending CLI replay no longer applies a write to the wrong session or database (Fixes #1614).** `pending apply` leaves `forget`, `invalidate` and session-scoped `remember` records without a stored session pending. New records name the database they were staged for, and replay into another one is refused unless `apply` names a target with `--bank`. Ctrl+C during `apply` or `discard` no longer strands a hidden `.claim` file.
- **An unreadable `memory.write_approval` setting no longer turns write approval off (Refs #944).** With a damaged `config.yaml` (broken YAML, invalid UTF-8 or wrong structure), `mnemosyne_remember` and `mnemosyne_batch` wrote straight to the bank instead of staging. On hermes-agent 0.19.0 this happened when the file was already damaged as the process started, or when its `memory` section had the wrong shape at any time; on 0.18.2 and 0.13.0 it also happened when the file broke while the process was running. Both providers now stage those writes, as they already denied agent replay, and mark the result `"reason": "write_approval_unreadable"`. Hosts that never enabled approval also get pending writes while the setting cannot be read. A readable setting that is off, a missing `config.yaml` and a host without `hermes_cli` behave as before.
- **Vector inserts read the quantization type from the table DDL.** `_vec_table_insert` resolved the type through `_effective_vec_type`, whose `vec_episodes` availability probe degrades to float32 on a transient failure; a consolidation could then send a raw float32 vector to an int8 `vec_working` table, which SQLite rejected without writing a row (`OperationalError: Inserted vector for the "embedding" column is expected to be of type int8, but a float32 vector was provided`). It now uses `_vec_table_type_strict`, the DDL-read contract the episodic KNN path already applies. The success path is unchanged.
- **Recall returns the stored trust tier on episodic results.** Python and MCP recall include `trust_tier`, which is `null` when the stored value is NULL, and Hermes Prefetch labels `DERIVED`, `EXTERNAL_WRITE` and `IMPORTED` memories.
- **New episodic consolidation rows retain source-derived trust provenance.** Direct consolidation uses the same source-to-trust mapping as working-memory writes; sleep summaries from both LLM and heuristic paths store `DERIVED` instead of the schema default `STATED`. Existing rows retain their stored values.
- **LLM conflict checks honor explicit provider request options (#1325).** Explicit `MNEMOSYNE_LLM_MAX_TOKENS` and `MNEMOSYNE_LLM_EXTRA_BODY` now reach both HTTP transports; the unset conflict-check token budget remains 512. Extra bodies containing nonfinite JSON numbers are ignored before either transport serializes the request. Optional `MNEMOSYNE_CONFLICT_LLM_EXTRA_BODY` replaces shared provider options for a separate conflict endpoint; `{}` or blank suppresses them. Documentation distinguishes the conflict-request fallback from the existing consolidation import error for non-integer token values.
- **Polyphonic recall looks past a run of near-duplicates (Fixes #1283).** With `MNEMOSYNE_POLYPHONIC_RECALL=1`, near-duplicate memories could fill a voice's candidate window, so recall returned one of them and none of the distinct matches ranked behind them. When that leaves recall short of `top_k`, each voice that filled its window is now asked once more, for a window eight times as wide, and distinct matches from it are added. Results of the first pass keep their scores, and the diversity threshold and recall filters are unchanged. The wider window is a hard bound: recall can still return fewer than `top_k` when the near-duplicates run past it. Cached enhanced-recall results from before this change are not reused for polyphonic recall.
- **A failed restore rollback now keeps the post-replace integrity failure as its cause (Refs #1600).** When post-replace `integrity_check` fails in `restore_backup()` and copying or syncing the preserved original back raises `OSError`, the raised `OSError` now chains the `_RestoreRefusedError` integrity failure as `__cause__` instead of hiding it. The Windows existing-target lock/replace contract remains unchanged.
- **Importing `mnemosyne.core.memory` no longer creates or migrates the default bank.** Schema initialization now happens on explicit bank initialization or first use instead of at module import, so a diagnostic dry run against a separate bank (or any read-only import) leaves an absent default bank absent and an existing default bank byte-for-byte identical.
- **The MCP server reuses its SQLite connection again (follow-up to #1584).** A dropped `Mnemosyne` instance stayed alive in a reference cycle until the next collection, so each tool call opened a new connection and every eighth one ran a full garbage collection.
- **Filtered recall no longer drops episodic vector matches behind closer ineligible rows (Fixes #1590).** The sqlite-vec episodic KNN search now applies the recall eligibility predicate before its `k` limit via a `rowid IN (SELECT rowid FROM episodic_memory WHERE ...)` pre-filter, so closer rows excluded by `veracity`, `memory_type`, `source`, scope, or date filters can no longer crowd out matching episodes.
- **The Hermes cron header is stripped completely (Fixes #1593).** A `[SILENT]` or `[CRON_FAILURE]` token inside the scheduler header ended it early, so the rest of the delivery instructions could be saved as a user memory when `cron` was removed from `skip_contexts`. Affects both Hermes providers.
- **A configured fleet root that does not exist no longer lets conflict rows through unchecked (#1540).** When `MNEMOSYNE_FLEET_ROOT` cannot be listed, for example because of a typo or a path that no longer exists, the federation handshake now refuses the insert and records a `scope_error` instead of proceeding without checking any bank. Banks without a configured root are unchanged.
- **An unrecognised Hermes `memory.write_approval` value now logs a warning (Refs #1588).** Values such as `maybe` or the integer `1` still count as off.
- **Upgrade note: with `memory.write_approval: true`, the agent no longer applies pending proposals (#944).** Use `hermes mnemosyne pending` from an interactive terminal to list, apply, or discard them (#1565).
- **Hermes agent-side pending replay is denied while `memory.write_approval` is enabled (#944).** Both providers hide `mnemosyne_apply_pending`, reject normal and direct handler calls before pending-file access, and stop instructing the agent to self-approve staged remember/batch writes. Pending proposals remain unchanged; this containment does not provide a trusted human approval/replay UI or extend approval gating to every durable mutation. Approval-OFF replay is retained. Replay is also denied when the setting cannot be read; staging keeps its existing configuration resolution.
- **A pending auto-sleep no longer runs after its Hermes home turned read-only without a profile name (Refs #1586, #1567).** With `profile_isolation` on, a binding made before the host could name the profile stayed writable when the home was re-initialized read-only under a profile.
- **Hermes read-only consolidation and per-home `profile_isolation` follow-ups (Fixes #1552).** Session-end consolidation workers use the ending session's captured database and session arguments instead of re-checking the current binding's read-only state, and deferred auto-sleep checks both the originating slot and that home's current binding read-only policy rather than another home that became active later. `MnemosyneMemoryProvider` scopes initialization routing to the initializing thread/context so concurrent callers keep their own turn bindings, tracks `profile_isolation` and its `Mnemosyne` wrapper per Hermes home while preserving inheritance for homes without an explicit `profile_isolation` setting, and selects the initializing home's bank when initialized during another home's turn.
- **A disk error while checking vector support is no longer reported as `no such savepoint: vec_type_probe` (Fixes #1579).** When SQLite ends the transaction during the check, startup now fails with the original error, such as `disk I/O error`.
- **Two memory instances built on one thread no longer hang the process (Fixes #1584).** Core gave every `BeamMemory` and `Mnemosyne` instance built on a thread the same cached SQLite connection, so using two of them from two threads could deadlock. While an instance holding the cached connection is alive, a further instance for the same database now opens its own. As a result it no longer sees the other instance's uncommitted writes, and SQLite arbitrates their concurrent writes. A single instance per thread behaves as before, and `close_thread_connection` also releases the additional connections.
- **Hermes providers initialized on one thread no longer share a SQLite connection (Fixes #1582).** Core reuses one cached connection per thread and database, so two providers for the same database used one connection behind separate locks, and an annotation read in one could deadlock against a remember in the other. Both Hermes memory providers now give each private and shared-surface Beam its own connection and restore the thread's cached connection afterwards. A failed initialization rolls back and closes the connection it opened.
- **Skip hedged and conditional English preference matches (Refs #1501, #1503).** Keep the source text without asserting a preference for “I don't think I like …” or “If I like …”.
- **Use the current same-session taste in MEMORIA preference retrieval (Refs #1502).** Hermes prefetch no longer presents an earlier “I like …” as current after “I hate …” for the same object. Stored history is unchanged.
- **A large `top_k` no longer drops every episodic vector candidate (Fixes #1576).** From `top_k` 1366 up, recall asked sqlite-vec for more neighbours than its limit of 4096, logged a warning and continued without the episodic vector arm. The request is now capped at 4096.
- **Saving a setting no longer wipes a `config.yaml` that cannot be read (#1157).** `config set`, `config migrate` and `profile apply` used to treat such a file as empty and replace it with only the new values, which dropped every other setting in it, such as `llm_enabled: false` or `wm_hard_expiry: false`. They now leave the file unchanged and say which file to fix. A file that holds something other than `key: value` settings is refused the same way.
- **Skip "never ever need to" and line-wrapped "never be required to" (Fixes #1573).** MEMORIA no longer stores these negated English obligations as active instructions.
- **Working memory that was never summarised is no longer deleted because of its age (#1406).** A write after an idle period removed every unconsolidated row older than `wm_ttl_hours`. The TTL now only controls consolidation eligibility; the per-session item limit is unchanged. To keep the old behaviour, set `MNEMOSYNE_WM_HARD_EXPIRY=1` or `wm_hard_expiry: true`. It deletes unsummarised content. Without it, each session keeps up to `wm_max_items` unpinned unconsolidated rows (pinned rows are not counted), and consolidated originals are kept as before, so expect larger databases. Run `mnemosyne sleep` regularly so rows get summarised; it does not bound database size.
- **Skip negated English requirements introduced by `won’t` and `no longer` (#1506).** MEMORIA omits the negated obligation and still records a separate requirement that follows in the same sentence.
- **MEMORIA extraction respects negation and quotations (Refs #1501).** "We don't need to ..." no longer becomes an active instruction, a requirement that follows it in the same sentence is kept, and quoted speech is no longer stored as the user's own preference.
- **The generated Hermes wrapper no longer fails to load when another thread imports during activation (Fixes #1495).** It now scans a snapshot of `sys.modules`. Existing installs keep the old wrapper until it is regenerated: after updating `mnemosyne-hermes`, run `mnemosyne-hermes install --mode wrapper --force --python <venv python>`.
- **Sync and hygiene deletes remove `memory_validations` history too (follow-up to #1556).** Both now delete and redact the same rows as forget, unless a copy of the memory survives in another tier.
- **`mnemosyne_validate` delete works with an older Core again (follow-up to #1556).** The standalone Hermes plugin no longer requires a helper that released Core versions do not have. On those versions it also redacts conflict rows that quote the deleted memory.
- **A conflict verdict now applies only to the memories the validator read (Refs #1554, #1555).** Sleep consolidation and the cross-session resolver re-check both texts in the supersession transaction and leave a pair that changed during LLM validation unresolved; sleep still summarises both rows and does not validate that pair again. The resolver also looks up the replacement in the bank it reviewed, so a private working row with the same id can no longer make it expire both the old memory and its replacement. `invalidate()` accepts an optional `replacement_bank`.
- **Forgetting a memory removes or redacts its `memory_validations` history (Fixes #1556).** Rows keyed by the forgotten ID are deleted, and `llm_conflict` rows under another memory that name it as `replacement_id` have `new_content` cleared, so sleep conflict verdicts cannot keep the forgotten text. `mnemosyne_validate` with `action: delete` runs the same cleanup when no tier parent survives, before recording its own delete row.
- **The cross-session conflict resolver no longer retires memories without a record or on heuristics alone (Refs #1218).** Each supersession now writes a `memory_validations` row in the same transaction and is rolled back if that row cannot be written. With `MNEMOSYNE_LLM_CONFLICT_DETECTION` off, an apply now only counts candidate pairs, as sleep consolidation already does; enable the flag to resolve them.
- **The federation handshake no longer re-walks the fleet for every queued conflict pair.** A queue drain now shares one bank enumeration, taken outside each probe's time budget and refreshed on long drains, and probes and settles one pair at a time; a bank created mid-drain can be missed until the refresh. One drain per bank and handshake setting runs at a time in a process (a caller inside its own transaction still drains inline), so a thread that queues a conflict during a drain returns before that pair is settled. A pair refused repeatedly, such as by an unreadable database under the fleet root (#1393), waits 60 s, doubling to 15 min. A pair already recorded leaves the queue, and one superseded while queued is recorded as resolved.
- **Small fixes to the conflict queue drain (Refs #1545).** The wait for a refused pair is forgotten once its queue row is gone. A caller that pins `federation_probe` no longer joins a drain that follows the environment, so that drain no longer settles its pair after the handshake is switched off; a separate drain running with it off still can. The reverse still coalesces: with the handshake on, a caller that follows the environment joins a drain pinned on. A bank without the unique pair index gets a non-unique one when a drain first settles a pair, so the lookup no longer scans `conflicts`.
- **Concurrent embedding callers no longer wedge the embedding path (Refs #1543).** Lazy `TextEmbedding` construction is double-checked and both embed call sites are single-flight; a failed model load is shared with waiting callers for a 30 s cooldown instead of being retried once per caller. Batch embeds hold the flight lock for the whole batch, so a recall query can queue behind a large batch.
- **A question is no longer stored as an instruction or a preference (#1527).** “Do I need to archive the draft?” was saved as both and could come back as the user's preference. English and German questions that end with a question mark are now skipped. The check is a word-list heuristic: some questions are still saved (“Were people told I need to archive the draft?”), and a requirement without its subject that is followed by a question can be skipped (“Muss den Entwurf immer archivieren, kannst du helfen?”). Entries already stored are not removed.
- **Preserve relevant long notes with CJK bigram recall (Refs #1491).** The opt-in working-memory scorer uses query coverage when a longer note matches at least two adjacent Han bigrams or complete Katakana terms. The default scorer is unchanged.
- **Recall no longer repeats the episode full-text search once per candidate (#1518).** The final rank pass streams a single `MATCH`, which cuts seconds off recall for long queries. Returned rows and ranks are unchanged.
- **Apply Hermes host LLM opt-in at consolidation time (Refs #586).** The active Hermes profile setting takes precedence over Core YAML and the environment. Edits take effect on the next consolidation run without a restart. A profile opt-in covers the Hermes adapter only; adapters registered by other hosts need the Core setting. `MNEMOSYNE_FORCE_LOCAL` now also keeps fact extraction and model refresh off the remote endpoint. Config writes replace the file in one step, so its folder must be writable as well. The new file keeps the old one's access list (Linux POSIX ACL, macOS ACL, Windows DACL). Writes stop with an error if the file has another hard link, or if they cannot keep its owner, group or access list. Windows has no owner check. A permission change made in the instant before the file is swapped cannot be detected.
- **Clarify `hygiene clean --action` errors (follow-up to #1484).** The CLI now reports a missing value or lists the allowed actions for an unknown value instead of reporting `hygiene_clean_failed`.
- **Extract more explicit date formats into event_date (Refs #1446).** Support DD.MM.YYYY (day-first, including D.M.YYYY), D Month YYYY (full or abbreviated month, optional ordinal suffix), YYYY/MM/DD and Month YYYY (month precision). Ambiguous NN/NN/YYYY interpretation and recall's date filters, which still use write time, are outside this change.
- **Keep the first date of dotted date ranges and parse German-style day names (follow-up to #1449, Refs #1446).** A range such as `10.5.2026-2026-06-11`, `10.5.2026-2026/06/11` or `10.5.2026-June 2026` now always yields its first date, also when an invalid dotted date appears earlier in the text. `2. September 2026` and `2.September 2026` are parsed at day precision. An impossible day-first date such as `31 November 2026` no longer hides a later valid one. A bare `may`/`mar` before a 4-digit number only counts as a month when capitalised (`May 2026`), so prose like `results may 2026 differ` gets no event_date. A dotted date inside a multi-piece compound token such as `pkg-2-10.5.2026` is no longer extracted, also when the token is longer than 64 characters.
- **An invalid second date of a dotted range no longer hides a later valid date (Refs #1446).** A dotted date followed by `-` and an impossible date in any supported form, such as `10.5.2026-2026-02-29`, `10.5.2026-2/30/2026`, `10.5.2026-31 February 2026` or `10.5.2026-29.2.2026`, no longer counts as a range. Any other valid absolute date in the text is now returned instead, such as `11 June 2026` in `10.5.2026-2026-02-29; confirmed 11 June 2026`. Without one, the dotted first date is still returned as before. A range with a valid second date keeps its first date.
- **Filter Hermes CLI skill-preloaded machine envelope turns (Refs #1414).** Both Hermes memory providers drop skill-preloaded machine envelopes (`Skill '…' preloaded and active…`) instead of storing them as user memories, while keeping genuine human inquiries about skill preloading intact.
- **Resolve Hermes persona files from the configured Hermes home (follow-up to #1437).** Persona-file lookup now checks `PERSONA_FILE`, `MNEMOSYNE_PERSONA_FILE`, the active provider `hermes_home`, `HERMES_HOME`, and the host Hermes home before falling back to the default location (including Windows `%LOCALAPPDATA%\hermes` when present). When a Hermes home is configured, lookup no longer falls back to `~/.hermes/memory/persona.md` if that home's `persona.md` is missing; cached persona state is cleared on path changes or missing/unreadable files, and read failures log a warning.
- **Reject unknown hygiene cleanup actions (Refs #1233(e)).** Core and MCP validate the existing `delete`/`archive`/`flag`/`keep` allowlist before bank access, even for empty candidates or previews. CLI typos now fail with a nonzero exit instead of reporting successful cleanup. Per-candidate behavior and delete force/confirmation guards are unchanged.
- **Include committed WAL pages in the E6 pre-migration backup.** The backup is taken with SQLite's online backup API instead of copying the main database file, so rows that are still only in the `-wal` file are no longer missing from the recovery copy.
- **Report working-memory rows without compatibility embeddings (Refs #1465).** Diagnose now counts rows without an entry in `memory_embeddings`, including when the sqlite-vec table is unavailable. Its complete-coverage finding applies to all working rows only when that count is zero. The existing `vec_working` backfill and embedding-disabled behavior are unchanged.
- **Reject truncated Hermes host and llama.cpp responses (follow-up to #1450).** Consolidation discards partial responses with explicit `finish_reason=length` and uses its existing fallback.
- **Restore a quiesced WAL bank after backup or verify (follow-up to #1304 and #1384).** `mnemosyne restore --offline` lets SQLite clean up leftover WAL sidecars before replacing the target. Stop all bank clients for the entire restore. The default and emergency restore still refuse existing WAL sidecars.
- **Keep matching memories in a full FTS pool (Refs #1447).** Linear recall with an explicit date or source filter fills the working and episodic FTS pools with eligible rows. When filters exclude every FTS match, recall uses the existing fallback rules without ranking the excluded rows. Enhanced recall refreshes cached results.
- **The Hermes installer no longer treats a missing sqlite-vec as a missing core.** The runtime already continues without it. The interpreter probe was importing `sqlite_vec`, so a lexical install looked absent and the installer retried a native extra. The probe also runs the interpreter isolated from the working directory, so a Mnemosyne checkout beside the installer cannot pass for an installed core.

## [4.2.5] - 2026-12-06

### Deprecated
- **`mnemosyne-browser` is deprecated and will be removed in a future release.** The optional memory browser dashboard now warns on startup. Use `mnemosyne recall` to search memories.

### Security
- **A non-loopback memory-browser bind now requires a bearer token (GHSA-7jmg-fvww-4h79, GHSA-2x89-cm6r-322h).** The dashboard serves every memory bank without authentication, and its `Host` check only stops DNS rebinding: a `Host` header is client-controlled, so any network client could still read the store. `mnemosyne-browser` now refuses to start on a non-loopback `--host` unless `--token` or `MNEMOSYNE_BROWSER_TOKEN` is set, and every request must then present that token as `Authorization: Bearer <token>` or `?token=`. The default loopback bind and its tokenless behavior are unchanged. The warning notes the connection is plain HTTP and needs TLS or an SSH tunnel.
- **Memory browser escapes all rendered values (GHSA-g8jq-6cjq-ppw7).** The search query, the detail page id, and every stored memory field were written into HTML without escaping, so a crafted link or memory content could run script in the browser's origin and read every memory through `/api/search`. All values are now HTML-escaped, detail links are URL-encoded, responses carry a nonce-based Content-Security-Policy, and requests whose `Host` header is not local (or the explicit `--host`) are rejected to block DNS rebinding. Thanks to @orshih6 for the report.

### Added
- **`mnemosyne_recall` tool exposes `from_date`, `to_date` and `source` (#1447).** `recall()` already accepted these filters but neither the Hermes nor the MCP tool could pass them. They are optional and forwarded only when non-blank, so existing calls are unchanged. `from_date`/`to_date` bound the write time (`timestamp`), not the event date (#1446). The upper date bound for ordinary memories includes the full final day, and nonblank source tags match verbatim. Standalone Hermes omits canonical enrichment on filtered calls. Episodic fact matches respect write dates and source tags. The opt-in fact merge checks active, visible source memories against these filters. Consolidation tracks repeated mentions per source so they can be returned when every mention is attributable. Older records with ambiguous attribution remain ineligible for filtered recall. Enhanced recall bypasses cached results on filtered calls with the linear fact merge enabled so expired sources are rechecked. Structured MEMORIA supplements retain their existing eligibility.
- **Hermes reports how background consolidation ended (#1289).** Auto-sleep and session-end log the outcome and elapsed time, including completions after the caller stops waiting. The diagnostic includes consolidation counts for known outcomes and the exception type on failure.
- **Shared MCP self-hosting with Docker.** Builds the checked-out source with local embeddings as a non-root container, documents stopped backup/ownership migration for existing root-owned volumes, preserves data and model cache in volumes, and provides Streamable HTTP deployment examples for an existing proxy, direct LAN HTTP and optional Caddy HTTPS. Named bearer tokens identify trusted agents sharing one memory; they do not provide tenant isolation. Includes bounded embedding readiness, container acceptance checks, client recipes and a disabled manual image-publication workflow. Compose defaults change from public SSE to loopback-bound Streamable HTTP and require named tokens plus allowed Hosts; existing deployments must update their configuration.
- **Opt-in position filter for regex entity extraction (#741, #1129).** `MNEMOSYNE_ENTITY_POSITION_FILTER` is OFF by default and read per call; `1`, `true`, `yes` or `on` enable it (case-insensitive, ignoring surrounding whitespace). For the fallback single-capitalized-word pattern, it rejects words after a position boundary, contraction stems and words opening quoted phrases followed by an ASCII lowercase letter. Boundaries include the start of text, `.`, `!`, `?`, `:`, `;`, `…`, LF (`\n`), CR (`\r`), and a line-opening bracketed uppercase speaker label followed by a space or tab; names after `:` or `;` may be filtered even within a sentence. Horizontal spaces/tabs are accepted before that lowercase word, and opening curly quotes are handled like straight quotes at sentence starts. The period in `Dr.`, `Mr.`, `Mrs.`, `Ms.`, `Prof.` or `St.` is not a sentence boundary when only spaces/tabs separate it from the following name; real line breaks remain boundaries. Possessive tails are exempt only from the contraction-stem check, so position checks can still reject the word. Multi-word name patterns, `@mentions` and `#hashtags` skip this position check; the existing extraction filters and longer-name merging still apply. When enabled, the rule can lose a subject name occurring only at the start of a short declarative fact (`Jane is an architect.`).
- **Advisory offline linear BEAM throughput benchmark (#901).** A fixed synthetic workload on a temporary database reports warm per-call latency, sequential throughput, raw samples and environment/revision metadata as JSON, with compatible same-machine baseline comparisons and a documented retention/interpretation policy. No runtime recall changes or CI timing threshold.
- **Cross-session LLM verdict cache for rejected pairs (Refs #712).** The cross-session contradiction resolver (`MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION`) re-flags the whole queue on every run, so previously LLM-rejected pairs re-burned a validation call on each run until the per-run cap was reached. Only valid negative verdicts are cached — a validation failure (provider unavailable, invalid response type, malformed JSON) is a distinct status and is never cached, so the next run retries it — and each verdict is bound to the content snapshots of both memories (`content_sig`, a delimiter-free JSON-encoded pair signature), so an edited memory invalidates the verdict and the pair re-adjudicates; a legacy row without a signature (the apply-time migration adds the column without populating existing rows) likewise reads as stale. Cached rejects are skipped on later runs (reported as `skipped_cached` in the result payload). The TTL is configurable via `MNEMOSYNE_CROSS_SESSION_VERDICT_TTL_DAYS` (default 30 days) so context drift is eventually re-adjudicated. Cache reads never create schema (a missing table reads as an empty cache) and cache writes are apply-only (a dry run reports hits but never writes). Writes are queued during the run and flushed once after every LLM validation call has finished; with a caller-owned transaction the flush is deferred through the connection's after-commit hook so it runs only after the caller's commit (the writer lock must be released first) and a rollback drops it, while with no open transaction it runs immediately. The flush itself runs on a dedicated fresh connection and self-commits: it is derived, best-effort state that never commits the caller's transaction, because a resolver connection whose WAL snapshot predates a concurrent writer's commit fails instantly (SQLITE_BUSY_SNAPSHOT) on its first write — the exact concurrent scenario the cache must survive. Any flush failure degrades to the normal always-LLM path. The failed-scan result now reports `skipped_cached` (0) so every result path carries the same key shape, and `validate_conflict_pair`'s return annotation matches its four-element result.

### Changed
- **Faster fuzzy entity matching in recall (#1252).** Short entity comparisons use exact bit-vector edit distance, preserving match scores, tie order, and case and Unicode behavior.

### Fixed
- **Reject truncated remote consolidation responses (Refs #1450).** A nonempty chat-completions answer with `finish_reason=length` no longer becomes an episodic summary. The existing complete-input fallback still runs. Complete and empty responses retain their previous behavior.
- **Keep `veracity` on shared-memory writes (follow-up to #386, #398).** `mnemosyne_shared_remember` advertised `veracity` but never passed it on, so every shared row was stored as `unknown`. It now stores the given value, clamped like `mnemosyne_remember`; unknown labels still become `unknown`. Shared rows written with a real value rank differently, because `unknown` weighs 0.8, above `inferred` (0.7), `imported` (0.6) and `tool` (0.5). A new test fails when any tool schema advertises a property its handler never reads.
- **Report skipped Hermes memory contexts in tool diagnostics (#1261).** Both provider surfaces now distinguish context skips, initialization failures, and live-beam resets; standalone lazy tool initialization also records the context when its skip guard suppresses initialization. Skip diagnostics explain how to enable memory for new sessions with `memory.mnemosyne.skip_contexts: []` (or a list without the skipped context). The skip policy and silent system prompt for a deliberate first skip are unchanged.
- **Purge forgotten text from SQLite free pages, FTS segments, and WAL files (#1413).** Bank and query-cache connections enable `PRAGMA secure_delete = ON`, and `forget` compacts affected FTS5 indexes and attempts a bounded `PRAGMA wal_checkpoint(TRUNCATE)` after commit. Enhanced recall checks the shared cache generation on opaque reads and writes. The security guide covers recovery if clearing the cache fails and explains how to rebuild existing files with pages freed before `secure_delete` was enabled. Operational audit IDs are preserved.
- **Check numeric metadata in strict write mode (follow-up to #1436).** The existing detector checks finite numbers in their metadata key context. Accepted numbers keep their JSON types.
- **Standalone Hermes canonical prefetch rejects English function-word matches (Refs #1263, #1137).** The automatic-injection generic-token defaults now also exclude a bounded English closed-class vocabulary (pronouns, determiners, auxiliaries/modals, conjunctions, negation and contraction stems such as `isn`). Two such words, for example `with` + `that` or `not` + one content word, no longer admit an unrelated canonical slot. Words that double as names, nouns or dates (`will`, `may`, `well`, `done`, `mine`, `don`) remain eligible. Explicit canonical recall, ordinary working/episodic prefetch, ranking and the replacement/additive token configuration are unchanged.
- **Resolve the remote LLM endpoint from `config.yaml` (Refs #1412).** `llm_base_url`, `llm_model` and `llm_api_key` set only in YAML now reach remote LLM calls made through `local_llm`; previously only the environment variables did, so `remember(extract=True)` stored no facts. A non-empty `config.yaml` value wins over the environment, which wins over the provider preset; empty YAML values fall back to the environment.
- **Classify metadata on memory writes (#1408).** Strict mode now also rejects secrets found in nested metadata. The `Mnemosyne.remember` facade screens metadata before content sanitization, so a rejected write no longer leaves an orphan blob file on disk.
- **Read Hermes persona files as UTF-8 (Refs #1437).** Both provider surfaces read `persona.md` as UTF-8 regardless of the system encoding. Convert existing files saved in a different encoding, such as Windows-1252, to UTF-8. If decoding fails, Hermes omits the persona block until the file is corrected.
- **Filter incidental raw-fact LIKE matches in Recall (#1422).** The fallback checks lexical relevance before admitting raw fact candidates. A single predicate hit in a multi-term query can no longer displace a matching memory. Enhanced recall refreshes cached results for the opt-in fact arm.
- **Fail closed on incomplete legacy contentless FTS5 restores (#1304).** A SQL dump that lacks the physical FTS5 snapshot cannot silently replace the target with a database that has lost its search index. Emergency restore reports target sidecars or a live writer directly, while invalid backup candidates still fall back to older backups.
- **Keep session-scoped memories private during `sleep()` consolidation (#1407).** `BeamMemory.sleep()` now groups eligible working-memory rows by `(source, scope)` instead of `source` alone, so session-scoped rows are summarized into a `session` episodic row while global rows from the same source produce a separate `global` summary. Other sessions in the same bank can still recall global summaries without recalling session-only content. For a confirmed same-source conflict, a newer global row may supersede an older session row. A newer session row leaves an older global row visible.
- **Persist knowledge-graph triples from Python and MCP memory writes (#1412).** Extraction joins the active SQLite write transaction instead of opening a second writer on the same bank. A failed triple replacement preserves the previous value, and a transaction-wide rollback is reported as a failed write.
- **SHMR honors the global LLM off-switch (#1427).** Harmonization and reflective recall skip both the local model and the cloud fallback when LLM inference is disabled.
- **Invalidating a working memory retires its sole-source summaries (#1409).** Recall excludes the retired summaries even when its cache was warm. Sleep discards an in-flight summary if its only source is retired before publication. New source links preserve literal commas in IDs. Summaries with multiple sources or ambiguous legacy source lists remain active.
- **Reasserting retired working memory creates an active row (#1410).** Exact-content deduplication reuses active rows only. An occupied ID supplied for a new row reports a conflict. Sleep excludes expired inputs from summaries. Retired rows that are unpinned and unconsolidated remain subject to existing working-memory TTL and size limits.
- **Working-memory vector backfill no longer scans the `vec_working` table on every `BeamMemory` init (#1404).** The backfill and the coverage counter's `missing_vec_working_rows` now compare against a materialized `NOT IN (SELECT rowid FROM vec_working)` list instead of `LEFT JOIN vec_working … WHERE vw.rowid IS NULL`. A join cannot probe a vec0 virtual table by rowid, so the old form scanned the whole table for every outer row group — 7.09–8.70 s on a 7 055-row bank that needed no backfill at all; a correlated `NOT EXISTS` is planned the same way (6.41 s). The list is built once and probed per row (0.008–0.013 s). Rows found, insert order, idempotency, preservation of existing vectors and every coverage counter are unchanged. vec0 rowids are never NULL, so `NOT IN`'s NULL-comparison pitfall cannot apply, and `orphan_vec_working_rows` already drove its scan from the virtual table, so it is untouched.
- **Exclude Hermes profile backups from fleet discovery (#1419).** Fleet census and federation handshake skip Hermes `backup/` directories under the fleet and profile roots. Archived banks there are left unopened and do not count toward the live fleet.
- **Automatic Hermes prefetch retains answer-bearing facts after a contained question (#1399).** A preceding ordinary question no longer suppresses a longer ordinary answer through symmetric token containment, including a fact followed by a separate question. Near and exact duplicates, other ordinary containment, canonical priorities, the five-row cap, session filtering and explicit recall keep their existing behavior.
- **`reindex --dry-run` leaves the target database untouched (#1395).** The plan reads the existing schema without running migrations or backfilling missing vectors. It requires an offline, checkpointed database.
- **Config-file `vec_type` applies on restart; existing tables need reindexing (#1378).** `beam.py` resolved `VEC_TYPE` from `MNEMOSYNE_VEC_TYPE` only, so values written by `mnemosyne config set vec_type` or `mnemosyne profile apply` never applied despite the documented `config.yaml > env vars > defaults` precedence and the CLI's restart instructions. The import-time read now goes through the config layer with the same precedence; env-var fallback, the `float32` fallback for unrecognized values, and startup-only semantics are unchanged. An unreadable `config.yaml` path (such as a root-owned data directory) falls back to env/default rather than raising at import. The resolved value governs newly written vectors; re-encoding already-stored vectors requires `mnemosyne reindex`.
- **Restore the ONNX Runtime minimum version for the embeddings and all extras (#1375).** Outside Intel macOS, the requirement is `>=1.21.0` with no upper bound. On Apple Silicon, the 1.21.0 wheel is tagged for macOS 13.0, while its inspected ARM64 binaries require macOS 13.3. macOS 12 has no matching published wheel at this floor, and CPython 3.14 wheels require at least a macOS 14.0 platform tag. Mnemosyne defaults `ORT_DISABLE_TELEMETRY` to `1` at import and respects explicit values, including `0`. A host that initializes ONNX Runtime first must set its desired value before that initialization.
- **Direct memory reads include stored channel and trust provenance (#1338).** `BeamMemory.get()`, `Mnemosyne.get()`, and MCP `mnemosyne_get` return `channel_id` and `trust_tier` for both working and episodic memories. JSON backup/restore preserves both fields, including explicit `NULL`; older exports without the keys retain the prior `NULL`/`STATED` import defaults. Legacy-schema migration defaults `channel_id` to `NULL` and `trust_tier` to `STATED`; explicitly stored `NULL` values pass through unchanged.
- **The `embeddings` extra resolves on Intel macOS with Python >=3.14 (#1364, #1317).** Both the `embeddings` and `all` extras exclude FastEmbed and ONNX Runtime on this platform/Python combination; `sqlite-vec` remains in `embeddings`. Local FastEmbed embedding generation is unavailable there; configured API embedding backends and stored-vector recall are separate capabilities. Intel macOS with Python <=3.13 retains its existing ONNX pin. Tested Python 3.14 binary resolutions select ONNX Runtime 1.28.0 on glibc Linux x86_64/aarch64 and Windows x64; no upper bound is declared for those platforms. macOS ARM64 still needs a compatible deployment target (14.0 in the tested resolution); existing musl and Windows ARM64 wheel limitations remain.
- **Standalone Hermes canonical prefetch rejects German function-word-only matches (#1263).** Its automatic-injection defaults now exclude a bounded German function-word vocabulary, including inflected `neue` forms. Accepted canonical rows rank by owner-local, rarity-weighted distinctive query coverage, without an overlap-count bonus that could reverse that ordering. Canonical rows meeting the configured distinctive query-coverage threshold precede ordinary rows before semantic deduplication; weaker admitted rows compete by adjusted score. Priority, provider-adjusted scoring (including source quality), and semantic deduplication apply before the three-candidate canonical limit; deduplication stops once that many distinct candidates are collected, and generic words cannot boost single-token admission coverage. A longer ordinary memory containing a canonical fact retains its additional content unless it is a near duplicate; ordinary-to-ordinary containment and explicit-recall deduplication retain their existing behavior. Weighted ordering among prioritized canonical rows is retained. Frequent technical terms remain eligible; the existing replacement/additive token configuration and single-token admission rules are retained. Names consisting only of these words, such as `Oder`, may require explicit recall or deployment-specific token configuration. Explicit recall, ordinary working/episodic admission and scoring, the legacy provider, and compound/morphology matching are unchanged.
- **Conflict-resolution preview documentation describes aggregate results (#1371).** Dry runs return counters rather than individual pairs, scores or verdicts. Opting into LLM evaluation can record costs without superseding memories and does not guarantee the outcome of a later apply. Return fields and runtime behavior are unchanged.
- **Vector-index repair works with plain SQLite connections (#1367).** Working-memory vector backfill reads the selected columns by position, so `repair_vec_working()` accepts the default tuple row format as well as `sqlite3.Row`. Existing vector rows are retained while missing vectors are repaired.
- **Hermes startup can explain loaded embedding configuration (#1347).** One INFO message per process reports loaded model/dimension, credential presence, endpoint origin and the import-time config-file locator without probing the backend or exposing secrets. Configuration precedence and transport policy are unchanged.
- **Consolidation retains factual text and refuses incomplete chunk summaries (#1255).** Only recognized echo headers are removed. Empty sanitized responses follow the existing local fallback; omitted oversized input, failed chunks or a failed final merge return no LLM summary so the caller retains its complete-input fallback. Prefetch admission and ranking are unchanged.
- **Batch tool previews inspect the selected target without applying mutations (#1130).** Missing, invisible and action-ineligible IDs return `not_found`; incompatible or unavailable stores fail closed. The contextless Python helper remains syntax-only. Existing lifecycle reason codes are retained for unavailable provider previews without initialization or retries. Snapshot previews do not simulate preceding operations or promise later write-policy admission.
- **Runtime diagnostics retain the measuring interpreter's role through Doctor, MCP and both Hermes providers (#1123).** Explicit target-Python probing and verified repairs from #1268 remain intact. Older Core provider diagnostics are explicitly unscoped rather than labelled as gateway measurements.
- **The Hermes provider reports embedding capabilities once per process (#1174).** Both provider copies distinguish unavailable embedding generation (local dependencies, API credentials or a configuration/environment opt-out) from missing native `sqlite_vec` indexing. Missing native indexing may retain semantic fallback through stored vectors and NumPy; unavailable generation does not disable graph, fact or temporal recall. Warnings name the applicable causes and repair hints; unavailable NumPy for API embeddings is not reported as missing credentials, and deliberate opt-out has no install hint. The diagnostic never blocks startup and changes no recall, ranking, writes or once-per-process warning policy. No new configuration or dependency.
- **Polyphonic temporal recall retains UTC `Z` timestamps on Python 3.10 (#1094).** Normalize the suffix only while parsing so valid rows are not silently dropped. Stored timestamps, UTC window selection, decay and visibility filters remain unchanged. Enhanced-recall cache generation 21 prevents reuse of results computed before this correction.
- **`mnemosyne diagnose` can check an explicitly selected Python interpreter (#813).** Use `--python PATH` to run runtime and dependency checks in that interpreter; `--fix` installs through the same Python. The report names the check scope and executable basename, and an unavailable target is reported as unknown instead of falling back to the CLI environment. In either runtime scope, a successful pip exit without a verified dependency is reported as a failed repair. Database and integrity checks remain in the CLI interpreter. Incomplete target capability reports are treated as unavailable, and failed installs report a generic error without returning or printing child output.
- **A per-call `bank=` on the module-level helpers no longer becomes the default bank (#1358).** `remember()`, `recall()` and the other helpers in `mnemosyne.core.memory` stored a per-call bank as the process-wide default, so a later call without `bank=` read from or wrote to that bank. The default now changes only through `set_bank()`. A per-call bank is served from a second cached instance, so alternating between the default and one other bank rebuilds neither. `scratchpad_clear()` accepts `bank=` like `scratchpad_write()` and `scratchpad_read()`. Code that relied on a per-call `bank=` to switch the default should call `set_bank()`. No schema change or migration.
- **Keep stored conflict vectors across SQLite bind limits.** Working-memory JSON embedding reads and both episodic vector lookups now batch IDs using the live connection limit, with the existing conservative fallback on Python 3.10. Large candidate lists no longer silently lose stored vector evidence merely because an `IN` query exceeds that limit. Source precedence, vector decoding and conflict heuristics are unchanged.
- **CLI recall displays selected working/episodic and MEMORIA content in full (#1118).** Human-readable output reads the current source using recall's cross-session setting, without changing recall ranking, public result caps or JSON output. `--preview` explicitly shows 150 characters and the full character count when available; missing, changed-prefix or unsupported sources remain labelled recall previews with unknown full length.
- **Linear recall recovers split CJK working-memory matches alongside FTS results (#1301).** A bounded lexical supplement checks adjacent character pairs from each query part and preserves the existing FTS ranks. The supplement checks the first 384 and last 128 working-memory rows by rowid, applies recall filters before retaining at most 16 rows, and requires pair evidence for each query run. It skips queries exceeding four runs or 32 distinct pairs and raw FTS pools reaching 257 matches. When pairs and filters exceed the live SQLite bind budget, the pair predicate is checked locally over the same bounded, SQL-filtered rows. Targets outside these bounds can still be missed. No schema migration is required. Enhanced-recall cache generation advances from 19 to 20 so cached results from before the fix are recomputed.
- **Proactive linking no longer reads every `references` edge for each duplicate check.** With `proactive_linking` on, each check used `idx_edges_type`, so its cost grew with the number of `references` edges, all while holding the write lock. It now searches the new memory's own edges through the source index. A source that already has many edges costs more: the check reads them all. The busiest source had 96 edges after 1,000 BEAM messages.
- **Russian fallback matches optional ё/е spelling (#1295, normalization portion).** Candidate prefixes and trigram scoring now fold case and ё to е, so an inflected query such as `свеклы` can retrieve stored `Свёкла`. The bounded candidate pool gives original-prefix and folded-only matches separate slots, then fills any leftover space with original-prefix matches. Stored text, FTS indexes, query-word mean aggregation and lexical gate thresholds are unchanged. Enhanced-recall cache generation advances to 19, invalidating results from Main generation 18. Multi-word score dilution remains separate work.
- **Hermes CLI selects the provider's profile database (#1346).** With `HERMES_HOME` set, packaged `stats`, `inspect`, `doctor`, `export`, `import`, `sleep`, and `clear` use the provider's explicit `<home>/mnemosyne/data` root, including its selected profile bank. Doctor's constructed memory and its initial beam now target the same database. A divergent `MNEMOSYNE_DATA_DIR` still controls standalone Core callers, and the CLI keeps the Core resolver when `HERMES_HOME` is absent. No database migration or merge is performed.
- **Fleet census bounds SQLite lock waits for read-only candidate banks (#1336).** Each locked file previously consumed SQLite's five-second default busy timeout. Census reads now wait up to 50 milliseconds per candidate; unreadable files remain in the report and keep the cross-bank bound unmeasured. Discovery and bank contents are unchanged.
- **Opt-in input caps now cover local embeddings as well as the API (Refs #1153).** Local document and query calls apply the existing character and UTF-8 byte caps to their prefixed text before fastembed runs. Both caps remain disabled by default, and query-cache entries remain keyed by effective cap and prefix. Enhanced recall snapshots both effective input caps for its cache key and embedding calls, with generation 18 invalidating results from the current Main predecessor, generation 17. Changing caps does not rebuild stored vectors; reindex when applying the new policy to existing documents. This limits input size only; it does not establish an ONNX memory ceiling or close the reported arena issue.

- **Polyphonic graph recall retains the strongest eligible traversal to a memory (#1303).** When multiple entity seeds reach the same memory, a later shorter path can replace an earlier weaker one. Scoped recall checks gist/fact seeds against a visible, unsuperseded and unexpired backing row satisfying the caller's date, source and topic filters before traversal; unscoped callers keep their prior behavior. The graph voice still emits each traversed memory once and excludes seed IDs. Enhanced recall cache version 17 invalidates results from the actual Main predecessor, generation 16.
- **Recency decay no longer rewards a row for being misdated.** `_recency_decay` now clamps the *age*, so a timestamp in the future saturates at exactly 1.0 instead of returning a factor above it, and a far-future timestamp can no longer overflow `math.exp` into the neutral 0.5 fallback. Legacy local-naive rows read as if they were older or newer depending on the host's UTC offset: on a host with a positive offset they land that offset in the future, where the unclamped factor reached 1.055 at UTC+9 — and because decay enters the score as a multiplier, that bonus silently promoted misdated rows. The enhanced-recall cache generation advances to 16 so entries holding the inflated score are recomputed rather than served. Timestamp provenance and any legacy-data migration remain separate work.
- **Legacy Hermes per-file plugin installation instructions no longer create an incomplete package on upgrade (#1095).** The README points to the supported directory installer, and the guide replaces its per-file fallback with an ownership-checked backup and installer recovery for a selected Hermes home. Custom and profile artifacts are not overwritten. The real Hermes loader regression covers published 0.5.0 to 0.7.0 provider wheels with a compatible core, plus recovery. PM-managed and native macOS update survival remain separate.
- **Graph recall no longer scans every edge for each walked node.** `find_related_memories` with an `edge_type` used `idx_edges_type`, which matches nearly every edge when one type dominates, as `ctx` does. It now uses the source and target indexes. On a database with no `ANALYZE` statistics, which Mnemosyne doesn't create, it returns the same results in the same order. A rare type on a node with very many edges costs more, because it reads all of that node's edges.
- **Interrupted transaction helpers release their owned SQLite write locks (#1319).** `KeyboardInterrupt` and `SystemExit` now follow the existing rollback paths in `_write_locked_transaction`, `_guarded_transaction`, and `VeracityConsolidator._serialized_write`, then propagate unchanged. Caller-owned transactions retain the existing savepoint and participation rules.
- **With no caller transaction open, `remember()` commits twice instead of about seven times.** Each local enrichment step (trim, the working-memory embedding, temporal annotations, entities, MEMORIA facts and the graph gist) committed on its own. In the default WAL mode with `synchronous` at FULL, each of those commits is an fsync. The row still commits first. With no caller transaction open, all local enrichment now runs in one write transaction after it. The LLM fact step runs after that transaction, so no write lock is held during a model call. A conflict between facts that needs a federation probe to peer banks is queued in that transaction and probed after it commits, as it was before. When `remember()` owns the enrichment transaction, an exception escaping that block rolls back the local enrichment and closes the transaction while keeping the already committed memory row. Best-effort failures caught inside the block do not trigger that rollback; earlier enrichment writes may still commit. An escaping interrupt such as `KeyboardInterrupt` follows the same rollback path. Taking the write lock for enrichment retries like the row write does. If it's still busy, a new row raises as before, and a dedup hit logs a warning and skips enrichment, because its row update already committed. When the caller already has a transaction open, nothing changes. When `remember()` succeeds, the stored data does not change.
- **Sleep recovers stale orphan claims without ever exposing the row to trim.** A `sleep()` interrupted between its claim and its episodic insert leaves working rows with `consolidated_at` set and no summary; they were skipped forever. `sleep()` (and so `sleep_all_sessions()`) now takes such a claim over in place, by compare-and-swap on the exact claim stamp it read, and summarizes it in the same pass. `consolidated_at` is never cleared during recovery, so the row keeps its trim exemption for the whole interval, including rows beyond one sleep batch. A claim older than one hour is only a candidate: the summary write checks, under the same write lock as the insert, that the claim is still the writer's, and the claim-clear only clears its own stamp, so a slow holder that is recovered mid-flight writes nothing and cannot clear the new holder's marker. Completion is judged per claim: a summary written at or after the claim stamp completes it, an earlier summary that merely names the same id does not. The judgment is deliberately conservative and is an accepted known limitation: completion evidence is second-granular and a summary with no timestamp always counts as completion, so a summary written in the same second as a claim — or a summary without a timestamp — completes that claim. A row summarized and refreshed within the same second and then re-claimed is not auto-recovered if that later claim is interrupted, and a second summary is never written, until completion evidence carries the claim identity. All claim statements honour the connection's live SQLite bind limit, and a failed session pass is reported in `errors` / `error_details` instead of only logged. `reclaim_orphans()` stays as the manual tool, now with the same per-claim completion test and a bind-count-independent compare-and-swap. `sleep()` results gain `recovered_orphans` and `claims_lost`; `sleep_all_sessions()` keeps `reclaimed_orphans` (now the number of stale claims taken over in place — a claim handover, not a finished recovery; `items_consolidated` counts the rows actually summarized). Dry runs change nothing.
- **Linear recall respects SQLite bind limits (#1307).** Candidate, annotation, tier, summary and MEMORIA lookups batch distinct IDs while reserving filter parameters; large-result recall credit is updated once per memory within the existing commit boundary. Enhanced-recall type hydration and staged Hangul FTS rank hydration are bounded too; small staged pools reserve the MATCH-expression bind, while large pools stream that MATCH once and retain only selected ranks to avoid repeated FTS scans. Equal-score candidate ordering is consistent across batch sizes; existing equal-score ties may resolve differently. Enhanced-recall cache generation moves to 15 so pre-fix results are not reused. Ledger exclusion policy and retrieval filters are unchanged.
- Precompute episodic degradation embeddings before row write savepoints, skip concurrently changed rows and preserve atomic vector rollback (#695).
- Refuse hygiene explicit-delete overrides of non-delete recommendations unless deliberately forced, consistently across core, CLI and MCP (#1074). MCP hygiene cleanup also rejects non-boolean confirmation values before bank initialization; a string such as `"false"` cannot authorize writes.
- **API embeddings report and recover a missing NumPy dependency (#1309).** Availability now checks NumPy independently of FastEmbed. Direct API embedding calls fail with a sanitized install/repair hint before sending input, instead of misreporting a successful HTTP response as an endpoint failure. Later imports can recover without a restart; broken installed packages use bounded retry backoff. API-only installation requirements are documented.
- **A query embedded while the embedding config changed is no longer stuck at `None` (#1296).** `embed_query()` chose its cache key before the model loaded. If the config moved to an API backend or to opt-out in between, the call returned `None` and that `None` was cached under the local key, so the query kept getting no vector after the config moved back. That one call still returns `None`, but nothing is cached, and the next call embeds normally.
- **Dense recall self-heals after `mnemosyne.core.embeddings` is first imported while numpy/fastembed are unreachable.** It used to report dense recall unavailable for the whole process lifetime, silently; now `available()` and `_get_model()` re-attempt the dense-stack import via the new thread-safe `_ensure_fastembed()`, which binds the stack on success, remembers the result, and logs exactly one WARNING naming the failing module (numpy or fastembed) on failure instead of degrading silently; the API-model branch of `available()` is unchanged.
- **Polyphonic recall no longer loses the caller's working memory to another session's episodic row with the same id (#1279).** Graph and fact hits don't say which tier they came from, so hydration tried the episodic table first and kept whatever row it found. If that row belonged to another session, the filter dropped it and the caller's own working row was never checked. Hydration now takes the first tier whose row passes the filters, still episodic first. Typed hits still read only their own tier. The enhanced-recall cache version moves to 14 so cached results from before the fix aren't reused.
- **Polyphonic recall with a `veracity` or `memory_type` filter no longer comes back empty when other memories match the query better (#1278).** With `MNEMOSYNE_POLYPHONIC_RECALL=1`, these filters were only checked after the working-memory vector scan, the temporal voice and the fused top-K cut had kept their best hits, so rows that failed the filter could fill every slot. Both filters now apply before those limits, as they already did for episodic memory. They're plain equality checks in both places, so the rows that pass don't change, only which ones are reachable. The `from_date` and `to_date` filters still run afterwards, because the SQL and Python date checks disagree on date-only timestamps. The enhanced-recall cache version moves to 13. The default linear path does not change.
- **Polyphonic recall removes the covered Python hash-order dependencies (#1284).** Gist participants now keep text order, deduplicate case-insensitively while retaining the first spelling, and then take the first five distinct participants. Entity names, graph seeds and traversal hops retain text or discovery order instead of set iteration order. Existing gists keep their stored participants. This does not establish a canonical order across equivalent database layouts or SQLite query plans; graph queries without a total order can still return tied rows differently. The enhanced-recall cache version moves to 12, invalidating earlier cached results. These changes do not establish an improvement in ranking quality.
- **Polyphonic recall no longer caps results at about 20 (#1274).** The vector and temporal voices kept only their top 20 hits, so with `MNEMOSYNE_POLYPHONIC_RECALL=1` a call for more than about 20 results came back short. A context budget step also cut results by the size of their metadata, not their content, which removed the over-fetch margin that recall keeps for filter drop-outs. Both voices now keep `max(20, top_k)` hits, and the budget step is removed. The temporal voice matters most without an embedding backend, where it can be the only voice for a query like "what happened today". `PolyphonicRecallEngine.recall()` still accepts `context_budget`, by name or by position, but ignores it. Callers that relied on it should apply any budget to the returned list themselves. For `top_k` of 10 or less both voices still keep 20 hits. The budget step could cut those calls only when the metadata was unusually large, which did not happen on the BEAM 100K data. A call can still come back short when the diversity re-rank drops near-duplicate results. The enhanced-recall cache version moves to 16, so results cached before the fix are not reused. The default linear path does not change.
- **Polyphonic recall no longer loses the caller's own memories to other sessions' rows (#1277).** With `MNEMOSYNE_POLYPHONIC_RECALL=1`, the working-memory vector scan, the temporal voice and the fused top-K cut kept their best hits before the session filter ran. So in a shared database, rows from other sessions could fill every slot, and recall returned nothing for the caller. The session, channel and author scope now applies before those limits, as it already did for episodic memory. Rows the post-filter keeps, such as global rows, channel matches and rows with a NULL session, stay eligible. Nothing leaked between sessions before or after this fix. The enhanced-recall cache version moves to 11, invalidating version-10 results from the earlier query-prefix fix as well. The default linear path does not change.
- **Polyphonic recall embeds the query with the query prefix (#1271).** It used the document prefix before. With `MNEMOSYNE_POLYPHONIC_RECALL=1`, the query now goes through `embed_query()`, as on the linear path. Query and document prefixes, including those used with E5 or EmbeddingGemma, apply only when `MNEMOSYNE_EMBEDDING_QUERY_PREFIX` and `MNEMOSYNE_EMBEDDING_DOC_PREFIX` are respectively configured. When both are unset, vectors remain unprefixed and unchanged; retrieval behavior changes when the configured prefixes differ. The enhanced-recall cache version moves to 10, so results cached before the fix are not reused. The default linear path does not change.
- **A cached query embedding is no longer reused after the embedding backend changes (#1273).** `embed_query()` cached vectors by query text and input caps only, so a query embedded locally kept its local vector after `embeddings_via_api` or `MNEMOSYNE_EMBEDDING_API_URL` moved the process to an API backend, and dense recall compared it against API document vectors. The cache key now includes the effective backend (the API URL, or local). Repeated queries on an unchanged backend still hit the cache.
- **Resolve `_initialize_locked` profile isolation ordering defect (#1177).** `MnemosyneMemoryProvider._initialize_locked` previously resolved `profile_isolation` before assigning `self._hermes_home`, causing config reads to miss profile-level configuration and defaulting isolation to `False` when `HERMES_HOME` was unset from the environment. `self._hermes_home` is now assigned before resolving profile isolation, ensuring the active profile identity is preserved and canonical owner settles to the active profile name.
- **The repo-path Hermes provider (`hermes_memory_provider`) no longer clears the shared host LLM backend while another primary instance of the same provider path remains active (#1119).** It now carries the same ownership lease as `mnemosyne_hermes` (#551): only a successfully initialized primary provider owns a lease, the final owner clears the backend, and lease transitions are serialized with the register/unregister calls. Both provider paths also retain the backend for memory operations when the sole primary provider is reinitialized into a cron or subagent context, without retaining a primary ownership lease. A failed new primary initialization leaves an existing skip-context backend intact.
- **Prefetch ignores unambiguous Hermes channel backfill.** Both Hermes providers remove a leading `[Recent channel messages]` envelope with exactly one `\n\n[New message]\n` separator before stripping speaker stamps from the current body. Multiple separators, including nested envelopes and literal separators in the current body, preserve the entire query to avoid truncation; history may still enter recall in these ambiguous cases. Reliable separation requires an upstream format or separate current-body signal. Literal markers in ordinary queries and other channel-context formats are retained, including in explicit recall. This changes queries only, not stored memories.
- **Local model selection honours `MNEMOSYNE_LLM_FILE` and `MNEMOSYNE_LLM_REPO` independently (#1242).** The filename override was gated on the repository override, so setting either one alone was silently ignored and the loader kept the shipped GGUF. Both are now resolved per call, applying immediately, and cache entries are keyed by the pair so one repository's cached file cannot satisfy a selection pointing at another. A filename containing a parent-directory component is rejected, an absolute selection must already exist rather than be fetched by name, and a failed download logs the resolved repository, filename and cache directory before re-raising. Existing flat cache entries for the shipped model keep working untouched, and an already-loaded model is never replaced.

### Standalone Hermes 0.7.7
- Adds explicit, consent-based legacy PM adoption preserving exact package versions and chosen extras (#1217); this is partial work for #1169, which remains open pending release acceptance.
- Reports PM ownership from installation metadata without importing Core or claiming runtime/autosave health (#1223).
- Releases worker-thread SQLite handles through the side-effect-free Core cleanup API (#1228); requires Core >=4.0.0 across base and optional dependencies, so no install pairs it with a beta.
- Refuses excluded Android/Emscripten native entry paths before activation (#1230), and logs wrapper Python mismatch diagnostics (#635).
- Clarifies media-hint ownership (#1225), foreign-key diagnostic connection provenance (#1248), and durable-memory guidance (#835).
- Synchronizes the standalone runtime, package and both manifests at 0.7.7. Core version is unchanged; the catalog pin moves to 0.7.7 after publication.

### Fixed
- **Persisted query cache entries obey TTL and eviction across restarts (#523).** `QueryCache` warm start loaded every SQLite row without its insert time, so a restored entry never expired, and TTL or size eviction dropped entries only from memory, so evicted rows loaded again on the next start. Warm start now restores each entry's `created_at` (UTC) as its insert time, applies TTL and `max_size` before the first lookup, and drops rows with no readable `created_at`. TTL expiry in `get()` / `get_opaque()` and every eviction in `_evict_if_needed()` delete the matching SQLite row, for semantic and opaque v2 keys alike. Key normalization, tier matching and the enhanced recall request key are unchanged. New writes retain fractional UTC insertion times, and restart loading remains compatible with older whole-second timestamps. Cleanup matches the persisted timestamp and payload snapshot so a stale cache instance cannot delete a peer’s replacement. No schema change: the existing `created_at` column carries the insert time.

## [4.0.0] - 2026-10-26

### Fixed
- **Remote consolidation summaries retain Markdown bullet facts (#1241).** OpenAI-compatible summarizer output keeps `-` and `*` list items while still removing prompt headers and template tokens and rejecting malformed reasoning. Remote bullet lines are retained even when they repeat input memories. Local GGUF cleanup, including host-to-local fallback, is unchanged. Remote fact extraction remains separate work (#1158).
- **Standalone Hermes diagnostics identify the foreign-key setting's connection (#1248).** `active_provider_orphan_diagnostics.foreign_keys_connection` now explicitly labels the existing `foreign_keys_enabled` value as belonging to a separate diagnostic connection, not the active BEAM connection. Existing numeric fields, enforcement settings, schema, stored data, and connection lifecycle are unchanged.
- **Mutating `mnemosyne_task_progress` actions enforce the canonical write guard (#1177 follow-up, CWE-863).** `mnemosyne_task_progress` with `action='set'` and `action='clear'` previously mutated canonical task state without verifying that the active turn profile owns the bound canonical identity. Under multi-profile gateways or sessions with unresolvable or mismatched profile bindings, task progress could be written under `owner_id='default'` or mutate another profile's canonical task. Mutating task actions now enforce `_canonical_write_guard` and fail closed with `canonical_owner_mismatch` or `canonical_profile_unavailable`; read actions (`get`, `list`) remain ungated.
- **Reading config no longer creates `config.yaml`.** `MnemosyneConfig` seeded the file on first access, so every read was also a write: read-only commands grew a file in the data tree (doctor asserts it does not), and the seed snapshotted the process environment into a file that then outranked later environment changes for the rest of the process. Seeding now happens only when a config command materializes the file (`config set`, `config migrate`), through `MnemosyneConfig.ensure_seeded()`.
- **Native Hermes integration fails closed on Android/Emscripten (#1230).** Both catalog dependency edges exclude those platforms, and catalog/package/early-CLI/legacy entry paths refuse activation before runtime imports or registration, even with dependencies present. Desktop behavior and existing floors/caps are unchanged. A maintainer-published guard-bearing standalone release, a catalog floor requiring that actual release, and native acceptance remain shipping gates; source repair alone does not deliver them.
- Generated Hermes wrappers emit a WARNING with the existing Python compatibility diagnostic before rejecting a mismatched selected environment (#635). The exception and pre-activation guard are unchanged; gateway log routing is not covered.

- **Backup serialization produces restorable binary SQLite archives with FTS/vec virtual tables (#640).** `create_backup()` previously serialized snapshots via `sqlite3.Connection.iterdump()`, emitting conflicting DDL statements against auto-maintained FTS shadow tables that failed with `OperationalError: no such table: fts_working` or `already exists` on restore. Backups now serialize the online snapshot into a compressed binary SQLite archive (`format: sqlite3`) created with private `0600` permissions. Note: binary archives cannot be restored by older SQL-only readers (pre-4.0 versions of Mnemosyne or unpatched releases); operators requiring downgrade compatibility with older readers can set `format='sql'` or `MNEMOSYNE_BACKUP_FORMAT=sql` (though legacy SQL dumps remain subject to the FTS/vec defect). `restore_backup()` detects the SQLite format header and restores it directly, retaining the legacy SQL dump playback branch for backward compatibility.
- **CLI `recall` and `search` reject missing explicitly selected named banks (#1236).** Validate `MNEMOSYNE_BANK` before memory initialization, reporting a missing bank or database instead of creating an empty store. Default bootstrap and write-command bank creation are unchanged.

- **Repeated hygiene archive preserves the first archive's restore value and provenance (#1235).** Already-archived rows are kept without another archive event; inconsistent unarchived rows with a saved archive importance fail without overwriting it. Audit visibility and historical recovery are unchanged.

- **MCP `mnemosyne_remember` and batch operations default omitted `scope` to `global` (#653).** Memories written via the MCP server previously defaulted to `scope='session'` under the fixed `session_id=mcp_{bank}`, making them invisible to CLI, Hermes, and SDK readers whose sessions differ. Defaulting omitted scope to `global` restores cross-session visibility while preserving explicit `scope='session'` isolation and explicit `MNEMOSYNE_DEFAULT_SCOPE` configuration.

- **Partial legacy Hermes PM adoption work (#1169 remains open).** An opt-in installer path preserves the verified installed core/provider pair and operator-selected extras through Hermes PM admission, refuses external wrappers, and provides a core-free read-only console plan without changing normal installation defaults; this does not close the broader issue.

- Match existing Hermes identity signal phrases only at Unicode word boundaries, preventing partial-word captures such as "I feel like as …" while preserving complete-phrase matches (PR #1202; partial fix for #1200).

- Filter Hermes machine-generated notice envelopes from conversation sync (#1102)

- **Open WebUI auto-save uses current API routes.** Probe `/health` and sync chats through `/api/v1/chats`, extracting messages from current history-map responses so an HTML fallback is not mistaken for an unreachable service.

- Added privacy guidance for backup snapshots containing local memory data and `.gz.json` metadata that may disclose the absolute `source_db` path (#1196).

- **`mnemosyne backup` and `mnemosyne restore` follow `MNEMOSYNE_BANK` (#1034).** Both commands read the default bank's database whatever `MNEMOSYNE_BANK` said, so `MNEMOSYNE_BANK=work mnemosyne backup` saved the default bank and `restore` overwrote it, and both reported success. They now resolve the bank at the CLI boundary, the way `store` and `recall` do, and pass its database to `create_backup` and `restore_backup`. A named bank that does not exist exits with code 2 before anything is written, including a missing data directory. `restore` into an existing bank whose database file is missing creates it. Without `MNEMOSYNE_BANK`, both commands behave as before.

- **Doctor artifact output works on Windows (#1189).** Skip unsupported directory fsync on Windows while retaining staged-file flush/fsync, replacement and rollback. POSIX directory open/fsync errors still propagate; Windows directory durability is not provided.

- **Concurrent `mnemosyne_remember` writes are serialized instead of dropped (#1147).** Two processes writing to one store at the same instant lost roughly half of the colliding writes: each losing call raised `sqlite3.OperationalError: database is locked` (`SQLITE_BUSY`) after ~200 ms even though the connection sets `PRAGMA busy_timeout=5000`. In WAL mode SQLite does not consult the busy handler when a deferred transaction that already holds a read snapshot promotes to a write transaction, so the duplicate-check SELECT and the write that followed it in `BeamMemory.remember` could not ride out a colliding writer. `Mnemosyne.remember` now opens its transaction with `BEGIN IMMEDIATE`, and `BeamMemory.remember` runs the duplicate check and the working-memory write inside a new `_write_locked_transaction` helper, which takes the writer lock before the read (with a bounded retry for locks held past `busy_timeout`) or isolates itself in a savepoint when the caller already owns a transaction. Row contents, ordering, single-process behavior and the existing fail-closed guards are unchanged, and a write that genuinely cannot take the lock still fails loudly. The guarantee comes from acquiring `BEGIN IMMEDIATE` before the dedup read, which `Mnemosyne.remember` opens itself; a caller that already owns a *deferred* transaction is not serialized by this change, because the helper isolates its write in a savepoint instead of taking the writer lock, so that path can still raise `SQLITE_BUSY_SNAPSHOT` and leaves the rollback to the caller. Measured with two lockstep writer processes: 8/16 writes dropped before, 0/16 after.

- **The legacy-memory deprecation no longer reads as covering always-injected memory (#835).** The LLM installation guide, the system prompt block and the advertised `mnemosyne_remember` description of both Hermes providers said the legacy `memory` tool is deprecated for durable storage, or that Mnemosyne is for ANY durable fact. Agents cited that wording to file standing user rules ("if X happens, do Y") into Mnemosyne, where ranked recall surfaces them only when they rank for the turn. The default is now stated everywhere: Mnemosyne handles bulk durable facts, preferences and insights, and small standing rules and context anchors may stay in the always-injected memory tier, which is bounded and loaded per session; this exception takes precedence over the general storage wording. The bundled `mnemosyne-memory-override` skill's description, trigger and migration instructions now describe it as a stricter policy that applies only when the user consciously selects it; installation, skill discovery or an ordinary memory task is not that selection. Tool routing, installation, user-edited skill copies and UNAVAILABLE behavior are unchanged.

- **The Hermes provider's construction failure prints the `[all]` install hint only for a missing import (#1178).** `register_memory_provider()` printed `FIX: Run: <hermes-python> -m pip install -U 'mnemosyne-hermes[all]'` for every exception from `MnemosyneMemoryProvider()` whenever Hermes and the installer ran in different environments, so a binding refusal or another constructor error came with an install command that cannot fix it. The hint is now printed only when construction raised `ImportError`; the error line, the interpreter lines and the re-raised original exception are unchanged.

- **Backups fsync their staged files through the handles that wrote them (#1160).** `create_backup()` reopened the staged `.db.gz` and `.gz.json` files with `O_RDONLY` before `os.fsync`; on Windows `os.fsync` maps to `_commit`/`FlushFileBuffers`, which needs write access, so every backup failed with `[Errno 9] Bad file descriptor` and `mnemosyne reindex` stopped before reindexing. Both staged files are now flushed and fsynced through their own write handles before either is published, and a failed fsync still raises and removes the staged files and the reservation. `_fsync_dir()` skips the directory fsync when the platform has no `os.O_DIRECTORY`, where it previously raised `AttributeError` after a backup or a restore had already published its files. Restore and rollback targets are not reopened writable.

- **Repair binding refusals now identify the failed safety gate or operation (#1040).** Previously distinct binding failures shared a generic error. Diagnostics now name the failed check or operation and report observed symbolic/numeric errno when available, without paths or raw OS error text; errno alone does not establish a capability or filesystem cause. The Hermes guide clarifies that dry-run does not certify apply compatibility. Fail-closed binding checks, repair behavior and storage policy are unchanged; no alternate-binding fallback is added.

- **Working-memory trim removes the derived vectors of the rows it deletes (#1164).** `_trim_working_memory()` runs after every `remember()` and `remember_batch()` and deleted only `working_memory` rows; the `wm_ad` trigger clears `fts_working`, so each trimmed row left its `vec_working` row and its `memory_embeddings` fallback row behind, and dense search kept scanning them. Trim now reads the trimmed set once under one write transaction and deletes the `vec_working` rows by rowid, the working rows, and their `memory_embeddings` rows. A `memory_embeddings` row stays while an episodic or legacy row owns the same id, as in `forget_working` (#1002). A failed trim or a failed commit rolls back all three deletes. Inside a caller-owned transaction the trim runs in its own savepoint: it neither commits the caller's writes nor leaves partial deletes behind when it fails. A store whose `vec_working` table exists but cannot be read on this connection (sqlite-vec not loaded) keeps its working rows until a trim with sqlite-vec deletes rows and vectors together. Orphans written before this fix are not removed.

- **Hermes conflict-resolution preview parity and reflection guardrails (extracted from #1122).** Both `mnemosyne_hermes` and the bundled `hermes_memory_provider` now advertise and forward default-false `llm_eval`. Apply and explicit LLM previews reserve one reflection invocation before core execution; evaluated previews that previously bypassed exhausted/cron guards in the standalone provider now return `skipped`. Deterministic previews remain unreserved and make no LLM calls or cost writes. An evaluated preview does not supersede memories or emit an apply audit, but can incur LLM costs and write `cost_entries`; reserved slots are not refunded for a disabled resolver, veto, invalid verdict or failed transport. The default-off cross-session gate and default-false `dry_run` (apply) are unchanged. Core release metadata moves to 4.0.0b5; the standalone provider retains its 0.7.x version line at 0.7.5 rather than adopting the unrelated persona PR's version scheme.

- **Invalidation and conflict-resolution eligibility judge `valid_until` chronologically (review follow-up on #1113).** The `BeamMemory.invalidate` replacement-path check and the cross-session resolver's candidate scan compared a stored `valid_until` to the current time as plain text, on a host-local naive clock. Legacy/imported rows can carry offset-bearing expiry values (e.g. `2026-10-06T18:30:00+07:00`, which is 11:30Z and already expired at a 12:00Z check), and those digits sort *after* a UTC timestamp, so the text comparison read the dead row as still active: an expired target could be superseded and the resolver could scan it as a live candidate. Both paths now use the same `julianday()` eligibility the rest of the store already uses (NULL stays no-expiry, the comparison stays strict `>`, unparseable values stay excluded) and read the current time as aware UTC like every other write path. No migration and no new input contract: current writers already normalize supported ISO inputs; this only fixes how stored values are read.

- **`mnemosyne reindex --batch-size N` supports embedding endpoints with per-request input caps (#1107).** The default remains 64; a positive integer can now be passed to both planning and execution. Invalid CLI values fail before target/model/database/backup work, and the core argument is validated before any SQL, including dry-run. Smaller batches preserve the existing single rebuild transaction; no text truncation or split-on-error retry is added.
- **Embedding transport-policy refusals now announce themselves instead of degrading silently (review follow-up to #748).** `EmbeddingPolicyError` (renamed public from `_EmbeddingPolicyError`, which remains as an alias) is raised for credentialed cleartext endpoints and credentialed redirects, but every `beam.py` call site catches broadly and degrades any embedding failure to keyword-only recall at INFO level, so a misconfigured deployment reported itself healthy while vector recall was off. Both raise sites now funnel through `_raise_policy_refusal`, which announces before raising: one ERROR-level log per refusal kind per process (redirect targets can vary per response, so kind-keyed dedup is what keeps the log bounded; unconfigured processes still see the record on stderr via logging's last-resort handler), so the degraded mode is operator-visible regardless of who swallows the error, and callers that listen can catch the public exception type. `embeddings.policy_refusal_message()` reports the active refusal (the live cleartext gate re-evaluated per call, so a mid-process configuration fix stops being reported; a credentialed-redirect refusal has no static signal and reports the last one raised in that process, cleared again by a successful API embed), and the recall explain traces, `mnemosyne doctor` and `mnemosyne diagnose` report the statically derivable kind as `embedding_policy_refusal`, so the machine-readable channels stop claiming full availability: processes that never embed report the cleartext refusal from configuration alone, and the redirect refusal is visible in the serving process's own explain traces and diagnostics. No request is sent either way; the security behaviour is unchanged.

- **Long queries no longer stall `recall()` in lexical scoring (#1124).** `_lexical_relevance()` rebuilt every query-side input (augmented tokens, hyphen components, weights, CJK set, Hangul and Cyrillic flags) for each candidate row, and its substring fallback compared each unmatched query token with every content token, so scoring cost grew with query bytes times rows. `recall()` now prepares the query once per call and each candidate's content once, and the working-memory multi-hit pre-pass reuses that content preparation instead of tokenizing each row a second time. The substring fallback indexes content tokens by their first four characters. Scores, floors, branch order and result order are unchanged: a differential test compares every float with the previous scorer. On 655 synthetic rows with 40 query tokens, one scoring pass for an 8 KB query with no matching token drops from 14.6 s to 0.46 s, and 8 KB with matching tokens from 2.7 s to 0.50 s. Peak memory for a pass rises by under 50 KiB.


- **Media assets summarize the provenance of their retained moments (#1044).** On `ok` and `partial`, the parent asset records the provider/model pair when all stored moments agree. A duplicate-only re-ingest preserves existing moment provenance, mixed provenance leaves both asset fields NULL, and `unavailable` or `refused` clears both fields. RFC 0003 §2.1 documents the contract.

- **Hermes prefetch now injects raw conversation transcripts under polyphonic recall (#696, #615, #677).** The Hermes prefetch adapter drops a result when it lacks the linear per-signal fields (`keyword_score`/`fts_score`/`dense_score`) and its `score` is below 0.20. Polyphonic engine results carry only `voice_scores` provenance (RRF-ranked) and a small combined `score`, so raw `[USER]` transcript rows were silently filtered out and never surfaced in prefetch under `MNEMOSYNE_POLYPHONIC_RECALL=1`. The adapter now recognises polyphonic results (`voice_scores` with vector/graph/fact/temporal keys), lets them pass their existing lexical gate without applying the linear per-signal signal and 0.20 score floors, and uses the strongest voice contribution for ranking. The core recall pipeline is unchanged.

- **The Hermes integration's `mnemosyne_invalidate` now behaves identically to the standalone provider (#1050 follow-up).** A self-replacement (`replacement_id == memory_id`) is rejected before any lookup, and a failed invalidation reports `replacement_not_found` — naming the bad replacement id — only when the target itself is still an ACTIVE row; re-invalidating an already superseded or expired row keeps reporting `memory_not_found` instead of wrongly blaming a healthy replacement. Previously the same tool call could return different results depending on which provider answered it, and a bare existence check (`get()`, which also returns dead rows) could send the caller hunting for the wrong id. The status selection in both providers now mirrors core's own active-row predicate. In the degraded path where that activity query cannot run, a `get()` row that does not positively declare `superseded_by`/`valid_until` — the real `BeamMemory.get()` shape omits both fields — counts as UNKNOWN and fails closed to `memory_not_found`; absent fields are never read as "active" (review on #1113, third round). The activity checks in both providers and in `BeamMemory.invalidate`'s replacement path now compare against UTC instead of host-local wall time: on a west-of-UTC host a recently expired UTC `valid_until` still compared active against the naive-local clock, so a correct rejection could be misreported as `replacement_not_found` (review on #1113, fourth round). The probe's own expiry check is now `julianday`-based, matching every other store surface: a stored offset-bearing expiry that sorts lexically after a UTC now string (e.g. `18:30+07:00`, past 11:30Z) no longer reads as active (review on #1113, fifth round; target/replacement eligibility in core is fixed in the companion UTC/expiry PR).

- **Canonical writes through the Hermes integration fail closed when the active profile cannot be resolved (#1050 follow-up, CWE-863).** `_canonical_write_guard()` converted a raising or empty host-profile lookup into `turn == ""` and then returned permission, so `mnemosyne_remember_canonical` / `mnemosyne_forget_canonical` could write without a verified owner. Both now return a structured `canonical_profile_unavailable` refusal before the write; reads are unaffected. The canonical-tools test fixture pins the turn profile with a minimal host stand-in when the Hermes host is absent, so the concordant-owner contract holds in every environment.

- **LLM-extracted `kg` triples are no longer parsed away and now reach the temporal TripleStore (#840).** The extraction prompt asks the model for a `kg` category of subject-predicate-object triples, but `_parse_facts()` only flattened facts/instructions/preferences/timelines, so every returned triple was dropped on the floor. Extraction now parses and validates them (`_parse_kg_triples` + `validate_kg_triples`: non-empty fields, conversational-filler rejection, word-boundary-safe object truncation, lowercase snake_case predicates, within-batch dedup) and `BeamMemory` writes them to the bank's TripleStore with `valid_from` set and `source='llm_extraction'`, readable through the existing triple query surface; supersession keeps one current truth per subject+predicate. The fact path still calls `extract_facts_safe`, so existing host patches keep working; a new best-effort `extract_triples_for_beam()` accessor shares the same LLM pass via a small content-keyed cache.
- **`_parse_facts()` no longer returns a statement once per category it appears in.** Items across `facts`, `instructions`, `preferences` and `timelines` are deduped on trimmed, case-folded text, first occurrence winning. A supported-category payload with no usable entries now returns no facts instead of falling through to the partial-JSON fallback, which matched the schema's own key names.

- **SHMR local LLM dispatch (#716).** The harmonization path no longer passes
  unsupported keyword arguments to the prompt-only local LLM helper, so local
  inference is reachable and failures remain diagnostically visible.

- **Backups of different stores no longer overwrite or mix with each other (#1049 follow-up).** `create_backup()` named every file to the second and wrote it with `gzip.open(..., "wb")` into one shared directory, so a second backup in the same second replaced the first, and a targeted `mnemosyne reindex --db`/`--bank` backup landed among the default store's backups, where `list_backups()`, `rotate_backups()` and `emergency_restore()` treated it as a default-store snapshot. Backup names now carry microseconds (`mnemosyne_backup_YYYYMMDD_HHMMSS_ffffff.db.gz`) and the file is created exclusively; a name that is already taken gets a numbered suffix instead of being replaced. Backups of any database other than the default one go to `<backup dir>/stores/<db stem>-<first 32 hex of the sha256 of its resolved path>/`. Default-store backups and `mnemosyne backup <output_dir>` write to the same place as before. The `.gz.json` metadata gains a `source_db` field with the resolved database path, and `emergency_restore()` selects only backups whose `source_db` names the database it restores. Backups without `source_db`, such as every backup written before this change, stay on disk but are never selected automatically, since a pre-fix root backup may hold a non-default store. `restore <backup.db.gz>` restores one explicitly only when its `.gz.json` metadata sidecar is present; a backup without a sidecar is refused by `restore` under the checksum-verification contract. The gzip stream is written to a hidden temporary file and gets a backup name only after it closes without error, so a failed write leaves no partial `.db.gz` for `rotate_backups()` to keep in place of a good one. Old and new backup names sort together in creation order.
- **Multiline prose is no longer mistaken for a dump when it uses CJK or line-ending sentence punctuation (#806).** Hygiene scoring and strict write classification now share sentence-boundary detection for `。！？` and ASCII `. ! ?` at whitespace or line ends, while preserving the existing low-structure dump controls.
- **Remote OpenAI-compatible requests now send an explicit `Mnemosyne/<version>` User-Agent.** Embedding providers, remote consolidation endpoints, modality/vision calls, the fact-extraction client and the third-party memory importers that reject the default library User-Agent (`Python-urllib/3.x`, `python-httpx/x.y`) now receive an application identity on both the `urllib` and `httpx` request paths. The version is resolved from the installed package at request time rather than hardcoded, so the header cannot advertise a release that no longer matches the running code.
- **An automatic init retry no longer lets a tool-name validation error escape into the turn (#1091).** `_maybe_retry_init()` called `initialize()` with no exception boundary, so a `memory.mnemosyne.tools` edit landing between the original transient-failure init and the automatic retry could raise straight out of `system_prompt_block()`, `prefetch()`, `sync_turn()` or `handle_tool_call()`. The retry path now catches it and reports it like a direct init failure; an explicit `initialize()` call still raises (#1063).

- **`BeamMemory.health()` no longer counts a successful consolidation as an error just because its summary text contains "fail" (#717).** The `error_count` predicate was missing parentheses around the `items_consolidated = 0` guard, so `AND` bound tighter than `OR` and `summary_preview LIKE '%fail%'` matched independently of `items_consolidated`. A consolidation that summarized, say, a memory about a failed deployment was counted as an error even though `items_consolidated` was nonzero. The guard now scopes both patterns.

- **Canonical `forget` and supersede now stamp `valid_until` (and `valid_from`) in UTC, the same clock as `created_at` (#1062).** `CanonicalStore` minted these stamps from naive host-local `datetime.now()` while `created_at` is SQLite `CURRENT_TIMESTAMP` (naive UTC), so on any host away from UTC one row carried two clocks: a host at UTC-4 wrote `created_at = 16:44:03` and `valid_until = 12:58:50` for a retirement seconds later. It is the same class as #525, which fixed `working_memory.valid_until`. The single `_now()` helper now returns naive-UTC `YYYY-MM-DD HH:MM:SS`, the exact shape of `created_at`, so the columns compare directly as text and through `julianday()`; this covers `forget()`, the `valid_until` stamped on the prior row by `remember()`, `valid_from` on insert and the `import_all()` fallbacks, and so both Hermes providers and the MCP `mnemosyne_forget_canonical` tool, which all call `store.forget()`. Rows already minted are not rewritten, because the host offset is not recorded and cannot be recovered reliably from the row; they are recognisable by a `T` separator (`2026-09-26T12:58:50`) where new stamps use a space, and consumers that need a common clock for them should keep counting from `created_at`.

- **The Hermes install docs name the plugin/core channel pairing (#1076).** `mnemosyne-hermes` 0.7.3 requires a prerelease core, so a stable-only `pip install mnemosyne-hermes` cannot resolve it. `docs/hermes-integration.md` now gives the 4.0 beta pair and the last audited stable pair (`mnemosyne-memory` 3.15.1 with `mnemosyne-hermes` 0.7.1), and says not to use 0.7.2, whose declared floor permits a core it cannot run against.

- **`mnemosyne media --help` now prints usage instead of triggering media ingestion (#1043).** The CLI's `cmd_media` accepted any string in the positional slot, so a user checking the available options would instead create a `media_assets` row with `ref_kind=file`, `ref_value=--help`, and `understanding_status=unavailable`. `--help` and `-h` anywhere in the arguments now print the usage string and exit 0 before any database or file write, and any other unrecognized option is rejected instead of being ingested as a file name; running `mnemosyne media` with no arguments produces the same help text. Behavior for valid paths, URLs and `data:` URIs is unchanged.

- **An interrupted `mnemosyne reindex` no longer leaves an empty vector index marked healthy (#1075).** `reindex_vectors()` cleared the normalized-format marker (`PRAGMA user_version`), dropped and recreated the vec tables, and committed before the first embedding batch, then overwrote `memory_embeddings` and `episodic_memory.binary_vector` batch by batch. A process killed after that first commit left the marker at 0 and the vec tables empty or partly filled while `quick_check` still reported `ok`, and a run that raised part-way left the same mixed store. The whole rebuild is now one transaction that takes the write lock up front, and the marker is set in the same commit as the tables it certifies. A failed, interrupted or SIGKILLed run leaves the pre-reindex store exactly as it was (vec tables at their old dimension, old marker, old float and binary vectors) and can simply be run again; no other connection ever sees the intermediate state. The trade-offs are deliberate. The database write lock is held for the whole run, so a competing writer makes the reindex fail immediately with a message that says nothing was changed, which enforces the documented "stop the provider first" step; the journal or WAL grows by the size of the rewrite until the commit, so a large store needs disk headroom; and `progress` callbacks report rows that are durable only once the call returns. The #603 guarantee that a reindex reporting success has really committed is unchanged (with commit deferral on, the one commit is still a real commit); its per-batch commit is dropped on purpose, because that is what produced the partial state. A store already damaged by an earlier interrupted run is not detected by this change; `mnemosyne reindex` repairs it. The memory growth also reported in #1075 (embedding thread and batch fan-out) is a separate performance issue and is not addressed here.

- **`mnemosyne-hermes` selects Hermes 0.21's staged runtime instead of its macOS TCC anchor venv (#1068).** Hermes 0.21 keeps `$HERMES_HOME/hermes-agent/venv` only as the TCC anchor and executes the provider from `$HERMES_HOME/installs/<key>/environments/<generation>/venv`, but `_find_hermes_python()` returned the anchor, so `install --mode wrapper` built the wrapper against the anchor's Python (3.11 in the report) while Hermes imported it under the staged runtime's (3.14), and the #630 compatibility guard rightly refused it. Discovery now reads the runtime Hermes committed for the checkout, `installs/<key>/facts.json` (`packages.venv.environment`, the record behind Hermes' `pm.environments.selected_venv`), where `<key>` is `sha256` of the resolved checkout path: it is derived, so `installs/` is never scanned and no directory is picked among several. It applies to the `hermes` launcher's checkout and to each known install root, at the priority the checkout's own venv already had, so `install` (including `--dry-run`), `status` and `runtime-python --json`, which share this path, all report the staged interpreter. A checkout with no committed runtime, or no record, keeps the previous venv-based discovery, as Hermes itself does, and an explicit `--python` is still authoritative. **Behavior change:** when a record exists but cannot be used (unreadable, outside that install's `environments/`, or without an executable interpreter), discovery fails closed with a warning naming the record and pointing at `--python`, rather than falling back to the anchor. Because a staged generation is replaceable by a Hermes update, a wrapper installed against it now prints the #1064 PM-generation warning. The guard's error never reaching the user (Hermes only debug-logs it) is not addressed here.

- **The legacy Hermes provider loads again when the gateway's working directory holds a `mnemosyne/` directory (#1056).** Hermes runs a directory plugin's sibling modules before its `__init__`, and `__init__` is what puts the source checkout on `sys.path`. v4 added a module-level `mnemosyne.core` import to `hermes_memory_provider/audit.py`, so with the default data directory `~/.hermes/mnemosyne/` and the gateway running from `~/.hermes`, `mnemosyne` resolved to the data directory, the failure was cached, and Hermes reported "loaded but no provider instance found". The import now happens when the audit table is opened. A subprocess test loads the provider in Hermes' order from a shadowing cwd, and a second test fails if any sibling module imports `mnemosyne` at module level again.

- **Hygiene no longer scores ordinary prose as terminal output (#1074, marker half).** The `terminal_output` marker matched `total ` and `installing ` as bare substrings, so a note such as "# Genova Walking Tour" containing "in total" or "after installing" scored 0.85 and was suggested for `delete`. Those two markers now only count in the shape a terminal prints them: a whole `total 48` or `total 4.0K` line, a line-start `Installing collected packages` (pip) and `==> Installing` (brew). Other markers such as `collecting ` and `downloading ` are still unanchored and are not part of this change.

- **Embedding opt-out aliases now parse Boolean values consistently (#1061).** `MNEMOSYNE_NO_EMBEDDINGS`, `MNEMOSYNE_SKIP_EMBEDDINGS` and `MNEMOSYNE_EMBEDDINGS_OFF` accept trimmed, case-insensitive `1/true/yes/on` and `0/false/no/off`; blank/unset means false. Every alias is validated before combining them, and other nonempty values now raise `ValueError` instead of silently disabling embeddings. Opt-out is checked before local loading, public API embedding dispatch and cached query results, including after the query cache is warmed. Re-enabling preserves normal cache reuse. This change is ENV-only; YAML model/dimension/endpoint resolution remains separate (#818).

- **An unknown `memory.mnemosyne.tools` name now fails at provider `initialize()` instead of the first tool-list or tool-call request (#1063).** The validation in `_configured_tool_schemas()` (#1021) now also runs right after `hermes_home` is bound, in both provider copies, so a config typo surfaces at startup rather than mid-session. A failure on a re-init of an already-active instance also deactivates it and releases its host-LLM backend lease, the same cleanup `shutdown()` performs, so the rejected re-init cannot leave the instance registered active with its beam already gone.
- **Working-memory top-k follows the reported cosine, not the L2 candidate window (#1069).** `_wm_vec_search_sqlite()` reads candidates in vec0 distance order and truncated them in that order. The blob-scored arms report an exact cosine, and the two orders only agree while every row is unit-normalized, so on a store that still holds pre-normalization rows the returned top-k was the *distance* top-k: with `k=1`, a legacy collinear norm-5 row (cosine 1.0) was dropped in favour of an orthogonal unit row (cosine 0.0) that the distance window ranked first, while the exact compatibility scan ranked the collinear row correctly. Scored candidates are now re-ranked by `sim` before truncation, and when the candidate window is bounded and the store is not in the normalized format - the boundary `_classify_vec_store_regime()` already exists for - the arm abstains so the compatibility scan ranks the candidate set instead of returning a wrong top-k. Both blob-scored arms are covered: `int8` as well as `float32` re-ranks and can abstain this way, so on a store that holds pre-normalization rows and is larger than the window the `int8` arm faces the same routing change. The bounded window stays exact only where the rows are stored unit-length: a normalized-format store guarantees that for `float32`, whereas normalizing before quantization does not equalize the stored byte norms of `int8`, so a bounded `int8` window can still omit a higher-cosine row (a pre-existing gap, not introduced here). The `bit` arm reports a distance-mapped score and is unaffected - its score stays monotone in the distance, so re-ranking leaves it exactly as it was. Regression tests cover the reported `k=1` case, the bounded-window case where the best cosine match is provably outside a 500-row window, and the unchanged fast path on a normalized `float32` store.
- **The `float32` arm of the working-memory vector search scores from the stored blob instead of guessing a similarity scale (#1069).** `_wm_vec_row_sim()` abstained for `int8` after #982/#987, but the `float32` arm still fell through to `1 - distance / (2 * EMBEDDING_DIM)`. That mapping assumes unit norms and divides by the dimension instead of 2, so on a `float32[1024]` store every candidate collapsed into a ~0.9993-0.9996 band: ordering survived, amplitude did not, and the 20% working-memory dense blend received a near-constant term, which is why the documented recall-first lexical admission opt-in could not be used. The score now comes from the stored blob through the existing `_vec_float32_blob_cosine()` helper, exactly like the int8 arm: `sim` is the true cosine, rows written before normalization was enforced are still exact, and a candidate whose blob is unavailable abstains (`None`) so the caller routes the whole candidate set through the exact compatibility scan rather than reporting a fabricated number (a blob whose length cannot be a vector of the query's shape counts as unavailable, matching the int8 arm's length check). `_wm_vec_search_sqlite()` now fetches the vector column for `float32` as it already did for `int8`; the `bit` arm, the admission gates and the schema are unchanged, and the `int8` arm kept its scoring (its candidate-window routing is covered by the entry above). Measured on a synthetic `float32[768]` store: a row at true cosine 0.3772 reported `dense_score` 0.999273 before and 0.377211 after. Regression tests live in `tests/test_wm_vec_float32_blob_scoring.py` (unit scoring, a real sqlite-vec `vec_working` table, the `_wm_vec_search()` wrapper and `recall()` gold-vs-distractor ranking); `float32` was removed from the `test_row_sim_other_arms_keep_legacy_mapping` parameter list, which asserted the old mapping for that arm.
- **Doctor and Repair share sqlite-vec capability for `vec0` databases (#1040 D1).** Repair loads the optional extension on planning and bound write connections to match Doctor's schema checks; without the `embeddings` extra, unverifiable schemas remain fail-closed. The separate D2–D4 restrictions remain unresolved.
- **Malformed Hermes `sync_roles` config now warns while remaining fail-closed (#1033).** Comma-separated strings and native role lists remain supported; explicit empty values still disable autosave. Invalid non-empty values, including stringified lists, no longer fail silently or broaden capture, and role precedence is recomputed on provider reinitialization so stale overrides do not persist.

- **`mnemosyne-uninstall --help` no longer uninstalls (#1048).** The `mnemosyne-uninstall` console script was wired to `uninstall()`, which never reads its arguments, so `--help`, or any argument at all, removed the provider plugin and reset `memory.provider` to `null` in the Hermes config. It now goes through `uninstall_main()`, which parses first: `--help` prints usage, unknown arguments are rejected, and `--hermes-home` is honored. `mnemosyne-install` was already fixed on the 4.0 line by #991. New tests run both scripts, resolved from `pyproject.toml` exactly as packaging does, against a seeded Hermes home and require `--help` and unknown options to leave it untouched, and require every console-script target to import and take only optional parameters.
- **`mnemosyne reindex` now honors `--db` and `--bank`, and rejects unknown options before opening a store (#1045).** `cmd_reindex` read flags with `"--x" in args` membership tests, never consumed a value for `--db`/`--bank`, and never rejected unrecognized flags; it always opened the default store, no matter which flags were passed. The automatic pre-reindex backup (`create_backup()`) also always targeted the default database, not the store reindex had actually opened. Args are now parsed in a loop, matching `cmd_doctor`: `--db PATH` and `--bank NAME` select the store, the two are rejected together, and any unrecognized flag exits before a store opens. The resolved path is passed to both the reindex operation and its backup. A `--db` file or `--bank` name that does not exist now exits with an error before any database, bank directory or backup is created, and reindex opens its target through `BeamMemory` so importing `mnemosyne.core.memory` no longer initializes the default database during a targeted run.
- **One process serving several Hermes homes now binds memory at call time, not at init time (#1050).** The provider captured the beam, agent identity, and session of whichever home initialized last and used that ambient slot for every later turn, so a write issued from home A could land in home B's database while the audit said A. The provider now keeps a home-keyed bindings dict and resolves the active binding from the turn's home on each call; the last-initialized binding is kept only as the out-of-turn fallback (cron/teardown keep their previous behavior). Canonical rows carry writer provenance (`writer_id`, `writer_home`, recorded per version, portably for `writer_id` and store-local for `writer_home`); canonical remember/forget fail closed with a structured `canonical_owner_mismatch` error when a turn's profile does not own the bound instance — a loud refusal, never a silent reroute; and the auto-sleep/flush workers run inside the caller's copied context so their capture writes bind to the session that spawned them.

- **Legacy `memory_events` databases missing `device_id` now open (#1047).** Initialization and `mnemosyne migrate` add the column before creating its index; migration dry-run reports the pending change. Historical sync-event schema conversion is not included.
- **Media understanding now works from configuration alone.** The documented setup for describing media is `MNEMOSYNE_MODALITY_ENABLED`, `_BASE_URL`, `_API_KEY` and a model, but nothing ever registered the built-in OpenAI-compatible adapter, so a fully configured install made no request and every `remember_media()` call returned `unavailable`. Only hosts that called `set_modality_backend()` themselves got descriptions. The adapter is now registered on the first describe after the operator opts in, never at import, and never over a backend the host registered. Local files also go out with their real media type (`image/png`, not `application/octet-stream`), which vision endpoints validate and would otherwise reject.
- **Authorized ID-based forget now reaches episodic memory without crossing tier ownership (#959, #1002).** `BeamMemory.forget_episodic()` and the core/Hermes forget paths delete session-owned or global episodic rows and their tier-specific vectors. Shared `annotations`, `memory_embeddings`, and `gists` rows are deleted only when no parent with the same ID survives in another tier; on a working/episodic ID collision they are retained rather than guessed away. The existing working-memory cascade uses the same symmetric guard. This is a backward-compatible safety boundary for the current untyped child schema; explicit typed child ownership and ambiguous-row migration remain tracked in #1002.

- **`memory.mnemosyne.tools` treats the serialized sentinels `"None"`/`"null"` (any case) and an empty string as unconfigured, not as a literal tool name or an empty allowlist (#1021).** A config/UI layer can round-trip a real `None` into one of those strings instead of YAML `null`; both providers previously raised `Unknown Mnemosyne tool(s)... None` for the quoted string and, for an empty string, silently exposed zero tools. Both now fall back to the documented default (expose every Mnemosyne tool), the same as an omitted key or YAML `null`. `tools: []` is unchanged and still exposes none.
- **Hermes package compatibility is now enforced at dependency resolution (#1014).** `mnemosyne-hermes 0.7.3` requires `mnemosyne-memory>=4.0.0b3`, the first core release that contains the write-policy, query-sanitization, verbatim-ledger, and upgrade APIs imported by the provider. The catalog wrapper carries the same floor. This prevents the resolver-valid but runtime-broken pair produced by `mnemosyne-hermes 0.7.2` with every then-released core wheel.
- **Hermes skip-context re-initialization now explains when it intentionally drops a live memory provider (#988).** A primary provider that is re-initialized under `subagent`, `cron`, or another configured skip context must clear its Beam to prevent writes into the wrong session. That safety reset remains unchanged, but it now emits one WARNING, returns additive `reason_code="reset_by_reinit"` in `memory_unavailable` tool payloads, and exposes an `UNAVAILABLE` system-prompt notice until a primary initialization restores memory. A provider that begins in a skip context remains silent and reports `reason_code="skipped_context"`; ordinary initialization failures report `init_failed`.

- **Hermes audit writes now survive provider/tool-call thread handoffs (#997).** Both the legacy and standalone provider surfaces open their audit connection for cross-thread use and serialize each execute/commit pair, while retaining best-effort non-raising behavior. The first write failure per provider instance is logged at warning level; later failures remain debug-level to avoid log flooding. Connection timeout and busy-retry behavior are unchanged.

- **beam**: score working-memory int8 vector candidates from their stored bytes (`_vec_int8_blob_cosine`) instead of the legacy `1 - distance / (2 * EMBEDDING_DIM)` mapping, which compressed every candidate into a 0.92-0.95 band and left the working-memory dense blend with no amplitude to re-rank. A candidate whose blob cannot be read is not scored from its distance: the arm abstains and the exact compatibility scan handles that candidate set, matching the episodic paths from #911. Other arms are unchanged. (#982)


- **`forget()` after-commit events now honor SQLite transaction terminators and `executescript()` implicit commits (#963).** Connection- and cursor-level `COMMIT`, `END`, `ROLLBACK TRANSACTION` and scripts now drain or clear queued `MEMORY_INVALIDATED` hooks at the actual transaction boundary, so rollback cannot publish a stale event and a script failure cannot delay an already-committed event until an unrelated later commit.

- **Standalone Hermes setup and status now survive every discovery path (#983).** The `mnemosyne-hermes` package, catalog directory wrapper, and generated persistent wrapper expose the provider CLI contract without declaring a desktop config schema that would write a second config store. `hermes memory status` uses a bounded, terminal-safe, read-only, fail-soft, secret-free view of `memory.mnemosyne`; setup keeps the provider name, existing config keys, data paths, tools, and CLI unchanged.
- **The standalone `mnemosyne-hermes` package builds again.** A direct push on 2026-09-17 replaced `integrations/hermes/pyproject.toml` with a Hermes catalog wrapper named `mnemosyne-plugin`, so `python -m build` produced a wheel under the wrong name and CI's editable install failed. Reverted; the catalog plugin gets its own directory instead of reusing the PyPI project root.

- **Hermes canonical recall no longer treats individual CJK characters as topical evidence (#971).** Canonical matching now uses overlapping CJK bigrams while leaving ordinary prefetch tokenization unchanged, so unrelated Japanese, Korean and Chinese profile facts cannot enter automatic context or displace ordinary explicit-recall results merely by sharing common characters. Exact one-character CJK queries remain supported, as do short two-character terms and the existing Latin and Cyrillic paths.
- **Polyphonic dense recall now honors episodic eligibility before its bounded vector result set.** Unmarked float32, int8 and binary stores are scanned over only the eligible episodic join with representation-safe cosine scoring, so another session, channel or filter cannot crowd out a valid vec-only row. Author and channel searches preserve the same cross-session scope rules through final Polyphonic filtering as linear recall. Marked stores retain sqlite-vec KNN and refill only while the finite KNN boundary may still hide an admissible row, falling back to an exact eligible scan when the 4096-candidate boundary cannot exclude one; ordinary low-similarity candidates no longer turn a bounded KNN lookup into a full-store scan. Pure and legacy Polyphonic scoring use the same stored-blob cosine and admission threshold as linear recall. If a blob-bearing KNN projection fails but its distance-only retry succeeds, unscoreable rows now fall through to the existing JSON fallback and set its diagnostic instead of suppressing a valid fallback result. A reindex performed without a usable sqlite-vec backend leaves both the untouched vec table and its existing format marker unchanged instead of falsely certifying legacy blobs as normalized. If the linear recall path cannot read the format marker, it now routes conservatively through the same exact-cosine scan instead of treating the unresolved store as KNN-safe. Existing JSON fallback rows remain available through the pre-existing fallback path when sqlite-vec is absent or unusable; this change does not add JSON-only candidate fusion or rewrite existing records.
- **Speaker-stamped recall queries now use one shared sanitizer in both Hermes providers (#919).** Stamp-only input skips query-driven prefetch while retaining existing query-independent identity context. Candidate-only normalization preserves unstamped text and retained suffixes. Explicit recall uses the same helper and rejects empty queries. Plugin-loader isolation is separate in #920.

- **Episodic consolidation now preserves its produced embedding when a sqlite-vec write fails (#948).** The summary and matching JSON fallback commit together inside the existing transaction, so a later process without sqlite-vec can still use dense fallback lookup. If both dense writes fail without aborting the transaction, the summary commits FTS-only and a redacted warning reports that outcome. Transaction-aborting SQLite failures instead roll back the summary and propagate, so no ID is returned. Embedding-provider failures retain the existing FTS-only best-effort behavior; successful sqlite-vec writes remain ANN-backed. No historical rows are rewritten.
- **Episodic degradation now refuses to split dense embedding stores when a persisted sqlite-vec table is unusable (#946).** If `vec_episodes` exists but the active connection cannot use it, the row's existing degradation savepoint rolls back the content, tier, timestamp, JSON/binary vectors, and ANN row together. Databases with no `vec_episodes` table retain the existing JSON/binary fallback behavior; no historical rows are rewritten.
- **Optional `embeddings` and `all` installs cap `sqlite-vec` below 0.1.10 (#889).** With `sqlite-vec>=0.1.0`, a fresh 4.0.0b1 install resolved the 0.1.10 alphas, whose `vec0` extension is compiled for AVX2 with no runtime dispatch. On any CPU without AVX2 the first `recall()` died with SIGILL, exit code 132, which an external tester hit on a real 86 MB store during the b1 beta (#849). The requirement is now `>=0.1.9,<0.1.10`. 4.0.0b2 exists to get this onto PyPI.
- **`mnemosyne_diagnose` ignored the requested bank.** `run_diagnostics()` has accepted a `bank` argument all along, but the MCP handler never passed one, so a caller diagnosing one bank was silently given the default bank's report and database path. The handler now forwards the bank and names it in the result. Unspecified stays `None` rather than collapsing to the literal `"default"`, because those select different databases and conflating them would change which database an existing caller inspects.

- **Deleting a memory no longer leaves its gist, annotations or fallback embedding orphaned (#904).** `BeamMemory.forget_working` has cascaded a memory's support rows since #782, but two other delete paths did not go through it. `mnemosyne_validate` with `action="delete"` removed the fallback embedding, the annotations and the vector row but not the gist, and the Hermes provider's own copy of that handler removed only the `working_memory` row, so every delete through the provider stranded all four. Because `remember()` writes a gist of its own, ordinary store/delete cycles accumulated one orphan per deleted memory indefinitely; the reporting database held 1,502 of them. Both handlers now perform the same cascade as `forget_working`, in the same transaction as the parent delete, and the gist step stays guarded on the table existing so databases predating the `gists` table are unaffected. The provider's validation handler also gained the rollback guard the MCP handler already had: it returned `validation_failed` without rolling back, so a failure after the deletes -- the `memory_validations` insert, say -- left them pending on a long-lived connection for a later unrelated commit to make permanent. Existing orphans are not cleaned up retroactively; `mnemosyne doctor --all` continues to report them.

- **Event timestamps and working-memory retention now use chronological UTC instants.** Mixed-offset and whitespace-padded timestamps are compared consistently for TTL and keep-newest limits. Consolidation preserves separately validated event dates, safely degrades invalid stored metadata, and does not strand source claims. Empty embedding results no longer roll back episodic summaries, including the non-sqlite-vec fallback. Existing records are not rewritten.

- Repeated discovery of a successfully loaded canonical plugin path reuses its module and classes across plugin managers. Discovery does not hot-reload changed plugin files.

- Plugin discovery uses lossless canonical-path module keys to avoid standard-library shadowing and cross-directory filename collisions. Failed loads restore only module and registry entries still owned by that load; successful modules remain importable.

- **The CLI no longer crashes on non-Windows-1252 memory content when its output is piped.** When `mnemosyne` is spawned by agent tooling with piped stdout on Windows, Python defaults `sys.stdout` to cp1252, and `recall` (or any command printing memory content) died with `UnicodeEncodeError: 'charmap' codec can't encode character '\u20b1'` the moment a stored memory contained a character outside cp1252, such as the peso sign, an emoji, or CJK text. `run_cli()` now reconfigures `sys.stdout` and `sys.stderr` to UTF-8 with `errors='replace'` at startup, so output stays correct when the environment provides UTF-8 (or supports it) and degrades to replacement characters instead of a traceback when it does not.
- **CI no longer hangs silently on an `mcp` release (#871).** `mcp` 2.1.0 deadlocks the streamable-http test teardown, so every matrix job burned its full time budget with zero `FAILED` lines and no commit to blame. The dependency now excludes 2.1.0, and the CI pytest invocations run under `pytest-timeout` (900 s per test, thread method) so a future hang surfaces as a named failure instead of a bare red job.
- **Fact extraction no longer persists truncated or value-free objects (#837).** The rule-based `EpisodicGraph.extract_facts` regexes matched their optional article inside the next word, so `"Alice is already ready"` stored `(Alice, is, lready)`; and nothing guarded the object side, so `"Bob is different"` stored `(Bob, is, different)` and `"Carol uses an extremely reliable editor"` stored `(Carol, uses, extremely)`. Those rows reached `facts`, `graph_edges` and `consolidated_facts` through `remember`, its dedup-update branch, `remember_batch` and `consolidate_to_episodic`, and `fact_recall` surfaced them. Because every such triple shares `(subject, predicate)` with the real facts about that subject, the veracity consolidator also read each one as a contradiction. The article group is now anchored as a whole word, and a new `_is_low_quality_object` rejects a lone lowercase object that is a function word, a transient-state adjective, a filler, or a stance/degree adverb. The guard is a closed word list, not a suffix or shape rule, so names and nouns such as `Sally`, `Italy`, `family` and `developer` cannot be rejected, and a capitalised token (`Rust`, `ComfyUI`) always passes. The patterns capture one object token and still do, so an adjective phrase reaches the guard as its leading modifier and the rule is about that word alone; widening the capture would change every object row and is deliberately not part of this fix. Article-led subjects are rejected when the article opens a common-noun phrase (`"The silence is different"`), and kept when it opens a name (`"The Matrix is a film"`, `"A New Hope has a sequel"`), which the word after the article decides. Existing junk rows are not cleaned retroactively. Restores, in a narrower shape, the fix from #248, whose commits are no longer reachable from `main` (#862); thanks @ekinnee for the independent report.
- **Optional `embeddings` and `all` installs cap `onnxruntime` below 1.29.** This avoids `blkid` stderr on minimal Linux/aarch64 systems.
- **CI stopped being able to verify anything, because an unpinned dependency changed ASGI behaviour (#860).** `tests/test_mcp_streamable_http.py` drives the authenticated SSE GET by hand through the TestClient portal, and its `receive()` never delivered the initial `http.request` message. That violates the ASGI contract, but mcp 2.0.0 answered without waiting for it, so the driver passed. mcp 2.1.0 reads the request body to enforce `max_request_body_size` (SDK #3336), so the handler now blocks before `http.response.start`, the test's wait fails, and `TestClient.__exit__` then blocks forever draining a task group that still holds the wedged ASGI task. The job ran to its six-hour ceiling and reported nothing.

  The dependency is declared `mcp>=2.0.0` with no upper bound, so every run resolves the newest release at install time. mcp 2.1.0 was published on 2026-08-24 at 19:04 UTC; every green run predates it and every hung run follows it. This was not intermittent and not a race: 0 hangs in 22 consecutive runs on 2.0.0, then 4 hangs in 4 runs on 2.1.x, and the same boundary reproduces locally on the unmodified test.

  The server itself is unaffected. Driven over a real socket, mcp 2.0.0 and 2.1.1 both answer the session GET with 200 and `text/event-stream` immediately, so no released version of Mnemosyne is affected and the requirement stays unbounded. Only the hand-written scope could omit a message a real server always sends.

  Three changes: `receive()` now delivers `http.request` before blocking; the ASGI call runs as a portal task whose future is cancelled in a `finally`, so a stuck stream or any failing assertion reports instead of wedging teardown; and `pytest-timeout` caps any single test at 300 seconds, roughly a hundred times the slowest test in the suite, so the next surprise of this shape costs five minutes and names itself instead of costing six silent hours.
- **Native Windows no longer defaults to an install mode that cannot succeed (#857).** `mnemosyne-hermes install` defaulted to `symlink` on every platform, but Windows only permits creating a symbolic link with Developer Mode enabled or an elevated shell. Without one, the install failed with `WinError 1314`, so it worked for some users and not others depending on a privilege nobody thinks to check. On native Windows the default is now persistent wrapper mode, which writes a real plugin directory and needs no privilege; `--mode symlink` still works for anyone who holds it, and nothing changes on Linux, macOS or WSL. An omitted `--mode` resolves to wrapper *before* installation begins rather than switching after a failure, and an explicit `--mode symlink` that hits `WinError 1314` is never switched automatically: it fails with recovery guidance, and the message says so plainly.
- **CLI failure boundaries now emit stable sanitized error codes.**
- **The Core wheel no longer ships `examples/` as an installed top-level package.** #729 excluded the repository-only `integrations` tree from root package discovery, but the same greedy finder still swept `examples`, so installing `mnemosyne-memory` placed a top-level `examples` package into `site-packages`, where it can collide with or shadow any other distribution's `examples` module and a user's own `import examples`. `examples*` is now excluded. The wheel regression suite asserts the entire top-level surface rather than individual leaked directories, so the next repository-root directory cannot reach `site-packages` unnoticed.
- **Portable JSON exports now disclose partial data (#602).** The additive completeness manifest lists populated persisted surfaces omitted entirely and exported sections that omit populated fields; import reports the source artifact's evidence instead of implying a lossless restore. Older export files remain importable with unknown completeness.

- **Hermes plugin tools no longer talk to a second, never-initialized provider.** `register()` constructed one `MnemosyneMemoryProvider` for MemoryManager and a second for PluginManager tool handlers. Desktop/`tool_call` hit the empty instance and returned `Mnemosyne not initialized` while the CLI and `hermes memory status` used the live DB. Both paths now share one instance, and a primary-context tool call lazy-initializes if Hermes never called `initialize()`.
- **Native Windows Hermes venv discovery now finds `Scripts/python.exe` (#809).** Implicit `mnemosyne-hermes install` discovery now supports validated native Windows virtual-environment layouts through launcher siblings, known Hermes roots, the active prefix, and `VIRTUAL_ENV`; explicit `--python` remains authoritative.
- **Windows Hermes symlink installs now explain WinError 1314 recovery (#807).** When Windows denies symbolic-link creation because Developer Mode or the symbolic-link privilege is unavailable, the installer fails closed and prints a command-safe persistent wrapper retry using the resolved Hermes Python; it does not switch modes automatically.
- **CJK-labelled secrets are now detected, flagged and redacted (#806).** A secret introduced by a Chinese/Japanese/Korean label with a fullwidth separator (`数据库密码：s3cr3t_...`) previously bypassed the write classifier, hygiene secret flagging and doctor preview redaction. `detect_secrets` now recognizes a curated set of CJK labels (`密码`/`密钥`/`令牌`/`口令`/`私钥`, `パスワード`/`秘密鍵`/`トークン`, `비밀번호`/`키`) followed by an ASCII or fullwidth separator, with a credential-value predicate that requires a non-CJK, token-like value (8+ chars, at least one ASCII letter or digit) so ordinary Chinese policy prose such as `密码：建议每90天更换一次` is never classified as a secret. The write classifier and hygiene consume this through `detect_secrets`; doctor preview compiles the same canonical patterns for redaction.
- **Hermes wrapper validation timeout is configurable (#804).** `mnemosyne-hermes install --mode wrapper` now accepts `--import-timeout SECONDS` (default: 60) for both selected-Python validation probes, rejects non-positive/non-finite values, and gives a retry command when validation times out.
- **Committed memory invalidations no longer report failure when enhanced-recall cache eviction fails (#594).** The mutation remains successful and the cache error is logged for reconciliation.
- **Hermes providers no longer clear the shared host LLM backend while another primary provider remains active (#551).**
- **The OpenAI-compatible modality retry test is deterministic under load (#798).** Its localhost stub handles one request at a time and records response statuses, so the 401/no-retry contract is checked against the response actually served.
- **Raw dialog no longer starves distilled facts out of the dense recall voice (#696).** Conversational capture (`source='conversation'`, and legacy `honcho_*` imports) is topically identical to the queries that retrieve it, so those rows saturated the nearest-N working-memory vector pool and pushed distilled facts beyond it. An affected fact surfaced with `dense_score=0.0` or did not surface at all. Dialog sources are now excluded from the working-memory dense candidate pool while remaining fully reachable through FTS. #608 widened the candidate neighbourhood, which helps a shallow flood; this is what makes that capacity effective against the flood itself.
- **`hermes mnemosyne export` honors the resolved bank instead of leaking the default (#690).** Explicit and profile-resolved bank selections are now passed to the export-side `Mnemosyne` instance. A selected bank is validated through a read-only SQLite preflight before any Beam, Mnemosyne or output initialization, and a missing, directory-incomplete, table-incomplete or column-incomplete bank is rejected without creating an output artifact or mutating the bank. Validation failures do not expose filesystem paths. Export with no selected bank is unchanged.
- **An uncached local model download now warns before it starts (#703).** The first use of the local GGUF path could spend a long time fetching roughly 656 MB with nothing said. A single warning now names the model file, the HuggingFace repository and the destination cache path, states the size for the built-in default artifact, and explains both the pre-cache option and the AAAK-only opt-out via `MNEMOSYNE_LLM_ENABLED=false`. Default, cache, download, retry and fallback behavior are unchanged, and nothing is written to CLI or MCP stdout.
- **Hermes wrapper installs are no longer clobbered by a forced symlink install.** Wrapper mode is the Docker-safe integration path, and a generic forced symlink install could remove its import bootstrap and leave profile links resolving to the package directory. A wrapper-to-symlink downgrade now requires an explicit request, and wrapper refreshes are validated and staged before they replace a working install. Legacy fresh symlink installs, opted-in profile links and the `upgrade` path are unchanged.
- **API embedding failures no longer vanish as a silent `None` (#735).** `embed()` / `embed_query()` returned a bare `None` whenever the OpenAI-compatible endpoint failed, so callers such as `BeamMemory.remember()` skipped vector storage with zero diagnostics and no log entry (the `except Exception` warning path never fired). The public API now fails loud: when the API path is active but yields no vectors, both functions raise `RuntimeError` naming the redacted endpoint and model (never the input text or credentials), and `_embed_api` logs the previously-silent missing-API-key path for OpenRouter endpoints. Best-effort call sites (`memory.py` legacy dual-write, Hindsight import backfill, SHMR `_embed`) catch the exception and degrade gracefully, so memory writes and imports still succeed without vectors. Endpoint URLs in the credentialed cleartext/redirect policy refusals are now redacted with `_safe_api_endpoint()` before formatting, non-finite API vectors (`NaN`/infinity) are rejected before storage, and `BeamMemory.update_working()` removes the row's previous derived vector from both `memory_embeddings` and `vec_working` when a content change cannot be re-embedded, so dense recall never scores new content with a stale embedding.
- **Forgetting a working memory now removes its associated gists (#782).** Direct and batch forget paths previously left derived gist rows behind, allowing stale context to survive deletion. Cleanup is atomic and preserves the existing session authorization boundary.
- **The `mnemosyne-stats.py` test suite now runs against a hermetic pytest-owned database instead of the developer's real one (#783).** `tests/test_mnemosyne_stats.py` shelled out to the stats CLI without an environment override, so on a developer machine it resolved the ambient `MNEMOSYNE_DATA_DIR` / `HERMES_HOME` / `HOME`, read and reported on the real Mnemosyne database, and wrote snapshots into real home directories; `test_rapid_fire` flaked when a live database had concurrent writers, and the tests exposed the developer's stored memories. An autouse module fixture now points the subprocess at a seeded `tmp_path` bank plus tmp home/wiki dirs and re-points the assertion helpers at the same locations, making the tests hermetic and ordering-independent.
- **Automatic working-memory consolidation no longer calls `sleep_all_sessions()`, and `auto_sleep_enabled: false` is honored (#771).** The Hermes provider's `_maybe_auto_sleep()` previously selected `sleep_all_sessions()` by capability probing, which could sweep unrelated sessions. Its worker now calls `sleep()` on the `BeamMemory` instance bound to the triggering session. The provider also reads the core `auto_sleep_enabled` config key (via the Mnemosyne config bridge, matching the root provider) in addition to the Hermes `auto_sleep` key, so `mnemosyne config set auto_sleep_enabled false` disables automatic consolidation.
- **The Core wheel no longer ships the repository-only Hermes provider source/test tree (#729).** The root setuptools package finder did not exclude the nested `integrations/` tree, so `mnemosyne-memory` wheels bundled the standalone Hermes provider and its tests even though it is published separately. `integrations*` is now excluded from Core package discovery, while the standalone `mnemosyne-hermes` package remains separate; regression tests build both wheels and assert their contents.
- **`valid_until` timestamps are now aware UTC everywhere (#525).** `invalidate()` wrote a naive local wall-clock ISO value while SQLite-side surfaces (doctor, repair, MCP validate) compare against UTC `julianday('now')` / `CURRENT_TIMESTAMP`, so expiry checks disagreed by the host's UTC offset and shifted with DST. The write path and every Python-side `valid_until > ?` comparison now use `datetime.now(timezone.utc)`. All read filters compare stored values chronologically (`julianday`) rather than by ISO string ordering, so offset-bearing and space-separated legacy rows are judged by their actual instant; offset-bearing values are canonicalized to UTC at every supported persistence boundary (`remember`, `consolidate_to_episodic`, `import_from_dict`, Hindsight import, sync-apply). Legacy rows written without an offset are interpreted as UTC (the same interpretation SQLite already applies), and only an exact `YYYY-MM-DD` `valid_until` input keeps pass-through semantics (any other parseable form, including lowercase `t` separators, is normalized; unparseable values pass through unchanged).
- **SHMR clustering no longer crashes with a dimension mismatch (#762).** `harmonize()`'s `_embed()` passed a `str` to `embeddings.embed()`, which expects `List[str]`; the string was iterated per character, so each embedding's dimension scaled with the text length and `_cluster_by_similarity()` failed whenever two candidates had different lengths. `_embed()` now wraps the text in a list, returns a fixed-dimension vector, and degrades to zeros when embeddings are unavailable. The `harmonize()` facts query also drops a filter on a `status` column that the `facts` table does not have, so the candidate step no longer raises `OperationalError`.
- **MCP `tools/list` no longer advertises tools that cannot be called (#728).** Eight schemas (`mnemosyne_triple_end`, `mnemosyne_sync_push`/`pull`/`status`, `mnemosyne_persona_promote`/`demote`/`list`/`reinforce`) were published over MCP without a dispatch handler, so every `tools/call` for them failed with `Unknown tool`. The advertised surface is now filtered to the handler registry, and a parity test asserts the advertised set matches it exactly.
- **The Hermes provider's failure diagnostic missed two virtualenvs over one base interpreter (#709).** `register_memory_provider()` compared `_hp.resolve()` against `Path(sys.executable).resolve()`. A venv's `bin/python` is a symlink to the interpreter it was created from, so resolving collapsed two distinct environments onto that one binary and skipped the diagnostic in exactly the case it exists to report; on macOS it also rewrote `/tmp` to `/private/tmp`. It now uses the `_hermes_python_mismatch()` helper added for #736, which compares environment roots, so the provider diagnostic and `mnemosyne-hermes status` answer the question the same way. That helper now normalises both sides with `os.path.normpath` before deriving the root: without it a path spelled `<venv>/bin/../bin/python` yielded `<venv>/bin/..`, which names `<venv>` but does not compare equal to it, so one environment was reported as two. Normalising is lexical and does not follow symlinks, so venv identity is preserved.
- **Recall no longer silently misses leading-hyphen and symbolic query fragments (#744).** Queries containing leading-hyphen fragments such as ``rm -rf`` or ``--force`` could produce invalid FTS5 queries or no usable FTS terms (a token must start with a word character, and FTS5 treats a leading ``-`` as the NOT / column-exclusion operator), and symbolic code names such as ``C++`` or ``C#`` were dropped by the three-character meaningful-token gate, so recall returned an empty list without an error. Leading-hyphen fragments are now split into their components and matched through the FTS5 and lexical paths (``-v``-style single-character flags are included while stopwords and digits stay excluded); literal flag queries reject bare-component-only candidates regardless of configurable scoring weights. Symbolic code names are admitted as exact lexical tokens on both sides, so ``C++`` recalls memories containing ``C++`` without admitting ``c``-token distractors.
- **`mnemosyne-hermes status` now reports the real interpreter mismatch (#736).** The warning compared interpreter paths but claimed a Python version mismatch and printed a bare version number instead of a runnable fix; it now compares the Hermes and installer environments and emits a shell-quoted `→ Run: <python> -m pip install -U 'mnemosyne-hermes[all]'` command.
- **A query embedding whose dimension disagreed with the store's `vec0` tables crashed `recall()` (#753, fixed in #754).** `_vec_search` (the episodic KNN over `vec_episodes`) executed its MATCH without exception handling, so `sqlite3.OperationalError: Dimension mismatch for query vector` propagated straight out of `recall()` and took down the calling process — while the write path (`_wm_vec_upsert`) logged and dropped the mismatched vector, and the working-memory KNN (`_wm_vec_search_sqlite`) already returned `[]`. Most often hit when a process resolves a different `MNEMOSYNE_EMBEDDING_DIM` than the one that dimensioned the store. `_vec_search` now degrades the same way: vector recall is disabled for that call, `recall()` falls back to its other voices, and the log carries actionable guidance: the existing `_dim_mismatch_message()` self-heal steps when the configured dimension disagrees with the store, or a pointer at the embedding endpoint (explicitly not a reindex) when the endpoint serves a differently-dimensioned query vector while store and configuration agree.
- **MCP SSE authentication rejects malformed non-ASCII bearer tokens with `401` instead of returning a server error (#739).**
- **Thread-local SQLite connection churn no longer accumulates file descriptors.** Connection creation now periodically runs process-wide cyclic-garbage collection, reclaiming unreachable SQLite handles without closing connections still referenced by live objects. Because collection scans all unreachable cycles, its occasional tail latency depends on process heap size.
- **API embedding failures now leave a redacted diagnostic trace (#735).** Final HTTP, network, and invalid-response failures still degrade to keyword-only retrieval, but now log the endpoint and safe error class or status without request content, API keys, URL userinfo, query strings, or fragments.
- **Hermes tool discovery now honors `memory.mnemosyne.tools` (#725).** Tools outside the configured allowlist are no longer advertised through Hermes provider schemas before provider initialization.
- **Truncated LLM reasoning traces no longer reach memory persistence (#734).** Malformed or unbalanced `<think>` output is rejected before fact extraction, model-refresh parsing, or sleep consolidation; sleep falls back to AAAK rather than persisting a partial LLM summary.
- **Single-item embedding observability (#718).** `remember()` now warns when
  an available embedding backend returns no vector or the wrong vector count,
  while preserving the best-effort memory write.
- **Episodic degradation preserves atomic vector refreshes (#691).** Refreshing sqlite-vec embeddings no longer commits inside a degradation savepoint, so a failed refresh rolls back its content and vector update together.
- **Hermes interpreter discovery accepted an unvalidated candidate (follow-up to #618/#620).** #620 taught `_find_hermes_python()` to follow a shell-wrapper launcher through its `exec` target, which fixed the reported case. Two paths still returned the wrong interpreter: a launcher that is neither a symlink nor an `exec` wrapper resolves to itself, so a sibling `python` in a shim directory such as `~/.local/bin` (commonly a Homebrew or system symlink) was still returned as "Hermes' Python"; and the known-install-root branches returned `candidate.resolve()`, which follows a venv's `bin/python` symlink to its base interpreter and discards the venv. An implicitly discovered candidate is now returned only when its directory is a real virtualenv (`pyvenv.cfg`) and its interpreter is executable, from the launcher, the install roots, `sys.prefix` and `VIRTUAL_ENV` alike, and no branch resolves the interpreter symlink. An explicit non-empty `--python` stays authoritative and deliberately bypasses that validation; an empty one is rejected rather than falling through to discovery. `--python` is now authoritative and reaches symlink-mode discovery and `--dry-run`, where it previously affected only wrapper installs. **Behavior change:** a symlink install fails closed when no validated interpreter is found, naming `--python`, where it previously proceeded; `--no-bootstrap` continues without dependency validation, since it already installs nothing into Hermes' environment.
- **Windows Git Bash/MSYS backup destinations no longer silently land on a drive-relative path (#659).** `mnemosyne backup /c/...` now writes to the intended `C:/...` destination. Ambiguous POSIX-rooted destinations are rejected before backup creation instead of reporting success for a different location; native Windows, UNC, and relative paths remain supported.
- **The built wheel now ships `hermes_memory_provider/plugin.yaml` (#656).** `pyproject.toml` declared no `package-data` for `hermes_memory_provider`, so a normal `pip install mnemosyne-memory` (unlike an editable install) omitted the manifest Hermes' plugin loader requires, leaving the documented `hermes_memory_provider` symlink install pointed at a directory with no `plugin.yaml`.
- **Invalidation replacement links now require an accessible memory (#676).** `mnemosyne_invalidate` rejects an unknown or out-of-scope non-empty `replacement_id` before changing the target, so rejected replacements do not create links at invalidation time.
- **`bge-m3` embedding alias resolves its 1024-dimensional vectors (#666).** The unqualified model name now resolves identically to `BAAI/bge-m3`, avoiding an unknown-model startup error when no explicit dimension override is set.
- **MCP invalidate now reports scope-safe failure (#660).** `mnemosyne_invalidate` returns `memory_not_found` instead of claiming success when its target is outside the current scope or cannot be mutated, preserving scope isolation.
- **Recall diagnostics were dead under `MNEMOSYNE_POLYPHONIC_RECALL=1`.** The polyphonic branch of `BeamMemory.recall()` returned before the C4 recording block, so every recall that ran through the polyphonic engine (vector/graph/fact/temporal voices) never incremented `mnemosyne_recall_diagnostics` counters — the tool reported `calls: 0` under the flag that production deployments use. The polyphonic branch now records tier hits and call counts itself, mapping engine voices to the existing diagnostic tiers (`vector`→`wm_vec`, `graph`→`em_vec`, `fact`→`em_fts`). Recording is read-only signal and never alters recall behavior. Documented in `docs/benchmarking.md`.
- **`fallback_rate` was dead under `MNEMOSYNE_POLYPHONIC_RECALL=1`.** The polyphonic diagnostics block (added in #668) recorded tier hits and call counts but never `record_fallback_used()`, so `mnemosyne_recall_diagnostics` reported `wm_fallback_rate`/`em_fallback_rate` as `0` on every polyphonic recall — including when the vector voice degraded from the sqlite-vec fast path to a numpy full-scan (sqlite-vec absent, failing, or its top-K ANN hits all dropped in the superseded/valid_until JOIN). The engine now exposes a per-call degraded-path flag and the polyphonic block records it as `em_fallback_used`. `wm_fallback_rate` stays `0` by design: the polyphonic engine has no substring-scoring tier for working memory. Recording is read-only signal and never alters recall behavior. Documented in `docs/benchmarking.md`.

- **Persisted Enhanced Recall cache was stale after fresh `remember()` writes (#556).** `BeamMemory.remember()` now uses the established persisted-cache invalidation helper after successful new-memory and dedup-update writes, so a fresh writer evicts results warmed by another instance before the next fresh enhanced-recall request. Live peer in-memory coherence remains tracked separately in #552.
- **Hermes wrapper runtime compatibility guard (#625).** The legacy provider and newly registered persistent wrappers reject selected Mnemosyne site-packages whose virtualenv targets a different Python major/minor, or has an unreadable version, before activation/import; the error directs operators to recreate the Mnemosyne environment using Hermes' Python. Existing persistent wrapper artifacts must be force-refreshed or re-registered from a compatible Hermes-Python venv to receive this guard.
- **Vector rebuild failures are now reported explicitly (#603).** Reindexing fails on incomplete embedding batches or derived-vector write failures. `vec_working` repair also fails when its final coverage check remains incomplete. `mnemosyne diagnose --repair-vec-working` returns a non-zero exit code when a requested repair fails.
- **Persona token-cap truncation (#621).** `render_persona_markdown` now skips oversized topic sections and continues evaluating later sections, so smaller persona sections that still fit within the approximate token cap are retained.
- **Silent hermes_plugin import failure in legacy provider (#649).** `hermes_memory_provider/__init__.py` `register()` replaced bare `except Exception: pass` with `logger.warning(...)` so that failures to import the legacy `hermes_plugin/` directory are visible in logs. Previously, a missing `__init__.py` (or stale `.pyc` files) silently prevented hook registration (pre_llm_call memory injection, tools) with no diagnostic output.
- **`degrade_batch` now honors `config.yaml` at the BEAM consumer (#482).** Episodic degradation resolves `degrade_batch` as `config.yaml > MNEMOSYNE_DEGRADE_BATCH > 100` once per complete degradation pass. Reloaded YAML applies to the next pass without changing the candidate limits of a running pass.
- **BEAM recall weights now honor `config.yaml` at runtime (#482).** `vec_weight`, `fts_weight`, and `importance_weight` now resolve as `config.yaml > MNEMOSYNE_*_WEIGHT > defaults` in direct and Hermes-provider recall paths. Reloaded weights apply to the next request, and enhanced recall cache entries are isolated by the effective weight snapshot.
- **Packaged Hermes plugin manifests match the released package version (#588).**
- **Hermes provider discovery and registration work through the provider `register()` bridge (#565).**
- **Invalidating a nonexistent memory explicitly reports `memory_not_found` (#542).**
- **sqlite-vec candidate retrieval is widened before working-memory filters (#608).** Matching results are no longer excluded prematurely.
- **File-import dry run.** File-import `--dry-run` now passes through the core, MCP, both Hermes providers, and CLI surfaces to clone-based validation without changing the active database or audit data. Dry-run responses report `"status": "dry_run"` so clients cannot mistake simulated import statistics for a completed import.
- **Repaired `hygiene audit --json` → `hygiene clean` workflow (#606).** `hygiene clean` now unwraps the audit envelope produced by `hygiene audit --json` and validates each candidate before cleanup. Raw candidate arrays remain supported, and candidates with persisted `importance` values outside `[0, 1]` are accepted so the audit-to-clean pipeline completes without manual editing.
- **Model-refresh confidence: NaN cleared every gate and legacy text crashed sleep mid-batch.** JSON round-trips NaN and Infinity, and `parse_model_update_proposals` clamped NaN to 1.0 (`min` and `max` keep their first argument when a NaN comparison is False), so a NaN-confidence proposal became a top-importance memory; the auto-apply gate's `confidence < minimum` check is also False for NaN, so the same proposal reached the canonical store regardless of threshold. Separately, `apply_model_refresh_proposal` and sleep()'s proposal-remember call site converted stored confidence with a bare `float()`, so a legacy bank's text value (for example `"high"`) raised ValueError. The sleep call site runs after the claim commit, so that raise stranded the group's `consolidation_claimed_at` and orphaned every later group's claimed rows. Non-numeric and non-finite confidence now degrades per site: skipped at parse, 0.0 at the auto-apply gate, 0.5 at apply and at proposal importance. Finite values outside [0.0, 1.0] clamp to the domain bound on every path before auto-apply threshold checks and canonical storage, so a persisted 2.0 cannot remain unbounded. Hardening split out of #546 per review.
- **Russian and Spanish MEMORIA patterns contained literal backslash escapes (#560).** The `ru` instruction pattern was written with `\\\\s+` and `[^.,;!?\\\\n]` inside a raw string, so it required a literal backslash in the text and Russian instruction extraction matched nothing at all. Six `es` patterns (`negation`, `decision`, `entity`, `sequence`, `instruction`, `preference`) carried the same doubled `\\\\n`, which turned the newline exclusion into an exclusion of the letter `n` and truncated every capture at the first `n`. Both are now single-escaped, and the locale guard test in `tests/test_memoria_instruction_boundaries.py` rejects any future doubled escape.
- **Hermes session switches left Mnemosyne memory bound to the previous session (#601).**
  The standalone `mnemosyne-hermes` provider now rebinds its `BeamMemory` session when Hermes
  rotates the agent session through `/new`, `/resume`, `/branch`, undo, or context
  compression, so subsequent writes, reads, and tools use the active session.

- **Sleep consolidation output outranked its source memories by default (#506).** Two defaults let derived rows beat the content they paraphrase. (1) `consolidate_to_episodic()` omitted `tier` from its `INSERT`, so every summary entered at the schema default tier 1 (`TIER1_WEIGHT` = 1.0, full ranking weight) and kept it until age-based degradation 30 days later, placing derived rows in ranking at the same weight as the sources they paraphrase. It now accepts a `tier` kwarg, defaulting from `MNEMOSYNE_CONSOLIDATION_TIER` (default `3` = 0.25×; set `1` to restore the old behavior), clamped to {1,2,3}. This sets ranking weight only — a summary inserted at tier 3 keeps its full stored text, since `degrade_episodic()` rewrites content only for rows it moves down from tier 1 or 2, and the `sleep()` summary is already the compressed artifact. (2) Model-refresh proposals mapped the consolidation LLM's self-reported `confidence` (routinely 0.85–0.95) straight to ranking importance, which let review artifacts outrank curated content and put them above the Hermes prefetch gate's drop condition (`importance < 0.65`). Proposal importance is now capped at `MNEMOSYNE_PROPOSAL_IMPORTANCE_CAP` (default `0.5`); the raw confidence is preserved in metadata, which is what the review/auto-apply flow reads, so auto-apply thresholds are unaffected. Measured on a ~9.8k-memory production bank: a single sleep pass wrote ~1,024 tier-1 `sleep_consolidation` rows plus ~2,048 proposal rows at avg importance 0.914 and dropped a fixed 8-query recall eval from 8/8 to 2/8 top-5 hits; demoting the episodic rows to tier 3 restored 8/8. Both settings reduce the default ranking pressure of derived rows rather than guaranteeing source precedence — tier and importance are two contributions to a score that also weighs vector, FTS and temporal signals. Both are applied at write time, so **existing rows are not migrated**; see "Migrating existing banks" in `docs/api/configuration.mdx` for the two `UPDATE` statements. Both env vars are read per call, not into module-level constants (#482).

- **After-commit event hooks are now savepoint-aware (#963).** `forget()` defers `MEMORY_INVALIDATED` past a caller-owned transaction so the event fires on commit and is suppressed on rollback, but a `ROLLBACK TO <savepoint>` inside the caller's transaction undid the delete while the queued hook survived, publishing an invalidation for a row that was never deleted. The connection now mirrors savepoint scope for its hook queue through both connection-level `execute()` and a hook-aware cursor: hooks queued inside a savepoint are discarded when it rolls back and kept when it releases, and a bare `ROLLBACK` issued as raw SQL clears them like `rollback()` does. Anything bypassing both paths (e.g. a foreign cursor factory) stays invisible and an untracked name is left alone rather than guessed at. Releasing the outermost savepoint — which implicitly commits — drains the queue at once instead of leaving the event for an unrelated later commit.
- **HTTP 429 now triggers the fallback model chain (#1000).** `_is_retryable_status()` previously treated 429 as terminal, so a rate limit on `MNEMOSYNE_LLM_REMOTE_MODEL` aborted the chain and degraded consolidation to AAAK even when `MNEMOSYNE_LLM_FALLBACK_MODELS` pointed at sibling models on the same OpenAI-compatible endpoint that still had quota. 429 is now retryable for the same reason 404 and 5xx already are: on shared gateways the quota is attached to the model, not the host, so swapping the model name is the fix. 401/403 stay non-retryable because those are endpoint-wide credentials. The chain still returns `None` (and falls through to local GGUF) when every candidate is rate-limited, matching the terminal-fallback contract. Test coverage: `test_is_retryable_status` now asserts 429 is retryable, and `TestRemoteLLMFallback` gains three regression cases (`test_429_triggers_fallback_when_candidate_remains`, `test_429_on_all_candidates_returns_none`, `test_429_mixed_with_other_failures`).

### Added

- **`MNEMOSYNE_EMBEDDING_MAX_BYTES` caps API embedding inputs by UTF-8 bytes (#1199).** A character cap (`MNEMOSYNE_EMBEDDING_MAX_CHARS`, #1052) does not bound tokens: against a llama.cpp endpoint with an 8192-token slot, 6000 characters of some scripts tokenized to 9–18k tokens and still overflowed. UTF-8 bytes bound tokens from above for byte-level BPE tokenizers, so a byte cap at or below the slot bounds the input text itself; leave headroom for tokens the endpoint adds (BOS/EOS, separators, an instruction prefix). The cap is off by default and applies only to the API embedding path. When set, lone surrogates are dropped from every input, the head of the text is kept on a whole-character boundary, every cut is logged with the actual result length, and a nonempty input with no UTF-8-encodable character left (emptied by normalization or caps) raises instead of sending an empty string (an originally empty input is preserved).

- **`recall_with_evidence_pack()` adds opt-in supplemental recall evidence (#545).** The API preserves the normal primary ranking and returns a bounded, provenance-preserving `evidence_pack` from eligible additional sessions. Candidate retrieval is telemetry-neutral, honors recall visibility and temporal filters, excludes consolidated and synthetic rows, and never exposes the raw candidate pool.

- **`mnemosyne_remember_media` tool and `mnemosyne media` CLI command.** Media understanding was SDK-only. It is now a tool over MCP (with a per-call tenant `bank`) and in both Hermes providers, and a CLI command. Because a tool caller can be a remote MCP client or a model steered by what it just read, the tool refuses local paths unless they resolve, after symlinks, inside `MNEMOSYNE_MEDIA_ALLOWED_PATHS`, refuses URLs that resolve to loopback, private or link-local addresses unless `MNEMOSYNE_MEDIA_ALLOW_PRIVATE_URLS` is set, and caps inline `data:` payloads at 25 MB. The CLI and SDK stay unrestricted. The Hermes catalog manifest declares the new tool.
- **Opt-in persistent recall provenance logging (`MNEMOSYNE_RECALL_PROVENANCE=1`).** `BeamMemory.recall()` can now append one JSONL line per call to `<db>.recall_provenance.jsonl` next to the database, one file per database so two stores in one directory never share an audit trail. Each line records the query (truncated to 200 chars of raw query text), `top_k`, and the first 20 returned memories with their tier, score, importance and timestamp; no content previews are written, so the audit trail answers "which memories shaped this answer?" without duplicating the store. The file is created with `0600` permissions regardless of umask, rotates at 1 MB into a single `.1` generation (retention is the current file plus one rotated generation, capped at roughly 2 MB), and reads examine at most the last 256 KB of the current generation. The new `mnemosyne/core/recall_provenance.py` also exposes `read_recall_provenance()` for newest-first bounded reads (`limit` is a cap, not a guarantee) and `cleanup_orphaned_provenance()` to remove the audit file once its database is gone (call it at init/upgrade time; it is not wired into recall). The flag is read per call (so it can be toggled without rebuilding `BeamMemory`) and defaults to OFF, keeping the zero-config no-surprise-writes contract. The honest cost when enabled is one small locked append per call: bounded record, per-store locks so different databases never serialize against each other, no fsync, and one `os.write` per record on an O_APPEND fd, which keeps records intact across processes on local Linux filesystems (interleaving can only happen between records, never within one); NFS and network filesystems are not supported. Every failure is swallowed and logged at debug level (fail-open), so a provenance problem never breaks recall. `explain=True` calls are intentionally not logged: the explain trace returned to the caller is already the audit surface for that call. Coverage is the linear recall path: provenance is suppressed only when `recall_enhanced()` takes its enhanced branch (`MNEMOSYNE_ENHANCED_RECALL=1`, which calls `recall()` with `_skip_provenance=True`) and on polyphonic delegation, which returns before the hook; with `MNEMOSYNE_ENHANCED_RECALL` unset, `recall_enhanced()` is a plain passthrough into `recall()` and its calls are logged. This complements the in-process recall diagnostics counters, which count signals per measurement window but do not persist query-to-result mappings.

- **`TripleStore.for_bank(bank)`** returns a `TripleStore` backed by the given bank's own `mnemosyne.db`, the same file the `mnemosyne_triple_add`/`mnemosyne_triple_query` MCP tools already read and write for that bank. Bare `TripleStore()` still defaults to its own standalone `triples.db`, unchanged, so existing callers and the existing `triples.db` are unaffected; `for_bank()` is a new way to get a store that lines up with what a bank's own MCP tools see (#548).

- **`mnemosyne doctor` now reports the vector store's write format, and warns when the stored blobs predate it.** Counting rows cannot see the dense-recall defect that a reindex repairs: blobs quantized without normalization are present, well-formed, correctly sized and fully counted, so `vec_working` and `vec_episodes` both read `complete` while every blob's norm is wrong. A wrong norm inflates raw-L2 distance regardless of direction and clamps stored-blob cosine toward zero, so dense episodic recall returns nothing useful while coverage calls the store healthy. `vector_coverage` gains a `vec_store_format` entry (`normalized`, `legacy_unnormalized`, `no_vectors`, `not_configured` or `unknown`) read from the normalized-format marker on the database's `user_version` rather than from a sample of the data, because a probabilistic verdict is not a retrieval guarantee; an unmarked store is routed conservatively, so recall stays correct, but its dense scores remain unusable until the rows are re-embedded. An unmarked store with rows warns (`vectors.legacy_unnormalized_blobs`) and offers a `reindex-vector-store` repair candidate naming `mnemosyne reindex`; a marked store is silent, and an unmarked store with no vec rows reports its format without warning because it holds no blob that could have been mis-encoded (`vec_facts` is excluded on the same grounds — it is recreated empty by a reindex and still has no writer). Read-only throughout, and a `beam` import that fails degrades the entry to `unknown` rather than to a verdict doctor cannot support.

- **A Hermes plugin-catalog directory, `integrations/hermes-catalog/`.** The catalog installs a directory, not a pip package, and a `plugin.yaml` with nothing loadable beside it installs and does nothing (hermes-agent#113851). The new directory is a thin wrapper: `plugin.yaml` (`name: mnemosyne`, `kind: exclusive`, `requires_hermes: ">=0.21.4"` and the tool list), a `pyproject.toml` whose dependencies (`mnemosyne-hermes`, `mnemosyne-memory[embeddings]`) Hermes installs into its venv and re-applies after every update, and an `__init__.py` that re-exports the package's registration hooks. The PyPI project in `integrations/hermes/` is untouched, per #859. Validated with `hermes plugins validate` at hermes-agent a08dee94, the #113851 merge on Hermes `main` rather than a released version. The `requires_hermes` floor names 0.21.4, the first Hermes release that carries both halves of the catalog path: declared Python dependencies installed and re-applied after `hermes update` (`96e8a23222`, hermes-agent#113851) and memory providers that leave core installed from the catalog automatically (hermes-agent#114569). Both landed on Hermes `main` after the 0.21.3 release (tag v2026.9.14) and are not in it, so a 0.21.3 install would load this plugin without the install path. Hermes refuses to load the plugin when the running version fails this specifier, so the gate fails closed below 0.21.4 by design; bump the floor only to a release that contains both behaviours, and only once that release is published.
- **Multi-token SSE auth with per-agent identity (`MNEMOSYNE_MCP_TOKENS`, issue #761).** The SSE and Streamable HTTP MCP servers accept a JSON object of named bearer tokens; each client authenticates with its own token, and in this opt-in multi-agent mode the matched token's name is the **authoritative** author identity on memories that client creates — a conflicting client-supplied `author_id` is rejected before any write (a matching or omitted `author_id` is fine). Non-string JSON names/secrets fail at startup instead of being coerced. Enables one instance to serve several agents with distinct audit attribution and per-agent token rotation/revocation. The session's identity is bound through the transports' native session ownership: the matched token name is exposed as an authenticated principal, so a request for a session presented with a different valid token is rejected exactly as if the session did not exist (SSE via `SseServerTransport._session_owners`, Streamable HTTP via the stateful session manager's principal check), and the binding is dropped on disconnect. Setting the variable to an empty or whitespace-only value fails at startup on every host (loopback included) instead of silently falling back to the legacy token, as do empty mappings, duplicate names (exact JSON duplicates and names colliding after whitespace normalization), and duplicate secrets; because the variable is evaluated before the loopback bypass, a valid mapping opts into multi-agent mode on every host — bearer auth with per-agent identity is enforced even on loopback. Single-token `MNEMOSYNE_MCP_TOKEN` is unchanged and fully backward compatible: it authenticates requests but binds no session-owning principal and introduces no author identity (explicit `author_id` / `MNEMOSYNE_AUTHOR_ID` keep their prior precedence).

- **The MCP tool surface now declares its per-call `bank` parameter.** `_resolve_bank()` has always read `arguments["bank"]` before falling back to `MNEMOSYNE_MCP_BANK`, so 24 of 29 handlers already routed each call to its own `Mnemosyne(bank=...)` instance rather than the process-global default. Only three schemas said so, which left the capability undiscoverable: a conforming MCP client cannot use a parameter that is not advertised, and a client validating arguments against the published schema may strip it. Every MCP-served tool that routes on it, 25 of the 29 the dispatcher handles, now declares `bank`, so a single MCP server can serve more than one tenant through its documented interface. Nothing about the runtime changed and calls that omit `bank` behave exactly as before.

  The four `mnemosyne_shared_*` tools are deliberately excluded: they operate on the shared surface database, which is one global store, and advertising a tenant bank there would promise an isolation that does not exist. `mnemosyne_validate` keeps its own `bank` parameter, which selects `private` or `surface` rather than a tenant partition; that collision predates this change and is left alone rather than repurposed under a shipped name. The persona, sync and `mnemosyne_triple_end` schemas are Hermes-provider-only and are not served over MCP, so they do not declare a bank either.

- **Hermes runtime-Python discovery (#938).** `mnemosyne-hermes runtime-python --json` reports the validated Python interpreter selected for Hermes, or fails closed when it cannot identify one. `--hermes-home` scopes discovery to that deployment; `--python` explicitly selects an interpreter.

- **Configurable recall content cap (#913).** `MNEMOSYNE_RECALL_CONTENT_CAP` lets operators override the per-result character limit while the default remains 500. The limit also covers enhanced associative results and cache hits. The enhanced-recall cache key now includes the cap, so cached results cannot cross between different configured limits.
- **`mnemosyne_apply_pending` now replays approved writes by their staged action.** Pending batches stage the complete normalized operation (memory_id, replacement_id, and action-specific fields) and return raw pending IDs (`staged`, forwardable verbatim to `mnemosyne_apply_pending`); action metadata is exposed through the additive `staged_actions` field. On apply, `update` mutates only the supplied fields on the existing row, `forget` deletes, and `invalidate` preserves `replacement_id` chaining — instead of re-running every approved op as a content-based remember. A failed operation never deletes its pending record, so no approved write is silently lost. Both Hermes provider surfaces (`hermes_memory_provider` and `mnemosyne_hermes`).

  Staged records are bound to the Hermes scope they were staged from. Because approval can arrive after `on_session_switch()` has rebound the provider Beam, a record staged in one session could otherwise be committed or applied under whichever session happened to be active at approval time — including `update`/`forget`/`invalidate`, where the mutation is session-scoped SQL. Each pending record now carries the effective Beam `session_id` and `channel_id`; replay restores that scope on the live Beam for the duration of the operation, under the Beam access lock, and reports the switch through `session_redirected_from`/`session_replayed_into` plus a `session_redirected_count`. The redirect is never silent. Records staged by an earlier release (no recorded scope) replay through the active Beam, and a rejected operation still leaves its pending record in place.

  The two provider surfaces now return the same staged response shape, including the `pending_ids`/`count` compatibility aliases the legacy surface has always documented, and replayed `forget`/`invalidate` emit the same audit events as the direct handlers (`source_tool="mnemosyne_apply_pending"`, with `replacement_id` metadata for invalidation). Root-provider tool calls and memory-write callbacks now share that replay lock too, so a concurrent callback cannot write under the replay's temporary staged session/channel; the lock is reentrant so `mnemosyne_apply_pending` can enter scoped replay from normal tool dispatch (#1005).

- **Remote consolidation: a per-endpoint extra request body, and an empty answer is named (#878).** `MNEMOSYNE_LLM_EXTRA_BODY` and `MNEMOSYNE_LLM_FALLBACK_EXTRA_BODY` each take a JSON object that is merged into the chat-completions payload last, one for the primary endpoint and one for the fallback endpoint, so a provider-specific key such as a thinking-mode toggle rides the same request; unset or invalid means nothing is merged, and the reserved keys `messages`, `model` and `stream` are dropped so the escape hatch cannot silently change the request the logs describe. A 2xx reply with no answer text (a thinking model that spends the whole `max_tokens` budget on reasoning returns `finish_reason=length`, `reasoning_content` set, `content` empty) now comes back from `_call_remote_llm_with_model` as an `EmptyAnswer` carrying `finish_reason` and `usage.completion_tokens_details.reasoning_tokens`. `local_llm.last_llm_failure()` keeps the most recent remote failure as `model: reason`, and the `sleep()` WARNING that announces the AAAK fallback carries it as `last_error=`, where before it named no cause.
- **BEAM initialization status is now available through the additive public Python `BeamInitResult`.** It reports the configured embedding dimension, any dimension mismatch, and immutable stored dimensions for each vector table.
- **Multimodal memory: images, video, audio and documents become recallable memories (RFCs 0002, 0003, 0004).** `BeamMemory.remember_media(ref)` takes a reference to a piece of media, registers it, understands it, and writes what it found back as ordinary memories that hybrid recall already understands, each located in the source. Nothing about text recall changes.

  | Modality | How it is understood | Needs |
  |---|---|---|
  | Image (png, jpg, gif, webp, …) | Vision model via `POST /chat/completions` with an `image_url` part; `caption` and `ocr` moments | `MNEMOSYNE_MODALITY_VISION_MODEL` |
  | Audio (mp3, wav, m4a, flac, ogg, …) | `POST /audio/transcriptions` with `verbose_json`; timed `transcript` moments, at most `max_moments` contiguous windows | `MNEMOSYNE_MODALITY_AUDIO_MODEL` |
  | Video (mp4, mov, webm, mkv, …) | ffmpeg samples up to 8 frames sent to the vision model in one call as timed `shot` moments; the soundtrack goes through the audio path | `ffmpeg` on PATH; `MNEMOSYNE_MODALITY_VIDEO_MODEL` (falls back to the vision model) and optionally the audio model |
  | Document (txt, md, docx, pptx, epub, pdf) | Read locally, no network and no model: text packed into ~1500-character `page` passages with char, slide, chapter or page spans. A PDF page with no text layer is rendered and sent to the image model | Nothing for text formats; the `media` extra for PDF |

  Every path is behind `modality_enabled` and degrades rather than fails: a missing model, a missing ffmpeg or a missing extra registers the asset as `unavailable` with a warning that says which.

  The stack is additive throughout. Two sidecar tables, `media_assets` and `media_moments`, are created `IF NOT EXISTS` by their own store when a bank is opened, so existing databases acquire them with no migration step and no change to any existing table. The only new dependency is optional: `pip install 'mnemosyne-memory[media]'` adds `pypdfium2` and `pillow` for PDFs. Video uses the system `ffmpeg` binary when present.

  It is off unless configured. `modality_enabled` defaults to `false` and every endpoint and model key defaults to empty, so an installation that does not opt in behaves exactly as before. The provider seam is named after the protocol rather than a vendor: `MNEMOSYNE_MODALITY_BASE_URL`, `MNEMOSYNE_MODALITY_API_KEY`, `MNEMOSYNE_MODALITY_VISION_MODEL`, `MNEMOSYNE_MODALITY_VIDEO_MODEL`, `MNEMOSYNE_MODALITY_AUDIO_MODEL` and `MNEMOSYNE_MODALITY_TIMEOUT` point it at any OpenAI-compatible endpoint, and a second backend can be added without inheriting the first one's name.

  `remember_media()` returns a `MediaIngestResult` rather than a bare id, because the ingest path degrades in stages and the caller needs to see which one it landed on: `ok`, `partial`, `unavailable` or `refused`. `unavailable` is a success, not an error. It means the asset was registered and can be described later once a provider is configured.

  Supporting pieces: `ContentResolver` with a `BlobResolver` implementation gives the blob store a reader, so a stored reference can be turned back into bytes; `remember()` accepts an explicit `memory_type` that overrides the content classifier and `dedupe=False` for callers that must write a row per call, both defaulting to current behaviour, with an unrecognized `memory_type` logging a warning and falling back to classification rather than writing a bad value; and `mnemosyne doctor` grows a media orphan check that counts both orphan kinds while treating only one of them as a warning, reporting reference columns only and never user content.
- **Native MCP Streamable HTTP transport for `mnemosyne mcp`.** `--transport streamable-http` (alias `http`) serves the modern MCP `http` transport on a single configurable endpoint (`--path`, default `/mcp`) that handles GET, POST, and DELETE, so clients POST JSON-RPC directly to it with no `/messages` route to proxy. Responses stream via SSE upgrade by default or are JSON-only with `--json-response`. Auth policy matches SSE: loopback binds need no token; non-loopback binds require `MNEMOSYNE_MCP_TOKEN` bearer auth. A non-loopback `streamable-http` bind exposes the selected local SQLite-backed memory bank to network clients and additionally requires `MNEMOSYNE_MCP_ALLOWED_HOSTS`, with `MNEMOSYNE_MCP_ALLOWED_ORIGINS` optionally restricting browser origins. Tracks #598 (this PR: #749); thanks @ekinnee for filing the issue and for the implementation (PR #599) shipped in the same window.

- **`MNEMOSYNE_JOURNAL_MODE` overrides the SQLite journal mode for store connections.** WAL readback on Linux containers over macOS virtiofs intermittently surfaces as `database disk image is malformed` at every open; deployments on such filesystems can now set `MNEMOSYNE_JOURNAL_MODE=delete` (or any sqlite journal mode) and the sync client (it rides the beam connection) and every connection that sets a journal mode (memory, beam, query cache, veracity consolidator) honors it. Only `wal` persists in the database file; every other mode is per-connection and reverts to SQLite's default (`delete`) on reopen, so each connection re-applies the mode rather than relying on persistence. WAL remains the default; the value is trimmed and lower-cased, unset or blank falls back to `wal`, and non-blank invalid values warn and fall back to `wal`. `memory` and `off` remove disk-backed rollback protection and can corrupt the database after a crash.
- **Report-only `mnemosyne migrate --dry-run`.** `migrate_311_tables(db_path, dry_run=True)` opens the bank read-only (`mode=ro` + `PRAGMA query_only=ON`), executes no DDL and commits nothing; the returned report carries `would_add` / `tables_would_add` / `indices_would_add` describing the pending DDL (all zero/empty when the bank does not exist). `mnemosyne migrate --dry-run` prints the pending DDL without writing. The read-only behaviour is proven by fingerprint tests: the ordered `sqlite_master` rows, `PRAGMA user_version`, and the on-disk byte size are identical before and after a dry run, including on a WAL-mode bank with a committed seed write. The existing E6 `migrate(dry_run=)` semantics are unchanged.
- **MCP clients can now retire canonical facts with `mnemosyne_forget_canonical` (#723).** The tool is discoverable and callable by default over MCP; retirement removes the current slot from active recall while preserving it as history.
- **`MNEMOSYNE_MODEL_CACHE_DIR` relocates the local GGUF cache (#708).** The ~656 MB consolidation model was pinned to `~/.hermes/mnemosyne/models`, so the only way off a small home partition was a symlink. The variable is environment-only and read at import, matching `MNEMOSYNE_LLM_REPO` / `MNEMOSYNE_LLM_FILE`; unset or blank keeps the historical path, `~` is expanded, and the value is used for the cached-file lookup, the directory creation and `hf_hub_download` alike. Existing models are never moved, copied or deleted. An explicitly set path is authoritative: when it cannot be created or written to, the local GGUF attempt fails with an error naming both the variable and the selected path rather than silently falling back to the default, which would reinstate the location the user moved away from. The error is logged as well as raised, because the download path degrades to AAAK on any exception and a raised message alone would never reach the user.
- **Cross-session contradiction resolution for global-scope facts (#712).** `BeamMemory.resolve_cross_session_conflicts(dry_run=False, min_gap_hours=None)` compares not-superseded `scope='global'` rows across **both** banks (`working_memory` and `episodic_memory`) and **all** sessions, grouped by `source`, and supersedes the older of each conflicting pair via the existing cross-session-safe `invalidate(older, replacement=newer)` — so recall and prefetch immediately agree (both already filter `superseded_by IS NULL`). Exposed on-demand as the `mnemosyne_resolve_conflicts` provider tool (`dry_run` reports candidates without mutating) and hooked at the end of `sleep_all_sessions()`, both gated by `MNEMOSYNE_CROSS_SESSION_CONFLICT_RESOLUTION` (default 0). Reuses `_detect_conflicts`, now parameterized with `min_gap_hours` (default 1.0, backward compatible), plus episodic-aware embedding lookup (`vec_episodes` + `memory_embeddings` fallback). LLM confirmation via `validate_conflict_pair` is honored when `MNEMOSYNE_LLM_CONFLICT_DETECTION` is on; the deterministic heuristic path is opt-in (see the tool's `dry_run`/apply boundary). A **retirement guard** (`superseded_by IS NULL`) was added to sleep's selection so a superseded working row is never re-minted into a fresh summary.
- **CLI version reporting (#642).** `mnemosyne --version` / `mnemosyne version` and `mnemosyne-hermes --version` / `mnemosyne-hermes version` report installed distribution versions without initializing Mnemosyne data. `hermes mnemosyne version` now reports both core and Hermes-provider versions.
- **Embedding dimension in doctor diagnostics.** `collect_runtime_diagnostics` (surfaced by `mnemosyne doctor`) now reports the resolved `embeddings_dim` alongside `embeddings_model`, so operators can confirm their `MNEMOSYNE_EMBEDDING_DIM` / model-table resolution without inspecting a traceback. Complements the fail-loud unknown-model resolver (#521); the version bump is deferred to that PR to avoid a duplicate bump.
- **Success-path coverage for the explicit-dimension contract (follow-up to #521).** The unknown-model-plus-explicit-dimension path (the mxbai-via-custom-endpoint scenario) now has end-to-end coverage proving a clean boot through `init_beam()` with `vec0` tables dimensioned at the explicit value, alongside tighter resolver-level assertions. README, the Hermes guide and the configuration reference now carry a privacy note matching the actual routing: a custom (non-OpenRouter) `MNEMOSYNE_EMBEDDING_API_URL` routes to that endpoint directly, while on the OpenRouter URL or its default only an API-shaped model name (`openai/*`, `text-embedding*`) or `MNEMOSYNE_EMBEDDINGS_VIA_API` routes; either way the service receives both memory text and recall query text, so local-embedding profiles are preferred for privacy-sensitive deployments. Credentialed embedding requests now require an `https://` endpoint and refuse to follow redirects (urllib would forward `Authorization` verbatim to the redirect target), so the credential and the embedded text can never travel over cleartext or to a third-party authority; both refusals fail loud instead of degrading to keyword-only recall.

### Changed

- **Prefetch rendering extracted into a host-agnostic core module, `mnemosyne/core/prefetch.py`.** The Hermes provider's per-turn injection pipeline — `PrefetchProfile` and its registry, the low-quality / topic-signal / source-quality filters, semantic dedup, and the bank, identity and model-slot renderers — moved verbatim out of `hermes_memory_provider/__init__.py`; the provider keeps its composition, locks and lifecycle and delegates through the same methods as before. No behavior change: every moved name stays importable from `hermes_memory_provider`, and module-level patches keep working for the names the provider's own composition still calls (`_resolve_profile`, `_coerce_source_output`, `_dedup_blocks`); patches on the moved leaf helpers must now target `mnemosyne.core.prefetch` directly. `render_bank_source(ledger=None)` only widens the echo-exclusion guard for direct callers, and a golden test pins provider delegation ≡ direct module call ≡ the exact expected context block. First step toward a shared core for the two forked provider copies (#655) and for non-Hermes host adapters.
- **Legacy regex `memoria_kg` writer is now opt-in via `MNEMOSYNE_REGEX_KG` (#840).** The regex prototype built to satisfy early BEAM benchmark oracles wrote hardcoded rows (`subject=user`, predicate in {negation, decision, requires}, confidence in {0.75, 0.65}) whose objects end at raw Python slices, producing mid-word junk like `killswi`. Structured recall reads these rows, so the junk reached consumers. The three prototype branches (negation, decision, entity-action) inside `BeamMemory.extract_and_store_facts` are now gated behind `MNEMOSYNE_REGEX_KG` (default off); metric/date/version/sequence extraction is untouched, every write path (remember, dedup-update, batch, Hindsight import) funnels through the same gate, and existing rows are never deleted or reinterpreted.
- **`mnemosyne_invalidate` can now name the store, and shared-surface rows can be invalidated.** A `bank` parameter (`'private' | 'surface'`, default `'private'`) mirrors the contract `mnemosyne_validate` already used; bare `sf_`-prefixed ids auto-route to the surface because that prefix is the generation-pinned id namespace minted by `mnemosyne_shared_remember` while private ids are bare hex. Previously the private beam answered `memory_not_found` for every `sf_` id, so a replacement-bearing invalidation — the way a supersedes chain lands on a shared surface — could never execute. The audit event and the JSON reply record the resolved bank. (Hermes provider, #1050.)

- **Write-policy rejections now have an explicit nullable return contract.** `remember()`, `update()`, and `scratchpad_write()` return `None` when the write-policy gate rejects the requested write; accepted calls keep their existing return values.

- **Episodic vector admission now defaults to a reachable threshold: `MNEMOSYNE_EM_VEC_ADMIT` is 0.62, not 0.80.** The episodic dense block compares each candidate's stored-blob cosine against this constant, so a default above the shipped embedding model's genuine-match band does not filter more strictly, it filters everything: the comparison can never succeed and vector-only episodic candidates are unreachable. On the default model, `BAAI/bge-small-en-v1.5` (384d), real memory text matches at 0.62-0.71 with a best observed 0.7090 while unrelated queries top out at 0.5960, so 0.80 sat above the entire band and session-scope dense recall returned nothing at all; 0.62 admits that band and still excluded every unrelated row measured, 0 of 390 candidates. Set `MNEMOSYNE_EM_VEC_ADMIT` to restore the previous floor; deployments on e5-style stores, whose paraphrase band sits at 0.74-0.80, should raise it. The gateway resolves the constant once at import, so an env change needs a restart.

- **`mnemosyne-install` delegates to the standalone provider instead of creating the legacy plugin symlink (#651).** The core package's `mnemosyne-install` / `mnemosyne-uninstall` entry points no longer link `~/.hermes/plugins/mnemosyne` at `hermes_memory_provider/`. That route is obsolete: the supported provider is the standalone `mnemosyne-hermes` package, whose installer owns the plugin directory, the bundled skill, the per-profile links and wrapper mode. The entry point now detects a legacy link by its *resolved target*, so a link into `mnemosyne_hermes` (including the documented manual fallback) is left alone, warns about a legacy install, removes it as part of an install, and delegates install, uninstall and status to the provider — in-process when it is importable, through the `mnemosyne-hermes` console script when it is on `PATH`, and through Hermes' own venv Python otherwise. Each delegated command drops the working directory from `sys.path` before importing anything, so a source checkout — or a workspace directory holding one — that shadows the package cannot make a healthy provider report `Core library: MISSING`. When none of those is available it fails with the install commands rather than recreating the obsolete link. Real directories are reported and never deleted, and `--dry-run` never promises a deletion the real run would refuse. `mnemosyne-install` now accepts `--status`, `--migrate`, `--force`, `--dry-run` and `--hermes-home`; previously the console script ignored every argument. `--status` exits non-zero unless the provider is importable-or-discoverable, the plugin directory is installed, and `memory.provider` selects mnemosyne.

- **`mnemosyne_validate` selects private or surface with `store`; `bank` now means the tenant bank (#939 follow-up).** The tool shipped with `bank` carrying `private`/`surface`, a store selector, while every other tool uses `bank` for a tenant partition. Over MCP, `store` picks the private memory or the shared surface, and `bank` routes a private-store call to a tenant bank exactly as it does elsewhere, so `validate` can finally reach a non-default bank. The two literal values `bank='private'` and `bank='surface'` are still accepted as an alias for `store` when `store` is absent; the response carries a `deprecated` note, and the alias is removed in 5.0. The Hermes providers, whose bank is fixed per profile, accept `store` and the alias but no tenant bank. Responses now carry `store` alongside `bank`. Done in the beta because a shipped parameter name cannot change after rc1.
- **The 98.9% LongMemEval figure is withdrawn from the README (#584).** No methodology or run log for the April 2026 run exists in any project repository, so the claim is removed until the benchmark is re-run on the current tree with a published setup. BEAM figures are unchanged and remain labeled with the version they were measured on.
- **Sponsorship wording now covers paid sponsorships.** The README no longer describes the program as credits-only; cash and credit sponsorships are both accepted, with the same disclosure and editorial-control rules.
- **Atlas Cloud is no longer a Compute Partner.** The sponsorship ended on 2026-09-08 and the placement was removed from the README, the partners page and the documentation. The Atlas Cloud configuration recipe stays as a plain provider guide, since it is just OpenAI-compatible environment variables. The Compute Partner position is open.
- **Heuristic-only sleep no longer invalidates memories (#917).** Similarity is not proof of contradiction: the motivating production audit found 142 of 243 items invalidated across consolidation passes, a specific observation rather than a universal failure rate. Both `sleep()` and `sleep_all_sessions()` now report `conflicts_detected_only` alongside `conflicts_resolved`, including no-op runs; every detected pair belongs to exactly one counter. Only a successful LLM-validated invalidation resolves a pair, with at most one successful supersession per older memory per sleep pass. Supersession and validation provenance commit atomically; insert or commit failures roll back the pair and leave it detected-only. Query-cache invalidation is deferred until after that commit, so cache I/O failure cannot undo a validated conflict resolution. Credentialed endpoints require HTTPS and neither transport follows redirects. `MNEMOSYNE_CONFLICT_PAIR_BUDGET` (default 20) and `MNEMOSYNE_CONFLICT_TIME_BUDGET_S` (default 300) bound conflict validation across all source groups in each `sleep()` invocation; empty, invalid, nonpositive or nonfinite values fall back to defaults. Dry runs do not call conflict validation, summarization, backend availability checks or model-refresh inference, and do not write cost or memory records. Fallback warnings no longer initialize or download a model during dry runs. Conflict-failure warnings expose only the exception class, and budget-skip warnings aggregate across source groups.

- **Removed the Hermes Tweet row from the README compatibility table.** The plugin has no Mnemosyne integration; its repository contains no reference to Mnemosyne or to any memory provider, so the July 3 listing was a drive-by placement. The matching 3.14.0 changelog line is removed as well.
- **Opt-in compression-boundary self-echo release (#918).** Both Hermes providers default to ordinary recall; `MNEMOSYNE_SELF_ECHO_ENABLED=1` enables best-effort suppression only after an actual `on_pre_compress` callback has been observed. Every callback releases **all** existing exclusions, including retained-tail, no-op and failed compression attempts; extra echo is intentional. New suppression requires a successful freshly marked provider-created working row and ordering evidence in the optional sync transcript: an unchanged unique boundary-tail text anchor must precede the uniquely projected source. Multimodal text parts are newline-joined; unknown projections, missing transcripts/anchors and repeated released text abstain. Generations revoke in-flight work and cached proof snapshots; cumulative released-source evidence prevents queued old sync from re-arming. Only exact row IDs with matching capture metadata, actual Beam session, source and stored content are excluded, never equal-content imports, NULL-session/unmarked rows or edited rows. Both recall engines remove supported working contributions before selection/fusion (linear FTS refills by excluded **rows**); episodic vector hits retain their own content, tier and scores. Untyped graph/fact hits conservatively abstain from suppression rather than invent tier ownership. Evidence is bounded (1024 captures and 8192 source hashes per session, 32 sessions per provider, 4 million projected characters / 16384 messages per payload); overflow disables suppression rather than dropping safety evidence. Reset disables affected keys for the current provider lifetime so queued calls cannot exploit forgotten safety evidence; reconstructed providers start without observed-hook capability. There are no timestamps, time windows, turn rings or exact live-context claims. `MNEMOSYNE_SELF_ECHO_HOURS` and `MNEMOSYNE_SELF_ECHO_RING_TURNS` are removed. The previous exclusion arguments are replaced by the internal provider contract `recall(exclude_captures=...)`; ordinary explicit recall is unchanged. Providers do not cache bank prefetch results and retry an in-flight recall whose proof snapshot was revoked; caches owned by the host are outside this plugin contract. This is v1 bookkeeping only, not issue #872 durable checkpoints, a v2 marker, or a Hermes configuration change. Older cores without the optional ledger retain ordinary capture and recall through provider-bundled compatibility adapters. Python 3.10 uses a conservative SQLite parameter budget; invalid session keys abstain, and standalone exclusion readback closes its owned connection on every path. Integration and installation guides document opt-in and lifecycle limits. MEMORIA source-row hydration applies the same working-row exclusions and eligibility filters, so it cannot reintroduce a suppressed raw capture under another tier; independently eligible structured facts remain available.
- **Entity extraction no longer stores whole quoted spans as entities (#891).** The `"..."` and `'...'` patterns in `_ENTITY_PATTERNS` captured any quoted span of 2-50 characters, so conversational and roleplay text wrote dialogue into the `mentions` vocabulary: `'Okay,'`, `'Talia pauses.'`, `'the light is fading.'`. Punctuation-bearing values also slip past the stop-word filter, which compares exact strings (`'okay,' != 'okay'`). Measured on one production store: 589 of 1,270 distinct `mentions` values (46%) carried punctuation or spaces, and of 9,831 `references` edges written by proactive linking, 127 connected pairs sharing such a fragment, 103 of them on nothing else, so junk vocabulary became graph topology that recall reads back. Both patterns are removed. A real name inside quotes is unaffected because quotes do not block `\b`, so it still extracts from the capitalized single-word and multi-word patterns; the values that disappear are exactly the spans no other pattern can produce, which are the lowercase and punctuation-bearing ones. A quoted lowercase single word was already dropped by the existing lowercase filter. Existing annotation rows are not cleaned retroactively.

- **Unknown embedding models now fail loud at startup instead of silently assuming 384 dimensions (#518, #521).** `_get_embedding_dim` resolves an explicit `MNEMOSYNE_EMBEDDING_DIM` first (must be a positive integer), then the built-in model table, and raises `ValueError` for an unknown model with no explicit dimension rather than falling back to 384 (bge-small's dimension). A vec0 table is dimensioned at creation, so a silent 384 guess baked the wrong dimension into a fresh database and corrupted vector search for anyone using a model absent from the table (e.g. `mxbai-embed-large` via a custom endpoint). Dimension resolution is centralized in `embeddings._get_embedding_dim`; Beam delegates to it, removing a duplicate resolver that could drift. Embeddings-disabled invocations keep the 384 fallback (the dimension is unused there).

  **Breaking:** pointing `MNEMOSYNE_EMBEDDING_API_URL` at a custom endpoint with a model not in the built-in table now requires `MNEMOSYNE_EMBEDDING_DIM=<N>`, otherwise direct core/MCP-provider startup exits at import with an actionable error (the `mnemosyne-hermes` wrapper catches this and reports the provider unavailable instead of exiting). Blank/empty `MNEMOSYNE_EMBEDDING_DIM` and `MNEMOSYNE_EMBEDDING_MODEL` (common in Docker Compose and `.env` files) are normalized to unset/default rather than treated as explicit invalid values.

  **Upgrade note for stores created under the old silent-384 fallback:** setting the model's true dimension can trigger the existing dimension-mismatch guard. Use the documented reindex/recovery path rather than treating the override as a one-step fix.

## [3.15.1] - 2026-07-30

### Fixed

- **`test_stored_offset_bearing_valid_until_chronologically_filtered` failed for two hours every day (#525 follow-up).** The test stores a space-separated naive `valid_until` two hours ahead and asserts a lexical filter drops it, since a space separator sorts before a `T` separator. That only holds while the date components match. Between 22:00 and 00:00 UTC the value rolled into tomorrow, sorted after aware-UTC now, and the sanity assertion failed on an unchanged tree. The naive value is now clamped to the current UTC date, behind a 30-second validity margin so a clamp near midnight cannot leave the row expiring mid-test, so the trap it sets actually holds, verified across all 1440 minutes of the day. Behavior under test is unchanged; this was a defect in the fixture, not in `valid_until` handling.
- **MEMORIA negation extraction no longer stores embedded-token false positives (#559).** The `negation` patterns for en/de/ru/it/es now start with a word boundary, so text such as `API never ...` cannot be matched as a first-person user negation and written to `memoria_kg`.
- **MEMORIA instruction extraction inverted "whenever X" into "never X" (#507).** The instruction pattern was not word-boundary anchored, so `never` matched inside `whenever` and the extractor stored the opposite of what the user said — on a production bank, "Good - whenever needed we can use it." was recorded as the instruction "never needed we can use it". All five locale patterns (en/de/ru/it/es) are now anchored with a leading `\b`. Genuine instructions are unaffected, including those preceded by another word or punctuation ("Note: never push to main", "wherever you go, always run the tests"). Reported by @Axmr1 from a 61-row production audit; original diagnosis and fix approach from @Sanjays2402 (#508) and @Souptik96 (#549).
- **`mnemosyne_recall` crashed on its own schema default (#555).** The tool schema declared `query_time` with `"default": ""`, but `_parse_query_time` mapped only `None` to "now" — a blank string fell through to the ISO parser and raised `Invalid query_time format: ''`. Any MCP harness that sends declared defaults could not call `mnemosyne_recall` at all. Blank and whitespace-only values are now treated as unset, the MCP handler normalizes `""` to `None` (matching the `or None` idiom already used for `valid_until` and `as_of`), and the schema no longer advertises a default that means "omitted". Thanks @dalkommatt for the report and the diagnosis.
- **Enhanced Recall served invalidated rows until TTL expiry (#550, #554).** `BeamMemory.invalidate()` now clears the query cache after a successful update, including the persisted `query_cache.db` when the instance has no in-memory cache of its own. Missing or unauthorized IDs leave the cache untouched. Remaining gaps are tracked in #552 (live peer coherence) and #553 (`forget_working`).
- **Catastrophic regex backtracking in version-string extraction (#544).** The pattern used by `extract_and_store_facts` could be driven into exponential backtracking by Title-Case input, hanging every `remember()` and import on attacker- or user-supplied content. The separator is now `\s+`, which makes each whitespace-delimited word consumable exactly one way. Behavioral equivalence was verified across a 200,000-string fuzz with zero differences.

## [3.15.0] - 2026-07-20

> Never published to PyPI. No `v3.15.0` tag was cut, so this section
> documents work that first reached users in 3.15.1. Kept for history
> rather than folded, so the individual changes stay attributable.

### Fixed

- **Memory browser startup and bank resolution (#532).** The browser now renders its CSS template safely, resolves the default and named-bank databases using the canonical paths, and opens databases read-only so a missing path cannot create an empty database.
- **Trim-before-embedding race (#491).** Working-memory embedding storage now atomically checks that its parent row still exists. If trimming or concurrent deletion removes the parent before the fallback insert executes, both fallback and `vec_working` writes become a clean no-op instead of logging an embedding-storage failure.
- **Jina v2 base embedding models silently fell back to 384 dimensions.** The
  `jinaai/jina-embeddings-v2-base-{es,en,de,zh,code}` models output 768-dim
  vectors, but were absent from `_get_embedding_dim`'s table and so resolved to
  the 384 unknown-model fallback — a silent dimension mismatch that corrupts
  vector similarity search for anyone using these popular models (notably the
  `-es` Spanish/English bilingual model). Added explicit 768-dim entries plus a
  regression test in `tests/test_embeddings_multilingual.py`.

## [3.14.0] - 2026-07-17

### Added

- **Write-approval gate for Mnemosyne memory writes (#456).** When `memory.write_approval: true` is set in Hermes config.yaml, `mnemosyne_remember` and `mnemosyne_batch` stage writes to `pending/memory/<id>.json` instead of committing directly. The new `mnemosyne_apply_pending` tool replays approved records through the BEAM write path. Both standalone and bundled Hermes providers are supported.
- **`mnemosyne_forget_canonical` tool (#435).** Completes the CRUD surface for canonical facts: remember, recall, and now forget (retire) a slot. Stamps `valid_until` on the current row, preserving history. Nothing is deleted.
- **Safe doctor and selected repair workflow.** The `mnemosyne doctor` command now supports a `--safe` mode that performs read-only diagnostics, plus a `--repair` mode that can fix selected issues (orphaned references, WAL cleanup, vec_working migration gaps).
- **Query/document embedding prompt prefix env vars (#401).** `MNEMOSYNE_EMBEDDING_QUERY_PREFIX` and `MNEMOSYNE_EMBEDDING_DOCUMENT_PREFIX` allow customizing embedding prompt prefixes for BGE-style models.
- **Shared-surface sync hardening (#442).** Blind-relay security: sync event payloads are sanitized before public broadcast, cross-model security findings are closed, and the sync server binds to a dedicated shared surface.
- **CLA requirement for contributors.** All PRs now require a signed Contributor License Agreement. Branch protection enforces the `license/cla` check on main.

### Fixed

- **Config set crash (#481).** `mnemosyne config set` no longer crashes with AttributeError after writing the value. The `REQUIRES_RESTART` check now imports from the module-level set.
- **Expired Discord links (#479).** All Discord invite links updated to `discord.gg/nousresearch`.
- **onnxruntime thread affinity spam in LXC containers (#453).** `TextEmbedding` now receives an explicit `threads=` parameter, preventing `pthread_setaffinity_np` EINVAL errors in unprivileged containers. Override with `MNEMOSYNE_EMBEDDING_THREADS` env var.
- **Polyphonic recall collapse (#389).** `_estimate_similarity` now uses word-level content Jaccard instead of voice-name Jaccard, preventing MMR diversity reranking from collapsing to a single result when one voice dominates.
- **Content mutation (#387).** Temporal annotations (`[DATES:]`, `[DURATIONS:]`) are now stored in metadata instead of appended to the content field, preserving byte-identical content for verbatim-reproduction workflows.
- **Polyphonic content hydration (#471).** `PolyphonicResult` now carries a `content` attribute, hydrated from the database before diversity ranking, so the content-Jaccard scorer works correctly.
- **Main CI contracts restored (#480).** Post-merge CI test alignment fixed, restoring green CI on main.
- **Unsafe connection lifecycle change reverted (#477, #382).** The `__del__`-based WAL cleanup was reverted. Safe multi-DB lifecycle support needs a defined lease contract, not a destructor.
- **Embedding API retries (#475, #478).** HTTP 429/5xx and transient network failures now receive bounded exponential-backoff retries with jitter. Permanent 4xx errors still fail fast.
- **Hermes provider diagnostics.** `mnemosyne diagnose` now resolves logs under `HERMES_HOME` when set, and the doctor tool respects the resolved bank.
- **Local LLM SSE errors (#447).** Streaming set to false to prevent SSE errors on certain local LLM backends.
- **Legacy memory_embeddings FK migration (#452).** Databases created by old DDL now migrate their foreign keys correctly on init.
- **Hyphenated recall query expansion.** Compound query tokens are now expanded for better matching.
- **Hermes provider defaults after config bridge.** New auto-seeded configs preserve user-only autosave and skip noisy contexts.
- **Code audit cleanup (#460).** Callable import, duplicate import, and F-rules linting fixed.

### Security

- Sync event payloads are sanitized before public broadcast.
- Cross-model security findings in sync layer closed.
- Branch protection enforces `license/cla` check on main (no admin bypass).
  `FOREIGN KEY (memory_id) REFERENCES memories(id)` constraint on
  `memory_embeddings`. The `memories` table is unused — working_memory
  ids are stored instead. When `PRAGMA foreign_keys=ON` was enabled
  (#408), every embedding insert silently failed with
  `IntegrityError: FOREIGN KEY constraint failed`. This release adds
  an idempotent migration that rebuilds the table without the FK
  and removes the FK from the `memory.py` DDL so fresh
  databases are clean.
- **`mcp_tools.py` validate(delete) path now cascades to child rows.**
  The bare `DELETE FROM working_memory` previously left orphaned
  `memory_embeddings`, `annotations`, and `vec_working` rows behind.
  The path now deletes all dependent rows before removing the parent,
  with guarded vec_working handling for sqlite-vec-unavailable environments.

## [3.12.2] - 2026-07-11

### Fixed

- **Config reload now bridges to the Hermes provider.** `mnemosyne config
  set` and `mnemosyne config reload` previously wrote to the Mnemosyne
  config.yaml but the Hermes provider only read from the Hermes config.yaml
  (`memory.mnemosyne.<key>`). The two files never connected, so config
  changes appeared to do nothing. Now the provider falls back to the
  Mnemosyne config singleton when the Hermes config has no value, and
  `MnemosyneConfig.get()` auto-reloads on file mtime changes so `config set`
  takes effect immediately without an explicit reload.

- **Config.yaml auto-seed on all entry points.** The auto-seed now fires on
  `Mnemosyne()` and `BeamMemory()` init, not just explicit config imports.
  Idempotent — checks file existence first.

- **Test isolation for config auto-seed.** Config profile tests now create
  an empty config.yaml before init so the auto-seed doesn't override test
  env vars with defaults.

## [3.12.1] - 2026-07-11

### Added

- **Config.yaml auto-seed on first access.** Mnemosyne now creates a
  `config.yaml` at the standard location with all 106 known keys and their
  default values. The file is created automatically on first access — no
  manual setup needed. For each key, if the corresponding env var is set,
  its value is used instead of the default, ensuring existing env var
  configurations are never silently overridden. Hot-reload with
  `mnemosyne config reload`. Precedence unchanged: config.yaml > env vars
  > hardcoded defaults.

### Fixed

- **Config.yaml auto-seed respects existing env vars.** The initial
  implementation wrote all defaults blindly, which would silently override
  any `MNEMOSYNE_*` env vars the user had set (since config.yaml takes
  precedence over env vars). Now each key checks for an active env var
  before writing. Type coercion is applied: env var strings are parsed as
  bool/int/float to match the default type.

## [3.12.0] - 2026-07-11

### Added

- **Config.yaml system with profiles, hot-reload, and write filters.**
  Mnemosyne now supports profile-based configuration, hot-reloading config
  changes without restart, and write filters for fine-grained control over
  what gets stored. (#431, #433)

- **`MNEMOSYNE_CROSS_SESSION` env var for cross-session recall.**
  When set, `recall()` searches across all sessions instead of only the
  current one. (#371)

- **Atomic `mnemosyne_batch` tool.** Batch multiple memory operations
  (remember, update, forget, invalidate) in a single atomic transaction
  via the Hermes provider. (#400)

- **Sync turn diagnostics.** `sync_turn` now exposes diagnostic information
  for debugging sync pipeline issues. (#115162b)

- **Read-only doctor hygiene signals.** The doctor diagnostic tool now
  reports hygiene signals (foreign key gaps, orphaned rows, stale
  connections) without requiring write access. (#71e013d)

- **Orphan diagnostics to doctor.** Doctor now detects orphaned memory
  rows with no corresponding FTS5 or embedding entries. (#417)

- **CLI bank selection, bank list, and schema migration.**
  `mnemosyne store` and other CLI commands now honor `MNEMOSYNE_BANK`.
  New `mnemosyne bank list` command for multi-tenant visibility.
  New `mnemosyne migrate` command for 3.11.0-era banks. (#404)

- **Hermes memory providers skill v2.0.0.** Bundled skill for the Hermes
  ecosystem documenting all memory providers. (#4ee3a58)

- **Zero and Pi agent integrations.** Mnemosyne now integrates with the Zero
  agent framework and Pi agent. (#418, #c0a7176)

- **Layered agent memory roadmap.** Architecture document defining the
  L0-L4 memory layer model for AI agents. (#96e6978)

### Fixed

- **`MNEMOSYNE_ENHANCED_RECALL=1` now routes through the full enhanced
  recall pipeline.** `Mnemosyne.recall()` always called `beam.recall()`
  directly, bypassing `beam.recall_enhanced()` entirely. The flag had zero
  effect on production call paths. Now routes to `recall_enhanced()` when
  the flag is set. (#436, reported by @ValentinSergief with full RCA)

- **SSE transport Route handlers no longer crash Starlette.** Route
  handlers returning `None` caused Starlette crashes in SSE transport
  mode. (#383)

- **Diagnostics fallback DB path now respects `HERMES_HOME`.**
  The diagnostics tool used a hardcoded fallback path instead of
  resolving from `HERMES_HOME`. (#384)

- **Veracity forwarding through `Mnemosyne.remember()`.** The module-level
  `remember()` function now forwards the veracity argument to the
  underlying beam, fixing the MCP remember handler silently dropping
  veracity. (#399, #386)

- **Namespace collision: `tools/` renamed to `_benchmarks/`.** The
  `tools/` directory collided with `hermes-agent` tool discovery.
  Renamed to avoid the conflict. (#9ca278a)

- **Profile bank resolution in standalone CLI.** CLI commands loaded
  standalone now correctly resolve the profile bank. (#6725b80)

- **ASGI middleware replaced with pure-ASGI bearer auth.** Replaced
  `BaseHTTPMiddleware` with a pure-ASGI approach for bearer auth in
  MCP SSE transport, fixing Mount compatibility. (#be8c865)

- **Current-state recall ranking.** Fixed a bug where recall ranking
  used stale scores instead of current-state values. (#416)

- **Bank name validation before path operations.** Bank names are now
  validated before any filesystem path operations, preventing directory
  traversal and invalid characters. (#415)

- **SQLite write lock released across consolidation LLM calls.**
  `BeamMemory` no longer holds the SQLite write lock while waiting for
  LLM consolidation responses, preventing WAL checkpoint blocking.
  (#432, reported by @kirocop in #382)

- **Recall-touch transaction rolled back on failure.** The recall-touch
  UPDATE now properly rolls back the transaction on failure instead of
  leaving a stale write lock. (#f418044)

- **`PRAGMA foreign_keys=ON` in both connection factories.**
  Foreign key enforcement is now enabled in both the main and the
  thread-local connection factories. (#408, reported by @Iman-Sharif)

- **Hygiene audit CLI and table handling hardened.** The doctor CLI
  now handles edge cases in table detection and reporting. (#f072e1a)

- **Host LLM timeout now configurable.** Added `MNEMOSYNE_LLM_TIMEOUT`
  env var (default 60s) for remote LLM consolidation and extraction
  calls. (#d290193)

- **Hermes provider fixes (6 commits):**
  - Auto-sleep default enabled across both provider surfaces (#429)
  - Bundled memory override skill installer (#424)
  - Cross-session recall and CLI default scope (#422)
  - Pip sync adapter parity with core (#419)
  - L3 persona prompt parity restored (#ed05503)
  - `HERMES_HOME` leak in CLI bank test (#6664e81)

### Changed

- **Default prompt context excludes consolidated working-memory rows.**
  `BeamMemory.get_context()` no longer includes rows where
  `consolidated_at IS NOT NULL`. Set `MNEMOSYNE_CONTEXT_INCLUDE_CONSOLIDATED=1`
  to restore legacy behavior. (#427)

### Documentation

- Installation steps revised for Hermes users (#414, @bruvv)
- Pi agent integration docs added (#c0a7176)
- `.coderabbit.yaml` with grouped reviews and architectural rigor (#da4832a)

### Thanks

@dplush (Denis H) — 11 commits: sync diagnostics, recall ranking, bank validation,
orphan detection, auto-sleep, cross-session recall, batch tool, L3 persona,
hygiene audit, veracity forwarding, pip sync parity

@codxt — 3 commits: CLI bank selection + migration, ASGI middleware fix,
layered memory roadmap

@Milgauss — 2 commits: SQLite write lock fix, recall-touch rollback

@TurgutKural — 2 commits: profile bank resolution, host LLM timeout

@ValentinSergief — thorough ENHANCED_RECALL RCA with file+line references

@PlainWu, @ClaytonChew, @bruvv, @justanotherAIcontributor, @BurakBayır,
@Iman-Sharif, @webtecnica — bug reports, fixes, and docs improvements

## [3.11.0] - 2026-06-30

### Added

- **Automated sleep model refresh.** During `sleep()`, Mnemosyne now asks
  the LLM for structured candidate updates to canonical model slots (user
  model, workflow model, project model). Validates the LLM response against
  the expected schema, generates proposals with confidence scores, and
  auto-applies or auto-rejects them by policy. New `mnemosyne_model_refresh`
  diagnostic tool for inspecting proposal outcomes.

- **Recall diagnostics and task progress tools.** `mnemosyne_recall_diagnostics`
  exposes per-row recall scoring breakdowns (weights, scores, signal
  contributions) for debugging hybrid ranking. `mnemosyne_task_progress`
  tracks multi-step task state across sessions with create/update/get/list
  operations.

- **`MNEMOSYNE_LLM_TIMEOUT` env var.** Configurable HTTP timeout for remote
  LLM consolidation and extraction calls (default 60s). Useful for deployments
  routing through local proxies or models with long generation times. (#375)

- **Tool whitelist allowlist.** Hermes Mnemosyne providers can now restrict
  exposed tools with the optional `memory.mnemosyne.tools` config key while
  preserving memory context and prefetch behavior. Unknown names raise a
  clear startup error so typos don't silently lose tools.

- **Hermes wrapper install mode for read-only / Docker deployments.**
  `mnemosyne-hermes install --mode wrapper --python <path>` creates a stable
  `$HERMES_HOME/plugins/mnemosyne/` shim that imports from the selected Python
  environment instead of symlinking into a rebuildable Hermes venv.
  `mnemosyne-hermes status` reports wrapper mode, target interpreter, import
  health, and stale/broken targets.

### Changed

- **Tool schemas consolidated to single source of truth.** All 37+ tool schema
  definitions moved from duplicate copies in `hermes_memory_provider/__init__.py`
  and `integrations/hermes/src/mnemosyne_hermes/tools.py` to a shared
  `mnemosyne/tool_schemas.py` module. Both provider copies import from the
  canonical source, ensuring tool definitions stay in sync.

- **Hermes sync role default now saves user turns only.** The `sync_roles`
  default changed from `["user", "assistant"]` to `["user"]` so automatic
  turn autosave avoids assistant transcript noise. Set
  `memory.mnemosyne.sync_roles: ["user", "assistant"]` in `config.yaml` to
  restore the prior behavior.

### Fixed

- **`mnemosyne backup` now works with sqlite-vec databases.** `create_backup()`
  loads the sqlite-vec extension on backup connections so `iterdump()` and
  `Connection.backup()` can serialize vec0 virtual tables. Previously raised
  `OperationalError: no such module: vec0` on all 3.10.x installs.

- **Named Hermes profiles now get the plugin link** (issue #365). Both
  `mnemosyne-install` and `mnemosyne-hermes install` now scan
  `~/.hermes/profiles/*/config.yaml` for `memory.provider: mnemosyne`, creating
  or removing the plugin symlink in each matching profile's `plugins/` directory.
  Previously the link was only created under the default `~/.hermes/`.

- **Host LLM backend registration in skip-context sessions.**
  `register_hermes_host_llm()` was at the end of `initialize()`, after the
  skip-context early return. Cron, subagent, and background sessions never
  reached it, so `mnemosyne_sleep` silently fell back to AAAK. Registration
  now fires before the skip-context check; `shutdown()` only unregisters when
  the session is not in a skip context (#368, supersedes #361).

- **`HERMES_HOME` respected for fastembed cache default.** The default ONNX
  model cache path resolves to `<HERMES_HOME>/cache/fastembed` (falling back
  to `~/.hermes/cache/fastembed`). `MNEMOSYNE_FASTEMBED_CACHE_DIR` still
  overrides.

- **`mnemosyne` CLI bank-aware under `profile_isolation`.** CLI commands
  (`stats`, `inspect`, `sleep`, `export`) now resolve the active profile bank
  instead of always reading the default bank, which reported empty state when
  the profile bank held the data. (#362, #363)

- **Scope model refresh auto-apply edge cases.** The auto-apply logic in
  sleep's model-refresh pass now handles edge cases around session boundaries
  and empty proposal sets.

## [3.10.1] - 2026-06-22

### Security

- **Fix critical JWT signature verification bypass in sync server
  ([GHSA-xcw4-53cc-hv32](https://github.com/mnemosyne-oss/mnemosyne/security/advisories/GHSA-xcw4-53cc-hv32),
  CVSS 9.1).** The sync server's authentication check decoded JWT bearer
  tokens but never verified their HMAC-SHA256 signatures, allowing any
  well-formed token (including `alg: none`) to be accepted. An
  unauthenticated attacker with network access to the sync endpoint could
  impersonate any user, read their sync state, and push malicious sync
  state to corrupt the local database.
  - Replaces broken decode with a from-scratch HS256 verifier
  - Constant-time signature comparison via `hmac.compare_digest`
  - Strict `alg: HS256` allowlist (rejects `none`, RS256, etc.)
  - UTC-aware `exp` validation with leeway
  - Loud, specific error messages
  - Reported by Denis Hache (@dplush) via private channel on 2026-06-13
  - Patched on 2026-06-19 (commit `a0b6b871`)

### Upgrade

```bash
pip install --upgrade mnemosyne-memory==3.10.1
```

If you operate a sync server with network exposure, upgrade immediately.
If you cannot upgrade right away, restrict network access to the sync
endpoint (firewall, reverse proxy with mTLS, or localhost bind with SSH
tunnel). The vulnerability is not exploitable against an unreachable
endpoint.

- **hermes integration:** `hermes mnemosyne <stats|sleep|inspect|export>` are now
  bank-aware under `profile_isolation` — they resolve the active profile bank (or an
  explicit `--bank`) instead of always reading the default bank, which reported empty
  state when the profile bank held the data. (#362, #363)

## [3.10.0] - 2026-06-18

### Added

- **L3 persona layer** — always-on behavioral rules tier that survives past
  the 24-hour working-memory TTL. New `memoria_persona` SQLite table with
  tiered retention (`permanent` / `long_term` / `working`). New tools:
  `mnemosyne_persona_promote`, `mnemosyne_persona_demote`,
  `mnemosyne_persona_list`, `mnemosyne_persona_reinforce`.
- **Rule-based persona extractor** (no LLM by default). Reads working_memory
  and episodic_memory, filters by source/importance, deduplicates by topic,
  renders Markdown grouped by topic. Deterministic and zero-cost.
- **Auto-injection into system prompt** via `persona.md`. Reads
  `~/.hermes/memory/persona.md` and includes it in the
  `system_prompt_block()` of the hermes provider. Feature-gated by
  `MNEMOSYNE_PERSONA_ENABLED=true` (default OFF). Mtime-cached for hot-path
  efficiency. Token cap enforced (`MNEMOSYNE_PERSONA_TOKEN_CAP`, default 1500).
- **5 trigger conditions** for persona regeneration (matches Hy-Memory
  PersonaTrigger pattern): explicit request, cold start, recovery,
  threshold (default 50 new memories), daily sync window.

### Design notes

- Schema migration is additive; existing tables untouched.
- Tool count: 28 -> 32.
- No breaking changes to existing `mnemosyne_remember` / `mnemosyne_recall`
  behavior.
- Default OFF to preserve opt-in upgrade story; turn on with
  `MNEMOSYNE_PERSONA_ENABLED=true` after upgrading.

## [3.9.0] - 2026-06-18

### Added

- **Synchronous memory reindex** (issue #308, PR by @Milgauss). New `mnemosyne
  reindex` command that rebuilds all vectors (working, episodic, facts) after an
  embedding model or dimension change. Reuses existing write helpers for
  consistent encodings across all five representations. Auto-backup first,
  `--dry-run`, `--model`, `--no-backup`, `--yes`. Synchronous/blocking with a
  duration warning.
- **vec_working migration diagnostics** (contributed by Denis H). `mnemosyne
  diagnose --repair-vec-working` reports migration coverage and idempotently
  backfills missing vec_working rows from the memory_embeddings fallback.
- **Bidirectional memory sync** with optional client-side encryption
  (issue #287). Event-log-based delta sync between Mnemosyne instances using
  the SyncEngine protocol:
  - `memory_events` table: append-only event log with conflict detection
  - stdlib-only HTTP sync server (no FastAPI deps)
  - `mnemosyne sync`, `sync-serve`, `sync-status`, `sync-generate-key` CLI
  - Encrypted payload detection and causal version chains for conflict
    resolution
  - Sync tutorial, troubleshooting guide, and deploy configs (Docker, Caddy,
    Fly.io)
- **Hermes plugin improvements:**
  - `mnemosyne-hermes upgrade` — smart install-method detection (pipx / uv-tool
    / pip), version comparison, auto re-register after upgrade (PR #319)
  - `mnemosyne-hermes cleanup` — removes plugin, old hermes-mnemosyne dir,
    resets config; `--dry-run` safe (PR #317)
  - `mnemosyne-hermes status` now shows Hermes' Python version + mismatch
    warning (PR #316)
  - `install --dry-run` for safe pre-flight checks
  - Sync tool schemas (SYNC_PUSH, SYNC_PULL, SYNC_STATUS) added to both
    provider copies. Total tool count: 25 -> 28
- **Sleep orphan-claim recovery** (issue #293). Added `reclaim_orphans()`
  to clear stale consolidation claims when `sleep()` was interrupted after
  claiming working-memory rows but before writing an episodic summary.

### Changed

- **vec_working dedicated table for working vector search** (contributed by
  Denis H). Working-memory vectors now live in a dedicated sqlite-vec table,
  with memory_embeddings as the compatibility fallback. New rows written to
  both, recall prefers vec_working when available. Import/backfill paths
  mirror to both stores.
- **CLI version no longer depends on `__author__`** (removed in v3.7.0).
  Imports `__version__` only for resilience across releases.
- **Lower prefetch noise from raw conversation turns.** sync_turn() now writes
  user messages at 0.5 importance (was 0.3) and assistant messages at 0.15
  (was 0.2).

### Fixed

- **auto-sleep uses `sleep_all_sessions()` causing timeout** (issue #342, PR by
  @ruangraung). `_maybe_auto_sleep()` called `sleep_all_sessions()` which loops
  ALL sessions instead of just the current one, always exceeding the timeout on
  databases with many sessions. Now uses session-scoped `beam.sleep()`.
- **daemon thread SQLite connection race** (issue #342, PR by @ruangraung). Both
  `_maybe_auto_sleep()` and `on_session_end()` ran `beam.sleep()` in daemon
  threads but reused `self._beam.conn` (the same SQLite connection as the main
  thread). Concurrent writes caused silent episodic INSERT failures. Now creates
  isolated `BeamMemory` instances in daemon threads so each gets its own
  connection via `_thread_local`.
- **fact_recall ranking by query relevance** (issue #309, PR by @Milgauss).
  fact_recall() now preserves FTS rank order (was re-ordering by stored
  confidence, collapsing all facts from the same path to one score), uses
  `relevance * confidence` scoring, and returns full subject-predicate-object
  triples as content. Opt-in via `MNEMOSYNE_FACT_RECALL_ENABLED`.
- **Audit log table renamed to `audit_log`** to avoid collision with the sync
  engine's `memory_events` table. Both were creating tables named
  `memory_events` with incompatible schemas — the audit silently failed on
  INSERT after beam.py created its version first.
- **UTC Z timestamp parsing on Python 3.10** in sync conflict detection.
  Normalizes trailing `Z` before `datetime.fromisoformat()`.
- **Security docs corrected** — documentation claimed XChaCha20 and keyring
  integration; actual code uses Fernet/XSalsa20 and key-manager-only key
  sources. `from_config()` scope fixed.
- **Provider diagnostic messages** — `register_memory_provider()` now catches
  construction failures and prints the actual exception, Python version, and
  Hermes' Python info to stderr instead of a vague warning.

### Performance

- **Dedicated vec_working table** — working vector search uses a focused
  sqlite-vec table instead of the shared memory_embeddings table, reducing
  candidate set size.
- **Query embedding cached once per recall() call** (PR #298). Previously the
  embedding model was invoked multiple times from different filter paths within
  the same recall.
- **Get_context hot path split** (contributed by Denis H). Separate global and
  session queries with targeted indexes instead of a broad OR or
  temporary-sort query shape.

## [3.7.0] - 2026-06-13

### Added

- **Usage-driven working memory decay** (issue #289). Memory now lives longer
  (default TTL 168h, was 24h), and frequently recalled items get their TTL
  bumped (capped at `MNEMOSYNE_WM_BUMP_CAP_HOURS`, default 24h per bump).
  - `MNEMOSYNE_WM_BUMP_CAP_HOURS` env var — configurable refresh ceiling
  - `MNEMOSYNE_WM_PINNED_IDS` env var — comma-separated memory IDs to pin
  - `pinned` column on `working_memory` — sleep consolidation skips pinned items

### Fixed

- **Temporal-triple lifecycle re-applied** (issue #246 regression). Triple
  `supersede`/`valid_until`/`end` lifecycle was absent from v3.5.0 and v3.6.0
  despite appearing merged. Re-applied cleanly. New `mnemosyne_triple_end` tool
  and `end_triple()` module function added.
- **Optional local LLM fallback log level.** `diagnose` no longer logs a
  warning when the optional fallback model is absent.
- **`sleep(force=False)` assertion corrected.** The `force` flag path now works
  without throwing.
- **`HERMES_HOME` resolution priority.** Check `HERMES_HOME` env var before
  falling back to `Path.home()` across beam, banks, memory, and integration
  files.
- **Packaging cleanup:** `openclaw` dependency removed from `[all]` extra.
  Python 3.9 classifier dropped (3.10+ only).

## [3.6.0] - 2026-06-10

### Added

- **Owner-scoped canonical (single-source-of-truth) facts** (issue #256). A new
  `CanonicalStore` (`mnemosyne/core/canonical.py`) gives long-running personas an
  identity layer where each `(owner_id, category, name)` slot holds exactly one
  current value. Restating a stable self-fact is a no-op (no duplicate
  accumulation); a new value supersedes the old one, which is preserved as
  history — the TripleStore `valid_until` pattern, extended with an owner
  dimension. Implemented as **one SQLite table plus a partial unique index**
  (`… WHERE valid_until IS NULL`); no new dependency, no FTS table.
  - Two new tools, `mnemosyne_remember_canonical` and `mnemosyne_recall_canonical`
    (the latter covers exact-slot read, category/whole-bank listing, version
    history, and owner-scoped substring search). Exposed on both the Hermes
    provider and the MCP surface — total tool count 23 → 25.
  - `BeamMemory` now exposes `self.canonical`, sharing its thread-local
    connection (no extra file descriptor), mirroring `self.annotations`.
  - Owner isolation is enforced by construction: the provider derives `owner_id`
    from the active profile identity and never reads it from tool args, so one
    profile cannot read or write another's canonical bank. The shared surface is
    untouched and keeps its cross-profile role.
  - Fully additive and opt-in: the `canonical_facts` table is created lazily on
    first init; existing tables, tools, and recall output are unchanged.

- **Hermes Holographic Memory importer** (`mnemosyne/core/importers/holographic.py`).
  Reads directly from Hermes' SQLite-based holographic memory plugin
  (`~/.hermes/memory_store.db`) — preserves content, category, tags, trust scores,
  timestamps, and entity links. Trust scores map to Mnemosyne importance (both 0-1).
  Entity extraction flag passes through to `mnemosyne.remember()` for annotation-store
  entity recall. Category/tag/min_trust filtering for targeted imports.
  Fully dry-run compatible. (`--from holographic`)

- **API embedding fallback chain.** `embed()` and `embed_query()` now fall through
  to local fastembed when the API embedding call fails (network outage, rate limit,
  timeout). The fallback model is configurable via `MNEMOSYNE_EMBEDDING_FALLBACK_MODEL`
  (default: `BAAI/bge-small-en-v1.5`). `available()` now accounts for fallback
  capability, so recall doesn't skip vector search just because the API is down.
  (#269)

### Fixed

- **Fact recall no longer treats one plain shared word as relevance for broad
  queries.** Single-token fact matches are now limited to lookup-style queries or
  distinctive structured identifiers, preventing unrelated high-importance facts
  from surfacing on conversational glue words while preserving direct lookups.

- **Holographic import CLI no longer demands an API key.** Holographic is a local
  SQLite importer (no API key needed) but the generic provider path checked for
  `--api-key` on every non-`hindsight` provider. Added `--db-path` and `--min-trust`
  CLI flags and a holographic special case (same pattern as hindsight) that skips
  the key gate. Import parity with docs at `api-reference.md` is now operational.

- **Provider registration + db_path on non-isolated init** (fixes #254, #255).
  `register()` now calls `register_memory_provider()` — the provider was silently
  failing to load. `BeamMemory()` now derives `db_path` from `hermes_home` when
  available instead of falling back to `Path.home()`, preventing silent data loss
  across processes. Installer auto-cleans old `hermes-mnemosyne` plugin directory
  and migrates config.

- **Embeddings deps are now unconditional.** Vector search (fastembed + sqlite-vec)
  is not optional — it's what makes recall work. The `[embeddings]` extra is now
  a hard dependency, so fresh installs don't silently ship with FTS5-only keyword
  search.

- **Hermes host LLM registration in CLI path.** Both copies of `cli.py` now call
  `register_hermes_host_llm()` before creating `BeamMemory`. Previously the
  registration only happened inside `MnemosyneMemoryProvider.initialize()` which the
  CLI handler never hits, so `MNEMOSYNE_HOST_LLM_ENABLED=true` was silently ignored
  when running `hermes mnemosyne sleep` from the terminal.

- **Per-entity identity injection in prefetch.** The provider now includes per-contact
  identity memories in every prefetch regardless of recall query, ensuring the agent
  always has the user's stable self-descriptors without requiring an explicit identity
  search.

- **Entity performance: skip Levenshtein when length ratio rules out a match.**
  The prefix-guard branch now bails out early when the token length ratio exceeds a
  threshold, avoiding expensive string edits on obviously non-matching candidates.

- **Docs generator overhaul.** Rewritten to be merge-conflict-free, single-source
  ground truth (24 MCP tools, 9 config keys), canonical copies always written to
  `docs/api/`. Website sibling writes guarded with `isdir` + `isfile` checks.
  Removed ghost `mnemosyne_end` tool (23 real tools). Plugin path corrected from
  `~/.hermes/plugins/memory/mnemosyne/` to `~/.hermes/plugins/mnemosyne/`. Switched
  from hardcoded `python3.11` path to dynamic resolution.

### Tests

- **Recall relevance before importance** (contributed by [WXBR](https://github.com/WXBR)).
  Proves high-importance unrelated memories cannot surface for an unrelated query.
  Locks in the invariant that importance may boost ordering only after a candidate
  has passed relevance, instead of rescuing unrelated rows.

## [3.4.0] - 2026-06-01

### Added

- **Known dimensions for local SentenceTransformers multilingual models.**
  `paraphrase-multilingual-MiniLM-L12-v2`, `all-MiniLM-L6-v2`, and
  `paraphrase-multilingual-mpnet-base-v2` are now listed for low-resource
  local multilingual embedding setups.

### Fixed

- **Unicode recall tokenization for Latin-script languages.** Recall lexical
  gates now keep diacritics inside tokens, so words like `Stoßlüften`,
  `Bürgeramt`, and `Primärquellen` are no longer split into ASCII fragments.

## [3.3.0] - 2026-06-01

### Added

- **`sync_roles` config for role-based autosave filtering.** `sync_turn()` now
  checks `memory.mnemosyne.sync_roles` before persisting conversation turns.
  Default `["user", "assistant"]` preserves existing behavior. Set to `["user"]`
  to save only user turns, or `[]` to disable conversation autosave while keeping
  explicit `mnemosyne_remember` calls working. Unknown roles are warned and ignored.
  (Contributed by **bitr8**, closes #209.)
- **`MNEMOSYNE_SYNC_TURN_USER_LIMIT` / `MNEMOSYNE_SYNC_TURN_ASSISTANT_LIMIT` env vars.**
  `sync_turn()` now respects configurable truncation limits instead of hardcoded
  500/800 slices. Defaults to `500` (user) and `800` (assistant) for backward
  compatibility. Set to `0` to disable truncation.
- **Fact recall merged into standard `beam.recall()` path.** Set
  `MNEMOSYNE_FACT_RECALL_ENABLED=1` to merge LLM-extracted facts (from `extract=true`)
  into recall results. Facts are deduplicated against regular memories by content
  hash and scored at 0.9x their confidence.
- **Auto-default `scope=global` when `extract=true`.** If a caller doesn't
  explicitly pass `scope`, setting `extract=true` now infers `scope=global`
  instead of the default `session`. Explicit scope overrides are respected.
- **`fact_recall()` now searches `consolidated_facts`** (sleep-consolidated fact
  triples) in addition to the raw `facts` table. Previously only accessible
  through polyphonic recall (`MNEMOSYNE_POLYPHONIC_RECALL=1`). Fact data stored
  with `extract=true` is now visible through the default recall path.
- **`MNEMOSYNE_EMBEDDING_API_URL` independent of `OPENROUTER_BASE_URL`.**
  Embedding models can now use local llama.cpp, OpenAI, Anthropic, or any
  other provider without requiring OpenRouter configuration. Also fixes a bug
  where `_OPENAI_BASE_URL` was stale after env read. (Contributed by
  **mia-fourier**, PR #206.)

### Fixed

- **`remember()` silently never stored embeddings.** Only `remember_batch()`
  called `_vec_insert()`. The Hermes provider uses `remember()`, so thousands
  of working memories had no vectors, making conflict detection always a no-op
  and degrading vector recall quality. Added `_vec_insert()` call to `remember()`.
  Threshold for conflict detection relaxed from 0.92 to 0.88 (32 conflicts found
  vs 23 in real data).
- **Hardcoded embedding dimension in `binary_vectors.py`.** `EMBEDDING_DIM` was
  hardcoded to 384 (bge-small-en-v1.5), causing `maximally_informative_binarization`
  to silently truncate larger embeddings (e.g. 1024-dim multilingual-e5-large) to
  the first 384 components, losing up to 62.5% of vector information. The dimension
  is now derived from `mnemosyne.core.embeddings.EMBEDDING_DIM` at import time with
  a 384 fallback when the embeddings module is unavailable. `BYTES_PER_VECTOR`,
  `compression_ratio`, and `theoretical_size_mb` in `get_stats()` are likewise
  computed from the resolved dimension instead of hardcoded constants.
  (Contributed by **Whishp**, PR #200.)
- **Same hardcoded 384 in `shmr.py` and `polyphonic_recall.py`.** `shmr.py` used
  the identical hardcoded constant. `polyphonic_recall.py` hardcoded `384` for
  bit-type vector normalization, silently breaking for non-384-dim models.
  Both now derive from `embeddings.EMBEDDING_DIM`. (Contributed by **Whishp**.)
- **Last hardcoded 384 in `test_integration.py`.** `np.random.randn(384)` on
  line 238 missed in the earlier pass. Now uses EMBEDDING_DIM like the rest.
  (Contributed by **Whishp**.)
- **Plugin directory named `mnemosyne` shadows pip package.** Hermes adds
  `~/.hermes/plugins/` to `sys.path`, so a symlink named `mnemosyne` resolves
  before the actual `mnemosyne-memory` pip package, causing `ModuleNotFoundError`
  on `from mnemosyne.core.memory import Mnemosyne`. The try/except swallowed
  this silently — tools never registered. Renamed to `hermes-mnemosyne`.
  (Fixes #212.)
- **Cross-session deletion of scope=global memories blocked.** `forget_working()`
  used `WHERE id = ? AND session_id = ?`, preventing deletion of global memories
  returned by recall() from a different session. Now uses the same pattern as
  `invalidate()`: `WHERE id = ? AND (session_id = ? OR scope = 'global')`.
  (Fixes #204.)
- **`_vec_insert()` ran inside deferred transaction.** sqlite-vec virtual table
  writes were silently lost when the transaction never committed. Now commits
  after each `_vec_insert` call. (Contributed by **chinesewebman**.)
- **`shutil.rmtree()` crashes on symlink targets.** Users who installed via
  `deploy_hermes_provider.sh` have a symlink at `~/.hermes/plugins/mnemosyne/`.
  `shutil.rmtree()` raises `Cannot call rmtree on a symbolic link`. Fixed with
  `is_symlink()` detection and `unlink()` fallback.
- **Directory junctions used on Windows.** Instead of symlinks (which require
  admin), the installer now creates directory junctions. No admin required.
- **Dead `hermes_plugin` tests breaking CI collection.** 4 test files still
  imported from the removed `hermes_plugin/` directory, causing
  `ModuleNotFoundError` and killing the entire test suite. Deleted:
  `test_hermes_plugin_session.py`, `test_hermes_plugin_tools.py`,
  `test_c13_memory_context_single_injection.py`,
  `test_c27_provider_init_error_visible.py`. Pruned 2 MCP-routing classes
  from `test_e6a_followup_gaps.py`.

### Changed

- **refactor: modular Hermes provider.** Split the 2007-line `__init__.py`
  monolith into 5 clean modules: `tools.py` (460L — 23 tool schemas),
  `__init__.py` (1515L — MemoryProvider), `audit.py` (138L),
  `cli.py` (332L), `hermes_llm_adapter.py` (164L). Moved to
  `integrations/hermes/src/mnemosyne_hermes/` following the MemoriLabs
  pattern. Ships as standalone `mnemosyne-hermes` pip package. Removed
  legacy `hermes_plugin/` directory, root `plugin.yaml`, and
  `deploy_hermes_provider.sh` hack.
- **refactor: consolidate `extensions/` and `hermes/` into `integrations/`.**
  Single directory for all external adapters: `integrations/hermes/`,
  `integrations/obsidian-mnemosyne/`, `integrations/vscode-mnemosyne/`.
  Python-package integrations stay in `mnemosyne/integrations/`.
- **Drop Python 3.9 CI support.** EOL since Nov 2025. `requires-python`
  bumped to `>=3.10` in `pyproject.toml` and `setup.py`. MCP and OpenClaw
  extras already gated on `>=3.10`, so this formalizes existing behavior.
- **`MNEMOSYNE_EMBEDDING_API_URL` env var no longer falls back to
  `OPENROUTER_BASE_URL`.** Embedding providers are independent of the
  general routing endpoint.

### Documentation

- **LongMemEval 98.9% recall benchmark restored** to README alongside BEAM
  numbers. Comparison table now shows both: `65.2% BEAM / 98.9% LongMem`.
- **Hermes Plugin section** revamped: 23 tools in 5 categories, pip install
  `mnemosyne-hermes` flow, `hermes tools disable memory` step, updated TOC.
- **Standalone README** for `mnemosyne-hermes`: Memori-inspired, no em-dashes,
  professional formatting, header image.
- **Hermes-first positioning** in root README.
- **Advise disabling built-in Hermes memory** when using Mnemosyne (prevents
  double-injection and token waste).
- **Multilingual embedding setup** documented in README with `MNEMOSYNE_EMBEDDING_MODEL`
  env var and Language Support section.
- **New env vars documented** in `integrations/hermes/README.md` config table:
  `SYNC_TURN_USER_LIMIT`, `SYNC_TURN_ASSISTANT_LIMIT`, `FACT_RECALL_ENABLED`,
  `PREFETCH_CONTENT_CHARS`.
- **Install script link fixed** in `hermes-mcp.md`. (Contributed by
  **Joao Fernandes**, PR #201.)
- **UPDATING.md** updated for v3.1.2 release notes.

### Tests

- 26 tests for `sync_roles` config (bitr8)
- 8 tests for sync_turn content limit env vars
- 4 tests for fact recall integration
- 5 tests for auto-scope-global
- Pre-existing fact concurrency, polyphonic, and prefetch tests preserved and passing

**Contributors:** Abdias J, Whishp, mia-fourier, bitr8, chinesewebman, Joao Fernandes

### Fixed

- **Irrelevant context injection in recall.** Three root-cause fixes for
  [#198](https://github.com/mnemosyne-oss/mnemosyne/issues/198):
  - Strict fact matching is now the default. Set `MNEMOSYNE_LENIENT_FACT_MATCH=1`
    to opt back into permissive matching (which matched any query word against any
    stored fact, dragging in unrelated memories with a false +20% score boost).
  - Entity prefix similarity (`similarity()` in `entities.py`) now requires a
    minimum 30% length ratio. Short prefixes like "her" no longer match "Hermes" at
    0.828.
  - Single-token strict fact queries (5+ chars, stopword-filtered) now match.
    Queries like "hermes", "python", "react" were silently rejected.
- `.codegraph/` no longer accidentally tracked in git.

### Changed

- `MNEMOSYNE_STRICT_FACT_MATCH` env var removed. Use `MNEMOSYNE_LENIENT_FACT_MATCH=1`
  to opt back into permissive fact matching.
- `RELEASING.md` added with official SemVer release policy.
- `.githooks/pre-push` hook validates tags match `__version__` and SemVer format.
- Git hooks path set to `.githooks` (run `git config core.hooksPath .githooks` on clones).

## [3.1.1] - 2026-05-28

### Added

- **Preferred embedding env vars.** `MNEMOSYNE_EMBEDDING_API_URL` and `MNEMOSYNE_EMBEDDING_API_KEY` are now the preferred names for custom embedding endpoints. The old `OPENROUTER_BASE_URL` and `OPENROUTER_API_KEY` names still work as fallbacks for backward compatibility. Restores the v2.8.x naming convention. ([#193](https://github.com/mnemosyne-oss/mnemosyne/issues/193))

## [3.1.0] - 2026-05-26

### Added

- **Shared surface memory CRUD.** Cross-agent shared memory database with dedicated read/write/search/delete/stats API. Each agent's shared surfaces are fully isolated from private memories. (`5a0b16a`)
- **Multilingual MEMORIA.** Language detection pipelines for German, Russian, and Chinese. MEMORIA now auto-detects the input language and applies language-specific extraction patterns. (`afd53c3`, `669a7cf`, `0f486cc`)
- **Custom embedding endpoints.** Configure any OpenAI-compatible embedding provider via `OPENROUTER_BASE_URL` (set to your own server URL), with Jina model dimension auto-detection and custom SSL cert support. Add `MNEMOSYNE_EMBEDDINGS_VIA_API=true` if using OpenRouter-hosted models. (`d0a8421`)
- **Deterministic `get(id)` primitive.** Direct memory retrieval by memory ID — no vector search, no ranking, just the exact memory. Useful for tool calls, confirmation UI, and graph traversal seed points. (`022929b`)
- **`hermes mnemosyne stats` command.** Exposes memoria-specific statistics (fact count, instruction count, preference count, language distribution) via the CLI. (`8b146dd`)
- **Chinese and multilingual embedding models.** Auto-dimension detection for models that don't expose fixed output sizes, enabling seamless use of multilingual embedding providers. (`f37f4bb`)
- **Community health files.** `CODE_OF_CONDUCT.md`, `SECURITY.md`, and a GitHub PR template for smoother community contributions. (`c2bf1d3`)
- **Community badges.** 100% Python badge added to README via shields.io. (`22e212f`)

### Fixed

- **sqlite-vec int8 search syntax.** The `AND k=N` clause (required by sqlite-vec's int8 vector type for proper search) replaces the standard `LIMIT` clause in vec_search. Without this fix, `int8` vector search silently returned wrong results. (`0a41e3b`)
- **Hermes plugin tool schemas.** All 6 hermes_plugin tool schemas now include the `bank` parameter, enabling multi-bank operation from the Hermes plugin layer. (`8cd718d`)
- **sqlite-vec extension loading.** `_get_connection` now correctly loads the `sqlite-vec` extension before any vector operations, preventing `no such function: vec_distance_cosine` crashes. (`a0de5f3`)
- **Working memory vector generation.** `remember()` now generates and persists the vector embedding on every call, not just during recall-time lazy generation. (`892f136`)
- **Active DB path in diagnose.** `mnemosyne diagnose` now reports the actual provider-level database path instead of the base config path. (`00ca612`)
- **Timezone normalization in temporal recall.** Temporal queries now properly normalize timezone-aware timestamps, fixing off-by-hour windowing errors. (`f4b18f7`)
- **MEMORIA regex cross-session dedup.** Tightened regex patterns to prevent fact duplication across sessions and improved metric extraction. (`81cc6fc`)
- **MULTILINGUAL_PATTERNS deduplication.** Removed duplicate `instruction` keys and false positive German patterns across multiple iterations. (`3f0e250`, `a16aa6e`, `cd3b1b2`)
- **E1 ingest type safety.** Fixed `tool count assertion` and `_lang string/int TypeError` during conversation ingestion. (`ed85e51`)
- **Fact accumulation metadata skip.** Fixed metadata keys being incorrectly counted in fact accumulation during `ingest_conversation`. (`86d8c1e`)
- **MEMORIA JSON parsing.** `_parse_facts` now handles both structured JSON and raw text output from the MEMORIA extraction prompt. (`d863220`)
- **String boolean config handling.** YAML config `true`/`false` strings are now properly coerced to Python booleans in `_apply_provider_config`. (`21a157d`)
- **Vector type probing.** Schema preservation during vector type probing prevents table corruption on re-probe. (`67fca7a`)
- **Sys.path ordering.** Fixed import resolution for `Hermes MemoryProvider` by moving sys.path setup before mnemosyne imports. (`62b0218`)
- **Test stability.** Patched lambda mocks and disabled embeddings in recall diagnostics tests to prevent CI flakiness. (`4ba74eb`, `066a3c6`, `e3bdc63`)
- **Config import in eval tool.** Moved logging import to module level in evaluation tool to prevent CI import errors.

### Changed

- **UPDATING.md rewritten.** Complete restructuring covering v2.7→v3.1 path, PEP 668 troubleshooting, and schema verification steps. (`dc170ce`)
- **README overhaul.** Centered hero section, table of contents, imperative tone throughout. (`887c8c0`)
- **BEAM benchmarks accuracy.** Corrected Hindsight benchmark from false 64.1% to 73.4% and removed unsupported SOTA claims. (`341c82e`)

### Removed

- **DEVOPS.md from git tracking.** Private operational doc removed from version control. (`34483af`)
- **Local scratch and benchmark artifacts.** Cleaned up development artifacts from the repo. (`7826de9`)
- **Personal emails from source files.** PII filter-repo scrub with .mailmap and PII pre-commit hook added. (`58507ea`)

## [3.0.0] - 2026-05-18

### Added

- **MEMORIA Architecture.** Structured fact extraction and retrieval system.
  New SQLite tables (`memoria_facts`, `memoria_timelines`, `memoria_kg`,
  `memoria_instructions`, `memoria_preferences`) with fact versioning,
  previous-value tracking, and valid-from/to windows.
- **Structured retrieval router.** `memoria_retrieve()` dispatches queries
  by ability (IE, MR, KU, TR, CR, EO, ABS, IF, PF, SUM) to specialized
  retrieval paths with different SQL strategies per question type.
- **Gap analysis loop.** Recursive re-querying for multi-hop and temporal
  questions. Extracts ISO dates from context, performs hard keyword
  searches for GAP-identified missing information.
- **Strict fact matching** (wysie, #143). Token-based conservative matching
  behind `MNEMOSYNE_STRICT_FACT_MATCH=1`. Filters stopwords, requires
  multi-token overlap or distinctive structural markers.
- **Proactive memory linking** (coe0718, #146). Zero-LLM graph edge creation
  at ingestion via content similarity (FTS5) and entity overlap strategies.
  Gated behind `MNEMOSYNE_PROACTIVE_LINKING=1`.
- **Benchmark LLM consolidation.** The evaluation harness now routes
  `beam.sleep()` summarization through OpenRouter with a cheap flash model
  instead of AAAK compression. The pipeline itself is unchanged — this is
  a benchmark config change only.

### Changed

- **Namespace migration.** All `nous_` tables/functions renamed to
  `memoria_` to avoid implying affiliation with any external entity.
- **Fact versioning.** Metrics with the same key now create version chains
  instead of overwriting. Previous values preserved for temporal recall.
- **Retrieval engine upgrade.** BEAM benchmark retrieval moved from
  FTS5-only to structured MEMORIA routing with 4-layer fallback.

### Fixed

- **KU key collision.** Context-aware metric keys prevent different metrics
  (e.g., `response_time_ms` vs `connection_timeout_ms`) from colliding on
  generic key names.
- **CR UNION search.** Contradiction resolution now searches both episodic
  memory and structured facts via UNION query.
- **EO strict JSON mode.** Event ordering prompts now force JSON-only output
  with negative examples to prevent rambling.
- **IE latest-value guidance.** Information extraction prompts now
  prioritize most recent values for evolving facts.
- **TR token bump.** Temporal reasoning max_tokens increased from 1024 to
  2048 to accommodate date extraction preamble.

### Performance

- BEAM 100K OVERALL: 65.2% (Llama 3.3 70B) — passes Honcho (63.0%)
- IE: 91.5%, MR: 87.5%, KU: 50%, TR: 75%, ABS: 100%
- Ingestion: 36s for 188 messages with full MEMORIA extraction

## [2.9.0] - 2026-05-17

### Fixed

- **MCP SDK 1.x compatibility** (`mcp_server.py`). The `stdio_server()`
  transport no longer accepts a `Server` object as argument since v0.9.1;
  the stream pair is obtained via `async with stdio_server()` and then
  passed to `server.run()`. Tool definitions are now returned as `Tool`
  Pydantic objects instead of raw dicts, matching the SDK 1.x `list_tools`
  handler signature. Both stdio and SSE transports are patched.

## [2.8.0] - 2026-05-14

### Added

- **CompressionPlugin** (`mnemosyne/core/plugins.py`) — new built-in plugin providing optional pre-compression of memory content before LLM summarization. Disabled by default; enabled via `MnemosyneConfig.compression.enabled = True` or the deprecated `MNEMOSYNE_USE_CAVEMAN=1` env var. Supports the `rust_cave_001` provider for stopword-based compression. Unknown providers fall back gracefully (no-op). Includes `compress_lines(text, provider)` method and `_plugins.get_manager().get_plugin("compression")` access point.
- **Deprecated env var** — `MNEMOSYNE_USE_CAVEMAN=1` still activates compression but emits a `DeprecationWarning` pointing to the config-based path (`MnemosyneConfig.compression.enabled = True`). `MNEMOSYNE_USE_CAVEMAN=0` explicitly disables it.
- **Test coverage** — 7 new tests in `tests/test_plugins.py` covering: disabled by default, enabled via config, `compress_lines` noop when disabled, `compress_lines` works with caveman provider, deprecated env var fallback, registered as builtin plugin, unknown provider fallback.
- **Provider tool parity (15 → 17 tools).** Added missing `export`, `import`, `diagnose`, `graph_query`, and `graph_link` tools to the Hermes memory provider.
- **Graph traversal & link memory.** BFS multi-hop traversal with `edge_type` and `min_weight` filtering, integrated into polyphonic recall's `_graph_voice`.
- **Entity extraction quality fix.** Case-insensitive meta-word stopword filtering blocks noise words (ASSISTANT, USER, SKILL) from mention annotations.
- **Bad domain database (669K entries).** Crowdsourced blocklists from BlocklistProject, Phishing Army, and URL shorteners. Sub-microsecond lookups for Discord link filtering.
- **IP:port detection in link filter.** Raw IP addresses like `182.3.4.5:8877` are now caught alongside domain-based URLs.
- **Automated version bump script.** Deterministic version bumper that updates all 8 version-carrying files and runs verification grep.

### Changed

- **Beam.py migration** — `beam.py` no longer directly imports and calls `rust_cave_001`. Instead it checks `_plugins.get_manager().get_plugin("compression")` and delegates to `CompressionPlugin.compress_lines()`. The `rust_cave_001` dependency is now fully encapsulated behind the plugin interface.
- **MNEMOSYNE_USE_CAVEMAN** — still activates compression but emits a `DeprecationWarning` pointing to the config-based path. Use `MnemosyneConfig.compression.enabled = True` instead.
- **Test assertion counts** — 3 existing assertion counts in `test_plugins.py` bumped from 3→4 to account for the 4th built-in plugin.

### Fixed

- **CI embedding timeout.** `fastembed` model downloads blocked subprocess tests. Added `MNEMOSYNE_NO_EMBEDDINGS` env guard and lazy-loading in `available()`.
- **Provider export/import routing.** Fixed handlers to route through the `Mnemosyne` wrapper instead of `BeamMemory` directly.
- **Stale version references.** Six files across the repo still displayed v2.7 after the initial v2.8.0 build (plugin yamls, docs pages, README badge, codebase surface). All corrected.

## [2.7.0] - 2026-05-12

### Fixed

- **LLM_MAX_TOKENS default too low for reasoning models (#81).** Default raised from 256 → 2048 tokens. Reasoning models (DeepSeek V4, Claude thinking, Kimi K2) need ~2K tokens to complete chain-of-thought and produce usable consolidation output. Previously `finish_reason=length` on reasoning models. Configurable via `MNEMOSYNE_LLM_MAX_TOKENS` env var.

### Added

- **Disaster recovery CLI commands (#69, D2+D3).** New `mnemosyne backup`, `mnemosyne restore`, `mnemosyne verify`, and `mnemosyne backups` commands. Backup and restore now use the sqlite3 online backup API (lock-aware, WAL-safe, atomic) instead of raw `shutil.copyfileobj`. Exposes the existing DR module (`mnemosyne/dr/recovery.py`) to users via first-class CLI.

- **Content sanitization on ingest (#69, D1).** `BeamMemory.remember()`, `remember_batch()`, and `Mnemosyne.remember()` now detect binary-shaped content and extract it to content-addressed blob storage (`~/.hermes/mnemosyne/blobs/`). Three-stage detection: (1) `data:` URI prefix decodes base64 payload, (2) >1MB content always extracted, (3) >100KB content with Shannon entropy >5.0 bits/char extracted. Prevents SQLite corruption and DB bloat from inline images, base64 payloads, and encoded blobs.

**E6.a — follow-up gaps surfaced by the E6 review**
- `Mnemosyne.forget()` and `BeamMemory.forget_working()` now cascade-delete annotations for the forgotten memory_id. Pre-fix, `mentions` / `fact` / `occurred_on` / `has_source` rows stayed in the annotations table after forget — they leaked through `export_to_file`, kept surfacing in `_find_memories_by_entity` and `_find_memories_by_fact`, and remained queryable through MCP tools. Privacy regression introduced by E6 (annotations table didn't exist pre-E6, so the cascade gap is new).
- `mnemosyne_triple_add` MCP tool now routes annotation-flavored predicates (`mentions`, `fact`, `occurred_on`, `has_source`) to `AnnotationStore.add()` instead of `TripleStore.add()`. Pre-fix, an agent calling the tool with `predicate="mentions"` would silently invalidate prior `(subject, "mentions")` annotation rows via the same auto-invalidation bug E6 was designed to fix — the bug remained reachable from the MCP layer. Current-truth predicates (anything outside `ANNOTATION_KINDS`) still route to `TripleStore` for backward compatibility.

**E6 — TripleStore silent-destruction bug**
- `TripleStore.add()` auto-invalidates rows with matching `(subject, predicate)` regardless of `object`. Every production write used annotation semantics (`(memory_id, "mentions", entity)`, `(memory_id, "fact", text)`, etc.), so each new annotation for a memory silently set `valid_until` on prior annotation rows with the same key. Effect: entity / fact graphs on each Mnemosyne database have lost data any time a memory had more than one entity or fact extracted.
- Fix splits storage into two purpose-specific tables:
  - `triples` table retains current-truth temporal semantics with auto-invalidation, suitable for facts like `(user, prefers, X)` later superseded by `(user, prefers, Y)`. No production caller writes here today; the table is preserved for future use.
  - New `annotations` table (`mnemosyne/core/annotations.py`, `AnnotationStore`) is append-only and now hosts `mentions`, `fact`, `occurred_on`, `has_source` — all multi-valued by design.
- Production call sites migrated to `AnnotationStore`:
  - `BeamMemory._extract_and_store_entities`, `_extract_and_store_facts`, `_add_temporal_triple`
  - `BeamMemory._find_memories_by_entity`, `_find_memories_by_fact`
  - `Mnemosyne.remember(extract_entities=True)` and `Mnemosyne.remember(extract=True)`
- **Auto-migration on first BeamMemory init.** Existing databases auto-migrate annotation-flavored rows from `triples` to `annotations` with a backup written to `{db}.pre_e6_backup`. Set `MNEMOSYNE_AUTO_MIGRATE=0` to disable auto-migration and run `python scripts/migrate_triplestore_split.py` manually instead.
- **`TripleStore.add_facts()` is deprecated.** Emits `DeprecationWarning`; legacy write behavior preserved for backward compatibility. New code should call `AnnotationStore.add_many(memory_id, "fact", facts)` directly.

### Added

- `mnemosyne/core/annotations.py` — `AnnotationStore` class + `ANNOTATION_KINDS` constant (`mentions`, `fact`, `occurred_on`, `has_source`)
- `scripts/migrate_triplestore_split.py` — idempotent, transactional, file-level-backup migration script with `--dry-run`, `--no-backup`, `--db PATH` flags
- `MNEMOSYNE_AUTO_MIGRATE` env var (default `1`; set to `0` for explicit operator control)
- `scripts/mnemosyne-stats.py` — new `annotations` section in JSON output alongside the existing `triples` section
- 30+ new tests covering the new store, the migration script, the auto-migrate hook, and end-to-end production-path regression guards

## [2.5] - 2026-05-10

### Added

**NAI-0 Algorithmic Sprint**
- `BeamMemory.format_context(results, format="bullet"|"json")` — structured context formatting
- `BeamMemory._sandwich_order()` — U-shaped attention ordering (high-first, medium-middle, high-last)
- `BeamMemory._fact_line()` — clean one-line fact format with date, source, confidence
- `BeamMemory._format_context_json()` / `_format_context_bullet()` — JSON and markdown output
- RRF (Reciprocal Rank Fusion) in `PolyphonicRecallEngine._combine_voices()` with k=60 constant
- Covering indexes: `idx_em_scope_imp`, `idx_wm_session_recall`, `idx_mem_emb_type`
- `tools/bench_nai0.py` — minimal 20-question benchmark for quick before/after measurement

**Self-Healing Quality Pipeline** (`scripts/heal_quality.py`, PR #67 by ether-btc)
- Detects degraded episodic memory entries (bullet-format, <300 chars) and repairs them via a 4-stage LLM-as-Judge closed loop: Extract → Generate → Judge → Repair
- Fault taxonomy: `truncated`, `generic`, `missing_facts`, `wrong_format`
- Judge scores 4 dimensions (factual density, format compliance, length sufficiency, grounding) each 0-100
- Repair strategies are fault-specific: context doubling, specificity enforcement, fact injection, format rewrite
- Loop with `MAX_RETRIES` (default 3) and automatic escalation to stronger model after 2 failures
- Quality provenance in `metadata_json`: `quality_score`, `judge_model`, `consolidated_at`, `fault_before_repair`, `retry_loop_count`
- Configurable via env: `MNEMOSYNE_HEAL_JUDGE_THRESHOLD`, `MNEMOSYNE_HEAL_MAX_RETRIES`, `MNEMOSYNE_HEAL_MIN_LEN`, `MNEMOSYNE_HEAL_BUDGET`, `MNEMOSYNE_HEAL_ESCALATE_AFTER`
- Works with any LLM backend (MiniMax M2.7 via mmx-cli, local GGUF, or remote OpenAI-compatible API)
- CLI: `python scripts/heal_quality.py [--detect-only] [--entry-id ID] [--dry-run]`

**Chunked LLM Summarization** (`mnemosyne/core/local_llm.py`)
- Splits large memory lists into context-window-sized chunks before summarization
- Two-pass: summarize each chunk individually, then consolidate chunk summaries
- Fixes truncation issues with smaller models (Qwen2.5-1.5B) on large sessions

### Changed
- `BeamMemory.recall()` default `top_k`: 5 → 40
- Polyphonic recall voice combination: weighted average → position-based RRF
- `mnemosyne/__init__.py`: version bump to 2.5.0

## [2.4] - 2026-05-07

### Added

**Hindsight Importer — migrate FROM Hindsight INTO Mnemosyne**
- New `HindsightImporter` class in `mnemosyne/core/importers/hindsight.py`
- Import from Hindsight JSON exports OR live Hindsight HTTP API (`/v1/default/banks/{bank}/memories/list`)
- Writes directly to `episodic_memory` (not working memory) — preserves original timestamps, fact types, session grouping, metadata, scope, and veracity
- Stable duplicate skipping via SHA256-based IDs (`hs_` prefix)
- Importance scoring derived from Hindsight `fact_type` (world=0.75, experience=0.65, observation=0.55) + proof_count bonus
- Full metadata preservation: hindsight_id, fact_type, context, dates, entities, chunk_id, tags, consolidation timestamps
- CLI: `mnemosyne import-hindsight <file.json|url> [bank]`
- Registered in provider registry alongside Mem0, Letta, Zep, Cognee, Honcho, SuperMemory
- 102 lines of regression tests: timestamp preservation, episodic-only import, stable duplicate skipping, FTS indexing, provider-registry usage

**Host LLM Adapter — route consolidation through Hermes' authenticated provider**
- New `mnemosyne/core/llm_backends.py` — tiny `LLMBackend` Protocol (one method: `complete()`), process-global registry, `CallableLLMBackend` dataclass for tests
- New `hermes_memory_provider/hermes_llm_adapter.py` — `HermesAuxLLMBackend` routes through `agent.auxiliary_client.call_llm(task="compression", ...)`
- `MnemosyneMemoryProvider.initialize()` registers the backend; `shutdown()` unregisters it with a brief drain for in-flight threads
- `summarize_memories()` and `extract_facts()` consult host first when `MNEMOSYNE_HOST_LLM_ENABLED=true`
- **Host-skips-remote rule (A3):** When host attempt produces no usable text, remote URL is skipped — falls straight to local GGUF. Prevents stale URL leaks.
- `llm_available()` returns `True` when host backend is registered, so Hermes-only users don't get short-circuited by `beam.sleep()`
- `on_session_end()` runs sleep in daemon thread with 15s join timeout; `shutdown()` drains 2s before unregistering
- Fact extraction uses `temperature=0.0` for determinism; consolidation stays at `0.3`
- 7 new tests covering registry round-trip, host-route precedence, A3 skip-remote rule, gate semantics, shutdown drain race, daemon exception logging, bullet-list output preservation
- Live end-to-end verified with `openai-codex` OAuth subscription through ChatGPT backend

### Why this matters

**Hindsight importer:** Before this, migrating FROM Hindsight required going through `remember()`, which assigned current timestamps and wrote to working memory. Historical memories lost their original context. Now Hindsight migrations preserve the full temporal record with zero data loss.

**Host LLM adapter:** Hermes users on OAuth-backed providers (ChatGPT/Codex subscriptions) could not use Mnemosyne's LLM-backed operations because `MNEMOSYNE_LLM_BASE_URL` expects an OpenAI-compatible API key endpoint, not OAuth. Now they can route through Hermes' already-authenticated auxiliary client with zero extra credentials.

---

## [2.3.1] - 2026-05-06

### Fixed

- **Auto-sleep consolidation blocks TUI agent**: `_maybe_auto_sleep()` now runs in a background thread with a 5-second timeout instead of synchronously. Local LLM summarization (ctransformers) can no longer hang the agent worker thread. (#23)
- `MNEMOSYNE_AUTO_SLEEP_ENABLED` env var now controls auto-sleep behavior. Default is `false` (disabled) for interactive safety. Set to `true` to re-enable.
- Config schema updated to reflect new default.

## [2.3] - 2026-05-05

### Added

**Tiered Episodic Degradation — long-term recall without unbounded growth**
- Three degradation tiers: Tier 1 (0-30d, full detail), Tier 2 (30-180d, LLM-compressed), Tier 3 (180d+, entity-extracted signal)
- Automatic tier promotion during `sleep()` — no manual maintenance
- Tier multipliers in recall scoring: cold memories need 4x stronger semantic match
- Configurable via `MNEMOSYNE_TIER2_DAYS`, `MNEMOSYNE_TIER3_DAYS`, `MNEMOSYNE_TIER*_WEIGHT`
- Mnemonics can now truthfully claim "remembers what you told it a year ago"

**Smart Compression — entity-aware tier 2→3 extraction**
- `_extract_key_signal()` scores sentences by entity density (proper nouns, acronyms, security terms, tech stack, urgency)
- Preserves facts buried anywhere in a long memory, not just the first sentence
- Configurable: `MNEMOSYNE_SMART_COMPRESS=1` (default on), `MNEMOSYNE_TIER3_MAX_CHARS=300`

**Memory Confidence — veracity signal for every memory**
- New `veracity` field: `stated`, `inferred`, `tool`, `imported`, `unknown`
- `remember(veracity="stated")` — set confidence at write time
- `recall(veracity="stated")` — filter by confidence level
- Recall applies veracity multiplier to scores (stated=1.0x, inferred=0.7x, tool=0.5x)
- `get_contaminated()` — surface non-stated memories for review
- Configurable weights via `MNEMOSYNE_*_WEIGHT` env vars

### Fixed
- `local_llm.summarize()` → `summarize_memories()` — would crash on LLM degradation path
- SQLite connection conflicts in batch degradation tests
- Removed hallucinated Phase 2 from roadmap

## [2.2] - 2026-05-02

### Added

**Cross-Provider Importers — migrate from any memory platform**
- New `mnemosyne/core/importers/` module with 6 provider importers
- **Mem0:** SDK pagination → REST → structured export fallback chain; preserves user/agent/app scoping
- **Letta (MemGPT):** AgentFile `.af` format parsing (JSON/YAML/TOML); memory blocks → working_memory, messages → episodic
- **Zep:** users → sessions → `memory.get()` per-session iteration; messages + summaries + facts extraction
- **Cognee:** `get_graph_data()` nodes/edges extraction; nodes → episodic memories, edges → triples
- **Honcho:** peers → sessions → `context()` + messages; peer identity preserved as author_id
- **SuperMemory:** `documents.list()` + `search.execute()`; container tags mapped to channel_id
- **Agentic importer:** generates ready-to-run Python migration scripts and AI agent instructions for all 6 providers

**CLI: `hermes mnemosyne import` extended**
- `--from <provider>` — import directly from Mem0, Letta, Zep, etc.
- `--list-providers` — show all supported providers with docs links
- `--generate-script` — generate a migration script for any provider
- `--agentic` — output instructions to give your AI agent for extraction
- `--dry-run` — validate and transform without writing

**Plugin tool updated**
- `mnemosyne_import` schema extended with `provider`, `api_key`, `user_id`, `agent_id`, `dry_run`, `channel_id` params

### Changed

- README: added "Migrate from other memory providers" section with examples

## [2.1] - 2026-05-02

### Added

**Multi-Agent Identity Layer**
- New columns `author_id`, `author_type`, `channel_id` on `working_memory` and `episodic_memory` with indexes
- `Mnemosyne(author_id=..., author_type=..., channel_id=...)` constructor params
- `remember()` auto-populates identity columns from session context
- `recall(author_id=..., author_type=..., channel_id=...)` filter params
- `get_stats(author_id=..., author_type=..., channel_id=...)` filter params
- Cross-session channel recall: when `channel_id` is provided, scope expands to include all memories in that channel regardless of session
- MCP server: per-connection instances replace module-level cache; identity via tool args or env vars (`MNEMOSYNE_AUTHOR_ID`, `MNEMOSYNE_AUTHOR_TYPE`, `MNEMOSYNE_CHANNEL_ID`)
- Hermes plugin `_get_memory()` reads identity from environment variables

### Changed
- MCP `_get_instance()` renamed to `_create_instance()` — creates fresh instances per connection
- Episodic memory SELECTs and recall-tracking UPDATEs use dynamic session/channel scope

## [2.0] - 2026-04-29

### Added

**Phase 1: Entity Sketching**
- Regex-based entity extraction (`@mentions`, `#hashtags`, quoted phrases, capitalized sequences)
- Pure-Python Levenshtein distance with O(min) space optimization
- Fuzzy entity matching with prefix/substring bonuses and configurable threshold
- `extract_entities=True` parameter on `remember()` — backward compatible, default False

**Phase 2: Structured Fact Extraction**
- LLM-driven fact extraction via `extract_facts()` and `extract_facts_safe()`
- Graceful fallback chain: remote OpenAI-compatible API → local ctransformers GGUF → skip
- Fact parsing with numbering/bullet cleanup, length filter, cap at 5 facts

**Phase 3: Temporal Recall**
- Exponential decay temporal scoring: `exp(-hours_delta / halflife)`
- `temporal_weight`, `query_time`, `temporal_halflife` parameters on `recall()`
- Environment variable `MNEMOSYNE_TEMPORAL_HALFLIFE_HOURS` for global default
- Temporal boost applied across all recall tiers (working, episodic, entity, fact)

**Phase 4: Configurable Hybrid Scoring**
- User-tunable scoring weights: `vec_weight`, `fts_weight`, `importance_weight`
- `_normalize_weights()` with env var fallback and sensible defaults (50/30/20)
- Per-query weight overrides without global state mutation

**Phase 5: Memory Banks**
- `BankManager` class for named namespace isolation
- Per-bank SQLite files under `banks/<name>/mnemosyne.db`
- Bank operations: create, delete, list, rename, exists check, stats
- `Mnemosyne(bank="work")` constructor parameter
- Bank name validation (alphanumeric + hyphens/underscores, max 64 chars)

**Phase 6: MCP Server**
- Model Context Protocol server with 6 tools
- stdio transport (Claude Desktop, etc.) and SSE transport (web clients)
- Per-bank instance caching
- CLI entry: `mnemosyne mcp`

**Phase 7: Hermes Agent Integration**
- 15 Hermes tools: remember, recall, stats, triple_add, triple_query, sleep, scratchpad_write/read/clear, invalidate, export, update, forget, import, diagnose
- 3 lifecycle hooks: `pre_llm_call` (context injection), `on_session_start`, `post_tool_call`
- AAAK compression for context injection
- Session-aware memory instances

**Phase 8: v2 Differentiation**
- `MemoryStream` — push (callbacks) and pull (iterator) event stream, thread-safe
- `DeltaSync` — checkpoint-based incremental synchronization between instances
- `MemoryCompressor` — dictionary-based, RLE, and semantic compression
- `PatternDetector` — temporal (hour/weekday), content (keyword, co-occurrence), sequence patterns
- `MnemosynePlugin` ABC with 4 lifecycle hooks
- `PluginManager` with auto-discovery from `~/.hermes/mnemosyne/plugins/`
- 3 built-in plugins: `LoggingPlugin`, `MetricsPlugin`, `FilterPlugin`

### Changed

- **CLI rewritten** — all commands now use v2 `Mnemosyne`/`BeamMemory` instead of stale v1 `MnemosyneCore`
- **SQLite WAL mode** — both `memory.py` and `beam.py` now use WAL journal mode with 5s busy timeout for better concurrency
- **FastEmbed cache** — model cache persists at `~/.hermes/cache/fastembed` instead of ephemeral `/tmp`
- **Legacy dual-write** — uses `INSERT OR REPLACE` for dedup safety

### Fixed

- `cli.py` DATA_DIR hardcoded to stale v1 path — now uses `MNEMOSYNE_DATA_DIR` env var
- Duplicate `_recency_decay()` definitions in `beam.py` merged into single function
- SQLite concurrency test failures — WAL mode + proper tearDown cleanup
- `plugin.yaml` declared only 9 of 15 tools — now declares all 15

### Tests

- 292 tests passing (up from unknown baseline)
- New test files: `test_entities.py`, `test_entity_integration.py`, `test_banks.py`, `test_mcp_tools.py`, `test_streaming.py`, `test_temporal_recall.py`
- All test tearDown methods handle WAL `-wal`/`-shm` files

---

## [1.13] - 2026-04-28

### Added

- **Temporal queries** — query the knowledge graph with time awareness (`temporal_halflife`, `temporal_weight`)
- **Memory bank isolation** — separate namespaces for different projects or contexts
- **Configurable hybrid scoring** — tune vector vs. FTS vs. importance weights per query
- **PII-safe diagnostic tool** (`mnemosyne_diagnose`) — inspect your memory without exposing sensitive data

### Fixed

- `sqlite-vec` LIMIT parameter handling
- Triples module-level helpers
- Embeddings fallback when `sqlite-vec` is absent
- Memory embeddings table auto-creation for sqlite-vec fallback

---

## [1.12] - 2026-04-26

### Added

- **Feature comparison matrix** vs. cloud providers (Honcho, Zep, Mem0, Hindsight)
- **DevOps policy** — comprehensive procedures for releases, security, and operations

### Changed

- Documentation cleanup — replaced placeholder files with proper repo docs

---

## [1.11] - 2026-04-25

### Added

- **Token-aware batch sizing** in consolidation — no more OOM on large memory sets
- **Remote API support** for LLM summarization in `sleep()`

### Fixed

- Consolidation edge cases with mixed local/remote LLM configs

---

## [1.10] - 2026-04-24

### Added

- **`mnemosyne_update` tool** — modify existing memories without full replacement
- **`mnemosyne_forget` tool** — targeted memory deletion
- **Global stats flag** — `hermes mnemosyne stats --global` for workspace-wide metrics

### Fixed

- Working memory scope handling across sessions (PR #11)
- Default scope set to 'global' for migrated memories
- Working memory stats and recall tracking consistency

---

## [1.9] - 2026-04-23

### Added

- **PyPI release** — `pip install mnemosyne-memory` works out of the box
- **CI/CD pipeline** — GitHub Actions for testing and release automation
- **`pyproject.toml`** — modern Python packaging
- **UPDATING.md** — migration guide for existing users

### Fixed

- Plugin `register()` export for Hermes plugin loader discovery
- Cross-session recall inconsistency (Issue #7, Bug 2)
- Subagent context write blocking (PR #8)

---

## [1.8] - 2026-04-22

### Added

- **Plugin auto-discovery** — `register()` method for Hermes plugin CLI
- **Bug report template** — official GitHub issue template

### Fixed

- 6 bugs from Issue #6 — edge cases in recall, scope handling, and tool registration

---

## [1.7] - 2026-04-22

### Added

- **PEP 668 PSA** — documentation for Ubuntu 24.04 / Debian 12 users hitting `externally-managed-environment`

### Fixed

- Provider `register_cli` using nested parser instead of subparser
- `sys.path` injection with graceful `ImportError` fallback

---

## [1.6] - 2026-04-21

### Added

- **Feature request template** — GitHub issue template for enhancements
- **Simple versioning** adopted — MAJOR.MINOR instead of semver

### Fixed

- `fastembed` dependency correction (was incorrectly listing `sentence-transformers`)
- Benchmarks restored to README with LongMemEval scores

---

## [1.5] - 2026-04-20

### Added

- **Export/import** — cross-machine memory migration (`mnemosyne_export` / `mnemosyne_import`)
- **One-command installer** — `curl | bash` setup for new users
- **MemoryProvider mode** — deploy Mnemosyne as a standalone memory provider via plugin system
- **Anchored table of contents** in README

### Changed

- README fully rewritten — professional, community-focused, removed bloat
- FluxSpeak branding removed from LICENSE and metadata (Mnemosyne is its own thing)

---

## [1.4] - 2026-04-19

### Added

- **Temporal validity** — memories can have expiration dates
- **Global scope** — memories visible across all sessions
- **Local LLM-based sleep()** — summarization without cloud APIs
- **Recall tracking** — knows what you already remembered
- **Recency decay** — older memories naturally fade in relevance

### Fixed

- Path type bug in memory override skill
- `plugin.yaml` moved to repo root for Hermes compatibility

---

## [1.3] - 2026-04-17

### Added

- **Memory override skill** — bake memory into pre_llm_call and session_start hooks
- **Critical deprecation notice** for legacy memory tool

---

## [1.2] - 2026-04-13

### Added

- **Scale limits** — tested and documented for 1M+ token capacity
- **Legacy DB migration script** — upgrade path from early schemas

### Changed

- Auto-logging of `tool_execution` disabled by default (privacy)

---

## [1.1] - 2026-04-10

### Added

- **BEAM architecture** — sqlite-vec + FTS5 + sleep consolidation
- **BEAM benchmarks** — dedicated benchmark suite with published results
- **Dense retrieval** via fastembed
- **AAAK compression** — compressed memory format for context injection
- **Temporal triples** — structured fact storage with subject/predicate/object

### Fixed

- Thread-local connection bug

---


## [1.0] - 2026-04-05

### Added

- **Initial release** — zero-dependency AI memory system
- **`remember()` / `recall()` / `sleep()`** — core memory cycle
- **SQLite + fastembed embeddings** — local vector search
- **Hermes plugin registration** — basic tool integration
- **AAAK compression** — early context compression for token limits

[3.7.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.7.0
[3.6.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.6.0
[3.5.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.5.0
[3.4.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.4.0
[3.8.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.8.0
[3.9.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.9.0
[3.10.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.10.0
[3.10.1]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.10.1
[3.11.1]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.11.1
[3.11.0]: https://github.com/mnemosyne-oss/mnemosyne/releases/tag/v3.11.0
