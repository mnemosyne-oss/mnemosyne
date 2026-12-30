# Security & Privacy Model

**Last updated:** June 2026 &middot; Mnemosyne v3.15.1

> **You are solely responsible for the content stored in Mnemosyne.**
> Mnemosyne Sync supports optional client-side encryption. When disabled, memory content travels over TLS and is stored according to your infrastructure's security settings.

---

## Philosophy

Mnemosyne is built on three security principles:

1. **User sovereignty** &mdash; You own your data. Mnemosyne has no telemetry, no tracking, no cloud dependency. The database file is yours.
2. **Privacy by design** &mdash; The default configuration stores everything locally. No data ever leaves your machine unless you explicitly enable sync or use remote embedding or LLM services; remote embeddings (a custom non-OpenRouter `MNEMOSYNE_EMBEDDING_API_URL`, an API-shaped model, or `MNEMOSYNE_EMBEDDINGS_VIA_API`) send the text of your memories and recall queries for vectorization, to the OpenRouter endpoint when no custom URL is set.
3. **Minimal trust in remote infrastructure** &mdash; When sync is enabled, optional client-side encryption ensures that even the remote server cannot read your memory contents. The remote side sees only routing metadata (timestamps, event IDs, device IDs).

---

## Data at Rest

Mnemosyne stores memory records in a SQLite bank (default: `~/.hermes/mnemosyne/data/mnemosyne.db`). Enhanced recall can also persist result text in a separate `query_cache.db` in the same directory. Banks in that directory share the cache. Payloads extracted to the blob store are files under `~/.hermes/mnemosyne/blobs` by default, or under `MNEMOSYNE_BLOB_DIR` when configured.

| Layer | Data | Security |
|-------|------|----------|
| **Working memory** | Recent agent context, preferences, facts | Plaintext in SQLite. File permissions control OS-level access. |
| **Episodic memory** | Consolidated long-term memories, vector embeddings | Same as working memory. Embeddings are mathematical vectors, not reversible to original text. |
| **TripleStore** | Temporal knowledge graph (subject-predicate-object triples) | Same as working memory. |
| **Config** | API keys, endpoints, encryption settings | Stored in environment variables or config.yaml. Never logged or transmitted. |

**Recommendations for data at rest:**

- Restrict the bank and blob directories to the account running Mnemosyne. On Unix, use mode `700` for those directories and `600` for the bank and cache files when they exist. Protect their WAL, shared-memory and rollback-journal files as well.
- Use full-disk encryption (LUKS, FileVault, BitLocker)
- On shared machines, use memory banks for isolation: `mnemosyne --bank <name>`

### Deletion and Erasure (`forget`)

- Bank and query-cache SQLite connections enable `PRAGMA secure_delete = ON`, so freed B-tree cells and overflow pages are zeroed when deletes commit.
- `forget` removes the target memory and subordinate records whose ownership is determined by its ID, such as annotations, extracted facts and `memory_validations` rows. If an `llm_conflict` `memory_validations` row under another memory names the forgotten memory as its `replacement_id`, its `new_content` is cleared so the forgotten text does not remain. `mnemosyne_validate` with `action: delete` runs the same cleanup once no tier parent survives, before recording its delete row. It compacts affected FTS5 indexes (`fts_working`, `fts_episodes`, `fts_facts`) and attempts to clear persisted `query_cache` entries. After a successful clear it also attempts to truncate the cache WAL. An opaque recall-cache hit must belong to the current cache generation.
- If a memory with the same ID survives in another tier, shared annotations, embeddings, gists, extracted facts and `memory_validations` rows can remain. `forget` removes these shared records only once no parent with that ID survives.
- For consolidated facts with a readable source list, `forget` removes the source ID once its last parent is gone. It deletes the fact when every recorded mention is accounted for and no source remains. Facts with other sources or unattributed mentions stay stored and can still appear in unfiltered fact recall. Removing a fact that won a conflict leaves previously superseded facts suppressed. If you need to erase a fact whose provenance is incomplete, identify the affected records in the bank and remove them with their associated conflict records during offline SQLite maintenance, then apply the FTS5, free-page and WAL cleanup below.
- Consolidated summaries are separate episodic memories with their own IDs. They remain stored when a source is forgotten, including summaries from a single source, and can still contain text from the source. Identify the affected summaries in the same bank and forget each by its own ID using `mnemosyne_forget` or Python `Mnemosyne.forget`. Use the owning session for session-scoped summaries and confirm deletion for each ID.
- Extracted blob files remain on disk after `forget`. When erasing such a payload, account for every memory that refers to the same content hash before removing the shared blob file separately.
- If another connection holds an active read snapshot, the bounded checkpoint can leave WAL data behind. For physical WAL truncation, release the active snapshots and complete a successful `PRAGMA wal_checkpoint(TRUNCATE)` on the affected database. An ordinary checkpoint can leave the WAL file allocated. SQLite's `PERSIST` rollback-journal mode can also retain journal bytes after a successful deletion. For erasure, use WAL with a successful truncating checkpoint and handle any retained journal from a previous mode under the storage's deletion procedure.
- Database backups, filesystem copies, sync event logs, and JSON exports created before `forget` still contain the prior text and must be rotated or re-exported separately when full erasure is required.
- In the Hermes integration, `memory_audit_events` (or `audit_log` in the legacy repo-path provider) keeps operational `remember` and `forget` audit rows (`memory_id`, `session_id`, timestamps, and tool metadata, without memory content). Integrators requiring full ID erasure should delete matching audit rows separately.

#### Clean up existing SQLite files

Existing files can retain deleted text in free pages and in older FTS5 index segments. Enabling `secure_delete` leaves those existing remnants in place. In an offline maintenance window, stop the clients of the affected files and open each file with an FTS5-enabled SQLite build. Run `optimize` on each listed index that exists in that file, then run `VACUUM` outside a transaction. For a database in WAL mode, finish with a successful truncating checkpoint.

```sql
PRAGMA secure_delete = ON;
INSERT INTO fts_working(fts_working) VALUES('optimize');
INSERT INTO fts_episodes(fts_episodes) VALUES('optimize');
INSERT INTO fts_facts(fts_facts) VALUES('optimize');
VACUUM;
PRAGMA wal_checkpoint(TRUNCATE);
```

#### Recover from a query-cache erasure warning

Outside a caller-owned transaction, a successful `forget` confirms that the bank deletion committed. Inside one, success means that the deletion is staged. The caller must commit to make it final. A rollback restores the memory. If the log reports "memory deletion committed but query-cache erasure failed", the separate cache can still contain the deleted content. Repeating `forget` for the same ID does not retry the cache clear.

Stop all clients and services using the affected bank directory, including other banks sharing that cache. Remove the disposable `query_cache.db` and its `query_cache.db-wal`, `query_cache.db-shm`, and `query_cache.db-journal` files if present, then restart the clients so the cache is rebuilt from the current banks. Keep the bank database and its sidecars in place. If your erasure requirements cover storage-level remnants, apply the storage's deletion procedure to the discarded cache files.

---

## Data in Transit (Sync)

When `mnemosyne sync` is enabled, memory content travels between instances over HTTP/HTTPS.

### Without Client-Side Encryption

| What the remote server sees | Example |
|-----------------------------|---------|
| Memory content (plaintext) | `"User prefers dark mode"` |
| Importance scores | `0.9` |
| Memory type / source | `"preference"`, `"cli"` |
| Event metadata | `event_id`, `timestamp`, `device_id`, `operation` (CREATE/UPDATE/DELETE) |
| Vector embeddings | Opaque binary data (not reversible to text, but could be used for similarity analysis) |

**Protection:** TLS encryption between instances (recommended). Behind a reverse proxy (Caddy, Nginx, Traefik) with automatic HTTPS.

### With Client-Side Encryption (`--encrypt`)

| What the remote server sees | Example |
|-----------------------------|---------|
| Memory content | `Encrypted::<base64 ciphertext>` (unreadable without the key) |
| Importance scores | Encrypted alongside content |
| Memory type / source | Encrypted alongside content |
| **Unencrypted metadata** (required for routing) | `event_id`, `timestamp`, `device_id`, `operation` |
| Vector embeddings | Encrypted as part of payload |

**Protection:** Authenticated encryption via `cryptography.fernet.Fernet` (AES-128-CBC) or `nacl.secret.SecretBox` (XSalsa20-Poly1305). The remote server cannot decrypt any payload content. See [Encryption in Mnemosyne Sync](#encryption-in-mnemosyne-sync) below.

---

## Encryption in Mnemosyne Sync

### Overview

Client-side encryption is **optional** but **first-class**. When enabled, memory payloads are encrypted on the sending side before transmission and decrypted on the receiving side after receipt. The remote server (including the Mnemosyne sync endpoint) never has access to the encryption key.

### How It Works

```
┌─────────────────────┐           ┌─────────────────────┐
│   Local Instance    │           │   Remote Instance   │
│                     │           │                     │
│  1. Encrypt payload │  ──────►  │  3. Store encrypted │
│     with local key  │  (TLS)   │     payload as-is   │
│                     │           │                     │
│  4. Request changes │  ◄────── │  2. Return encrypted │
│  5. Decrypt payload │  (TLS)   │     payloads         │
│     with local key  │           │                     │
└─────────────────────┘           └─────────────────────┘
```

The encryption key never leaves the local instance. The remote instance stores and serves encrypted payloads without ever decrypting them.

### Key Sources

| Source | Configuration | Security Level | Where Supported |
|--------|---------------|----------------|-----------------|
| **Environment variable** | `MNEMOSYNE_SYNC_KEY=<base64-key>` | Medium (env may be logged) | Core, Hermes adapter |
| **File path** | `--encrypt /path/to/keyfile` | Medium (file perms) | CLI, Hermes adapter |
| **Raw key string** | `--encrypt <base64-key>` | Low (visible in ps) | CLI, Hermes adapter |
| **OS keyring** | `MNEMOSYNE_SYNC_KEY_SOURCE=keyring` | High (OS keychain) | Hermes adapter only |
| **Interactive prompt** | `MNEMOSYNE_SYNC_KEY_SOURCE=prompt` | High (never stored) | Hermes adapter only |
| **Key file** | `MNEMOSYNE_SYNC_KEY_SOURCE=file:<path>` | Medium (file perms) | Hermes adapter only |

Core `SyncEncryption.from_config()` reads from `$MNEMOSYNE_SYNC_KEY`, a file path, or a raw key string. The Hermes sync adapter adds `keyring`, `prompt`, and `file:<path>` sources via `MNEMOSYNE_SYNC_KEY_SOURCE`.

### Key Derivation

`SyncEncryption.derive_key()` converts a passphrase to a 32-byte key:

- **Default:** PBKDF2-HMAC-SHA256 with 600,000 iterations
- **If argon2-cffi is installed:** Argon2id (memory-hard, recommended)

Note: `from_config()` does not currently call `derive_key()` — passphrases require the Hermes sync adapter or manual key derivation.

```bash
# Generate a random key
mnemosyne sync-generate-key
# Output: 7A8B3C... (base64, 32 bytes)

# Use with CLI
mnemosyne sync --encrypt MNEMOSYNE_SYNC_KEY=7A8B3C...
mnemosyne sync --encrypt /path/to/keyfile

# Enable in Hermes (config.yaml)
mnemosyne:
  sync:
    key: "7A8B3C..."
    encrypt: true
```

### What Gets Encrypted

The **payload** field of each sync event is encrypted. Payload includes:

- Memory `content` text
- `importance` score
- `source` field
- `metadata_json` (if present)
- `memory_type` / `veracity` fields
- Vector embeddings (`binary_vector`)

### What Stays Unencrypted (Metadata)

These fields are always sent in plaintext for routing and conflict resolution:

- `event_id` &mdash; Unique event identifier (UUID)
- `memory_id` &mdash; References the memory row
- `operation` &mdash; CREATE / UPDATE / DELETE / CONSOLIDATE
- `timestamp` &mdash; ISO 8601 timestamp
- `device_id` &mdash; Which device originated the event
- `parent_event_ids` &mdash; Causality chain for conflict detection

This means an adversary with access to the remote sync server can learn:
- How many memory events are being synced
- When they occurred
- Which events are related to each other
- Which devices are syncing

They **cannot** learn the content or meaning of those memories when encryption is enabled.

---

## Liability & Disclaimer

> **Mnemosyne is provided "as is", without warranty of any kind.**
>
> You are solely responsible for:
> - The content you store in Mnemosyne
> - Securing your database file (file permissions, disk encryption)
> - Securing your sync channel (TLS certificates, network configuration)
> - Managing your encryption keys (key rotation, backup, loss prevention)
> - Compliance with applicable laws regarding data storage and transfer
>
> Mnemosyne Sync supports optional client-side encryption. When disabled, memory content travels over TLS and is stored according to your infrastructure's security settings. Even with encryption enabled, metadata (event counts, timestamps, device IDs) is visible to the remote server for routing purposes.
>
> See the [LICENSE](../LICENSE) file for the full terms.

---

## Comparison with Alternatives

| System | Data at Rest | Data in Transit | Client-Side Encryption | Self-Hostable |
|--------|-------------|-----------------|----------------------|---------------|
| **Mnemosyne** | Local SQLite (file permissions) | TLS + optional client-side encryption | **Yes (sync, Fernet/XSalsa20-Poly1305)** | Yes |
| **Mem0** | Qdrant/PostgreSQL | TLS | No | Optional |
| **Zep** | BYOK (data at rest) | TLS | BYOK only (server-managed) | Yes |
| **Letta** | PostgreSQL | TLS | No | Yes |
| **Honcho** | PostgreSQL | TLS | No | Yes |
| **Supermemory** | Cloud (SaaS) | TLS | No | Enterprise only |
| **Hindsight** | Local SQLite | TLS | No | Yes |

Mnemosyne is the only memory system with **client-side encryption of sync payloads** as a core feature, not an afterthought. Zep offers BYOK for data-at-rest but manages the key server-side &mdash; Mnemosyne keeps the key entirely client-side.

---

## Threat Model

### In Scope

| Threat | Mitigation |
|--------|-----------|
| Remote server compromise &rarr; memory content exposure | Client-side encryption renders payloads unreadable |
| TLS interception (MITM) | TLS with certificate validation |
| Unauthorized sync access | API key / JWT authentication on sync endpoints |
| Replay attacks | Unique event IDs + timestamp validation |
| Sync of malicious content | Destination-side content filtering via ignore_patterns |

### Out of Scope (v1)

| Threat | Rationale |
|--------|----------|
| Side-channel attacks on encryption timing | Performance-sensitive sync makes constant-time hard. Use TLS for transit security. |
| Quantum cryptanalysis of Fernet/SecretBox | Not a practical threat for memory content. Key rotation mitigates long-term risk. |
| Physical access to the database file | OS-level controls (file permissions, disk encryption) are the user's responsibility |
| Denial of service on sync endpoint | Self-hosted deployments manage their own rate limiting and firewall rules |

---

## Best Practices

1. **Always use HTTPS/TLS** for sync connections. Never sync over plain HTTP outside a local network.
2. **Enable client-side encryption** if syncing over the internet or to a shared/VPS instance.
3. **Rotate sync keys periodically** (e.g., every 90 days).
4. **Back up your encryption keys** separately from your Mnemosyne database. Losing the key means losing access to encrypted memories.
5. **Use environment-specific keys** &mdash; separate keys for development, staging, and production.
6. **Monitor sync events** with `mnemosyne sync-status --remote <url>` to verify no unexpected sync activity.

---

## Related

- [Sync Documentation](sync.md) &mdash; Full sync protocol, CLI usage, and deployment
- [Architecture](architecture.md) &mdash; How Mnemosyne's BEAM tiers work
- [Configuration](configuration.md) &mdash; Environment variables and settings
