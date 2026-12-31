"""
ChatGPT data export importer.

Imports conversation history and optional saved memories from a ChatGPT
data export (``.zip`` archive, extracted directory, or ``conversations.json``)
into Mnemosyne through ``remember()``.

Design choices (issue #1602):
    - **Write path:** Calls ``mnemosyne.remember()`` exclusively — never
      writes directly to working or episodic tables.
    - **No silent row loss (10k cap):** Working memory trims the oldest
      un-consolidated rows past ``WORKING_MEMORY_MAX_ITEMS`` (default
      ``10000``, configurable via ``MNEMOSYNE_WM_MAX_ITEMS``) per session.
      This importer counts the target session's unpinned, un-consolidated
      rows and **aborts before writing** if existing plus incoming records
      exceed that storage cap.
    - **Recallability (scope + session):** Writes with ``scope="global"``
      by default so imported memories are recallable from future sessions
      via ``(session_id = ? OR scope = 'global')`` rather than being locked
      to the import run's session.
    - **Timestamps:** ``remember()`` has no timestamp parameter, so each
      record stores its original ``create_time`` in metadata as
      ``imported_at_original`` (ISO-8601 UTC string, matching the mem0
      importer convention) alongside the raw ``create_time`` value.
    - **Active branch only:** Walks from ``current_node`` up via ``parent``
      pointers to the root and reverses to chronological tree order,
      ignoring abandoned edit and regenerate sibling branches.
    - **Default filter:** Imports user turns and saved memories by default.
      Assistant turns are included only when ``include_assistant=True``
      (``--include-assistant`` on the CLI). System and tool turns are
      skipped.
    - **Idempotency:** Records with conversation/message identity receive a
      stable memory ID and are checked through ``mnemosyne.get()`` before
      writing. This preserves distinct messages with identical text while
      making re-runs idempotent. Records without source identity retain
      ``remember()``'s exact-content deduplication.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mnemosyne.core.beam import WORKING_MEMORY_MAX_ITEMS, _deferred_commits
from mnemosyne.core.filters import _RESTORE_WRITE_CAPABILITY
from mnemosyne.core.importers.base import BaseImporter, ImporterResult

_SAVED_MEMORY_FILENAMES = (
    "memories.json",
    "saved_memories.json",
    "user_memories.json",
)


def _is_conversation_filename(filename: str) -> bool:
    if filename == "conversations.json":
        return True
    prefix = "conversations-"
    return (
        filename.startswith(prefix)
        and filename.endswith(".json")
        and filename[len(prefix) : -len(".json")].isdigit()
    )


def _conversation_filename_sort_key(filename: str) -> Tuple[int, int, str]:
    if filename == "conversations.json":
        return (0, 0, filename)
    number = int(filename[len("conversations-") : -len(".json")])
    return (1, number, filename)


def _memory_id_for_record(
    memory: Dict[str, Any], session_id: Optional[str]
) -> Optional[str]:
    """Create a stable ID when ChatGPT provides message-level identity."""
    metadata = memory.get("metadata", {})
    if not isinstance(metadata, dict):
        return None

    conversation_id = metadata.get("conversation_id")
    message_id = metadata.get("message_id")
    create_time = metadata.get("create_time")
    if message_id is None and conversation_id is None and create_time is None:
        return None

    identity = {
        "provider": "chatgpt",
        "record_type": metadata.get("record_type"),
        "conversation_id": conversation_id,
        "message_id": message_id,
        "scope": memory.get("scope", "global"),
    }
    if identity["scope"] == "session":
        identity["session_id"] = session_id
    if message_id is None:
        identity.update(
            {
                "create_time": create_time,
                "role": metadata.get("role"),
                "content": memory["content"],
            }
        )

    serialized_identity = json.dumps(
        identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized_identity.encode("utf-8")).hexdigest()[:16]


def _content_fingerprint(content: str) -> str:
    """Fingerprint the exact normalized content passed to ``remember()``."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _epoch_to_iso(value: Any) -> Optional[str]:
    """Convert a ChatGPT Unix timestamp (float/int) or ISO string to ISO-8601 UTC.

    Returns ``None`` when the value is missing or unparseable.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat()
    return None


def _sort_key_for_time(value: Any, index: int) -> Tuple[int, float, int]:
    """Return a stable chronological sort key; missing times fall back to order."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), index)
    return (1, float(index), index)


def _extract_message_text(content: Any) -> str:
    """Extract plain text from a ChatGPT message ``content`` object.

    Tolerates non-text multimodal parts (images, audio pointers, ``None``)
    by keeping string parts and dict parts containing a string ``text`` key.
    """
    if not isinstance(content, dict):
        return ""

    chunks: List[str] = []
    parts = content.get("parts")
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    elif isinstance(content.get("text"), str):
        chunks.append(content["text"])

    return "\n".join(c for c in chunks if c).strip()


def _is_saved_memory_message(message: Dict[str, Any], role: str) -> bool:
    """Return True if a conversation message explicitly represents a saved memory."""
    if role == "memory":
        return True
    content = message.get("content")
    if isinstance(content, dict) and content.get("content_type") == "memory":
        return True
    metadata = message.get("metadata")
    if isinstance(metadata, dict) and metadata.get("is_saved_memory"):
        return True
    return False


def _reconstruct_active_branch(conversation: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Walk from ``current_node`` to root via ``parent`` and reverse.

    Guards against cycles and tolerates ``null`` message placeholders and
    missing parent references. All sibling branches are ignored.
    """
    mapping = conversation.get("mapping")
    current_node = conversation.get("current_node")
    if not isinstance(mapping, dict) or not current_node:
        return []

    branch: List[Dict[str, Any]] = []
    visited = set()
    node_id: Optional[str] = current_node

    while node_id and node_id not in visited:
        visited.add(node_id)
        node = mapping.get(node_id)
        if not isinstance(node, dict):
            break
        branch.append(node)
        parent = node.get("parent")
        node_id = parent if isinstance(parent, str) else None

    branch.reverse()
    return branch


def _normalize_saved_memory_items(data: Any) -> List[Dict[str, Any]]:
    """Normalize optional ChatGPT saved-memory JSON files into raw records."""
    if isinstance(data, dict):
        for key in ("memories", "items", "results", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]

    if not isinstance(data, list):
        return []

    records: List[Dict[str, Any]] = []
    for item in data:
        if isinstance(item, str):
            text = item.strip()
            if text:
                records.append(
                    {
                        "record_type": "saved_memory",
                        "role": "memory",
                        "content": text,
                        "create_time": None,
                        "conversation_id": None,
                        "conversation_title": None,
                        "message_id": None,
                    }
                )
        elif isinstance(item, dict):
            text = item.get("content") or item.get("memory") or item.get("text") or ""
            if not isinstance(text, str):
                continue
            text = text.strip()
            if not text:
                continue
            records.append(
                {
                    "record_type": "saved_memory",
                    "role": "memory",
                    "content": text,
                    "create_time": (
                        item.get("create_time")
                        or item.get("created_at")
                        or item.get("timestamp")
                    ),
                    "conversation_id": item.get("conversation_id"),
                    "conversation_title": item.get("conversation_title"),
                    "message_id": item.get("id"),
                }
            )
    return records


def _extract_conversation_records(
    conversations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Flatten conversations (chronological) into active-branch message records."""
    indexed = [
        (i, conv) for i, conv in enumerate(conversations) if isinstance(conv, dict)
    ]
    indexed.sort(
        key=lambda pair: _sort_key_for_time(pair[1].get("create_time"), pair[0])
    )

    records: List[Dict[str, Any]] = []
    for _, conv in indexed:
        conv_id = conv.get("id") or conv.get("conversation_id")
        conv_title = conv.get("title")
        active_nodes = _reconstruct_active_branch(conv)

        for node in active_nodes:
            message = node.get("message")
            if not isinstance(message, dict):
                continue

            author = message.get("author")
            role = ""
            if isinstance(author, dict) and isinstance(author.get("role"), str):
                role = author["role"].strip().lower()

            text = _extract_message_text(message.get("content"))
            if not text:
                continue

            is_saved_memory = _is_saved_memory_message(message, role)
            records.append(
                {
                    "record_type": "saved_memory" if is_saved_memory else "turn",
                    "role": "memory" if is_saved_memory else role,
                    "content": text,
                    "create_time": message.get("create_time"),
                    "conversation_id": conv_id,
                    "conversation_title": conv_title,
                    "message_id": message.get("id") or node.get("id"),
                }
            )

    return records


class ChatGPTImporter(BaseImporter):
    """Import ChatGPT data exports into Mnemosyne via ``remember()``.

    Usage:
        importer = ChatGPTImporter(file_path="chatgpt-export.zip")
        result = importer.run(mnemosyne)

        importer = ChatGPTImporter(
            file_path="path/to/extracted_export",
            include_assistant=True,
        )
        result = importer.run(mnemosyne, dry_run=True)
    """

    provider_name = "chatgpt"

    def __init__(
        self,
        file_path: Optional[str] = None,
        include_assistant: bool = False,
        scope: str = "global",
        max_items: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.file_path = file_path
        self.include_assistant = bool(include_assistant)
        self.scope = scope
        self.max_items = max_items

    def _load_export(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Load conversations and optional saved memories from zip, dir, or JSON."""
        if not self.file_path:
            raise ValueError(
                "ChatGPT import requires file_path pointing to a .zip export, "
                "extracted directory, or conversations.json file."
            )

        path = Path(self.file_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"ChatGPT export not found: {path}")

        if path.is_dir():
            return self._load_from_directory(path)
        if zipfile.is_zipfile(path):
            return self._load_from_zip(path)
        return self._load_from_json_file(path)

    def _load_from_zip(
        self, path: Path
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        conversations: List[Dict[str, Any]] = []
        saved_memories: List[Dict[str, Any]] = []

        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            conv_entries: Dict[str, str] = {}
            for name in names:
                filename = Path(name).name
                if not _is_conversation_filename(filename):
                    continue
                existing = conv_entries.get(filename)
                if existing is None or (name.count("/"), len(name)) < (
                    existing.count("/"),
                    len(existing),
                ):
                    conv_entries[filename] = name

            ordered_conv_entries = sorted(
                conv_entries.values(),
                key=lambda n: _conversation_filename_sort_key(Path(n).name),
            )
            for conv_entry in ordered_conv_entries:
                with zf.open(conv_entry) as f:
                    data = json.load(f)
                conversations.extend(self._coerce_conversations(data))

            for mem_filename in _SAVED_MEMORY_FILENAMES:
                mem_entry = self._find_zip_entry(names, mem_filename)
                if mem_entry:
                    with zf.open(mem_entry) as f:
                        mem_data = json.load(f)
                    saved_memories.extend(_normalize_saved_memory_items(mem_data))

            if not ordered_conv_entries and not saved_memories:
                raise ValueError(
                    f"No conversations*.json found inside ChatGPT zip archive: {path}"
                )

        return conversations, saved_memories

    @staticmethod
    def _find_zip_entry(names: List[str], target_filename: str) -> Optional[str]:
        """Find a zip member by exact name or basename (preferring shallowest)."""
        matches = [n for n in names if Path(n).name == target_filename]
        if not matches:
            return None
        matches.sort(key=lambda n: (n.count("/"), len(n)))
        return matches[0]

    def _load_from_directory(
        self, path: Path
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        conversations: List[Dict[str, Any]] = []
        saved_memories: List[Dict[str, Any]] = []

        conv_paths = sorted(
            (
                candidate
                for candidate in path.iterdir()
                if candidate.is_file() and _is_conversation_filename(candidate.name)
            ),
            key=lambda candidate: _conversation_filename_sort_key(candidate.name),
        )
        for conv_path in conv_paths:
            with conv_path.open("r", encoding="utf-8") as f:
                conversations.extend(self._coerce_conversations(json.load(f)))

        for mem_filename in _SAVED_MEMORY_FILENAMES:
            mem_path = path / mem_filename
            if mem_path.is_file():
                with mem_path.open("r", encoding="utf-8") as f:
                    saved_memories.extend(_normalize_saved_memory_items(json.load(f)))

        if not conv_paths and not saved_memories:
            raise ValueError(f"No conversations*.json found in directory: {path}")

        return conversations, saved_memories

    def _load_from_json_file(
        self, path: Path
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return self._coerce_conversations(data), []

    @staticmethod
    def _coerce_conversations(data: Any) -> List[Dict[str, Any]]:
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            return [data]
        return []

    def extract(self) -> List[Dict]:
        """Extract chronological active-branch records and saved memories."""
        conversations, saved_memories = self._load_export()
        records = _extract_conversation_records(conversations)
        records.extend(saved_memories)
        return records

    def transform(self, raw_data: List[Dict]) -> List[Dict]:
        """Filter records by role and map to ``remember()`` payloads."""
        memories: List[Dict] = []
        allowed_roles = {"user", "memory"}
        if self.include_assistant:
            allowed_roles.add("assistant")

        for item in raw_data:
            if not isinstance(item, dict):
                continue

            record_type = item.get("record_type", "turn")
            role = (item.get("role") or "").strip().lower()
            if record_type != "saved_memory" and role not in allowed_roles:
                continue

            content = (item.get("content") or "").strip()
            if not content:
                continue

            raw_ts = item.get("create_time")
            iso_ts = _epoch_to_iso(raw_ts)

            metadata: Dict[str, Any] = {
                "source": "chatgpt-import",
                "role": "memory" if record_type == "saved_memory" else role,
                "record_type": record_type,
            }
            if item.get("conversation_id") is not None:
                metadata["conversation_id"] = item["conversation_id"]
            if item.get("conversation_title") is not None:
                metadata["conversation_title"] = item["conversation_title"]
            if item.get("message_id") is not None:
                metadata["message_id"] = item["message_id"]
            if raw_ts is not None:
                metadata["create_time"] = raw_ts
            if iso_ts is not None:
                metadata["imported_at_original"] = iso_ts

            importance = 0.7 if record_type == "saved_memory" else 0.5

            metadata["chatgpt_import_content_sha256"] = _content_fingerprint(content)
            memories.append(
                {
                    "content": content,
                    "source": "chatgpt-import",
                    "importance": importance,
                    "metadata": metadata,
                    "valid_until": None,
                    "scope": self.scope,
                }
            )

        return memories

    def run(
        self,
        mnemosyne,
        dry_run: bool = False,
        session_id: str = None,
        channel_id: str = None,
    ) -> ImporterResult:
        """Run extract -> validate -> transform -> cap check -> remember().

        Pre-counts transformed records and the target session's remaining
        working-memory capacity before writing, to avoid trimming earlier rows.
        """
        result = ImporterResult(
            provider=self.provider_name,
            started_at=datetime.now().isoformat(),
        )

        try:
            raw_data = self.extract()
            result.total = len(raw_data)

            if result.total == 0:
                result.errors.append("No messages or memories found in ChatGPT export")
                result.finished_at = datetime.now().isoformat()
                return result

            if not self.validate(raw_data):
                result.errors.append("Validation failed")
                result.finished_at = datetime.now().isoformat()
                return result

            memories = self.transform(raw_data)
            storage_limit = WORKING_MEMORY_MAX_ITEMS
            import_limit = (
                min(self.max_items, storage_limit)
                if self.max_items is not None
                else storage_limit
            )
            working_stats = mnemosyne.beam.get_working_stats(
                session_id=mnemosyne.session_id
            )
            existing_unconsolidated = (
                working_stats["unconsolidated"] - working_stats["pinned_unconsolidated"]
            )
            new_count = 0
            for mem_dict in memories:
                memory_id = _memory_id_for_record(
                    mem_dict, getattr(mnemosyne, "session_id", None)
                )
                if memory_id is None or mnemosyne.get(memory_id) is None:
                    new_count += 1

            if (
                len(memories) > import_limit
                or existing_unconsolidated + new_count > storage_limit
            ):
                result.errors.append(
                    f"Export contains {len(memories)} records to import; the import "
                    f"limit is {import_limit}, and the target session has "
                    f"{existing_unconsolidated} unpinned, unconsolidated rows. "
                    f"Working memory retains at most {storage_limit} such rows per session. "
                    "Aborting to prevent silent row loss. Proceed by splitting the "
                    "export into smaller batches (and running sleep(force=True) on "
                    "the import session between batches until enough capacity is "
                    "free), excluding assistant turns if they were included, or "
                    "raising MNEMOSYNE_WM_MAX_ITEMS."
                )
                result.finished_at = datetime.now().isoformat()
                return result

            if dry_run:
                result.imported = len(memories)
                result.finished_at = datetime.now().isoformat()
                return result

            for index, mem_dict in enumerate(memories):
                capacity_reached = False
                try:
                    with _deferred_commits(mnemosyne.conn, immediate=True):
                        memory_id = _memory_id_for_record(
                            mem_dict, getattr(mnemosyne, "session_id", None)
                        )
                        if memory_id is not None:
                            existing = mnemosyne.get(memory_id)
                            if existing is not None:
                                existing_metadata = existing.get("metadata", {})
                                if isinstance(existing_metadata, str):
                                    try:
                                        existing_metadata = json.loads(
                                            existing_metadata
                                        )
                                    except json.JSONDecodeError:
                                        existing_metadata = {}
                                if not isinstance(existing_metadata, dict):
                                    existing_metadata = {}
                                existing_fingerprint = existing_metadata.get(
                                    "chatgpt_import_content_sha256"
                                )
                                if (
                                    existing_fingerprint is not None
                                    and existing_fingerprint
                                    != mem_dict["metadata"][
                                        "chatgpt_import_content_sha256"
                                    ]
                                ):
                                    raise ValueError(
                                        "ChatGPT message identity already exists "
                                        "with different content"
                                    )
                                result.memory_ids.append(memory_id)
                                result.imported += 1
                                continue

                        working_stats = mnemosyne.beam.get_working_stats(
                            session_id=mnemosyne.session_id
                        )
                        current_unconsolidated = (
                            working_stats["unconsolidated"]
                            - working_stats["pinned_unconsolidated"]
                        )
                        if current_unconsolidated >= storage_limit:
                            remaining = len(memories) - index
                            result.skipped += remaining
                            result.errors.append(
                                f"Working-memory capacity was reached during import; "
                                f"{remaining} remaining records were not imported. "
                                f"The target session has {current_unconsolidated} "
                                f"unpinned, unconsolidated rows and the storage limit "
                                f"is {storage_limit}. Stopping to prevent silent row loss."
                            )
                            capacity_reached = True
                        else:
                            mid = mnemosyne.remember(
                                content=mem_dict["content"],
                                source=mem_dict.get("source", self.provider_name),
                                importance=mem_dict.get("importance", 0.5),
                                metadata=mem_dict.get("metadata", {}),
                                valid_until=mem_dict.get("valid_until"),
                                scope=mem_dict.get("scope", self.scope),
                                memory_id=memory_id,
                                dedupe=memory_id is None,
                                _write_kind=_RESTORE_WRITE_CAPABILITY,
                            )
                            if mid is None:
                                result.skipped += 1
                            else:
                                result.memory_ids.append(mid)
                                result.imported += 1
                except Exception as e:
                    result.failed += 1
                    result.errors.append(
                        f"Failed to import '{mem_dict.get('content', '')[:80]}': {e}"
                    )
                if capacity_reached:
                    break

        except Exception as e:
            result.errors.append(f"ChatGPT import failed: {e}")

        result.finished_at = datetime.now().isoformat()
        return result


def import_from_chatgpt(
    file_path: str,
    mnemosyne,
    include_assistant: bool = False,
    scope: str = "global",
    max_items: Optional[int] = None,
    dry_run: bool = False,
    session_id: str = None,
    channel_id: str = None,
) -> ImporterResult:
    """Import a ChatGPT data export into Mnemosyne via ``remember()``.

    Args:
        file_path: Path to ``.zip`` export, extracted directory, or JSON file.
        mnemosyne: Mnemosyne instance to import into.
        include_assistant: Include assistant turns in addition to user turns
            and saved memories. Defaults to ``False``.
        scope: Scope passed to ``remember()``. Defaults to ``"global"`` so
            imported memories remain recallable from later sessions.
        max_items: Override per-session cap (defaults to
            ``WORKING_MEMORY_MAX_ITEMS`` / 10,000).
        dry_run: If True, validate and transform without writing.
        session_id: Accepted for importer interface parity (bind session on
            the ``mnemosyne`` instance).
        channel_id: Accepted for importer interface parity (bind channel on
            the ``mnemosyne`` instance).

    Returns:
        ImporterResult with counts and errors.
    """
    importer = ChatGPTImporter(
        file_path=file_path,
        include_assistant=include_assistant,
        scope=scope,
        max_items=max_items,
    )
    return importer.run(
        mnemosyne,
        dry_run=dry_run,
        session_id=session_id,
        channel_id=channel_id,
    )
