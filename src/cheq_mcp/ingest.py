"""Build the canonical SQLite database and derived LanceDB vector table.

Ingestion is an explicit command rather than MCP startup work. That separation
keeps server startup fast, makes OpenAI cost visible, and prevents a reviewer
from triggering a 61k-row rebuild by merely connecting a host.

The command builds a complete staging generation and promotes it only after
row-count and ID-parity checks pass. SQLite remains canonical; LanceDB stores the
minimum metadata needed to pre-filter vector search and can always be rebuilt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import lancedb
import pyarrow as pa
from datasets import Dataset, load_dataset
from openai import OpenAI

from cheq_mcp import __version__
from cheq_mcp.config import (
    ACTIVE_DATA_DIR,
    DATA_ROOT,
    DATASET_CONFIG,
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    DATASET_SPLIT,
    EXPECTED_COLUMNS,
    EXPECTED_ROW_COUNT,
    LANCEDB_TABLE,
    MANIFEST_VERSION,
    NORMALIZATION_VERSION,
    OPENAI_EMBEDDING_MODEL,
    SEARCH_DOCUMENT_VERSION,
    SOURCE_FILE_RANGES,
    STAGING_DATA_DIR,
)


LOGGER = logging.getLogger(__name__)
EMBEDDING_BATCH_SIZE = 64


def normalize_text(value: object, *, collapse_whitespace: bool) -> str | None:
    """Normalize a nullable source value without inventing missing content.

    Multiline ticket text keeps its paragraph structure. Categorical values and
    tags collapse internal whitespace because visually equivalent categories
    should group together in exact analytics.
    """

    if value is None:
        return None
    text = unicodedata.normalize("NFC", str(value)).replace("\r\n", "\n").replace(
        "\r", "\n"
    )
    text = " ".join(text.split()) if collapse_whitespace else text.strip()
    return text or None


def source_location(source_row: int) -> tuple[str, int]:
    """Map the combined Hugging Face row to its pinned CSV and local row."""

    for filename, start, end in SOURCE_FILE_RANGES:
        if start <= source_row < end:
            return filename, source_row - start
    raise ValueError(f"source row {source_row} falls outside pinned file ranges")


def search_document(ticket: dict[str, Any]) -> str:
    """Create the single labeled document embedded for one canonical ticket.

    The source profile's longest combined record is only 3,266 characters, so a
    chunking policy would add overlap, de-duplication, and provenance machinery
    without helping this dataset.
    """

    fields = (
        ("Subject", ticket["subject"]),
        ("Customer message", ticket["body"]),
        ("Agent answer", ticket["answer"]),
        ("Ticket type", ticket["ticket_type"]),
        ("Queue", ticket["queue"]),
        ("Priority", ticket["priority"]),
        ("Language", ticket["language"]),
        ("Tags", ", ".join(ticket["tags"]) if ticket["tags"] else None),
    )
    return "\n\n".join(f"{label}: {value}" for label, value in fields if value)


def normalize_row(raw: dict[str, Any], source_row: int) -> dict[str, Any]:
    """Return one deterministic canonical ticket with lineage and hashes."""

    tags: list[str] = []
    for position in range(1, 9):
        tag = normalize_text(raw[f"tag_{position}"], collapse_whitespace=True)
        if tag and tag not in tags:
            tags.append(tag)

    source_file, source_file_row = source_location(source_row)
    normalized: dict[str, Any] = {
        "source_row": source_row,
        "source_file": source_file,
        "source_file_row": source_file_row,
        "subject": normalize_text(raw["subject"], collapse_whitespace=False),
        "body": normalize_text(raw["body"], collapse_whitespace=False),
        "answer": normalize_text(raw["answer"], collapse_whitespace=False),
        "ticket_type": normalize_text(raw["type"], collapse_whitespace=True),
        "queue": normalize_text(raw["queue"], collapse_whitespace=True),
        "priority": normalize_text(raw["priority"], collapse_whitespace=True),
        "language": normalize_text(raw["language"], collapse_whitespace=True),
        "dataset_version": raw["version"],
        "tags": tags,
    }
    if normalized["priority"]:
        normalized["priority"] = normalized["priority"].lower()
    if normalized["language"]:
        normalized["language"] = normalized["language"].lower()

    # Hash only normalized source content. The row number is separately encoded
    # in the ID so two identical rows remain distinct canonical tickets.
    hash_payload = {
        key: normalized[key]
        for key in (
            "subject",
            "body",
            "answer",
            "ticket_type",
            "queue",
            "priority",
            "language",
            "dataset_version",
            "tags",
        )
    }
    canonical_json = json.dumps(
        hash_payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    content_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    normalized["content_hash"] = content_hash
    normalized["ticket_id"] = f"TKT-{source_row:06d}-{content_hash[:8]}"

    document = search_document(normalized)
    normalized["search_hash"] = hashlib.sha256(document.encode("utf-8")).hexdigest()
    return normalized


def _create_sqlite_schema(connection: sqlite3.Connection) -> None:
    """Create the two canonical tables; generated data uses rebuilds, not migrations."""

    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE tickets (
            ticket_id TEXT PRIMARY KEY,
            source_row INTEGER UNIQUE NOT NULL,
            source_file TEXT NOT NULL,
            source_file_row INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            search_hash TEXT NOT NULL,
            subject TEXT,
            body TEXT,
            answer TEXT,
            ticket_type TEXT,
            queue TEXT NOT NULL,
            priority TEXT NOT NULL,
            language TEXT NOT NULL,
            dataset_version INTEGER
        );
        CREATE TABLE ticket_tags (
            ticket_id TEXT NOT NULL REFERENCES tickets(ticket_id),
            position INTEGER NOT NULL,
            tag TEXT NOT NULL,
            PRIMARY KEY (ticket_id, position),
            UNIQUE (ticket_id, tag)
        );
        """
    )


def _insert_canonical_rows(
    connection: sqlite3.Connection, dataset: Dataset
) -> tuple[str, int]:
    """Populate SQLite and return aggregate content fingerprint and tag count."""

    aggregate_hash = hashlib.sha256()
    tag_count = 0

    with connection:
        for source_row, raw in enumerate(dataset):
            ticket = normalize_row(raw, source_row)
            connection.execute(
                """
                INSERT INTO tickets (
                    ticket_id, source_row, source_file, source_file_row,
                    content_hash, search_hash, subject, body, answer, ticket_type,
                    queue, priority, language, dataset_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket["ticket_id"],
                    ticket["source_row"],
                    ticket["source_file"],
                    ticket["source_file_row"],
                    ticket["content_hash"],
                    ticket["search_hash"],
                    ticket["subject"],
                    ticket["body"],
                    ticket["answer"],
                    ticket["ticket_type"],
                    ticket["queue"],
                    ticket["priority"],
                    ticket["language"],
                    ticket["dataset_version"],
                ),
            )
            connection.executemany(
                "INSERT INTO ticket_tags (ticket_id, position, tag) VALUES (?, ?, ?)",
                (
                    (ticket["ticket_id"], position, tag)
                    for position, tag in enumerate(ticket["tags"], start=1)
                ),
            )
            tag_count += len(ticket["tags"])
            aggregate_hash.update(ticket["content_hash"].encode("ascii"))
            aggregate_hash.update(b"\n")

    return aggregate_hash.hexdigest(), tag_count


def _embed_documents(client: OpenAI, documents: list[str]) -> list[list[float]]:
    """Embed one ordered batch and reject malformed provider responses."""

    response = client.embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=documents,
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    if len(ordered) != len(documents):
        raise RuntimeError(
            "OpenAI returned a different number of embeddings than requested"
        )
    return [item.embedding for item in ordered]


def _lance_schema(vector_dimension: int) -> pa.Schema:
    """Define the minimal derived vector table after dimension is observed."""

    return pa.schema(
        [
            pa.field("ticket_id", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), vector_dimension), nullable=False),
            pa.field("ticket_type", pa.string()),
            pa.field("queue", pa.string(), nullable=False),
            pa.field("priority", pa.string(), nullable=False),
            pa.field("language", pa.string(), nullable=False),
        ]
    )


def _build_lance_table(
    dataset: Dataset, staging_lance_path: Path, client: OpenAI
) -> tuple[int, int]:
    """Embed the pinned rows in batches and return row count and vector dimension."""

    database = lancedb.connect(staging_lance_path)
    table = None
    vector_dimension: int | None = None
    pending: list[dict[str, Any]] = []

    for source_row, raw in enumerate(dataset):
        ticket = normalize_row(raw, source_row)
        pending.append(ticket)
        is_final_row = source_row == len(dataset) - 1
        if len(pending) < EMBEDDING_BATCH_SIZE and not is_final_row:
            continue

        vectors = _embed_documents(
            client, [search_document(ticket) for ticket in pending]
        )
        if vector_dimension is None:
            vector_dimension = len(vectors[0])
            table = database.create_table(
                LANCEDB_TABLE,
                schema=_lance_schema(vector_dimension),
                mode="create",
            )
        if any(len(vector) != vector_dimension for vector in vectors):
            raise RuntimeError("OpenAI returned inconsistent embedding dimensions")

        assert table is not None  # Established with the first successful batch.
        table.add(
            [
                {
                    "ticket_id": ticket["ticket_id"],
                    "vector": vector,
                    "ticket_type": ticket["ticket_type"],
                    "queue": ticket["queue"],
                    "priority": ticket["priority"],
                    "language": ticket["language"],
                }
                for ticket, vector in zip(pending, vectors, strict=True)
            ]
        )
        completed = source_row + 1
        # One progress line per 1,024 records is enough for a reviewer to see
        # forward motion without burying the meaningful build stages in logs.
        if completed % 1_024 == 0 or completed == len(dataset):
            LOGGER.info("Embedded %s/%s tickets", completed, len(dataset))
        pending.clear()

    if table is None or vector_dimension is None:
        raise RuntimeError("the pinned dataset unexpectedly contained no tickets")
    return table.count_rows(), vector_dimension


def _validate_id_parity(sqlite_path: Path, lance_path: Path) -> None:
    """Prove the derived table references exactly the canonical ticket IDs."""

    with sqlite3.connect(sqlite_path) as connection:
        sqlite_ids = {
            row[0] for row in connection.execute("SELECT ticket_id FROM tickets")
        }
    table = lancedb.connect(lance_path).open_table(LANCEDB_TABLE)
    lance_ids = set(table.to_arrow().column("ticket_id").to_pylist())
    if sqlite_ids != lance_ids:
        raise RuntimeError("SQLite and LanceDB ticket IDs do not match")


def _existing_generation_matches() -> bool:
    """Return whether active artifacts still satisfy the complete build contract.

    This is the only no-op path in ingestion, so a matching manifest by itself
    is not enough. A deleted or partially copied store must require an explicit
    rebuild instead of being reported as ready.
    """

    manifest_path = ACTIVE_DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    contract_matches = all(
        (
            manifest.get("status") == "ready",
            manifest.get("manifest_version") == MANIFEST_VERSION,
            manifest.get("dataset", {}).get("id") == DATASET_ID,
            manifest.get("dataset", {}).get("config") == DATASET_CONFIG,
            manifest.get("dataset", {}).get("revision") == DATASET_REVISION,
            manifest.get("dataset", {}).get("split") == DATASET_SPLIT,
            manifest.get("dataset", {}).get("row_count") == EXPECTED_ROW_COUNT,
            manifest.get("embedding", {}).get("model") == OPENAI_EMBEDDING_MODEL,
            manifest.get("embedding", {}).get("distance") == "cosine",
            manifest.get("counts", {}).get("sqlite_tickets")
            == EXPECTED_ROW_COUNT,
            manifest.get("counts", {}).get("lance_vectors")
            == EXPECTED_ROW_COUNT,
            manifest.get("normalization_version") == NORMALIZATION_VERSION,
            manifest.get("search_document_version") == SEARCH_DOCUMENT_VERSION,
        )
    )
    if not contract_matches:
        return False

    sqlite_path = ACTIVE_DATA_DIR / "tickets.sqlite3"
    lance_path = ACTIVE_DATA_DIR / "tickets.lance"
    if not sqlite_path.is_file() or not lance_path.exists():
        return False
    try:
        with sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True) as connection:
            sqlite_count = int(
                connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            )
        table = lancedb.connect(lance_path).open_table(LANCEDB_TABLE)
        if sqlite_count != EXPECTED_ROW_COUNT or table.count_rows() != EXPECTED_ROW_COUNT:
            return False
        _validate_id_parity(sqlite_path, lance_path)
    except Exception as exc:
        # LanceDB's concrete corruption/open exceptions vary by release. This
        # check only decides whether to reuse; any failure safely means rebuild.
        LOGGER.warning(
            "active_generation_validation_failed error_class=%s", type(exc).__name__
        )
        return False
    return True


def _promote_staging_generation() -> None:
    """Replace the active generation while retaining a rollback until success."""

    previous = DATA_ROOT / ".previous"
    if previous.exists():
        shutil.rmtree(previous)
    if ACTIVE_DATA_DIR.exists():
        ACTIVE_DATA_DIR.rename(previous)
    try:
        STAGING_DATA_DIR.rename(ACTIVE_DATA_DIR)
    except Exception:
        if previous.exists() and not ACTIVE_DATA_DIR.exists():
            previous.rename(ACTIVE_DATA_DIR)
        raise
    if previous.exists():
        shutil.rmtree(previous)


def build(*, rebuild: bool = False) -> None:
    """Build or reuse one complete local artifact generation."""

    if ACTIVE_DATA_DIR.exists() and not rebuild:
        if _existing_generation_matches():
            LOGGER.info("Matching ready data already exists; nothing to rebuild")
            return
        raise RuntimeError(
            "Local data exists but does not match this build contract. "
            "Run `cheq-tickets-ingest --rebuild` to replace it."
        )

    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise RuntimeError(
            "OPENAI_API_KEY is required to build semantic search vectors"
        )

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if STAGING_DATA_DIR.exists():
        # This path is reserved for rebuildable partial artifacts from a previous
        # failed run; the active generation remains untouched.
        shutil.rmtree(STAGING_DATA_DIR)
    STAGING_DATA_DIR.mkdir()

    LOGGER.info("Loading pinned dataset revision %s", DATASET_REVISION)
    dataset = load_dataset(
        DATASET_ID,
        name=DATASET_CONFIG,
        revision=DATASET_REVISION,
        split=DATASET_SPLIT,
    )
    if tuple(dataset.column_names) != EXPECTED_COLUMNS:
        raise RuntimeError(
            f"Pinned dataset schema mismatch: expected {EXPECTED_COLUMNS!r}, "
            f"received {tuple(dataset.column_names)!r}"
        )
    if len(dataset) != EXPECTED_ROW_COUNT:
        raise RuntimeError(
            f"Pinned dataset row count mismatch: expected {EXPECTED_ROW_COUNT}, "
            f"received {len(dataset)}"
        )

    sqlite_path = STAGING_DATA_DIR / "tickets.sqlite3"
    connection = sqlite3.connect(sqlite_path)
    try:
        _create_sqlite_schema(connection)
        content_fingerprint, tag_count = _insert_canonical_rows(connection, dataset)
        ticket_count = connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    finally:
        connection.close()
    if ticket_count != EXPECTED_ROW_COUNT:
        raise RuntimeError("SQLite ticket count does not match the pinned dataset")

    client = OpenAI()
    lance_path = STAGING_DATA_DIR / "tickets.lance"
    lance_count, vector_dimension = _build_lance_table(dataset, lance_path, client)
    if lance_count != ticket_count:
        raise RuntimeError("LanceDB row count does not match SQLite ticket count")
    _validate_id_parity(sqlite_path, lance_path)

    manifest = {
        "status": "ready",
        "manifest_version": MANIFEST_VERSION,
        "package_version": __version__,
        "built_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "id": DATASET_ID,
            "config": DATASET_CONFIG,
            "revision": DATASET_REVISION,
            "split": DATASET_SPLIT,
            "license": DATASET_LICENSE,
            "row_count": ticket_count,
            "columns": [
                {"name": name, "type": str(dataset.features[name])}
                for name in EXPECTED_COLUMNS
            ],
            "source_files": [
                {"name": name, "start_row": start, "end_row_exclusive": end}
                for name, start, end in SOURCE_FILE_RANGES
            ],
        },
        "normalization_version": NORMALIZATION_VERSION,
        "search_document_version": SEARCH_DOCUMENT_VERSION,
        "content_fingerprint": content_fingerprint,
        "embedding": {
            "model": OPENAI_EMBEDDING_MODEL,
            "dimension": vector_dimension,
            "distance": "cosine",
        },
        "counts": {
            "sqlite_tickets": ticket_count,
            "sqlite_tags": tag_count,
            "lance_vectors": lance_count,
        },
    }
    (STAGING_DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _promote_staging_generation()
    LOGGER.info("Ready data promoted to %s", ACTIVE_DATA_DIR)


def main(argv: Iterable[str] | None = None) -> None:
    """CLI entry point for the one explicit optional rebuild flag."""

    parser = argparse.ArgumentParser(
        description="Build the pinned support-ticket SQLite and LanceDB data."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="replace an existing generation after a complete staged build",
    )
    arguments = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # The SDKs otherwise emit one HTTP line per embedding batch. Provider
    # failures still surface through exceptions; routine request noise does not
    # help explain the ingestion state.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    build(rebuild=arguments.rebuild)


if __name__ == "__main__":
    main()
