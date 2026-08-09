"""Focused deterministic contracts for ingestion, analytics, and MCP runtime.

The suite uses four in-memory source rows and temporary local artifacts.  It
does not download the Hugging Face dataset, call OpenAI, or create a real
LanceDB index.  Third-party libraries are exercised only at the narrow public
registration boundary; their own behavior is outside this project's tests.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.client import Client

from cheq_mcp import analytics, ingest, server
from cheq_mcp.analytics import (
    CountRequest,
    DistinctValuesRequest,
    EqFilter,
    GroupCountRequest,
    InFilter,
    PercentageRequest,
    TopTagsRequest,
    run_analytics,
)


REVISION = "test-revision"


def _raw_ticket(
    *,
    subject: str | None,
    body: str | None,
    answer: str | None,
    ticket_type: str | None,
    queue: str,
    priority: str,
    language: str,
    version: int | None,
    tags: list[str | None],
) -> dict[str, Any]:
    """Build one source-shaped row, including all eight pinned tag columns."""

    row: dict[str, Any] = {
        "subject": subject,
        "body": body,
        "answer": answer,
        "type": ticket_type,
        "queue": queue,
        "priority": priority,
        "language": language,
        "version": version,
    }
    for position in range(1, 9):
        row[f"tag_{position}"] = (
            tags[position - 1] if position <= len(tags) else None
        )
    return row


@pytest.fixture
def source_rows() -> list[dict[str, Any]]:
    """Return a tiny bilingual dataset with nulls, tags, and one search duplicate."""

    first = _raw_ticket(
        subject="  Cafe\u0301 access  ",
        body="  First line\r\n\r\nSecond line  ",
        answer=None,
        ticket_type=" Incident   Report ",
        queue=" Billing ",
        priority=" HIGH ",
        language=" EN ",
        version=None,
        tags=[" billing ", "billing", " urgent  ", None],
    )
    second = _raw_ticket(
        subject="Verdächtige Anmeldung",
        body="Unbekannter Zugriff",
        answer="Passwort zurücksetzen",
        ticket_type="Request",
        queue="Security",
        priority="high",
        language="DE",
        version=1,
        tags=["security", "urgent"],
    )
    third = _raw_ticket(
        subject="Refund status",
        body="Where is my refund?",
        answer="It is processing.",
        ticket_type="Question",
        queue="Billing",
        priority="low",
        language="EN",
        version=1,
        tags=["billing"],
    )
    # Dataset version contributes to canonical identity but intentionally not to
    # the embedded search document.  These remain two analytics rows while one
    # is suppressed from qualitative search results.
    fourth = dict(third)
    fourth["version"] = 2
    return [first, second, third, fourth]


def _write_manifest(path: Path, *, ticket_count: int, fingerprint: str) -> None:
    """Write the complete pinned manifest contract consumed by the runtime."""

    manifest = {
        "status": "ready",
        "manifest_version": server.MANIFEST_VERSION,
        "dataset": {
            "id": server.DATASET_ID,
            "config": server.DATASET_CONFIG,
            "revision": server.DATASET_REVISION,
            "split": server.DATASET_SPLIT,
            "row_count": ticket_count,
        },
        "normalization_version": server.NORMALIZATION_VERSION,
        "search_document_version": server.SEARCH_DOCUMENT_VERSION,
        "content_fingerprint": fingerprint,
        "embedding": {
            "model": server.OPENAI_EMBEDDING_MODEL,
            "dimension": 3,
            "distance": "cosine",
        },
        "counts": {
            "sqlite_tickets": ticket_count,
            "lance_vectors": ticket_count,
        },
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_rows: list[dict[str, Any]],
) -> SimpleNamespace:
    """Build canonical SQLite plus a ready manifest under ``tmp_path``."""

    # Keep the fixture tiny while exercising the same exact-contract checks as
    # production. Only the resolved module constants are patched; no ambient
    # environment or user paths are involved.
    monkeypatch.setattr(server, "DATASET_ID", "synthetic/test-tickets")
    monkeypatch.setattr(server, "DATASET_CONFIG", "default")
    monkeypatch.setattr(server, "DATASET_REVISION", REVISION)
    monkeypatch.setattr(server, "DATASET_SPLIT", "train")
    monkeypatch.setattr(server, "EXPECTED_ROW_COUNT", len(source_rows))

    sqlite_path = tmp_path / "tickets.sqlite3"
    connection = sqlite3.connect(sqlite_path)
    try:
        ingest._create_sqlite_schema(connection)
        fingerprint, tag_count = ingest._insert_canonical_rows(
            connection, source_rows
        )
    finally:
        connection.close()

    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path, ticket_count=len(source_rows), fingerprint=fingerprint
    )
    lance_path = tmp_path / "tickets.lance"
    lance_path.mkdir()

    # server.py imports these constants directly, so patch its resolved seams
    # rather than ambient environment variables or the source config module.
    monkeypatch.setattr(server, "SQLITE_PATH", sqlite_path)
    monkeypatch.setattr(server, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(server, "LANCEDB_PATH", lance_path)

    normalized = [
        ingest.normalize_row(row, source_row)
        for source_row, row in enumerate(source_rows)
    ]
    return SimpleNamespace(
        sqlite_path=sqlite_path,
        manifest_path=manifest_path,
        lance_path=lance_path,
        fingerprint=fingerprint,
        tag_count=tag_count,
        tickets=normalized,
    )


def _analytics_connection(artifacts: SimpleNamespace) -> sqlite3.Connection:
    """Open a row-aware connection for direct analytics and hydration tests."""

    connection = sqlite3.connect(artifacts.sqlite_path)
    connection.row_factory = sqlite3.Row
    return connection


def test_normalization_ids_nulls_lineage_and_tag_deduplication(
    source_rows: list[dict[str, Any]],
) -> None:
    """Normalization preserves source meaning while producing stable lineage."""

    normalized = ingest.normalize_row(source_rows[0], 0)
    repeated = ingest.normalize_row(source_rows[0], 0)

    assert normalized == repeated
    assert normalized["subject"] == "Café access"
    assert normalized["body"] == "First line\n\nSecond line"
    assert normalized["answer"] is None
    assert normalized["ticket_type"] == "Incident Report"
    assert normalized["priority"] == "high"
    assert normalized["language"] == "en"
    assert normalized["dataset_version"] is None
    assert normalized["tags"] == ["billing", "urgent"]
    assert re.fullmatch(r"TKT-000000-[0-9a-f]{8}", normalized["ticket_id"])
    assert len(normalized["content_hash"]) == 64
    assert normalized["source_file"] == ingest.SOURCE_FILE_RANGES[0][0]
    assert normalized["source_file_row"] == 0


def test_combined_rows_map_to_pinned_source_file_boundaries() -> None:
    """Every combined row resolves to its exact CSV and file-local row."""

    first, second, third = ingest.SOURCE_FILE_RANGES
    assert ingest.source_location(first[1]) == (first[0], 0)
    assert ingest.source_location(first[2] - 1) == (
        first[0],
        first[2] - first[1] - 1,
    )
    assert ingest.source_location(second[1]) == (second[0], 0)
    assert ingest.source_location(third[1]) == (third[0], 0)
    with pytest.raises(ValueError, match="outside pinned file ranges"):
        ingest.source_location(-1)
    with pytest.raises(ValueError, match="outside pinned file ranges"):
        ingest.source_location(third[2])


def test_all_five_analytics_operations_return_exact_results(
    artifacts: SimpleNamespace,
) -> None:
    """The constrained intents reproduce direct facts from the four-row fixture."""

    with _analytics_connection(artifacts) as connection:
        counted = run_analytics(
            connection,
            CountRequest(
                operation="count",
                filters=[
                    InFilter(
                        operator="in",
                        field="queue",
                        values=["Billing", "Security"],
                    )
                ],
            ),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )
        grouped = run_analytics(
            connection,
            GroupCountRequest(operation="group_count", group_by="language"),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )
        percentage = run_analytics(
            connection,
            PercentageRequest(
                operation="percentage",
                base_filters=[
                    EqFilter(operator="eq", field="queue", value="Billing")
                ],
                condition=EqFilter(
                    operator="eq", field="priority", value="high"
                ),
            ),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )
        distinct = run_analytics(
            connection,
            DistinctValuesRequest(
                operation="distinct_values", field="priority", limit=10
            ),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )
        tags = run_analytics(
            connection,
            TopTagsRequest(operation="top_tags", limit=10),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )
        tagged = run_analytics(
            connection,
            CountRequest(
                operation="count",
                filters=[EqFilter(operator="eq", field="tag", value="billing")],
            ),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )

    assert counted.status == "ok"
    assert counted.value == 4
    assert counted.ticket_definition == "one ticket equals one pinned source row"
    assert [(row.value, row.ticket_count) for row in grouped.rows] == [
        ("en", 3),
        ("de", 1),
    ]
    assert percentage.denominator == 3
    assert percentage.numerator == 1
    assert percentage.percentage == pytest.approx(100 / 3)
    assert [(row.value, row.ticket_count) for row in distinct.rows] == [
        ("high", 2),
        ("low", 2),
    ]
    assert [(row.value, row.ticket_count) for row in tags.rows] == [
        ("billing", 3),
        ("urgent", 2),
        ("security", 1),
    ]
    assert tagged.value == 3


def test_percentage_with_zero_denominator_is_explicitly_undefined(
    artifacts: SimpleNamespace,
) -> None:
    """An empty base set is not misreported as a measured zero percent."""

    request = PercentageRequest(
        operation="percentage",
        base_filters=[EqFilter(operator="eq", field="queue", value="Absent")],
        condition=EqFilter(operator="eq", field="priority", value="high"),
    )
    with _analytics_connection(artifacts) as connection:
        result = run_analytics(
            connection,
            request,
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )

    assert result.status == "no_results"
    assert result.denominator == 0
    assert result.numerator == 0
    assert result.percentage is None
    assert "undefined" in (result.explanation or "")


@pytest.mark.parametrize(
    "request_data",
    [
        {"operation": "count", "filters": [{"operator": "eq", "field": "body", "value": "x"}]},
        {"operation": "count", "filters": [{"operator": "contains", "field": "queue", "value": "Bill"}]},
        {"operation": "count", "filters": [{"operator": "in", "field": "queue", "values": []}]},
        {"operation": "distinct_values", "field": "queue", "limit": 101},
    ],
    ids=["unsupported-field", "unsupported-operator", "empty-in", "limit-too-large"],
)
def test_invalid_analytics_contracts_are_rejected(
    request_data: dict[str, Any],
) -> None:
    """The public analytics boundary refuses unsupported or unbounded intents."""

    with pytest.raises(ValueError):
        analytics.validate_analytics_request(request_data)


def test_injection_shaped_filter_is_bound_data_and_connection_becomes_read_only(
    artifacts: SimpleNamespace,
) -> None:
    """Host-controlled text cannot become SQL syntax or enable a later write."""

    shaped_value = "Billing' OR 1=1 --"
    filter_ = EqFilter(operator="eq", field="queue", value=shaped_value)
    sql, parameters = analytics._compile_filters([filter_])
    assert shaped_value not in sql
    assert "?" in sql
    assert parameters == [shaped_value]
    assert server._lance_filter_predicate({"queue": [shaped_value]}) == (
        "queue IN ('Billing'' OR 1=1 --')"
    )

    connection = _analytics_connection(artifacts)
    try:
        result = run_analytics(
            connection,
            CountRequest(operation="count", filters=[filter_]),
            dataset_revision=REVISION,
            content_fingerprint=artifacts.fingerprint,
        )
        assert result.status == "no_results"
        assert result.value == 0
        assert connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 4
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM tickets")
    finally:
        connection.close()


def test_manifest_count_mismatch_surfaces_not_ready_for_exact_tools(
    artifacts: SimpleNamespace,
) -> None:
    """A stale manifest never turns an artifact mismatch into empty data."""

    _write_manifest(
        artifacts.manifest_path,
        ticket_count=5,
        fingerprint=artifacts.fingerprint,
    )

    lookup = server.get_ticket(artifacts.tickets[0]["ticket_id"])
    analysis = server.analyze_dataset(CountRequest(operation="count"))
    assert lookup.status == "not_ready"
    assert analysis.status == "not_ready"
    assert "does not match" in (lookup.message or "")
    assert "Rebuild local artifacts" in (analysis.message or "")


def test_invalid_manifest_status_surfaces_not_ready(
    artifacts: SimpleNamespace,
) -> None:
    """A partial generation cannot satisfy the ready-manifest discriminator."""

    manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "building"
    artifacts.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = server.get_ticket(artifacts.tickets[0]["ticket_id"])
    assert result.status == "not_ready"
    assert "manifest is unreadable or invalid" in (result.message or "")


def test_stale_manifest_contract_surfaces_not_ready(
    artifacts: SimpleNamespace,
) -> None:
    """A ready flag cannot authorize a stale normalization contract."""

    manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))
    manifest["normalization_version"] += 1
    artifacts.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = server.get_ticket(artifacts.tickets[0]["ticket_id"])
    assert result.status == "not_ready"
    assert "pinned runtime contract" in (result.message or "")
    assert "--rebuild" in (result.message or "")


def test_get_ticket_found_and_not_found_preserve_nullable_lineage(
    artifacts: SimpleNamespace,
) -> None:
    """Exact lookup returns full normalized data and honest valid-ID absence."""

    found = server.get_ticket(artifacts.tickets[0]["ticket_id"])
    absent = server.get_ticket("TKT-999999-deadbeef")

    assert found.status == "ok"
    assert found.ticket is not None
    assert found.ticket.dataset_version is None
    assert found.ticket.answer is None
    assert found.ticket.tags == ["billing", "urgent"]
    assert found.ticket.source_file == ingest.SOURCE_FILE_RANGES[0][0]
    assert found.provenance is not None
    assert found.provenance.dataset_revision == REVISION
    assert absent.status == "not_found"
    assert absent.ticket is None
    assert absent.provenance is not None


def test_zero_candidate_search_skips_lance_and_embedding(
    artifacts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact filter emptiness short-circuits before vector or provider work."""

    calls = {"lance": 0, "embedding": 0}

    def unexpected_lance_open(manifest: object) -> object:
        calls["lance"] += 1
        raise AssertionError("LanceDB must not open for zero candidates")

    async def unexpected_embedding(query: str, model: str) -> tuple[None, str]:
        calls["embedding"] += 1
        raise AssertionError("OpenAI must not be called for zero candidates")

    monkeypatch.setattr(server, "_open_lance_table", unexpected_lance_open)
    monkeypatch.setattr(server, "_embed_query", unexpected_embedding)

    result = asyncio.run(
        server.search_tickets("refund", queue="No such queue", top_k=3)
    )
    assert result.status == "no_results"
    assert result.candidate_count == 0
    assert calls == {"lance": 0, "embedding": 0}


def test_provider_failure_is_visible_and_search_does_not_run(
    artifacts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Embedding failure is distinct from a semantic search with no matches."""

    sentinel_table = object()
    search_called = False

    monkeypatch.setattr(server, "_open_lance_table", lambda manifest: sentinel_table)

    async def failed_embedding(query: str, model: str) -> tuple[None, str]:
        return None, "timeout"

    def unexpected_search(*args: object, **kwargs: object) -> list[dict[str, Any]]:
        nonlocal search_called
        search_called = True
        raise AssertionError("vector search must not run without an embedding")

    monkeypatch.setattr(server, "_embed_query", failed_embedding)
    monkeypatch.setattr(server, "_search_lance", unexpected_search)

    result = asyncio.run(server.search_tickets("refund", queue="Billing"))
    assert result.status == "embedding_unavailable"
    assert result.candidate_count == 3
    assert "timeout" in (result.message or "")
    assert result.matches == []
    assert search_called is False


def test_embedding_model_mismatch_blocks_only_semantic_search(
    artifacts: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale vector contract cannot disable independent exact evidence paths."""

    monkeypatch.setattr(server, "OPENAI_EMBEDDING_MODEL", "different-model")

    search = asyncio.run(server.search_tickets("refund"))
    analysis = server.analyze_dataset(CountRequest(operation="count"))
    lookup = server.get_ticket(artifacts.tickets[0]["ticket_id"])

    assert search.status == "not_ready"
    assert "embedding model" in (search.message or "")
    assert analysis.status == "ok"
    assert lookup.status == "ok"


def test_rank_hydration_preserves_vector_order_and_suppresses_search_duplicates(
    artifacts: SimpleNamespace,
) -> None:
    """SQLite hydration cannot reorder vector rank or repeat identical documents."""

    vector_rows = [
        {"ticket_id": artifacts.tickets[1]["ticket_id"], "_distance": 0.05},
        {"ticket_id": artifacts.tickets[0]["ticket_id"], "_distance": 0.10},
        {"ticket_id": artifacts.tickets[2]["ticket_id"], "_distance": 0.20},
        {"ticket_id": artifacts.tickets[3]["ticket_id"], "_distance": 0.25},
    ]
    with _analytics_connection(artifacts) as connection:
        matches, suppressed = server._fetch_ranked_matches(
            connection, vector_rows, limit=4
        )

    assert [match.ticket_id for match in matches] == [
        artifacts.tickets[1]["ticket_id"],
        artifacts.tickets[0]["ticket_id"],
        artifacts.tickets[2]["ticket_id"],
    ]
    assert [match.rank for match in matches] == [1, 2, 3]
    assert [match.distance for match in matches] == [0.05, 0.10, 0.20]
    assert suppressed == 1
    assert artifacts.tickets[2]["search_hash"] == artifacts.tickets[3]["search_hash"]


def test_mcp_exposes_exactly_the_three_planned_read_only_tools() -> None:
    """The protocol surface cannot silently expand beyond the assignment."""

    tools = asyncio.run(server.mcp.list_tools())
    assert [tool.name for tool in tools] == [
        "search_tickets",
        "analyze_dataset",
        "get_ticket",
    ]
    assert all(tool.annotations is not None for tool in tools)
    assert all(tool.annotations.read_only_hint is True for tool in tools)


def test_mcp_client_round_trip_returns_structured_lookup(
    artifacts: SimpleNamespace,
) -> None:
    """The SDK boundary decodes input and validates structured tool output."""

    async def call_lookup() -> dict[str, Any]:
        async with Client(server.mcp) as client:
            result = await client.call_tool(
                "get_ticket", {"ticket_id": artifacts.tickets[0]["ticket_id"]}
            )
        assert result.structured_content is not None
        return result.structured_content

    structured = asyncio.run(call_lookup())
    assert structured["status"] == "ok"
    assert structured["ticket"]["ticket_id"] == artifacts.tickets[0]["ticket_id"]
