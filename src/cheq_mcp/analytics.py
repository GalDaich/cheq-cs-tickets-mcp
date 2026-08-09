"""Constrained, read-only analytics over the canonical ticket database.

This module is deliberately the entire SQL security boundary for the
``analyze_dataset`` MCP tool.  Callers provide one of five typed intents rather
than SQL.  Field names and operators are translated through hardcoded
allowlists, while every caller-supplied value is passed to SQLite as a bound
parameter.

``run_analytics`` accepts an existing SQLite connection because connection and
manifest lifecycle belong to the MCP server.  It still enables SQLite's
``query_only`` pragma defensively: an accidentally read/write connection must
not turn this read-only tool into a mutation path.
"""

from __future__ import annotations

import sqlite3
from typing import Annotated, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)


ScalarField: TypeAlias = Literal["ticket_type", "queue", "priority", "language"]
FilterField: TypeAlias = Literal[
    "ticket_type", "queue", "priority", "language", "tag"
]

# SQL identifiers cannot be bound parameters.  This closed mapping is therefore
# the only route from a public field name to an identifier placed in a query.
# Do not replace it with getattr(), string formatting of request data, or a
# caller-extensible registry.
_SCALAR_COLUMNS: dict[ScalarField, str] = {
    "ticket_type": "ticket_type",
    "queue": "queue",
    "priority": "priority",
    "language": "language",
}

MAX_FILTER_VALUE_LENGTH = 256
MAX_IN_VALUES = 10
MAX_FILTERS = 5
MAX_RESULT_LIMIT = 100
DEFAULT_DISTINCT_LIMIT = 25
DEFAULT_TAG_LIMIT = 10
MAX_GROUP_ROWS = 100
TICKET_DEFINITION = "one ticket equals one pinned source row"

_NO_RESULTS = "no_results"
_OK = "ok"


class _DataModel(BaseModel):
    """Shared strict configuration for public analytics data models.

    Strict validation avoids surprising coercions at the MCP boundary (for
    example, treating a numeric JSON value as a categorical string), and
    ``extra='forbid'`` keeps unsupported operators or fields visible to the
    caller instead of silently ignoring them.
    """

    model_config = ConfigDict(extra="forbid", strict=True)


class EqFilter(_DataModel):
    """Match one allowlisted field to one exact, case-sensitive value."""

    operator: Literal["eq"]
    field: FilterField
    value: str = Field(min_length=1, max_length=MAX_FILTER_VALUE_LENGTH)

    @field_validator("value")
    @classmethod
    def normalize_value(cls, value: str) -> str:
        """Trim transport whitespace while preserving exact source casing."""

        normalized = value.strip()
        if not normalized:
            raise ValueError("filter value must contain non-whitespace characters")
        return normalized


class InFilter(_DataModel):
    """Match one allowlisted field to any value in a short, non-empty list."""

    operator: Literal["in"]
    field: FilterField
    values: list[str] = Field(min_length=1, max_length=MAX_IN_VALUES)

    @field_validator("values")
    @classmethod
    def normalize_values(cls, values: list[str]) -> list[str]:
        """Canonicalize list values and reject ambiguous duplicates."""

        normalized: list[str] = []
        for value in values:
            if len(value) > MAX_FILTER_VALUE_LENGTH:
                raise ValueError(
                    f"filter values may contain at most {MAX_FILTER_VALUE_LENGTH} characters"
                )
            stripped = value.strip()
            if not stripped:
                raise ValueError(
                    "filter values must contain non-whitespace characters"
                )
            normalized.append(stripped)

        if len(set(normalized)) != len(normalized):
            raise ValueError("an 'in' filter cannot contain duplicate values")
        return normalized


AnalyticsFilter: TypeAlias = Annotated[
    EqFilter | InFilter, Field(discriminator="operator")
]


def _reject_duplicate_filter_fields(
    filters: list[AnalyticsFilter], *, label: str
) -> None:
    """Reject multiple predicates for one field instead of guessing precedence.

    A field appearing twice could mean intersection, union, or accidental host
    duplication.  Refusing it keeps requests explainable and prevents the tool
    from silently choosing semantics the user did not request.
    """

    seen: set[FilterField] = set()
    for filter_ in filters:
        if filter_.field in seen:
            raise ValueError(f"{label} contain more than one filter for {filter_.field!r}")
        seen.add(filter_.field)


class CountRequest(_DataModel):
    """Count canonical tickets that satisfy all supplied filters."""

    operation: Literal["count"]
    filters: list[AnalyticsFilter] = Field(default_factory=list, max_length=MAX_FILTERS)

    @model_validator(mode="after")
    def validate_filters(self) -> CountRequest:
        """Ensure every filtered dimension occurs at most once."""

        _reject_duplicate_filter_fields(self.filters, label="filters")
        return self


class GroupCountRequest(_DataModel):
    """Count tickets by one allowlisted scalar dimension."""

    operation: Literal["group_count"]
    group_by: ScalarField
    filters: list[AnalyticsFilter] = Field(default_factory=list, max_length=MAX_FILTERS)

    @model_validator(mode="after")
    def validate_filters(self) -> GroupCountRequest:
        """Reject duplicate predicates before grouping."""

        _reject_duplicate_filter_fields(self.filters, label="filters")
        return self


class PercentageRequest(_DataModel):
    """Measure one additional condition within a base-filter denominator."""

    operation: Literal["percentage"]
    base_filters: list[AnalyticsFilter] = Field(
        default_factory=list, max_length=MAX_FILTERS
    )
    condition: AnalyticsFilter

    @model_validator(mode="after")
    def validate_filters(self) -> PercentageRequest:
        """Keep denominator and numerator dimensions unambiguous."""

        _reject_duplicate_filter_fields(self.base_filters, label="base_filters")
        if any(filter_.field == self.condition.field for filter_ in self.base_filters):
            raise ValueError(
                "condition must use a field not already present in base_filters"
            )
        return self


class DistinctValuesRequest(_DataModel):
    """List counted values for one allowlisted scalar dimension."""

    operation: Literal["distinct_values"]
    field: ScalarField
    filters: list[AnalyticsFilter] = Field(default_factory=list, max_length=MAX_FILTERS)
    limit: int = Field(default=DEFAULT_DISTINCT_LIMIT, ge=1, le=MAX_RESULT_LIMIT)

    @model_validator(mode="after")
    def validate_filters(self) -> DistinctValuesRequest:
        """Reject duplicate filter fields before SQL compilation."""

        _reject_duplicate_filter_fields(self.filters, label="filters")
        return self


class TopTagsRequest(_DataModel):
    """List tags by the number of distinct matching tickets containing them."""

    operation: Literal["top_tags"]
    filters: list[AnalyticsFilter] = Field(default_factory=list, max_length=MAX_FILTERS)
    limit: int = Field(default=DEFAULT_TAG_LIMIT, ge=1, le=MAX_RESULT_LIMIT)

    @model_validator(mode="after")
    def validate_filters(self) -> TopTagsRequest:
        """Reject duplicate filter fields before SQL compilation."""

        _reject_duplicate_filter_fields(self.filters, label="filters")
        return self


AnalyticsRequest: TypeAlias = Annotated[
    CountRequest
    | GroupCountRequest
    | PercentageRequest
    | DistinctValuesRequest
    | TopTagsRequest,
    Field(discriminator="operation"),
]

_REQUEST_ADAPTER = TypeAdapter(AnalyticsRequest)


class AnalyticsRow(_DataModel):
    """One counted value returned by a grouped, distinct, or tag operation."""

    value: str | None
    ticket_count: int = Field(ge=0)


class AnalyticsResponse(_DataModel):
    """Machine-readable result shared by all constrained analytics operations.

    Fields that do not apply to an operation remain ``None`` or empty.  A stable
    common envelope makes MCP integration small while the explicit ``operation``
    discriminator tells clients how to interpret the populated result fields.
    """

    status: Literal["ok", "no_results", "not_ready"]
    operation: Literal[
        "count", "group_count", "percentage", "distinct_values", "top_tags"
    ]
    value: int | None = None
    rows: list[AnalyticsRow] = Field(default_factory=list)
    filters_applied: list[AnalyticsFilter] = Field(default_factory=list)
    numerator_condition: AnalyticsFilter | None = None
    matched_ticket_count: int = Field(ge=0)
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)
    percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    explanation: str | None = None
    message: str | None = None
    ticket_definition: str = TICKET_DEFINITION
    sorting: str | None = None
    limit: int | None = Field(default=None, ge=1)
    assumptions: list[str] = Field(default_factory=list)
    dataset_revision: str | None = Field(default=None, min_length=1)
    content_fingerprint: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def require_ready_provenance(self) -> AnalyticsResponse:
        """Require lineage for data-bearing outcomes, but not ``not_ready``.

        A server cannot truthfully provide a verified revision or fingerprint
        when its ready manifest is missing or invalid.  Allowing ``None`` only
        for that explicit failure status lets the MCP tool keep one output
        schema without inventing provenance placeholders.
        """

        if self.status != "not_ready" and (
            self.dataset_revision is None or self.content_fingerprint is None
        ):
            raise ValueError(
                "dataset_revision and content_fingerprint are required unless status is not_ready"
            )
        if self.status == "not_ready" and not self.message:
            raise ValueError("not_ready responses require an explanatory message")
        return self


def validate_analytics_request(data: object) -> AnalyticsRequest:
    """Validate untrusted decoded input as one analytics request variant.

    MCP servers whose framework annotation handling does not directly support an
    ``Annotated`` union can accept a JSON object and call this helper.  Pydantic
    then applies the same strict discriminators and validators used by direct
    model construction.
    """

    return _REQUEST_ADAPTER.validate_python(data)


def _filter_values(filter_: AnalyticsFilter) -> list[str]:
    """Return a canonical list of bound values for either filter operator."""

    if isinstance(filter_, EqFilter):
        return [filter_.value]
    return filter_.values


def _compile_filters(
    filters: list[AnalyticsFilter], *, ticket_alias: str = "t"
) -> tuple[str, list[str]]:
    """Compile validated filters to a SQL suffix and positional parameters.

    ``ticket_alias`` is internal-only and every call site passes a literal.  It
    is not part of the public interface.  User values never enter the SQL text;
    even injection-shaped strings are ordinary equality parameters.
    """

    clauses: list[str] = []
    parameters: list[str] = []

    for index, filter_ in enumerate(filters):
        values = _filter_values(filter_)
        placeholders = ", ".join("?" for _ in values)
        comparator = "= ?" if filter_.operator == "eq" else f"IN ({placeholders})"

        if filter_.field == "tag":
            # The alias suffix comes from our loop counter, never from request
            # data.  EXISTS avoids multiplying ticket rows when other tag rows
            # are present, so counts remain counts of canonical tickets.
            tag_alias = f"filter_tag_{index}"
            clauses.append(
                "EXISTS ("
                f"SELECT 1 FROM ticket_tags AS {tag_alias} "
                f"WHERE {tag_alias}.ticket_id = {ticket_alias}.ticket_id "
                f"AND {tag_alias}.tag {comparator}"
                ")"
            )
        else:
            column = _SCALAR_COLUMNS[filter_.field]
            clauses.append(f"{ticket_alias}.{column} {comparator}")

        parameters.extend(values)

    if not clauses:
        return "", parameters
    return " WHERE " + " AND ".join(clauses), parameters


def _count_tickets(
    connection: sqlite3.Connection, filters: list[AnalyticsFilter]
) -> int:
    """Return the exact number of canonical tickets matching all filters."""

    where_sql, parameters = _compile_filters(filters)
    row = connection.execute(
        "SELECT COUNT(*) AS ticket_count FROM tickets AS t" + where_sql,
        parameters,
    ).fetchone()
    # SQLite COUNT(*) always returns exactly one non-null row.
    return int(row[0])


def _common_response_fields(
    *,
    operation: str,
    filters: list[AnalyticsFilter],
    matched_ticket_count: int,
    dataset_revision: str,
    content_fingerprint: str,
) -> dict[str, object]:
    """Build the provenance and semantics repeated in every response."""

    return {
        "operation": operation,
        "filters_applied": filters,
        "matched_ticket_count": matched_ticket_count,
        "dataset_revision": dataset_revision,
        "content_fingerprint": content_fingerprint,
        "assumptions": [
            "Filters use exact, case-sensitive matches against normalized stored values.",
            (
                "Missing scalar values cannot be selected by filters; grouped and "
                "distinct results represent them as null."
            ),
        ],
    }


def run_analytics(
    connection: sqlite3.Connection,
    request: AnalyticsRequest,
    *,
    dataset_revision: str,
    content_fingerprint: str,
) -> AnalyticsResponse:
    """Execute one validated analytics intent using read-only SQLite queries.

    Args:
        connection: Open connection to the canonical SQLite database.  The
            server should open it with URI ``mode=ro``; this function also turns
            on ``query_only`` as a second, local safety layer.
        request: A validated discriminated analytics request.
        dataset_revision: Full pinned source revision from the ready manifest.
        content_fingerprint: Aggregate content fingerprint from that manifest.

    Returns:
        A structured response with exact result values and dataset lineage.

    Raises:
        sqlite3.Error: If the canonical database is missing or corrupt.  The MCP
            server owns artifact readiness/error translation; returning
            ``no_results`` for storage failure would be dishonest.
    """

    if not dataset_revision.strip():
        raise ValueError("dataset_revision must be non-empty")
    if not content_fingerprint.strip():
        raise ValueError("content_fingerprint must be non-empty")

    # ``query_only`` is connection-scoped and rejects INSERT/UPDATE/DELETE/DDL.
    # It does not weaken a URI ``mode=ro`` connection and is intentionally set
    # before even the first SELECT.
    connection.execute("PRAGMA query_only = ON")

    if isinstance(request, CountRequest):
        count = _count_tickets(connection, request.filters)
        return AnalyticsResponse(
            status=_OK if count else _NO_RESULTS,
            value=count,
            **_common_response_fields(
                operation=request.operation,
                filters=request.filters,
                matched_ticket_count=count,
                dataset_revision=dataset_revision,
                content_fingerprint=content_fingerprint,
            ),
        )

    if isinstance(request, PercentageRequest):
        denominator = _count_tickets(connection, request.base_filters)
        common = _common_response_fields(
            operation=request.operation,
            filters=request.base_filters,
            matched_ticket_count=denominator,
            dataset_revision=dataset_revision,
            content_fingerprint=content_fingerprint,
        )
        if denominator == 0:
            return AnalyticsResponse(
                status=_NO_RESULTS,
                numerator=0,
                denominator=0,
                percentage=None,
                numerator_condition=request.condition,
                explanation=(
                    "Percentage is undefined because the base filters match zero "
                    "tickets; no percentage value is reported."
                ),
                **common,
            )

        numerator = _count_tickets(
            connection, [*request.base_filters, request.condition]
        )
        return AnalyticsResponse(
            status=_OK,
            numerator=numerator,
            denominator=denominator,
            percentage=(numerator / denominator) * 100.0,
            numerator_condition=request.condition,
            explanation="Percentage equals numerator divided by denominator times 100.",
            **common,
        )

    matched_ticket_count = _count_tickets(connection, request.filters)
    common = _common_response_fields(
        operation=request.operation,
        filters=request.filters,
        matched_ticket_count=matched_ticket_count,
        dataset_revision=dataset_revision,
        content_fingerprint=content_fingerprint,
    )

    if isinstance(request, GroupCountRequest):
        column = _SCALAR_COLUMNS[request.group_by]
        where_sql, parameters = _compile_filters(request.filters)
        rows = connection.execute(
            f"SELECT t.{column} AS value, COUNT(*) AS ticket_count "
            "FROM tickets AS t"
            + where_sql
            + f" GROUP BY t.{column}"
            + " ORDER BY ticket_count DESC, value ASC LIMIT ?",
            [*parameters, MAX_GROUP_ROWS],
        ).fetchall()
        result_rows = [
            AnalyticsRow(value=row[0], ticket_count=int(row[1])) for row in rows
        ]
        return AnalyticsResponse(
            status=_OK if result_rows else _NO_RESULTS,
            rows=result_rows,
            sorting="ticket_count descending, then value ascending",
            limit=MAX_GROUP_ROWS,
            **common,
        )

    if isinstance(request, DistinctValuesRequest):
        column = _SCALAR_COLUMNS[request.field]
        where_sql, parameters = _compile_filters(request.filters)
        rows = connection.execute(
            f"SELECT t.{column} AS value, COUNT(*) AS ticket_count "
            "FROM tickets AS t"
            + where_sql
            + f" GROUP BY t.{column}"
            + " ORDER BY ticket_count DESC, value ASC LIMIT ?",
            [*parameters, request.limit],
        ).fetchall()
        result_rows = [
            AnalyticsRow(value=row[0], ticket_count=int(row[1])) for row in rows
        ]
        return AnalyticsResponse(
            status=_OK if result_rows else _NO_RESULTS,
            rows=result_rows,
            sorting="ticket_count descending, then value ascending",
            limit=request.limit,
            **common,
        )

    # The discriminated request union makes TopTagsRequest the only remaining
    # variant.  Keeping this as a direct branch avoids a generic operation/query
    # registry whose flexibility would make the security boundary harder to
    # audit.
    where_sql, parameters = _compile_filters(request.filters)
    rows = connection.execute(
        "SELECT tt.tag AS value, COUNT(DISTINCT tt.ticket_id) AS ticket_count "
        "FROM ticket_tags AS tt "
        "JOIN tickets AS t ON t.ticket_id = tt.ticket_id"
        + where_sql
        + " GROUP BY tt.tag"
        + " ORDER BY ticket_count DESC, value ASC LIMIT ?",
        [*parameters, request.limit],
    ).fetchall()
    result_rows = [
        AnalyticsRow(value=row[0], ticket_count=int(row[1])) for row in rows
    ]
    return AnalyticsResponse(
        status=_OK if result_rows else _NO_RESULTS,
        rows=result_rows,
        sorting="distinct ticket_count descending, then tag value ascending",
        limit=request.limit,
        **common,
    )


__all__ = [
    "AnalyticsFilter",
    "AnalyticsRequest",
    "AnalyticsResponse",
    "AnalyticsRow",
    "CountRequest",
    "DistinctValuesRequest",
    "EqFilter",
    "GroupCountRequest",
    "InFilter",
    "PercentageRequest",
    "TopTagsRequest",
    "run_analytics",
    "validate_analytics_request",
]
