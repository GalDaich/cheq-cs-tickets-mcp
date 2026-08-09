# Support Ticket MCP Server

A local, read-only MCP server for searching and analyzing 61,765 synthetic
customer support tickets.

`Question -> MCP tool -> SQLite or LanceDB -> result with ticket IDs`

## Design

The setup command downloads one pinned version of the Hugging Face dataset. It
cleans the fields, gives each row a stable ticket ID, and stores the full tickets
in SQLite. It also creates one OpenAI embedding per ticket and stores the vectors
in LanceDB. A manifest records the dataset revision, model, and row counts so the
server can reject missing or mismatched files.

The server provides three tools:

- `search_tickets` finds tickets with similar meaning and supports exact filters.
- `analyze_dataset` answers count, percentage, grouping, and top-tag questions.
- `get_ticket` returns one full ticket and its source details.

Codex or Claude Code decides which tool to call and writes the final response.
The server only returns search results or calculated values.

## Why

The dataset supports two different kinds of questions. Questions such as "find
tickets about VPN failures" need semantic search, while questions such as "how
many high-priority tickets are German?" need exact database queries. LanceDB
handles the first case and SQLite handles the second.

SQLite remains the main copy of the data. LanceDB is only a search index and can
be rebuilt. I used one vector per ticket because the records are short enough
that chunking would add work without a clear benefit.

I did not add raw SQL access, another answer-writing model, an agent workflow, a
web API, or cloud infrastructure. They are not needed for this assignment and
would make the result harder to check.

## Production

With real customer data, I would add authentication, tenant and role checks,
encryption, audit logs, retention rules, and PII handling. Ingestion would run as
an incremental scheduled job instead of a manual full rebuild. The database and
vector index would move to managed services with backups and rollback support.

I would also track search quality, latency, API cost, and failures. Retrieval
tests would use reviewed examples from real support teams before setting any
confidence threshold or changing the search approach.

## Risks

- **The source has duplicate rows.** Exact analysis counts every source row,
  while search removes repeated copies from its top results.
- **Embedding calls can fail or add cost.** Completed builds are reused, and
  provider failures are shown as errors instead of empty results.
- **Tickets may contain sensitive text or instructions.** Treat ticket content
  as untrusted data and add access, redaction, and retention controls in
  production.
- **The host model can overstate a result.** Answers should cite ticket IDs and
  keep semantic search results separate from exact counts.

## Business Impact

Support and product teams could use this server to find repeated complaints even
when customers use different wording, measure how often an issue appears, and
open the original tickets behind the result. At CHEQ, that could help teams spot
recurring product, automation, or security-related issues earlier and give them
clear examples to review. The synthetic dataset demonstrates the workflow; it
does not prove production impact.
