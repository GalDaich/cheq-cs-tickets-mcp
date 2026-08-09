"""Fixed dataset, embedding, and local artifact contract.

Changing the evidence set, model, or data location is an implementation change,
not an ambient environment toggle. The OpenAI API key is the only runtime
environment variable.
"""

from __future__ import annotations

from pathlib import Path


# ``config.py`` lives at ``<repo>/src/cheq_mcp/config.py``. Resolving from the
# source file keeps commands stable even when an MCP host starts in another cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ID = "Tobi-Bueck/customer-support-tickets"
DATASET_REVISION = "ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb"
DATASET_SPLIT = "train"
DATASET_CONFIG = "default"
DATASET_LICENSE = "cc-by-nc-4.0"
EXPECTED_ROW_COUNT = 61_765
EXPECTED_COLUMNS = (
    "subject",
    "body",
    "answer",
    "type",
    "queue",
    "priority",
    "language",
    "version",
    "tag_1",
    "tag_2",
    "tag_3",
    "tag_4",
    "tag_5",
    "tag_6",
    "tag_7",
    "tag_8",
)

# Hugging Face's automatic CSV builder concatenates these pinned files in this
# order. Keeping the boundaries lets a local ticket point back to a concrete
# source file and file-local row, not merely an opaque combined-split position.
SOURCE_FILE_RANGES = (
    ("aa_dataset-tickets-multi-lang-5-2-50-version.csv", 0, 28_587),
    ("dataset-tickets-german_normalized_50_5_2.csv", 28_587, 41_765),
    ("dataset-tickets-multi-lang-4-20k.csv", 41_765, 61_765),
)

OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"
DATA_ROOT = (PROJECT_ROOT / "data").resolve()

# Ingestion builds a complete sibling directory first and promotes it only after
# parity checks. Runtime readers therefore see either the previous good
# generation or the new good generation, never deliberate partial artifacts.
ACTIVE_DATA_DIR = DATA_ROOT / "current"
STAGING_DATA_DIR = DATA_ROOT / ".building"
SQLITE_PATH = ACTIVE_DATA_DIR / "tickets.sqlite3"
LANCEDB_PATH = ACTIVE_DATA_DIR / "tickets.lance"
MANIFEST_PATH = ACTIVE_DATA_DIR / "manifest.json"
LANCEDB_TABLE = "ticket_vectors"

MANIFEST_VERSION = 1
NORMALIZATION_VERSION = 1
SEARCH_DOCUMENT_VERSION = 1


__all__ = [
    "ACTIVE_DATA_DIR",
    "DATASET_ID",
    "DATASET_CONFIG",
    "DATASET_LICENSE",
    "DATASET_REVISION",
    "DATASET_SPLIT",
    "DATA_ROOT",
    "EXPECTED_COLUMNS",
    "EXPECTED_ROW_COUNT",
    "LANCEDB_PATH",
    "LANCEDB_TABLE",
    "MANIFEST_PATH",
    "MANIFEST_VERSION",
    "NORMALIZATION_VERSION",
    "OPENAI_EMBEDDING_MODEL",
    "PROJECT_ROOT",
    "SEARCH_DOCUMENT_VERSION",
    "SOURCE_FILE_RANGES",
    "SQLITE_PATH",
    "STAGING_DATA_DIR",
]
