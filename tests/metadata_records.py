"""OpenAlex metadata records for tests, shaped like the records the fetch stores."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

FETCHED = "2026-11-13"


def metadata_record(
    work: int,
    *,
    source_type: str | None = "journal",
    indexed_in: Sequence[str] = ("crossref",),
    issn_l: str | None = None,
    publisher: str | None = None,
    is_open_access: bool | None = None,
    topic_score: float | None = None,
) -> dict[str, Any]:
    """A found work's record: its primary source's type and the indexes that list it.

    The source's ISSN-L and publisher, the open-access flag and the primary topic's score are
    added when given.
    """
    source: dict[str, Any] = {"display_name": "A source", "type": source_type}
    if issn_l is not None:
        source["issn_l"] = issn_l
    if publisher is not None:
        source["host_organization_name"] = publisher
    location: dict[str, Any] = {"source": source}
    if is_open_access is not None:
        location["is_oa"] = is_open_access
    record = {
        "id": f"https://openalex.org/W{work}",
        "fetched": FETCHED,
        "doi": None,
        "primary_location": location if source_type else None,
        "indexed_in": list(indexed_in),
        "is_paratext": False,
        "is_retracted": False,
    }
    if topic_score is not None:
        record["primary_topic"] = {"score": topic_score}
    return record


def missing_record(work: int) -> dict[str, Any]:
    """The record of a work OpenAlex no longer returns."""
    return {"id": f"https://openalex.org/W{work}", "fetched": FETCHED, "missing": True}


def linked_metadata_record(work: int, *, doi: bool = True, pmid: bool = False) -> dict[str, Any]:
    """A found work's record with a DOI, a PubMed id, both or neither, as the lookups read them."""
    record = metadata_record(work)
    record["doi"] = f"https://doi.org/10.1000/Work.{work}" if doi else None
    record["ids"] = {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{900 + work}"} if pmid else {}
    return record


def read_records(records: Sequence[Mapping[str, Any]], schema: pl.Schema) -> pl.DataFrame:
    """Records as the staging build reads them: JSON Lines through Polars with the given fields."""
    lines = "".join(json.dumps(record) + "\n" for record in records)
    return pl.read_ndjson(io.BytesIO(lines.encode("utf-8")), schema=schema)
