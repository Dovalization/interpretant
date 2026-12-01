"""Which other sources hold an abstract where OpenAlex has none (docs/corpus_audit.md).

The corpus audit found that OpenAlex holds an abstract for very few works of some large
publishers. This probe samples works that OpenAlex lists with no abstract, in four fields and four
decades, from three large publishers and from all publishers together, and asks four open sources
for each one's abstract by its DOI: Crossref, PubMed, Europe PMC and Semantic Scholar. It reports
the share with an abstract by source, publisher, decade and field.

Counts only: no abstract's text is kept or written. An abstract counts when its text holds at
least ``MIN_CHARACTERS`` characters. Run on the runner from the repository root:
``python scripts/evidence/abstract_sources_probe.py --out FILE``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from Bio import Entrez
from habanero import Crossref

from interpretant.corpus.crossref import parse_jats_text
from interpretant.corpus.openalex import OpenAlexClient, OpenAlexSettings, works_filter
from interpretant.corpus.pubmed import configure_entrez
from interpretant.pipelines.fetch_coverage_counts import PUBLISHER_GROUP
from interpretant.pipelines.fetch_linked_sources import TOOL_NAME, LinkedSourcesSettings

SEED = 20261415
FIELDS = ("ai", "psychology", "sociology", "philosophy")
DECADES = (1980, 2000, 2010, 2020)
PUBLISHERS = ("Elsevier BV", "Springer Nature", "Springer Science+Business Media")
ANY_PUBLISHER = "any publisher"
WORKS_PER_STRATUM = 10
# A text under this length is a stub (a title, a line of metadata), not an abstract
MIN_CHARACTERS = 200
SOURCES = ("crossref", "pubmed", "europe_pmc", "semantic_scholar")
_SELECT = "id,doi,ids,publication_year"
_EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/batch"
_SEMANTIC_SCHOLAR_BATCH = 400
_HEADERS = {"User-Agent": "abstract-sources-probe"}
_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ProbedWork:
    """One sampled work: where it was sampled, its DOI, and the sources holding an abstract.

    ``found`` maps a source to whether it holds an abstract; a source that could not be asked
    (no DOI, or a failed request) is missing from it.
    """

    field: str
    decade: int
    publisher: str
    doi: str | None
    pmid: str | None
    found: dict[str, bool]


def is_abstract(text: str | None) -> bool:
    """Whether a source's text is long enough to be an abstract."""
    return text is not None and len(text.strip()) >= MIN_CHARACTERS


def summarize(works: Sequence[ProbedWork]) -> dict[str, Any]:
    """The probe's counts: in all, and by publisher, decade and field."""
    return {
        "all": _count(works),
        "by_publisher": _count_by(works, lambda work: work.publisher),
        "by_decade": _count_by(works, lambda work: str(work.decade)),
        "by_field": _count_by(works, lambda work: work.field),
    }


def _count_by(works: Sequence[ProbedWork], key: Callable[[ProbedWork], str]) -> dict[str, Any]:
    return {
        value: _count([work for work in works if key(work) == value])
        for value in sorted({key(work) for work in works})
    }


def _count(works: Sequence[ProbedWork]) -> dict[str, Any]:
    """Works, those with a DOI, those each source was asked about and holds, and any source."""
    asked = Counter(source for work in works for source in work.found)
    held = Counter(source for work in works for source, has in work.found.items() if has)
    return {
        "works": len(works),
        "with_doi": sum(work.doi is not None for work in works),
        "asked": {source: asked[source] for source in SOURCES},
        "with_abstract": {source: held[source] for source in SOURCES},
        "with_abstract_anywhere": sum(any(work.found.values()) for work in works),
    }


def sample_works(
    client: OpenAlexClient, fields: Sequence[str], decades: Sequence[int], per_stratum: int
) -> list[dict[str, Any]]:
    """Works OpenAlex lists with no abstract: a seeded sample per field, decade and publisher."""
    sampled = []
    for field in fields:
        for decade in decades:
            everything = works_filter(field, decade)
            # The client's public method returns the groups' names without their keys
            groups = client._get(
                {"filter": everything, "group_by": PUBLISHER_GROUP, "per-page": 200}
            )["group_by"]
            keys = {group["key_display_name"]: group["key"].rsplit("/", 1)[-1] for group in groups}
            scopes = {ANY_PUBLISHER: f"{everything},has_abstract:false"}
            for publisher in PUBLISHERS:
                if publisher in keys:
                    scopes[publisher] = (
                        f"{everything},has_abstract:false,{PUBLISHER_GROUP}:{keys[publisher]}"
                    )
            for publisher, scope in scopes.items():
                page = client.sample_page(scope, per_stratum, SEED, 1, select=_SELECT)
                sampled += [
                    {"field": field, "decade": decade, "publisher": publisher, "work": work}
                    for work in page
                ]
    return sampled


def ask_crossref(crossref: Crossref, doi: str) -> bool:
    """Whether Crossref's record of the DOI holds an abstract."""
    answer = crossref.works(ids=doi, warn=True)
    if answer is None:
        return False
    markup = answer["message"].get("abstract")
    return is_abstract(parse_jats_text(markup) if markup else None)


def ask_pubmed(doi: str, pmid: str | None) -> bool:
    """Whether PubMed holds an abstract for the work, found by its PubMed id or its DOI."""
    identifiers = [pmid] if pmid else _search_pubmed(doi)
    if not identifiers:
        return False
    stream = Entrez.efetch(db="pubmed", id=identifiers[:1], retmode="xml")
    try:
        answer = Entrez.read(stream)
    finally:
        stream.close()
    articles = answer.get("PubmedArticle", [])
    if not articles:
        return False
    abstract = articles[0]["MedlineCitation"]["Article"].get("Abstract", {})
    return is_abstract(" ".join(str(part) for part in abstract.get("AbstractText", [])))


def _search_pubmed(doi: str) -> list[str]:
    stream = Entrez.esearch(db="pubmed", term=f"{doi}[AID]")
    try:
        return [str(identifier) for identifier in Entrez.read(stream)["IdList"]]
    finally:
        stream.close()


def ask_europe_pmc(doi: str) -> bool:
    """Whether Europe PMC's record of the DOI holds an abstract."""
    response = requests.get(
        _EUROPE_PMC,
        params={"query": f'DOI:"{doi}"', "resultType": "core", "format": "json", "pageSize": 1},
        headers=_HEADERS,
        timeout=_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json().get("resultList", {}).get("result", [])
    return bool(results) and is_abstract(results[0].get("abstractText"))


def ask_semantic_scholar(dois: Sequence[str]) -> dict[str, bool]:
    """Whether Semantic Scholar holds an abstract, for each DOI it answered about.

    The batch endpoint is asked without a key; a batch still refused after five waits is left
    out, so its works count as not asked.
    """
    found: dict[str, bool] = {}
    for start in range(0, len(dois), _SEMANTIC_SCHOLAR_BATCH):
        batch = list(dois[start : start + _SEMANTIC_SCHOLAR_BATCH])
        for attempt in range(5):
            response = requests.post(
                _SEMANTIC_SCHOLAR,
                params={"fields": "abstract"},
                json={"ids": [f"DOI:{doi}" for doi in batch]},
                headers=_HEADERS,
                timeout=_TIMEOUT_SECONDS,
            )
            if response.status_code == requests.codes.ok:
                for doi, paper in zip(batch, response.json(), strict=True):
                    found[doi] = is_abstract(paper.get("abstract") if paper else None)
                break
            time.sleep(30 * (attempt + 1))
    return found


def probe(sampled: Sequence[dict[str, Any]], crossref: Crossref) -> list[ProbedWork]:
    """Ask every source about every sampled work with a DOI; a failed request asks nothing."""
    dois = [_read_doi(row["work"]) for row in sampled]
    scholar = ask_semantic_scholar([doi for doi in dict.fromkeys(dois) if doi])
    works = []
    for row, doi in zip(sampled, dois, strict=True):
        pmid = _read_pmid(row["work"])
        found: dict[str, bool] = {}
        if doi:
            askers: dict[str, Callable[[], bool]] = {
                "crossref": lambda doi=doi: ask_crossref(crossref, doi),
                "pubmed": lambda doi=doi, pmid=pmid: ask_pubmed(doi, pmid),
                "europe_pmc": lambda doi=doi: ask_europe_pmc(doi),
            }
            for source, ask in askers.items():
                try:
                    found[source] = ask()
                except (requests.RequestException, OSError, RuntimeError, KeyError, ValueError):
                    continue
            if doi in scholar:
                found["semantic_scholar"] = scholar[doi]
        works.append(ProbedWork(row["field"], row["decade"], row["publisher"], doi, pmid, found))
    return works


def _read_doi(work: dict[str, Any]) -> str | None:
    doi = work.get("doi")
    return doi.removeprefix("https://doi.org/").lower() if doi else None


def _read_pmid(work: dict[str, Any]) -> str | None:
    pmid = (work.get("ids") or {}).get("pmid")
    return pmid.rsplit("/", 1)[-1] if pmid else None


def render(summary: dict[str, Any]) -> str:
    """The counts as lines: one per group, the works and each source's share of those asked."""
    lines = []
    for title, groups in (
        ("all", {"all": summary["all"]}),
        ("by publisher", summary["by_publisher"]),
        ("by decade", summary["by_decade"]),
        ("by field", summary["by_field"]),
    ):
        lines.append(f"== {title}")
        for name, counts in groups.items():
            shares = ", ".join(
                f"{source} {counts['with_abstract'][source]}/{counts['asked'][source]}"
                for source in SOURCES
            )
            lines.append(
                f"{name}: {counts['works']} works, {counts['with_doi']} with a DOI, "
                f"{counts['with_abstract_anywhere']} with an abstract somewhere | {shares}"
            )
    return "\n".join(lines)


def main() -> None:
    """Sample, ask the four sources, write the counts and print them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the JSON file of counts to write")
    parser.add_argument(
        "--trial", action="store_true", help="one field and decade, three works per publisher"
    )
    options = parser.parse_args()
    fields, decades = (FIELDS[:1], DECADES[2:3]) if options.trial else (FIELDS, DECADES)
    per_stratum = 3 if options.trial else WORKS_PER_STRATUM
    settings = LinkedSourcesSettings()
    configure_entrez(tool=TOOL_NAME, email=settings.contact_email)
    crossref = Crossref(mailto=settings.contact_email, ua_string=TOOL_NAME, timeout=120)
    client = OpenAlexClient(OpenAlexSettings().openalex_api_key)
    summary = summarize(probe(sample_works(client, fields, decades, per_stratum), crossref))
    record = {
        "fetched": datetime.datetime.now(tz=datetime.UTC).date().isoformat(),
        "seed": SEED,
        "fields": fields,
        "decades": decades,
        "publishers": [*PUBLISHERS, ANY_PUBLISHER],
        "works_per_stratum": per_stratum,
        "min_characters": MIN_CHARACTERS,
    } | summary
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(render(summary) + "\n")


if __name__ == "__main__":
    main()
