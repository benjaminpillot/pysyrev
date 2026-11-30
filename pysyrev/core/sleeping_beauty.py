"""
Sleeping beauties — papers whose citations lay dormant for years, then took off.

Implements the *beauty coefficient* of Ke, Ferrara, Radicchi & Flammini (2015),
"Defining and identifying Sleeping Beauties in science", PNAS 112(24):7426-31.

For a paper with yearly citations ``c_t`` (``t = 0`` is its publication year)
peaking at ``t_m``, draw the straight line from ``(0, c_0)`` to ``(t_m, c_m)``::

    l_t = (c_m - c_0) / t_m * t + c_0
    B   = sum_{t=0..t_m} (l_t - c_t) / max(1, c_t)

``B`` grows when the curve sags far below that line — a long, quiet sleep then a
late surge — and is ``<= 0`` for a paper cited right away (concave curve). The
*awakening* ``t_a`` is the year before the peak farthest from the line::

    d_t = |(c_m - c_0) t - t_m c_t + t_m c_0| / sqrt((c_m - c_0)^2 + t_m^2)
    t_a = argmax_{t <= t_m} d_t

A paper peaking in its publication year (``t_m = 0``) has ``B = 0``.

Why not :mod:`pyscisci` (``pyscisci.methods.sleepingbeauty``)? Its version
crashes on pandas >= 3 (it writes into a read-only ``.values`` view). Patched
around that, it still gets the result wrong in three ways:

* ``B_denom = c; B_denom[c == 0] = 1`` aliases the series, so every zero of
  ``c`` becomes a one *in the numerator too* — wrong ``B`` and awakening year
  for any paper with citation-free years, i.e. every real sleeper;
* ``t_m = 0`` divides by zero (``NaN`` instead of ``B = 0``);
* ``compute_sleepingbeauty`` starts the series at the first *citing* year,
  not the publication year, so the sleep before the first citation is lost.

Here the series always starts at the publication year and runs to
``last_year`` (by default the last *complete* year: a running year would make
a recent surge look smaller than it is).

Where the citation histories come from:

* :func:`local_citation_history` — the corpus's own reference lists: how often
  the corpus cited a work, per citing year. Free, and answers "when did *this
  field* discover it" — but on a review-sized corpus the counts are small.
* :func:`fetch_citation_history_openalex` — the work's global citations per
  year from OpenAlex (``filter=cites:W…&group_by=publication_year``), over its
  whole life. ``counts_by_year`` is not used: it stops around 2012, too short
  to see an older paper sleep.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from pysyrev.core.bib import REFS, YEAR, split_references
from pysyrev.core.references import (_as_openalex_id, _ensure_parent_dir,
                                     _normalize_doi_value)

# A yearly citation history: citing year -> number of citations that year.
History = Dict[int, int]

# Ids per OR-ed OpenAlex filter request (OpenAlex caps an OR list at 100).
_ID_CHUNK = 50


# ---------------------------------------------------------------------------
# The coefficient
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Beauty:
    """Beauty coefficient of one citation series (indices relative to ``t = 0``)."""
    beauty: float       # B
    awakening: int      # t_a
    peak: int           # t_m


def beauty_coefficient(counts) -> Beauty:
    """Ke et al. (2015) beauty coefficient and awakening time of *counts*.

    *counts* is the yearly citation series, ``counts[0]`` being the
    publication year. An empty series, or one peaking at ``t = 0``, gives
    ``B = 0`` with awakening and peak at 0.
    """
    c = np.asarray(counts, dtype=float)
    if c.size == 0:
        return Beauty(0.0, 0, 0)
    t_m = int(np.argmax(c))
    if t_m == 0:
        return Beauty(0.0, 0, 0)

    c0, cm = c[0], c[t_m]
    t = np.arange(t_m + 1)
    head = c[:t_m + 1]

    line = (cm - c0) / t_m * t + c0
    beauty = float(((line - head) / np.maximum(1.0, head)).sum())

    dist = np.abs((cm - c0) * t - t_m * head + t_m * c0) / np.hypot(cm - c0, t_m)
    return Beauty(beauty, int(np.argmax(dist)), t_m)


def citation_series(history: Mapping[int, int], publication_year: int,
                    last_year: int) -> np.ndarray:
    """Dense yearly series from *publication_year* to *last_year* inclusive.

    Citations dated before the publication year (early access, preprints,
    plain metadata noise) are counted in the publication year; those after
    *last_year* are dropped. Empty when *last_year* precedes publication.
    """
    publication_year, last_year = int(publication_year), int(last_year)
    if last_year < publication_year:
        return np.zeros(0)
    series = np.zeros(last_year - publication_year + 1)
    for year, n in history.items():
        year = int(year)
        if year > last_year:
            continue
        series[max(year, publication_year) - publication_year] += n
    return series


# ---------------------------------------------------------------------------
# Detection over a set of works
# ---------------------------------------------------------------------------

SB_COLUMNS = ["id", "publication_year", "beauty", "awakening_year", "sleep_years",
              "sleep_mean", "peak_year", "peak_citations", "total_citations",
              "awakening_ratio", "is_sleeping_beauty"]


def sleeping_beauties(histories: Mapping[str, History],
                      publication_years: Mapping[str, Optional[int]],
                      last_year: Optional[int] = None,
                      min_age: int = 10,
                      min_sleep_years: int = 5,
                      min_peak_citations: int = 10,
                      max_sleep_mean: Optional[float] = 3.0,
                      min_beauty: float = 0.0) -> pd.DataFrame:
    """Beauty coefficient of every work in *histories*, best sleepers first.

    Parameters
    ----------
    histories : ``{work_id: {citing_year: count}}``.
    publication_years : ``{work_id: year}``; a work without a year is skipped.
    last_year : last year of every series. ``None`` → the year before the
        current one, the last complete year.
    min_age : a work younger than this many years (``last_year -
        publication_year + 1``) has had no time to sleep: it is scored but
        never flagged.
    min_sleep_years : least years from publication to awakening.
    min_peak_citations : least citations in the peak year — a "surge" from
        0 to 3 citations is noise, not an awakening. Lower it for local
        histories, whose counts are small.
    max_sleep_mean : most mean yearly citations during the sleep — van Raan's
        (2004) "depth of sleep". ``B`` alone rewards any curve that bends
        upward, and the literature's own growth bends the curve of nearly
        every old, steadily cited work: this keeps only the ones that were
        truly ignored. van Raan's own bound is 2 citations a year, set on the
        Web of Science; OpenAlex indexes many more citing sources, hence 3 by
        default. ``None`` disables it.
    min_beauty : least ``B`` to be flagged.

    Returns
    -------
    DataFrame
        One row per scored work (:data:`SB_COLUMNS`), sorted by ``beauty``
        descending: ``awakening_year`` / ``peak_year`` are calendar years,
        ``sleep_years`` = awakening - publication, ``sleep_mean`` = mean yearly
        citations during the sleep, ``awakening_ratio`` = peak citations /
        max(1, sleep_mean), and ``is_sleeping_beauty`` whether every
        threshold holds.
    """
    if last_year is None:
        last_year = date.today().year - 1

    rows = []
    for wid, history in histories.items():
        year = publication_years.get(wid)
        if year is None or pd.isna(year):
            continue
        year = int(year)
        series = citation_series(history, year, last_year)
        if series.size == 0:
            continue
        b = beauty_coefficient(series)
        sleep = series[:b.awakening]
        sleep_mean = float(sleep.mean()) if sleep.size else 0.0
        peak = float(series[b.peak])
        flagged = (series.size >= min_age
                   and b.awakening >= min_sleep_years
                   and peak >= min_peak_citations
                   and (max_sleep_mean is None or sleep_mean <= max_sleep_mean)
                   and b.beauty >= min_beauty)
        rows.append({
            "id":                 wid,
            "publication_year":   year,
            "beauty":             b.beauty,
            "awakening_year":     year + b.awakening,
            "sleep_years":        b.awakening,
            "sleep_mean":         sleep_mean,
            "peak_year":          year + b.peak,
            "peak_citations":     int(peak),
            "total_citations":    int(series.sum()),
            "awakening_ratio":    peak / max(1.0, sleep_mean),
            "is_sleeping_beauty": bool(flagged),
        })
    out = pd.DataFrame(rows, columns=SB_COLUMNS)
    return out.sort_values(["beauty", "id"], ascending=[False, True],
                           ignore_index=True)


# ---------------------------------------------------------------------------
# Citation histories — local (the corpus's own references)
# ---------------------------------------------------------------------------

def _work_key(token) -> Optional[str]:
    """Shared identity of a reference token or corpus id: the bare OpenAlex id,
    else the normalised DOI, else the stripped token."""
    if not isinstance(token, str) or not token.strip():
        return None
    token = token.strip()
    wid = _as_openalex_id(token)
    if wid:
        return wid
    doi = _normalize_doi_value(token)
    return doi if doi and doi.startswith("10.") else token


def local_citation_history(df: pd.DataFrame, ref_col: str = REFS,
                           year_col: str = YEAR,
                           targets: Optional[Iterable[str]] = None
                           ) -> Dict[str, History]:
    """``{work: {citing_year: n}}`` — how often the corpus cited each work, per
    year of the citing document.

    Works are keyed by :func:`_work_key` (bare ``W…`` id or DOI), so the keys
    line up with corpus ids and with :func:`fetch_citation_history_openalex`.
    A document citing a work twice counts once. *targets* restricts the
    output to those works (any id form); ``None`` keeps every cited work.
    """
    wanted = None if targets is None else {_work_key(t) for t in targets} - {None}
    out: Dict[str, History] = {}
    for refs, year in zip(df[ref_col], df[year_col]):
        if pd.isna(year):
            continue
        year = int(year)
        for key in {_work_key(t) for t in split_references(refs)} - {None}:
            if wanted is not None and key not in wanted:
                continue
            hist = out.setdefault(key, {})
            hist[year] = hist.get(year, 0) + 1
    return out


# ---------------------------------------------------------------------------
# Citation histories — global (OpenAlex)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CitedWork:
    """A work as OpenAlex knows it, with its global yearly citations."""
    openalex_id: str
    year: Optional[int]
    doi: Optional[str]
    title: Optional[str]
    first_author: Optional[str]
    counts: History


def load_history_cache(path: Optional[str]) -> Dict[str, dict]:
    """The raw ``{key: entry}`` JSON cache; missing / unreadable file → ``{}``.

    An entry is ``{"fetched": iso_date, "missing": true}`` for a key OpenAlex
    does not know, else ``{"fetched", "openalex_id", "year", "doi", "title",
    "first_author", "counts": {year: n}}``.
    """
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_history_cache(path: Optional[str], table: Mapping[str, dict]) -> None:
    if not path:
        return
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(sorted(table.items())), fh, indent=0)


def _is_fresh(entry, max_age_days: Optional[int]) -> bool:
    """Whether a cache entry is complete and young enough to reuse — a
    citation history keeps growing, so an old one is fetched again."""
    if not isinstance(entry, dict):
        return False
    if not entry.get("missing") and "openalex_id" not in entry:
        return False            # written by an older layout
    try:
        fetched = datetime.fromisoformat(entry["fetched"]).date()
    except (KeyError, TypeError, ValueError):
        return False
    return max_age_days is None or (date.today() - fetched).days <= max_age_days


def _first_author(record: dict) -> Optional[str]:
    for authorship in record.get("authorships") or []:
        name = (authorship.get("author") or {}).get("display_name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def _openalex_works(keys, client, chunk: int = _ID_CHUNK) -> Dict[str, dict]:
    """``{key: work fields}`` for OpenAlex ids and DOIs, in OR-ed batches.
    Keys OpenAlex does not know are absent."""
    works = [k for k in keys if _as_openalex_id(k)]
    dois = [k for k in keys if not _as_openalex_id(k)]
    asked = set(keys)
    out: Dict[str, dict] = {}
    for scheme, group in (("openalex_id", works), ("doi", dois)):
        for i in range(0, len(group), chunk):
            batch = group[i:i + chunk]
            values = ([f"https://openalex.org/{w}" for w in batch]
                      if scheme == "openalex_id" else batch)
            page = client._fetch_page({
                "filter":   f"{scheme}:" + "|".join(values),
                "select":   "id,doi,publication_year,display_name,authorships",
                "per-page": len(batch)})
            for rec in page.get("results", []):
                wid = _as_openalex_id(rec.get("id"))
                if wid is None:
                    continue
                title = rec.get("display_name")
                fields_ = {
                    "openalex_id":  wid,
                    "year":         rec.get("publication_year"),
                    "doi":          _normalize_doi_value(rec.get("doi")),
                    "title":        title.strip() if isinstance(title, str) else None,
                    "first_author": _first_author(rec),
                }
                for key in (wid, fields_["doi"]):
                    if key in asked:
                        out[key] = fields_
    return out


def fetch_citation_history_openalex(keys: Iterable[str], client,
                                    cache_path: Optional[str] = None,
                                    max_age_days: Optional[int] = 90,
                                    show_progress: bool = True
                                    ) -> Dict[str, CitedWork]:
    """Global yearly citations of each work, from OpenAlex.

    *keys* are bare ``W…`` ids or DOIs (see :func:`_work_key`). Each work
    costs one ``cites:`` request grouped by citing year, plus one batched
    lookup per 50 keys for its id, year, DOI, title and first author. Answers,
    negatives included, are cached at *cache_path* (JSON) and reused for
    *max_age_days* (``None`` = forever).

    Returns ``{key: CitedWork}``; a key OpenAlex does not know is absent.
    """
    keys = [k for k in dict.fromkeys(keys) if k]
    cache = load_history_cache(cache_path)
    todo = [k for k in keys if not _is_fresh(cache.get(k), max_age_days)]

    if todo:
        today = date.today().isoformat()
        works = _openalex_works(todo, client)
        try:
            for key in tqdm(todo, desc="Citation histories",
                            disable=not show_progress):
                if key not in works:
                    cache[key] = {"fetched": today, "missing": True}
                    continue
                work = works[key]
                page = client._fetch_page({"filter": f"cites:{work['openalex_id']}",
                                           "group_by": "publication_year",
                                           "per-page": 200})
                counts = {str(int(g["key"])): int(g["count"])
                          for g in page.get("group_by", [])
                          if str(g.get("key", "")).isdigit()}
                cache[key] = {"fetched": today, **work, "counts": counts}
        finally:
            # an interrupted run keeps what it already paid for
            save_history_cache(cache_path, cache)

    out: Dict[str, CitedWork] = {}
    for key in keys:
        entry = cache.get(key)
        if not entry or entry.get("missing"):
            continue
        year = entry.get("year")
        out[key] = CitedWork(
            openalex_id=entry["openalex_id"],
            year=int(year) if year is not None else None,
            doi=entry.get("doi"), title=entry.get("title"),
            first_author=entry.get("first_author"),
            counts={int(y): int(n) for y, n in (entry.get("counts") or {}).items()})
    return out


# ---------------------------------------------------------------------------
# Duplicate records
# ---------------------------------------------------------------------------

def _title_key(work: CitedWork) -> Optional[tuple]:
    """``(title, year, first author)`` normalised — None when too thin to
    identify a work (a short generic title, no year or no author)."""
    title = re.sub(r"[^a-z0-9]+", " ", (work.title or "").lower()).strip()
    surname = (work.first_author or "").split()[-1:] or [""]
    author = re.sub(r"[^a-z]+", "", surname[0].lower())
    if len(title) < 15 or work.year is None or not author:
        return None
    return title, work.year, author


def duplicate_groups(works: Mapping[str, CitedWork]) -> List[List[str]]:
    """Keys of *works* that are one and the same work, as lists (singletons
    included, in input order).

    Two keys are the same work when they share an OpenAlex id, a DOI, or a
    normalised ``(title, year, first author)``: OpenAlex often keeps a
    DOI-less twin of a classic — *The Metabolism of Cities* (Wolman, 1965) is
    two records — and splits its citations between them.
    """
    parent = {k: k for k in works}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen: Dict[tuple, str] = {}
    for key, work in works.items():
        for ident in (("id", work.openalex_id), ("doi", work.doi),
                      ("title", _title_key(work))):
            if ident[1] is None:
                continue
            if ident in seen:
                parent[find(key)] = find(seen[ident])
            else:
                seen[ident] = key
    groups: Dict[str, list] = {}
    for key in works:
        groups.setdefault(find(key), []).append(key)
    return list(groups.values())


def merge_histories(histories: Iterable[Mapping[int, int]]) -> History:
    """Year-by-year sum of several citation histories."""
    out: History = {}
    for history in histories:
        for year, n in history.items():
            out[year] = out.get(year, 0) + n
    return out
