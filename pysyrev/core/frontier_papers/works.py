"""
The cited works, as OpenAlex knows them.

A corpus carries its papers and their reference lists, nothing about the
cited works. The metrics need, for every work: its year, its journal (Uzzi)
and its field (interdisciplinarity), and the LLM needs their names. They are
fetched from OpenAlex in OR-ed batches of 50 and kept in a JSON cache.

Uzzi's null model also needs a *background*: what the literature around the
corpus cites. A corpus of a few hundred papers is too small to tell a rare
journal pair from an unlucky one on its own, so :func:`fetch_background`
draws OpenAlex articles of the corpus's main subfields and years, and the
journals of their references.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from pysyrev.core.references import _as_openalex_id

#: OpenAlex hierarchy of a work's primary topic, finest first.
FIELD_LEVELS = ("topic", "subfield", "field", "domain")

_SELECT = "id,publication_year,primary_location,primary_topic"
_LIGHT_SELECT = "id,publication_year,primary_location"
_CHUNK = 50                 # OpenAlex OR-filter cap


def _node_id(node: dict) -> Optional[str]:
    nid = (node or {}).get("id")
    return str(nid).rsplit("/", 1)[-1] if nid else None


def work_record(r: dict) -> dict:
    """One OpenAlex work reduced to what the metrics and the LLM read."""
    src = (r.get("primary_location") or {}).get("source") or {}
    topic = r.get("primary_topic") or {}
    out = {"year": r.get("publication_year"),
           "source": _node_id(src), "source_name": src.get("display_name")}
    for level in FIELD_LEVELS:
        node = topic if level == "topic" else (topic.get(level) or {})
        out[level] = _node_id(node)
        out[f"{level}_name"] = node.get("display_name")
    return out


def _light_record(r: dict) -> dict:
    """Year and journal only: what a background reference is read for."""
    src = (r.get("primary_location") or {}).get("source") or {}
    return {"year": r.get("publication_year"), "source": _node_id(src)}


def load_cache(path: Optional[str]) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_cache(cache: dict, path: Optional[str]) -> None:
    """Write atomically: an interrupted write never leaves half a cache."""
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(cache, fh)
    os.replace(path + ".tmp", path)


def fetch_works(ids: Iterable[str], client, cache_path: Optional[str] = None,
                light: bool = False, show_progress: bool = True
                ) -> Dict[str, Optional[dict]]:
    """``{W-id: record}`` for the OpenAlex works *ids* (any id form; those
    that are not OpenAlex work ids are left out). A work OpenAlex does not
    return is cached as ``None``. Only the ids missing from *cache_path* are
    requested; *light* keeps the year and journal only."""
    from tqdm import tqdm

    cache = load_cache(cache_path)
    todo = sorted({w for w in (_as_openalex_id(i) for i in ids) if w} - set(cache))
    batches = [todo[k:k + _CHUNK] for k in range(0, len(todo), _CHUNK)]
    make = _light_record if light else work_record
    try:
        for k, batch in enumerate(tqdm(batches, desc="OpenAlex works",
                                       disable=not show_progress or not batches)):
            page = client._fetch_page({
                "filter":   "openalex_id:" + "|".join(f"https://openalex.org/{w}"
                                                      for w in batch),
                "select":   _LIGHT_SELECT if light else _SELECT,
                "per-page": len(batch)})
            for r in page.get("results", []):
                w = _as_openalex_id(r.get("id"))
                if w:
                    cache[w] = make(r)
            for w in batch:
                cache.setdefault(w, None)
            if k % 100 == 99:
                save_cache(cache, cache_path)
    finally:
        save_cache(cache, cache_path)
    return cache


# ---------------------------------------------------------------------------
# The background of Uzzi's null
# ---------------------------------------------------------------------------

def background_strata(doc_years: Sequence[int], doc_subfields: Sequence[Optional[str]],
                      size: int, coverage: float) -> List[tuple]:
    """The draws of the background: ``(subfield, first year, last year, n)``
    for the corpus's main subfields — those covering *coverage* of its
    papers — over its publication years, *size* articles shared out by the
    subfields' weight."""
    years = pd.Series(list(doc_years), dtype="float").dropna().astype(int)
    sub = pd.Series([s for s in doc_subfields if s]).value_counts(normalize=True)
    if years.empty or sub.empty:
        return []
    keep = sub[(sub.cumsum() - sub) < coverage]
    keep = keep / keep.sum()
    return [(str(sf), int(years.min()), int(years.max()),
             max(1, int(round(size * share)))) for sf, share in keep.items()]


def fetch_background(strata: List[tuple], exclude: Iterable[str], client,
                     known: Dict[str, Optional[dict]], min_refs: int = 5,
                     seed: int = 7, cache_path: Optional[str] = None,
                     show_progress: bool = True) -> dict:
    """Background articles drawn at random per stratum (OpenAlex ``sample``,
    *seed*), each with at least *min_refs* references, and the year and
    journal of those references.

    Returns ``{"papers": {W-id: {"year", "refs": [W-id…]}}, "works": {W-id:
    {"year", "source"}}}``. The draws are cached at *cache_path*, the
    references' records beside it (``…_works.json``); *known* (the corpus's
    own records) are not fetched again.
    """
    from tqdm import tqdm

    store = load_cache(cache_path) or {"strata": {}, "papers": {}}
    exclude = set(exclude)
    keys = []
    try:
        for sf, a, b, n in tqdm(strata, desc="Background draws",
                                disable=not show_progress or not strata):
            key = f"{sf}|{a}-{b}|{n}|{min_refs}|{seed}"
            keys.append(key)
            if key in store["strata"]:
                continue
            got, page = [], 1
            while len(got) < n:
                res = client._fetch_page({
                    "filter": (f"primary_topic.subfield.id:{sf},publication_year:{a}-{b},"
                               f"type:article,referenced_works_count:>{min_refs - 1}"),
                    "sample": n, "seed": seed, "per-page": min(200, n), "page": page,
                    "select": "id,publication_year,referenced_works"})
                rows = res.get("results", [])
                for r in rows:
                    w = _as_openalex_id(r.get("id"))
                    if w and w not in exclude:
                        got.append(w)
                        store["papers"][w] = {
                            "year": r.get("publication_year"),
                            "refs": [x for x in (_as_openalex_id(t) for t in
                                                 r.get("referenced_works") or []) if x]}
                if len(rows) < min(200, n):
                    break
                page += 1
            store["strata"][key] = got[:n]
    finally:
        save_cache(store, cache_path)

    papers = {p: store["papers"][p] for k in keys for p in store["strata"][k]}
    refs = {r for p in papers.values() for r in p["refs"]}
    root, ext = os.path.splitext(cache_path) if cache_path else (None, None)
    missing = refs - {k for k, v in known.items() if v is not None}
    fetched = fetch_works(missing, client, cache_path=f"{root}_works{ext}" if root else None,
                          light=True, show_progress=show_progress)
    works = {k: {"year": v.get("year"), "source": v.get("source")}
             for k, v in known.items() if v is not None}
    works.update({k: v for k, v in fetched.items() if v is not None and k in refs})
    return {"papers": papers, "works": works}
