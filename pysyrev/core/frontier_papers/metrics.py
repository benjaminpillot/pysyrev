"""
The publication metrics of pySciSci (Gates & Barabási 2023), on one corpus.

Four families, each answering one question about a corpus paper:

* **disruption** — did the field, after it, cite it *instead of* what it
  built on? The CD index of Funk & Owen-Smith (2017):
  ``(n_i - n_j) / (n_i + n_j + n_k)``, where ``n_i`` papers cite it but none
  of its references, ``n_j`` cite it and some of its references, ``n_k``
  cite its references but not it. On the whole of OpenAlex when its counts
  are given (:mod:`.citations`), and always on the corpus's own citations as
  ``disruption_local`` (what this field did with the paper).
  Own implementation, not pySciSci's ``disruption_index``, which counts the
  focal paper among the papers citing its references (one more ``n_k``
  each time) and counts in ``n_k`` papers published *before* it.
* **novelty** / **conventionality** — Uzzi et al. (2013): every pair of
  journals in the paper's reference list gets a z-score against a null
  where the cited journals are shuffled among references of the same year.
  The 10th percentile is the *novelty* score (low: the paper makes atypical
  combinations), the median the *conventionality* (high: its core is
  familiar). pySciSci's ``novelty_conventionality``, its null widened by a
  background of OpenAlex articles around the corpus (:mod:`.works`).
* **field interdisciplinarity** — Rao-Stirling diversity of the references
  over the OpenAlex fields (``Σ_{i<j} d_ij p_i p_j``: pySciSci sums over the
  unordered pairs, half the ordered sum some authors use), with Simpson and Shannon
  beside it. pySciSci's functions; the distance between fields is 1 − the
  cosine of their citation profiles over the corpus papers (fields cited by
  the same papers are close) — pySciSci's own distance needs the fields'
  references, which a corpus does not hold.
* **topic interdisciplinarity** — the same Rao-Stirling over the paper's
  BERTopic topic distribution, the distance between two topics being
  1 − the cosine of their columns: a paper the topic model splits between
  distant topics of the review.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from pysyrev.core.bib import split_references
from pysyrev.core.references import _as_openalex_id
from pysyrev.core.frontier_papers.works import FIELD_LEVELS

#: The metric columns of :func:`frontier_metrics`.
METRICS = ["disruption", "disruption_local", "uzzi_novelty", "uzzi_conventionality",
           "rao_stirling", "simpson", "shannon", "topic_rao_stirling"]


@dataclass
class MetricParams:
    """Knobs of the metrics.

    ``field_level``: the OpenAlex level of the fields (``topic``,
    ``subfield``, ``field``, ``domain``). ``min_refs``: references with a
    known journal / field a paper needs for its Uzzi / diversity scores.
    ``uzzi_samples``: shuffled networks of the null; ``uzzi_cohort``: width in
    years of the citing cohorts pooled into one null (``None``: one cohort —
    a corpus has too few papers a year for one null each). ``seed`` makes
    the shuffles reproducible.
    """
    field_level:  str = "subfield"
    min_refs:     int = 5
    uzzi_samples: int = 10
    uzzi_cohort:  Optional[int] = None
    seed:         int = 7

    def __post_init__(self):
        if self.field_level not in FIELD_LEVELS:
            raise ValueError(f"field_level must be one of {FIELD_LEVELS}, "
                             f"got {self.field_level!r}")


@dataclass
class MetricResult:
    """The metrics of every corpus paper, and what they were read from."""
    table:    pd.DataFrame                     # one row per corpus paper
    evidence: Dict[str, dict] = field(default_factory=dict)   # id -> details for the LLM


# ---------------------------------------------------------------------------
# The corpus as pySciSci tables
# ---------------------------------------------------------------------------

def corpus_links(docs: pd.DataFrame, ref_col: str = "references"):
    """``(ids, refsets, years)`` of the corpus papers that have an OpenAlex
    id: bare ``W…`` ids, their sets of cited ``W…`` ids (other references —
    WoS strings, bare DOIs — cannot be placed and are left out), and
    ``{id: year}``."""
    ids, refsets, years = [], [], {}
    for doc_id, refs, year in zip(docs["id"], docs[ref_col], docs["year"]):
        w = _as_openalex_id(doc_id) if isinstance(doc_id, str) else None
        if w is None:
            continue
        ids.append(w)
        refsets.append({r for r in (_as_openalex_id(t) for t in split_references(refs))
                        if r and r != w})
        years[w] = None if pd.isna(year) else int(year)
    return ids, refsets, years


def build_tables(ids: Sequence[str], refsets: Sequence[set], doc_years: Dict[str, int],
                 works: Dict[str, Optional[dict]], field_level: str = "subfield"
                 ) -> Dict[str, pd.DataFrame]:
    """pySciSci's tables: ``pub`` (``PublicationId``, ``Year``, ``JournalId``)
    for every corpus paper and cited work, ``pub2ref`` (corpus paper → cited
    work, both years) and ``pub2field`` (``PublicationId``, ``FieldId``)."""
    rows = []
    for wid in dict.fromkeys(list(ids) + sorted({r for refs in refsets for r in refs})):
        rec = works.get(wid) or {}
        year = rec.get("year") or doc_years.get(wid)
        rows.append((wid, year, rec.get("source"), rec.get(field_level)))
    pub = pd.DataFrame(rows, columns=["PublicationId", "Year", "JournalId", "FieldId"])
    pub["Year"] = pd.to_numeric(pub["Year"], errors="coerce")
    pub2field = pub[["PublicationId", "FieldId"]].dropna().reset_index(drop=True)
    pub = pub.drop(columns="FieldId")
    year = dict(zip(pub["PublicationId"], pub["Year"]))
    pub2ref = pd.DataFrame(
        [(pid, ref, year.get(pid), year.get(ref))
         for pid, refs in zip(ids, refsets) for ref in sorted(refs)],
        columns=["CitingPublicationId", "CitedPublicationId", "CitingYear", "CitedYear"])
    return {"pub": pub, "pub2ref": pub2ref, "pub2field": pub2field}


# ---------------------------------------------------------------------------
# Disruption
# ---------------------------------------------------------------------------

def disruption(ids: Sequence[str], refsets: Sequence[set], years: Dict[str, int]
               ) -> pd.DataFrame:
    """Local CD index of every corpus paper (Funk & Owen-Smith 2017).

    Only corpus papers cite, so ``n_i`` / ``n_j`` / ``n_k`` count corpus
    papers. ``n_k`` leaves out the focal paper itself and the papers
    published before it (they cannot have chosen its references over it).
    A paper the corpus never cites, or that cites nothing of the corpus's
    references, has no index (``NaN``).
    """
    refs_of = dict(zip(ids, refsets))
    citers_of: Dict[str, set] = {}
    for pid, refs in zip(ids, refsets):
        for r in refs:
            citers_of.setdefault(r, set()).add(pid)

    rows = []
    for f in ids:
        cites_f = citers_of.get(f, set())
        refs = refs_of.get(f, set())
        yf = years.get(f)
        cites_refs = set().union(*(citers_of.get(r, set()) for r in refs)) - {f}
        if yf is not None:
            cites_refs = {p for p in cites_refs
                          if years.get(p) is None or years[p] >= yf}
        nj = len(cites_f & cites_refs)
        ni = len(cites_f) - nj
        nk = len(cites_refs - cites_f)
        total = ni + nj + nk
        d = (ni - nj) / total if cites_f and refs and total else np.nan
        rows.append((f, d, ni, nj, nk))
    return pd.DataFrame(rows, columns=["id", "disruption", "cd_ni", "cd_nj", "cd_nk"])


# ---------------------------------------------------------------------------
# Uzzi novelty and conventionality
# ---------------------------------------------------------------------------

def _cohorts(years: pd.Series, width: Optional[int]) -> pd.Series:
    y0 = years.min()
    if not width:
        return pd.Series(y0, index=years.index)
    return y0 + ((years - y0) // width) * width


def uzzi(tables: Dict[str, pd.DataFrame], focus: set, params: MetricParams,
         background: Optional[dict] = None) -> pd.DataFrame:
    """Uzzi novelty and conventionality of the *focus* papers.

    The citing papers enter pySciSci under their cohort's first year and an
    id of their own (a corpus paper may also be cited). With *background*,
    its articles cite alongside the corpus in the null. Only references of a
    known year and journal are kept (pySciSci left-joins them and fails on a
    miss); the journals the corpus never cites are pooled into one, which
    leaves the null's counts of the corpus's own pairs unchanged.
    """
    from pyscisci.methods.novelty import novelty_conventionality

    pub, p2r = tables["pub"], tables["pub2ref"]
    p2r = p2r.loc[p2r["CitingPublicationId"].isin(focus),
                  ["CitingPublicationId", "CitedPublicationId", "CitingYear"]]
    if p2r.empty:
        return pd.DataFrame(columns=["id", "uzzi_novelty", "uzzi_conventionality"])
    p2r = p2r.assign(CitingPublicationId="citing:" + p2r["CitingPublicationId"])
    known = pub.dropna()
    y0 = p2r["CitingYear"].min()
    if background:
        bg = pd.DataFrame([("citing:bg:" + pid, ref, rec["year"])
                           for pid, rec in background["papers"].items()
                           for ref in rec["refs"]],
                          columns=["CitingPublicationId", "CitedPublicationId",
                                   "CitingYear"])
        bg = bg[bg["CitingYear"] >= y0]
        extra = pd.DataFrame([(k, v.get("year"), v.get("source"))
                              for k, v in background["works"].items()],
                             columns=["PublicationId", "Year", "JournalId"]).dropna()
        known = pd.concat([known, extra[~extra["PublicationId"].isin(known["PublicationId"])]],
                          ignore_index=True)
        p2r = pd.concat([p2r, bg], ignore_index=True)
    p2r = p2r[p2r["CitedPublicationId"].isin(known["PublicationId"])]
    focus_refs = p2r.loc[~p2r["CitingPublicationId"].str.startswith("citing:bg:"),
                         "CitedPublicationId"]
    cited = known[known["PublicationId"].isin(p2r["CitedPublicationId"])].copy()
    ours = set(cited.loc[cited["PublicationId"].isin(focus_refs), "JournalId"])
    cited["JournalId"] = cited["JournalId"].where(cited["JournalId"].isin(ours), "_other")

    cohort = _cohorts(p2r["CitingYear"].fillna(y0).clip(lower=y0), params.uzzi_cohort)
    citing = pd.DataFrame({"PublicationId": p2r["CitingPublicationId"].values,
                           "Year": cohort.values, "JournalId": "_citing"}
                          ).drop_duplicates("PublicationId")
    np.random.seed(params.seed)
    with np.errstate(all="ignore"):
        nc = novelty_conventionality(pd.concat([citing, cited], ignore_index=True),
                                     p2r[["CitingPublicationId", "CitedPublicationId"]],
                                     n_samples=params.uzzi_samples)
    nc = nc[~nc["PublicationId"].str.startswith("citing:bg:")].copy()
    nc["id"] = nc["PublicationId"].str.removeprefix("citing:")
    return nc.rename(columns={"NoveltyScore": "uzzi_novelty",
                              "ConventionalityScore": "uzzi_conventionality"}
                     )[["id", "uzzi_novelty", "uzzi_conventionality"]]


# ---------------------------------------------------------------------------
# Interdisciplinarity
# ---------------------------------------------------------------------------

def cocitation_field_distance(pub2ref: pd.DataFrame, pub2field: pd.DataFrame) -> np.matrix:
    """1 − the cosine between the fields' citation profiles over the citing
    papers, rows and columns in sorted field order (pySciSci's)."""
    from sklearn.metrics import pairwise_distances

    fields = np.sort(pub2field["FieldId"].unique())
    m = pub2ref.merge(pub2field, left_on="CitedPublicationId", right_on="PublicationId")
    X = pd.crosstab(m["FieldId"], m["CitingPublicationId"]).reindex(fields, fill_value=0)
    D = pairwise_distances(X.to_numpy(dtype=float), metric="cosine")
    np.fill_diagonal(D, 0.0)
    return np.asmatrix(D)


def field_diversity(tables: Dict[str, pd.DataFrame], focus: set,
                    min_refs: int) -> pd.DataFrame:
    """Rao-Stirling, Simpson and Shannon diversity of the *focus* papers'
    references over the fields, for papers with at least *min_refs*
    references of a known field."""
    from pyscisci.methods.diversity import (shannon_interdisciplinarity,
                                            simpson_interdisciplinarity)
    from pyscisci.methods.raostirling import raostriling_interdisciplinarity

    cols = ["id", "rao_stirling", "simpson", "shannon"]
    p2r = tables["pub2ref"]
    p2r = p2r[p2r["CitingPublicationId"].isin(focus)]
    p2f = tables["pub2field"]
    p2f = p2f[p2f["PublicationId"].isin(p2r["CitedPublicationId"])].reset_index(drop=True)
    known = p2r.merge(p2f, left_on="CitedPublicationId", right_on="PublicationId"
                      ).groupby("CitingPublicationId").size()
    keep = known.index[known >= min_refs]
    p2r = p2r[p2r["CitingPublicationId"].isin(keep)].reset_index(drop=True)
    if p2r.empty or p2f["FieldId"].nunique() < 2:
        return pd.DataFrame(columns=cols)
    p2f = p2f[p2f["PublicationId"].isin(p2r["CitedPublicationId"])].reset_index(drop=True)

    rs = raostriling_interdisciplinarity(
        p2r, p2f, distance_matrix=cocitation_field_distance(p2r, p2f))
    sim = simpson_interdisciplinarity(p2r, p2f)
    sha = shannon_interdisciplinarity(p2r, p2f)
    out = (rs.rename(columns={"PublicationId": "id", "RaoStirling": "rao_stirling"})
           .merge(sim.rename(columns={"PublicationId": "id",
                                      "SimpsonInterdisciplinarity": "simpson"}),
                  on="id", how="outer")
           .merge(sha.rename(columns={"PublicationId": "id"}), on="id", how="outer"))
    out = out.rename(columns={c: "shannon" for c in out.columns
                              if c not in ("id", "rao_stirling", "simpson")})
    return out[cols]


def _topic_cols(bertopic_results: pd.DataFrame) -> List[str]:
    return sorted((c for c in bertopic_results.columns if c.startswith("topic#")),
                  key=lambda c: int(c.split("#")[1]))


def topic_diversity(bertopic_results: pd.DataFrame) -> pd.DataFrame:
    """Rao-Stirling diversity of each document's BERTopic topic distribution
    (``topic_rao_stirling``), the topic distance being 1 − the cosine of the
    topics' columns over the documents; with the document's ``topic``."""
    from sklearn.metrics.pairwise import cosine_similarity

    cols = _topic_cols(bertopic_results)
    ids = [_as_openalex_id(i) if isinstance(i, str) else None
           for i in bertopic_results["id"]]
    topic = pd.to_numeric(bertopic_results.get("Topic"), errors="coerce")
    if len(cols) < 2:
        return pd.DataFrame({"id": ids, "topic": topic, "topic_rao_stirling": np.nan}
                            ).dropna(subset=["id"])
    P = bertopic_results[cols].to_numpy(dtype=float)
    P = np.nan_to_num(P)
    D = 1.0 - cosine_similarity(P.T)
    np.fill_diagonal(D, 0.0)
    D = np.clip(D, 0.0, None)
    sums = P.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(sums > 0, P / sums, 0.0)
    rs = 0.5 * np.einsum("ni,ij,nj->n", p, D, p)     # over unordered pairs, as pySciSci
    rs[sums.ravel() == 0] = np.nan
    return pd.DataFrame({"id": ids, "topic": topic, "topic_rao_stirling": rs}
                        ).dropna(subset=["id"])


# ---------------------------------------------------------------------------
# All of them
# ---------------------------------------------------------------------------

def _shares(items, top: int) -> List[tuple]:
    """The *top* most frequent items and their shares, ties by name: the
    order must not depend on the run, or the LLM's prompt — and its cache
    key — would change from one run to the next."""
    counts = Counter(str(i) for i in items if i)
    total = sum(counts.values())
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return [(name, n / total) for name, n in ranked] if total else []


def _evidence(ids, refsets, works, bertopic_results, field_level) -> Dict[str, dict]:
    """What the LLM is shown of each paper's metrics: the fields and the
    journals of its references, its topic mix."""
    cols = _topic_cols(bertopic_results) if bertopic_results is not None else []
    topic_mix = {}
    if cols:
        for doc_id, row in zip(bertopic_results["id"], bertopic_results[cols].to_numpy(float)):
            w = _as_openalex_id(doc_id) if isinstance(doc_id, str) else None
            if w is None or not np.isfinite(row).any() or np.nansum(row) <= 0:
                continue
            row = np.nan_to_num(row) / np.nansum(row)
            order = np.argsort(-row, kind="stable")[:4]
            topic_mix[w] = [(int(cols[k].split("#")[1]), float(row[k]))
                            for k in order if row[k] >= 0.05]
    out = {}
    for pid, refs in zip(ids, refsets):
        recs = [works.get(r) or {} for r in sorted(refs)]
        out[pid] = {
            "fields":  _shares((r.get(f"{field_level}_name") for r in recs), 6),
            "sources": _shares((r.get("source_name") for r in recs), 8),
            "topics":  topic_mix.get(pid, []),
            "n_refs":  len(refs),
        }
    return out


def frontier_metrics(docs: pd.DataFrame, works: Dict[str, Optional[dict]],
                     bertopic_results: Optional[pd.DataFrame] = None,
                     params: Optional[MetricParams] = None,
                     background: Optional[dict] = None,
                     ref_col: str = "references",
                     global_cd: Optional[pd.DataFrame] = None) -> MetricResult:
    """Every metric of every corpus paper with an OpenAlex id.

    *docs* is the reviewed corpus (``id``, ``year``, *ref_col* holding
    OpenAlex work ids); *works* the OpenAlex records of its papers and their
    references (:func:`.works.fetch_works`); *background* the widened Uzzi
    null (:func:`.works.fetch_background`), or ``None`` for the corpus's
    references alone; *global_cd* the OpenAlex CD counts
    (:func:`.citations.global_disruption`) — without them ``disruption`` is
    the local index.

    The table carries, besides :data:`METRICS`: ``n_refs`` (OpenAlex
    references), ``refs_known_journal`` / ``refs_known_field``, the counts
    of the CD index used (``cd_ni`` / ``cd_nj`` / ``cd_nk``, ``cd_citations``
    = ``n_i + n_j``, ``cd_scope``: ``global`` or ``local``), its variant
    without ``n_k`` (``disruption_nok``),
    ``corpus_citations`` and the BERTopic ``topic``. A metric a paper has too
    little for is ``NaN``.
    """
    params = params or MetricParams()
    ids, refsets, years = corpus_links(docs, ref_col)
    tables = build_tables(ids, refsets, years, works, params.field_level)
    focus = set(ids)

    table = pd.DataFrame({"id": ids, "year": [years[i] for i in ids],
                          "n_refs": [len(r) for r in refsets]})
    p2r = tables["pub2ref"]
    jour = p2r.merge(tables["pub"].dropna(subset=["JournalId"]),
                     left_on="CitedPublicationId", right_on="PublicationId"
                     ).groupby("CitingPublicationId").size()
    fld = p2r.merge(tables["pub2field"], left_on="CitedPublicationId",
                    right_on="PublicationId").groupby("CitingPublicationId").size()
    table["refs_known_journal"] = table["id"].map(jour).fillna(0).astype(int)
    table["refs_known_field"] = table["id"].map(fld).fillna(0).astype(int)

    local = disruption(ids, refsets, years)
    local["corpus_citations"] = local["cd_ni"] + local["cd_nj"]
    if global_cd is None:
        dis = local.assign(disruption_local=local["disruption"], cd_scope="local")
    else:
        dis = (global_cd.drop(columns=["cd_reason"], errors="ignore")
               .merge(local[["id", "disruption", "corpus_citations"]]
                      .rename(columns={"disruption": "disruption_local"}),
                      on="id", how="right")
               .assign(cd_scope="global"))
    dis["cd_citations"] = dis["cd_ni"] + dis["cd_nj"]
    # Bornmann et al. (2020)'s variant without n_k: the CD index is dominated
    # by n_k, so a paper whose references are rarely cited scores near 1 by
    # construction. Shown beside it, not ranked on.
    with np.errstate(invalid="ignore", divide="ignore"):
        dis["disruption_nok"] = np.where(dis["cd_citations"] > 0,
                                         (dis["cd_ni"] - dis["cd_nj"]) / dis["cd_citations"],
                                         np.nan)
    table = table.merge(dis, on="id", how="left")

    uzzi_focus = set(table.loc[table["refs_known_journal"] >= params.min_refs, "id"])
    table = table.merge(uzzi(tables, uzzi_focus, params, background), on="id", how="left")
    table = table.merge(field_diversity(tables, focus, params.min_refs), on="id", how="left")
    if bertopic_results is not None and "id" in bertopic_results.columns:
        table = table.merge(topic_diversity(bertopic_results), on="id", how="left")
    else:
        table["topic"] = np.nan
        table["topic_rao_stirling"] = np.nan

    for c in METRICS:
        table[c] = pd.to_numeric(table[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return MetricResult(table=table,
                        evidence=_evidence(ids, refsets, works, bertopic_results,
                                           params.field_level))
