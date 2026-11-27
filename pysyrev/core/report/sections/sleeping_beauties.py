"""Sleeping beauties: works the field ignored for years, then rediscovered.

Two steps, so the live report can redraw the section without a request:

* :func:`collect_sleeping_beauty_data` — the expensive part, run once: pick
  the works to score (the references the corpus cites most, and the corpus
  documents), fetch their global citation histories, merge OpenAlex's
  duplicate records, and note what the corpus itself says of each work (how
  often and since when it cites it, from which topic).
* :func:`_build_sleeping_beauties_section` — score them with the beauty
  coefficient (:mod:`pysyrev.core.sleeping_beauty`) under the section's
  thresholds, and lay out the tables and curves.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Optional

import pandas as pd

from pysyrev.core import sleeping_beauty as SB
from pysyrev.core.bib import split_references
from pysyrev.core.references import _as_openalex_id, _normalize_doi_value
from pysyrev.core.report.sections.common import _short_label, _topic_label
from pysyrev.core.report.sections.guides import sleeping_beauties_guide

REFERENCE, DOCUMENT = "reference", "document"

#: Columns of :attr:`SleepingBeautyData.works`.
WORK_COLUMNS = ["key", "population", "openalex_id", "doi", "title", "first_author",
                "year", "counts", "corpus_cites", "first_corpus_year", "topic",
                "n_records"]


@dataclass
class SleepingBeautyData:
    """What the section draws, collected once."""
    works: pd.DataFrame       # one row per work, :data:`WORK_COLUMNS`
    n_documents: int          # corpus size
    min_ref_freq: int         # the reference threshold the works were picked with


def citation_history_fetcher(cfg) -> Callable:
    """``keys -> {key: CitedWork}`` for the ``citation_history`` block *cfg*."""
    from functools import partial

    from pysyrev.core.api.openalex_client import OpenAlexClient
    client = OpenAlexClient(api_key=cfg.api_key, email=cfg.email)
    return partial(SB.fetch_citation_history_openalex, client=client,
                   cache_path=cfg.cache, max_age_days=cfg.max_age_days)


# =============================================================================
# Collection
# =============================================================================

def _doc_aliases(doc_id, doi) -> List[str]:
    """The keys a corpus document can be cited under: its OpenAlex id, its DOI."""
    out = []
    wid = _as_openalex_id(doc_id) if isinstance(doc_id, str) else None
    if wid:
        out.append(wid)
    doi = _normalize_doi_value(doi) if isinstance(doi, str) else None
    if doi and doi.startswith("10."):
        out.append(doi)
    return out


def _topic_by_row(df: pd.DataFrame, bertopic_results) -> List[Optional[int]]:
    """Each corpus row's BERTopic topic (``None`` when unknown or outlier)."""
    if bertopic_results is None or not {"id", "Topic"}.issubset(bertopic_results.columns):
        return [None] * len(df)
    topic_of = dict(zip(bertopic_results["id"].astype(str),
                        bertopic_results["Topic"].astype(int)))
    out = []
    for doc_id in df["id"].astype(str):
        t = topic_of.get(doc_id)
        out.append(None if t is None or t < 0 else int(t))
    return out


def _corpus_side(rows: set, years: List[Optional[int]], topics: List[Optional[int]]):
    """``(corpus_cites, first_corpus_year, main citing topic)`` of a work
    cited by the corpus rows *rows*."""
    cited_years = [years[i] for i in rows if years[i] is not None]
    topic_counts = Counter(topics[i] for i in rows if topics[i] is not None)
    main = (min(topic_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if topic_counts else None)
    return len(rows), (min(cited_years) if cited_years else None), main


def collect_sleeping_beauty_data(df: pd.DataFrame, ref_col: str, min_ref_freq: int,
                                 fetch: Callable, bertopic_results=None
                                 ) -> Optional[SleepingBeautyData]:
    """The works to score, with their global citation histories.

    *df* is the reviewed corpus (``id``, ``year``, *ref_col*, and ``title`` /
    ``doi`` when present); *fetch* maps a list of keys (OpenAlex ids or DOIs)
    to ``{key: CitedWork}`` (see :func:`citation_history_fetcher`). References
    cited by at least *min_ref_freq* corpus documents are scored, except the
    corpus documents themselves, which form the second population.

    Returns ``None`` when OpenAlex knows none of the works.
    """
    n = len(df)
    years = [None if pd.isna(y) else int(y)
             for y in pd.to_numeric(df["year"], errors="coerce")]
    dois = df["doi"] if "doi" in df.columns else [None] * n
    titles = df["title"] if "title" in df.columns else [None] * n
    topics = _topic_by_row(df, bertopic_results)

    aliases = [_doc_aliases(i, d) for i, d in zip(df["id"], dois)]
    row_of_alias = {a: i for i, al in enumerate(aliases) for a in al}

    citing: Dict[str, set] = {}
    for i, refs in enumerate(df[ref_col]):
        for key in {SB._work_key(t) for t in split_references(refs)} - {None}:
            citing.setdefault(key, set()).add(i)
    ref_keys = sorted((k for k, rows in citing.items()
                       if len(rows) >= min_ref_freq and k not in row_of_alias),
                      key=lambda k: (-len(citing[k]), k))
    doc_keys = [al[0] if al else None for al in aliases]

    fetched = fetch(ref_keys + [k for k in doc_keys if k])
    rows: List[dict] = []

    # -- references: duplicate OpenAlex records merged into one work
    ref_works = {k: fetched[k] for k in ref_keys if k in fetched}
    for group in SB.duplicate_groups(ref_works):
        group.sort(key=lambda k: (-len(citing[k]), k))
        rep = ref_works[group[0]]
        with_doi = next((ref_works[k] for k in group if ref_works[k].doi), rep)
        cited_by = set().union(*(citing[k] for k in group))
        cites, first, topic = _corpus_side(cited_by, years, topics)
        rows.append({
            "key": group[0], "population": REFERENCE,
            "openalex_id": rep.openalex_id, "doi": with_doi.doi,
            "title": rep.title or with_doi.title, "first_author": rep.first_author,
            "year": rep.year,
            "counts": SB.merge_histories(ref_works[k].counts for k in group),
            "corpus_cites": cites, "first_corpus_year": first, "topic": topic,
            "n_records": len(group),
        })

    # -- corpus documents: their own year and topic, cited by any alias
    for i, key in enumerate(doc_keys):
        work = fetched.get(key) if key else None
        if work is None:
            continue
        cited_by = set().union(*(citing.get(a, set()) for a in aliases[i])) - {i}
        cites, first, _ = _corpus_side(cited_by, years, topics)
        title = titles[i] if isinstance(titles[i], str) and titles[i].strip() else work.title
        rows.append({
            "key": key, "population": DOCUMENT,
            "openalex_id": work.openalex_id,
            "doi": next((a for a in aliases[i] if a.startswith("10.")), work.doi),
            "title": title, "first_author": work.first_author,
            "year": years[i] if years[i] is not None else work.year,
            "counts": work.counts,
            "corpus_cites": cites, "first_corpus_year": first, "topic": topics[i],
            "n_records": 1,
        })

    if not rows:
        return None
    return SleepingBeautyData(pd.DataFrame(rows, columns=WORK_COLUMNS), n, min_ref_freq)


# =============================================================================
# Scoring and layout
# =============================================================================

def _score(works: pd.DataFrame, cfg, last_year: int) -> pd.DataFrame:
    """Beauty coefficient of *works* under *cfg*, best first, with each work's
    collected fields alongside."""
    scored = SB.sleeping_beauties(
        dict(zip(works["key"], works["counts"])),
        dict(zip(works["key"], works["year"])),
        last_year=last_year, min_age=cfg.min_age,
        min_sleep_years=cfg.min_sleep_years,
        min_peak_citations=cfg.min_peak_citations,
        max_sleep_mean=cfg.max_sleep_mean, min_beauty=cfg.min_beauty)
    info = works.drop(columns=["year"]).rename(columns={"key": "id"})
    out = scored.merge(info, on="id", how="left")
    out["not_retained_because"] = [
        "" if row.is_sleeping_beauty else _why_not(row, cfg, last_year)
        for row in out.itertuples()]
    return out


def _why_not(row, cfg, last_year: int) -> str:
    """The thresholds a work missed, in words."""
    reasons = []
    age = last_year - int(row.publication_year) + 1
    if age < cfg.min_age:
        reasons.append(f"too recent ({age} y)")
    if row.sleep_years < cfg.min_sleep_years:
        reasons.append(f"short sleep ({row.sleep_years} y)")
    if row.sleep_mean > cfg.max_sleep_mean:
        reasons.append(f"cited while asleep ({row.sleep_mean:.1f}/y)")
    if row.peak_citations < cfg.min_peak_citations:
        reasons.append(f"low peak ({row.peak_citations})")
    if row.beauty < cfg.min_beauty:
        reasons.append(f"B < {cfg.min_beauty:g}")
    return "; ".join(reasons)


def _surname(name) -> str:
    """A person's surname; an organisation (more than three words, initials
    aside) in full."""
    parts = name.split() if isinstance(name, str) else []
    if not parts:
        return "?"
    words = [p for p in parts if not (p.endswith(".") or len(p) <= 2)]
    return parts[-1] if len(words) <= 3 else _short_label(" ".join(parts), max_len=40)


def _work_label(row, max_len: int = 110) -> str:
    title = row.title if isinstance(row.title, str) and row.title.strip() else "(untitled)"
    return _short_label(f"{_surname(row.first_author)} ({row.publication_year}) — {title}",
                        max_len=max_len)


def _year(v) -> str:
    return "-" if v is None or pd.isna(v) else str(int(v))


def _topic_cell(topic, topic_labels) -> str:
    if topic is None or pd.isna(topic):
        return "-"
    topic = int(topic)
    return f"{topic}. {_short_label(_topic_label(topic, topic_labels), max_len=28)}"


def _beauty(b: float) -> str:
    return f"{b:.0f}" if abs(b) >= 100 else f"{b:.1f}"


def _table(rows: pd.DataFrame, population: str, topic_labels, title: str,
           why_not: bool = False) -> dict:
    headers = ["#", "Work", "B", "Awake", "Sleep (y)", "Cit./y", "Peak (cit.)",
               "Corpus cit.", "1st corpus",
               "Citing topic" if population == REFERENCE else "Topic"]
    if why_not:
        headers.append("Not retained because")
        widths = [0.5, 4.6, 1.0, 1.1, 0.9, 0.9, 1.4, 1.0, 1.1, 1.6, 2.9]   # 17 cm
    else:
        headers.append("DOI")
        widths = [0.5, 5.2, 1.0, 1.1, 0.9, 0.9, 1.4, 1.0, 1.1, 1.6, 2.3]   # 17 cm
    out = []
    for rank, row in enumerate(rows.itertuples(), start=1):
        cells = [str(rank), _work_label(row), _beauty(row.beauty),
                 str(row.awakening_year), str(row.sleep_years),
                 f"{row.sleep_mean:.1f}", f"{row.peak_year} ({row.peak_citations})",
                 str(row.corpus_cites), _year(row.first_corpus_year),
                 _topic_cell(row.topic, topic_labels)]
        cells.append(row.not_retained_because if why_not
                     else (row.doi if isinstance(row.doi, str) and row.doi else "-"))
        out.append(cells)
    return {"type": "table", "title": title, "headers": headers, "rows": out,
            "col_widths": widths}


#: The PDF's narrower twin of each table: ``(column index, header, width cm)``.
#: Eleven columns do not fit a 17 cm page; the PDF drops the DOI / topic
#: columns, which the HTML page keeps (DOIs there are links).
_PDF_COLUMNS = [(0, "#", 0.6), (1, "Work", 6.4), (2, "B", 1.3), (3, "Awake", 1.3),
                (4, "Sleep", 1.2), (5, "Cit./y", 1.3), (6, "Peak", 2.1),
                (7, "Corpus", 1.4), (8, "1st cit.", 1.4)]
_PDF_COLUMNS_WHY_NOT = [(0, "#", 0.6), (1, "Work", 6.0), (2, "B", 1.3), (4, "Sleep", 1.2),
                        (5, "Cit./y", 1.3), (6, "Peak", 2.1), (10, "Not retained because", 4.5)]


def _tables(rows: pd.DataFrame, population: str, topic_labels, title: str,
            why_not: bool = False) -> List[dict]:
    """The table twice: in full for the HTML page, narrowed for the PDF."""
    full = _table(rows, population, topic_labels, title, why_not=why_not)
    cols = _PDF_COLUMNS_WHY_NOT if why_not else _PDF_COLUMNS
    pdf = {"type": "table", "title": title, "only": "pdf",
           "headers": [h for _, h, _ in cols],
           "rows": [[r[i] for i, _, _ in cols] for r in full["rows"]],
           "col_widths": [w for _, _, w in cols]}
    return [dict(full, only="html"), pdf]


def _curves_figure(rows: pd.DataFrame, last_year: int, title: str):
    """One small panel per work: citations per year, its awakening, and the
    year the corpus first cited it."""
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    safe = px.colors.qualitative.Safe     # colour-blind safe; the paler hues left out
    line, awake_c, corpus_c = safe[4], safe[1], safe[3]
    n = len(rows)
    cols = min(3, n)
    nrows = math.ceil(n / cols)
    fig = make_subplots(
        rows=nrows, cols=cols, horizontal_spacing=0.07,
        vertical_spacing=min(0.12, 0.5 / nrows),
        subplot_titles=[_work_label(r, max_len=48) for r in rows.itertuples()])

    for k, row in enumerate(rows.itertuples()):
        r, c = k // cols + 1, k % cols + 1
        pub = int(row.publication_year)
        series = SB.citation_series(row.counts, pub, last_year)
        x = list(range(pub, last_year + 1))
        first = k == 0
        fig.add_trace(go.Scatter(
            x=x, y=series, mode="lines", line={"color": line, "width": 2},
            name="Citations per year", legendgroup="cit", showlegend=first,
            hovertemplate="%{x}: %{y:.0f} citations<extra></extra>"), row=r, col=c)
        awake = int(row.awakening_year)
        fig.add_trace(go.Scatter(
            x=[awake], y=[series[awake - pub]], mode="markers",
            marker={"color": awake_c, "size": 11, "symbol": "diamond"},
            name="Awakening", legendgroup="awake", showlegend=first,
            hovertemplate="Awakening: %{x}<extra></extra>"), row=r, col=c)
        fc = row.first_corpus_year
        if fc is not None and not pd.isna(fc) and pub <= int(fc) <= last_year:
            fc = int(fc)
            fig.add_trace(go.Scatter(
                x=[fc], y=[series[fc - pub]], mode="markers",
                marker={"color": corpus_c, "size": 11, "symbol": "triangle-up"},
                name="First cited by corpus", legendgroup="corpus", showlegend=first,
                hovertemplate="First cited by the corpus: %{x}<extra></extra>"),
                row=r, col=c)

    fig.update_annotations(font_size=11)
    fig.update_layout(
        title=title, width=900, height=120 + 260 * nrows,
        legend={"orientation": "h", "y": -0.08 if nrows > 1 else -0.2},
        margin={"t": 100})
    return fig


def _population_blocks(scored: pd.DataFrame, population: str, cfg, topic_labels,
                       last_year: int, summary: str) -> List[dict]:
    what, one = (("references", "reference") if population == REFERENCE
                 else ("corpus documents", "corpus document"))
    flagged = scored[scored["is_sleeping_beauty"]]
    missed = scored[~scored["is_sleeping_beauty"]]
    blocks: List[dict] = [{"type": "paragraph", "text": summary}]

    if len(flagged):
        blocks += _tables(flagged.head(cfg.top_n), population, topic_labels,
                          f"Sleeping beauties among the {what} "
                          f"({min(len(flagged), cfg.top_n)} of {len(flagged)})")
        if cfg.n_curves:
            fig = _curves_figure(flagged.head(cfg.n_curves), last_year,
                                 f"Citations per year — {what}")
            blocks.append({"type": "plotly", "figure": fig, "caption": (
                "Global citations per year (OpenAlex), from publication to "
                f"{last_year}. Diamond: awakening; triangle: first citation by a "
                "corpus document.")})
    else:
        blocks.append({"type": "paragraph",
                       "text": f"No {one} meets every threshold."})

    n_missed = max(3, cfg.top_n // 3)
    if len(missed):
        blocks += _tables(missed.head(n_missed), population, topic_labels,
                          f"Highest B among the {what} not retained", why_not=True)
    return blocks


def _build_sleeping_beauties_section(data: SleepingBeautyData, cfg, topic_labels,
                                     export_to, section_n, last_year: Optional[int] = None):
    """Section — sleeping beauties of the intellectual base and of the corpus."""
    if last_year is None:
        last_year = date.today().year - 1
    works = data.works
    refs = _score(works[works["population"] == REFERENCE], cfg, last_year)
    docs = _score(works[works["population"] == DOCUMENT], cfg, last_year)

    n_twins = int((works.loc[works["population"] == REFERENCE, "n_records"] - 1).sum())
    ref_summary = (
        f"{len(refs)} references cited by at least {data.min_ref_freq} corpus "
        f"documents were found in OpenAlex and scored"
        + (f" ({n_twins} duplicate records merged)" if n_twins else "")
        + f"; {int(refs['is_sleeping_beauty'].sum())} meet every threshold.")
    old = int((last_year - docs["publication_year"] + 1 >= cfg.min_age).sum())
    doc_summary = (
        f"{len(docs)} of the {data.n_documents} corpus documents were found in "
        f"OpenAlex and scored; {old} are at least {cfg.min_age} years old, the "
        f"least age to have slept; {int(docs['is_sleeping_beauty'].sum())} meet "
        f"every threshold.")
    if len(docs) and old < len(docs) / 4:
        doc_summary += (" Most of the corpus is too recent for a sleep to show: "
                        "its sleeping beauties, if any, are in the references above.")

    blocks = [
        sleeping_beauties_guide(cfg),
        {"type": "subsection", "title": "Intellectual base — cited references",
         "blocks": _population_blocks(refs, REFERENCE, cfg, topic_labels,
                                      last_year, ref_summary)},
        {"type": "subsection", "title": "Corpus documents",
         "blocks": _population_blocks(docs, DOCUMENT, cfg, topic_labels,
                                      last_year, doc_summary)},
    ]

    if cfg.export_annex and export_to:
        os.makedirs(export_to, exist_ok=True)
        path = os.path.join(export_to, "sleeping_beauties.csv")
        annex = pd.concat([refs, docs], ignore_index=True).drop(columns=["counts"])
        annex.rename(columns={"id": "key"}).to_csv(path, index=False)
        blocks.append({"type": "paragraph", "text":
                       f"Every scored work ({len(annex)}) exported to: {path}"})

    return {"title": f"{section_n}. Sleeping beauties", "blocks": blocks}
