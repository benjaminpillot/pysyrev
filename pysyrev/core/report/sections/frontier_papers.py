"""Frontier papers: original, disruptive and interdisciplinary papers pointed at
by publication metrics, each checked by an LLM against its abstract.

Two steps, so the live report can redraw the section without a request:

* :func:`collect_frontier_data` — the expensive part, run once: OpenAlex
  records, the metrics, the candidates and the LLM's verdicts
  (:func:`pysyrev.core.frontier_papers.find_frontier_papers`, cached);
* :func:`_build_frontier_papers_section` — the tables and the figure.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from pysyrev.core.report.sections.common import _short_label, _topic_label
from pysyrev.core.report.sections.guides import frontier_papers_guide

FAMILY_TITLES = {
    "original":                 "Original",
    "disruptive":               "Disruptive",
    "interdisciplinary_fields": "Interdisciplinary (fields)",
    "interdisciplinary_topics": "Across topics",
}
FAMILY_METRIC_TEXT = {
    "original":                 "Uzzi novelty (10th percentile z-score; lower = more atypical)",
    "disruptive":               "CD index",
    "interdisciplinary_fields": "Rao-Stirling diversity of the references' fields",
    "interdisciplinary_topics": "Rao-Stirling diversity of the topic mix",
}
UNVERIFIED = "unverified"
VERDICT_ORDER = ["confirmed", "partly", "undetermined", "refuted", UNVERIFIED]


@dataclass
class FrontierData:
    """What the section draws, collected once."""
    result:     object               # FrontierResult
    papers:     Dict[str, dict]      # W-id -> title, year, doi
    n_documents: int
    verified:   bool
    families:   List[str]
    subject:    Optional[str] = None  # the field the LLM judged against
    subject_from: Optional[str] = None  # where it came from, for the reader


def _papers(df: pd.DataFrame) -> Dict[str, dict]:
    from pysyrev.core.references import _as_openalex_id, _normalize_doi_value

    out = {}
    for row in df.to_dict("records"):
        w = _as_openalex_id(row.get("id")) if isinstance(row.get("id"), str) else None
        if not w:
            continue
        year = row.get("year")
        doi = row.get("doi")
        out[w] = {"title": row.get("title"),
                  "year": None if pd.isna(year) else int(year),
                  "doi": _normalize_doi_value(doi) if isinstance(doi, str) else None}
    return out


def collect_frontier_data(df: pd.DataFrame, cfg, bertopic_results, topic_labels,
                          llm_config, run_dir: str, review_criteria: Optional[str] = None,
                          show_progress: bool = True) -> Optional[FrontierData]:
    """Run the frontier-papers pipeline on the reviewed corpus *df* (its raw
    ``references``, which hold the OpenAlex ids). ``None`` when no paper could
    be scored.

    The LLM is told the review's field: the section's ``scope`` when set,
    else *review_criteria* (the ``review`` stage's inclusion criteria)."""
    from pysyrev.core.api.openalex_client import OpenAlexClient
    from pysyrev.core import frontier_papers as FP

    verified = bool(cfg.verify and llm_config is not None)
    if cfg.verify and llm_config is None:
        print("[report] frontier papers: no `llm` section, the candidates are "
              "listed without the LLM's check.")
    client = OpenAlexClient(api_key=cfg.openalex.api_key, email=cfg.openalex.email)
    cache_dir = cfg.openalex.cache_dir or os.path.join(run_dir, "frontier_papers")
    criteria = " ".join((review_criteria or "").split()) or None
    scope = cfg.scope or None
    subject, subject_from = ((scope, "the section's scope") if scope else
                             (criteria, "the review's inclusion criteria") if criteria else
                             (None, None))
    result = FP.find_frontier_papers(
        df, client, llm_config=llm_config if verified else None,
        bertopic_results=bertopic_results, topic_labels=topic_labels, scope=scope,
        criteria=None if scope else criteria, cache_dir=cache_dir,
        metric_params=FP.MetricParams(field_level=cfg.field_level, min_refs=cfg.min_refs,
                                      uzzi_samples=cfg.uzzi_samples),
        selection_params=FP.SelectionParams(n_per_family=cfg.n_per_family,
                                            min_citations=cfg.min_citations,
                                            families=tuple(cfg.families)),
        background=cfg.background, background_size=cfg.background_size,
        disruption_scope=cfg.disruption_scope, llm_min_tokens=cfg.min_llm_tokens,
        show_progress=show_progress)
    if result.metrics.table.empty:
        return None
    return FrontierData(result=result, papers=_papers(df), n_documents=len(df),
                        verified=verified, families=list(cfg.families),
                        subject=subject if verified else None,
                        subject_from=subject_from if verified else None)


# =============================================================================
# Layout
# =============================================================================

def _verdict(v) -> str:
    return v if isinstance(v, str) and v else UNVERIFIED


def _paper_cell(pid: str, papers: dict, max_len: int = 120) -> str:
    p = papers.get(pid, {})
    title = p.get("title") if isinstance(p.get("title"), str) else pid
    year = f" ({p['year']})" if p.get("year") else ""
    doi = f" — {p['doi']}" if p.get("doi") else ""
    return _short_label(title, max_len=max_len) + year + doi


def _topic_cell(topic, topic_labels) -> str:
    if topic is None or pd.isna(topic) or int(topic) < 0:
        return "-"
    return f"{int(topic)}. {_short_label(_topic_label(int(topic), topic_labels), 28)}"


def _metric_cell(row) -> str:
    v = row["value"]
    txt = f"{v:.2f}" if row["family"] == "original" else f"{v:.3f}"
    return f"{txt} (#{int(row['rank'])}/{int(row['n_scored'])})"


def _candidate_rows(data: FrontierData, topic_labels) -> pd.DataFrame:
    """Candidates joined with their metrics, plus the cells the tables show."""
    from pysyrev.core.frontier_papers.verification import claim

    res = data.result
    cands = res.candidates.copy()
    if "verdict" not in cands.columns:
        for c in ("verdict", "llm_verdict", "evidence", "evidence_found", "rationale",
                  "confidence"):
            cands[c] = None
    by_id = res.metrics.table.set_index("id")
    facts, topics = [], []
    for row in cands.to_dict("records"):
        merged = {**by_id.loc[row["id"]].to_dict(), **row}
        facts.append(claim(row["family"], merged, res.metrics.evidence.get(row["id"], {}),
                           topic_labels)[1])
        topics.append(merged.get("topic"))
    cands["facts"] = facts
    cands["topic"] = topics
    cands["verdict_shown"] = [_verdict(v) for v in cands["verdict"]]
    return cands


def _summary_table(cands: pd.DataFrame, data: FrontierData) -> dict:
    table = data.result.metrics.table
    from pysyrev.core.frontier_papers.selection import FAMILIES
    rows = []
    for fam in data.families:
        g = cands[cands["family"] == fam]
        counts = g["verdict_shown"].value_counts()
        scored = int(table[FAMILIES[fam].metric].notna().sum())
        rows.append([FAMILY_TITLES[fam], str(scored), str(len(g))]
                    + [str(int(counts.get(v, 0))) for v in VERDICT_ORDER])
    return {"type": "table", "title": "What the LLM made of each family",
            "headers": ["Family", "Scored", "Candidates", "Confirmed", "Partly",
                        "Undetermined", "Refuted", "Unverified"],
            "rows": rows, "col_widths": [4.0, 1.6, 1.9, 2.0, 1.6, 2.4, 1.7, 1.8]}


def _confirmed_table(cands: pd.DataFrame, data: FrontierData, topic_labels) -> Optional[dict]:
    good = cands[cands["verdict_shown"].isin(["confirmed", "partly"])]
    if good.empty:
        return None
    rows = []
    order = (good.assign(c=good["verdict_shown"].eq("confirmed"))
             .groupby("id")["c"].sum().sort_values(ascending=False).index)
    for pid in order:
        g = good[good["id"] == pid]
        conf = ", ".join(FAMILY_TITLES[f] for f in g.loc[g["verdict_shown"] == "confirmed",
                                                           "family"])
        part = ", ".join(FAMILY_TITLES[f] for f in g.loc[g["verdict_shown"] == "partly",
                                                         "family"])
        rows.append([_paper_cell(pid, data.papers), _topic_cell(g["topic"].iloc[0], topic_labels),
                     conf or "-", part or "-"])
    return {"type": "table", "title": f"Papers the LLM confirmed ({len(rows)})",
            "headers": ["Paper", "Topic", "Confirmed as", "Partly as"],
            "rows": rows, "col_widths": [8.0, 3.0, 3.0, 3.0]}


def _family_tables(g: pd.DataFrame, data: FrontierData, topic_labels, title: str) -> List[dict]:
    """The candidates of one family: in full for the HTML page, narrowed for the PDF."""
    full, pdf = [], []
    for k, row in enumerate(g.to_dict("records"), start=1):
        quote = row.get("evidence") if isinstance(row.get("evidence"), str) else ""
        found = row.get("evidence_found")
        if quote and found is not None and not pd.isna(found) and not bool(found):
            quote += " [not found in the abstract]"
        why = row.get("rationale") if isinstance(row.get("rationale"), str) else "-"
        full.append([str(k), _paper_cell(row["id"], data.papers),
                     _topic_cell(row["topic"], topic_labels), _metric_cell(row),
                     row["facts"], row["verdict_shown"], quote or "-", why])
        pdf.append([str(k), _paper_cell(row["id"], data.papers, max_len=90),
                    _metric_cell(row), row["verdict_shown"], why])
    return [
        {"type": "table", "title": title, "only": "html",
         "headers": ["#", "Paper", "Topic", "Metric (rank)", "What the metric saw",
                     "Verdict", "Quote", "Why"],
         "rows": full, "col_widths": [0.5, 3.4, 1.6, 1.4, 3.2, 1.2, 3.0, 2.7]},
        {"type": "table", "title": title, "only": "pdf",
         "headers": ["#", "Paper", "Metric", "Verdict", "Why"],
         "rows": pdf, "col_widths": [0.6, 5.6, 2.0, 2.2, 6.6]},
    ]


_COLOURS = {"confirmed": "#117733", "partly": "#DDCC77", "undetermined": "#888888",
            "refuted": "#CC6677", UNVERIFIED: "#332288"}


def _uzzi_figure(table: pd.DataFrame, cands: pd.DataFrame, papers: dict):
    """Novelty against conventionality, every paper, the original candidates
    coloured by verdict (Uzzi's quadrants)."""
    import plotly.graph_objects as go

    t = table.dropna(subset=["uzzi_novelty", "uzzi_conventionality"])
    if t.empty:
        return None
    fig = go.Figure(go.Scatter(
        x=t["uzzi_novelty"], y=t["uzzi_conventionality"], mode="markers",
        marker={"color": "#BBBBBB", "size": 6}, name="Corpus papers",
        text=[_paper_cell(i, papers, 80) for i in t["id"]],
        hovertemplate="%{text}<br>novelty %{x:.2f}, conventionality %{y:.2f}<extra></extra>"))
    orig = cands[cands["family"] == "original"].merge(
        t[["id", "uzzi_conventionality"]], on="id", how="inner")
    for verdict in VERDICT_ORDER:
        g = orig[orig["verdict_shown"] == verdict]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(
            x=g["value"], y=g["uzzi_conventionality"], mode="markers",
            marker={"color": _COLOURS[verdict], "size": 11, "symbol": "diamond",
                    "line": {"width": 1, "color": "#333333"}},
            name=f"Candidate — {verdict}",
            text=[_paper_cell(i, papers, 80) for i in g["id"]],
            hovertemplate="%{text}<br>novelty %{x:.2f}, conventionality %{y:.2f}<extra></extra>"))
    fig.add_vline(x=0, line={"dash": "dot", "color": "#888888"})
    fig.update_layout(title="Novelty against conventionality (Uzzi et al. 2013)",
                      xaxis_title="Novelty — 10th percentile z (left: atypical combinations)",
                      yaxis_title="Conventionality — median z",
                      width=900, height=550, legend={"orientation": "h", "y": -0.2})
    return fig


def _build_frontier_papers_section(data: FrontierData, cfg, topic_labels, export_to,
                                   section_n) -> dict:
    """Section — frontier papers, family by family, with the LLM's verdicts."""
    cands = _candidate_rows(data, topic_labels)
    table = data.result.metrics.table
    level = cfg.field_level
    blocks = [frontier_papers_guide(cfg, data.verified, level, data.subject,
                                    data.subject_from),
              {"type": "paragraph", "text": (
                  f"{len(table)} of the {data.n_documents} corpus papers have an "
                  f"OpenAlex id and were scored; {len(cands)} candidates over "
                  f"{len(data.families)} families"
                  + (", each checked by the LLM." if data.verified else "."))},
              _summary_table(cands, data)]
    confirmed = _confirmed_table(cands, data, topic_labels)
    if confirmed is not None:
        blocks.append(confirmed)
    elif data.verified:
        blocks.append({"type": "paragraph",
                       "text": "The LLM confirmed none of the candidates."})

    shown = set(cfg.show_verdicts) | ({UNVERIFIED} if not data.verified else set())
    for fam in data.families:
        g = cands[cands["family"] == fam]
        sub: List[dict] = [{"type": "paragraph", "text": (
            f"{FAMILY_METRIC_TEXT[fam]}: the {len(g)} best of the papers it could "
            f"score.")}]
        if fam == "original":
            fig = _uzzi_figure(table, cands, data.papers)
            if fig is not None:
                sub.append({"type": "plotly", "figure": fig, "caption": (
                    "Every corpus paper with enough references of a known journal; "
                    "diamonds: the original candidates, coloured by the LLM's verdict. "
                    "Uzzi et al. found the highest-impact papers combine a familiar "
                    "core (high conventionality) with a tail of atypical pairs "
                    "(novelty below 0).")})
        g = g[g["verdict_shown"].isin(shown)]
        if g.empty:
            sub.append({"type": "paragraph",
                        "text": "No candidate with the verdicts shown "
                                f"({', '.join(cfg.show_verdicts)})."})
        else:
            sub += _family_tables(g, data, topic_labels,
                                  f"{FAMILY_TITLES[fam]} candidates ({len(g)})")
        blocks.append({"type": "subsection", "title": FAMILY_TITLES[fam], "blocks": sub})

    if cfg.export_annex and export_to:
        os.makedirs(export_to, exist_ok=True)
        mpath = os.path.join(export_to, "frontier_metrics.csv")
        cpath = os.path.join(export_to, "frontier_candidates.csv")
        titles = {k: v.get("title") for k, v in data.papers.items()}
        table.assign(title=table["id"].map(titles)).to_csv(mpath, index=False)
        cands.drop(columns=["verdict_shown"]).assign(
            title=cands["id"].map(titles)).to_csv(cpath, index=False)
        blocks.append({"type": "paragraph", "text":
                       f"Metrics of every paper exported to: {mpath}; the candidates "
                       f"and the LLM's answers to: {cpath}"})
    return {"title": f"{section_n}. Frontier papers", "blocks": blocks}
