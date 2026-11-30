"""
Frontier papers: the original, disruptive and interdisciplinary papers of a
corpus, pointed at by publication metrics and checked by an LLM.

1. :mod:`.works` — the cited works completed from OpenAlex (year, journal,
   field), and a background for Uzzi's null;
2. :mod:`.metrics` — pySciSci's publication metrics on the corpus: novelty
   and conventionality (Uzzi), disruption (CD index), interdisciplinarity
   over fields (Rao-Stirling, Simpson, Shannon) and over the review's topics;
3. :mod:`.selection` — the best papers of each family;
4. :mod:`.verification` — an LLM reads each one and confirms, qualifies or
   refutes what its metric says.

:func:`find_frontier_papers` runs the four steps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from pysyrev.core.frontier_papers.citations import global_disruption
from pysyrev.core.frontier_papers.metrics import (METRICS, MetricParams, MetricResult,
                                                  corpus_links, frontier_metrics)
from pysyrev.core.frontier_papers.selection import (DISRUPTIVE, FAMILIES, FIELDS,
                                                    ORIGINAL, TOPICS, SelectionParams,
                                                    select_candidates)
from pysyrev.core.frontier_papers.verification import VERDICTS, verify_candidates
from pysyrev.core.frontier_papers.works import (background_strata, fetch_background,
                                                fetch_works)

__all__ = ["find_frontier_papers", "FrontierResult", "MetricParams", "SelectionParams",
           "FAMILIES", "ORIGINAL", "DISRUPTIVE", "FIELDS", "TOPICS", "METRICS",
           "VERDICTS", "frontier_metrics", "select_candidates", "verify_candidates",
           "fetch_works", "fetch_background", "global_disruption"]


@dataclass
class FrontierResult:
    metrics:    MetricResult        # every corpus paper's metrics
    candidates: pd.DataFrame        # one row per (paper, family) kept, with the LLM verdict


def _papers(docs: pd.DataFrame) -> dict:
    """``{W-id: {"title", "abstract", "year"}}`` of the corpus papers."""
    from pysyrev.core.references import _as_openalex_id

    out = {}
    for row in docs.to_dict("records"):
        w = _as_openalex_id(row.get("id")) if isinstance(row.get("id"), str) else None
        if w:
            year = row.get("year")
            out[w] = {"title": row.get("title"), "abstract": row.get("abstract"),
                      "year": None if pd.isna(year) else int(year)}
    return out


def find_frontier_papers(docs: pd.DataFrame, client, llm_config=None,
                         bertopic_results: Optional[pd.DataFrame] = None,
                         topic_labels: Optional[dict] = None,
                         scope: Optional[str] = None,
                         criteria: Optional[str] = None,
                         cache_dir: Optional[str] = None,
                         metric_params: Optional[MetricParams] = None,
                         selection_params: Optional[SelectionParams] = None,
                         background: bool = True, background_size: int = 400,
                         disruption_scope: str = "global",
                         llm_min_tokens: int = 4000,
                         background_coverage: float = 0.9,
                         ref_col: str = "references",
                         show_progress: bool = True) -> FrontierResult:
    """The four steps on one corpus.

    *docs*: the reviewed corpus (``id``, ``year``, ``title``, ``abstract``,
    *ref_col* with OpenAlex work ids). *client*: an
    :class:`~pysyrev.core.api.openalex_client.OpenAlexClient`.
    *llm_config*: the LLM settings (the ``llm`` config section); ``None``
    skips the verification. *bertopic_results* / *topic_labels*: the topic
    model's documents and labels (topic interdisciplinarity, and the topic
    names the LLM sees). *scope*: the review's subject, in a few words, and
    *criteria*: its inclusion criteria, both for the LLM (the field each paper
    is judged against; either or both may be given). *cache_dir*: where the OpenAlex records, the background and the
    LLM answers are kept (``works.json``, ``background.json``,
    ``disruption.json``, ``verification.json``). *background*: widen Uzzi's
    null with *background_size* OpenAlex articles of the corpus's main
    subfields. *disruption_scope*: ``"global"`` (the CD index over OpenAlex,
    three count requests per paper) or ``"local"`` (the corpus's citations
    only). *llm_min_tokens*: the least output budget per LLM answer.
    """
    if disruption_scope not in ("global", "local"):
        raise ValueError(f"disruption_scope must be 'global' or 'local', "
                         f"got {disruption_scope!r}")
    metric_params = metric_params or MetricParams()

    def path(name):
        return os.path.join(cache_dir, name) if cache_dir else None

    ids, refsets, years = corpus_links(docs, ref_col)
    wanted = set(ids) | {r for refs in refsets for r in refs}
    works = fetch_works(wanted, client, cache_path=path("works.json"),
                        show_progress=show_progress)

    bg = None
    if background:
        strata = background_strata([years[i] for i in ids],
                                   [(works.get(i) or {}).get("subfield") for i in ids],
                                   background_size, background_coverage)
        bg = fetch_background(strata, ids, client, works, min_refs=metric_params.min_refs,
                              seed=metric_params.seed, cache_path=path("background.json"),
                              show_progress=show_progress)

    global_cd = (global_disruption(ids, refsets, years, client,
                                   cache_path=path("disruption.json"),
                                   show_progress=show_progress)
                 if disruption_scope == "global" else None)
    metrics = frontier_metrics(docs, works, bertopic_results, metric_params, bg, ref_col,
                               global_cd=global_cd)
    candidates = select_candidates(metrics.table, selection_params)
    if llm_config is not None and len(candidates):
        candidates = verify_candidates(candidates, metrics.table, _papers(docs),
                                       metrics.evidence, llm_config, topic_labels, scope,
                                       criteria=criteria,
                                       cache_path=path("verification.json"),
                                       show_progress=show_progress,
                                       min_tokens=llm_min_tokens)
    return FrontierResult(metrics=metrics, candidates=candidates)
