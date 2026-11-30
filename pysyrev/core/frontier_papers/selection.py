"""
Which papers each metric points at.

A family ranks the corpus papers it can score on one metric, oriented so that
higher means *more* of what the family looks for, and keeps the best
``n_per_family``. A paper can be a candidate of several families. Each
candidate carries its score and its percentile within the family — the
LLM then checks, family by family, whether the paper is what the metric says
(:mod:`.verification`).

Eligibility keeps the metrics where they mean something: a disruption index
from two citing papers, or a diversity over three references, would be noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

ORIGINAL, DISRUPTIVE, FIELDS, TOPICS = ("original", "disruptive",
                                        "interdisciplinary_fields",
                                        "interdisciplinary_topics")


@dataclass(frozen=True)
class Family:
    metric:  str          # column of the metrics table
    sign:    int          # +1: high = more of it; −1: low = more of it
    claim:   str          # what a high rank means, in a few words


FAMILIES: Dict[str, Family] = {
    ORIGINAL:   Family("uzzi_novelty", -1,
                       "original: its references combine journals rarely cited together"),
    DISRUPTIVE: Family("disruption", +1,
                       "disruptive: it is cited instead of the works it builds on"),
    FIELDS:     Family("rao_stirling", +1,
                       "interdisciplinary: its references span distant fields"),
    TOPICS:     Family("topic_rao_stirling", +1,
                       "across topics: the topic model splits it between distant topics"),
}


@dataclass
class SelectionParams:
    """``n_per_family``: candidates kept per family. ``min_citations``:
    papers citing a paper (``n_i + n_j`` of its CD index) before its
    disruption is ranked. ``min_disruption``: a disruptive candidate must at
    least lean that way (``> 0``: more papers cite it alone than with its
    references)."""
    n_per_family:   int = 10
    min_citations:  int = 5
    min_disruption: float = 0.0
    families:             tuple = tuple(FAMILIES)

    def __post_init__(self):
        unknown = set(self.families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}; "
                             f"choose among {list(FAMILIES)}")


def _eligible(table: pd.DataFrame, family: str, params: SelectionParams) -> pd.Series:
    ok = table[FAMILIES[family].metric].notna()
    if family == DISRUPTIVE:
        ok &= table["cd_citations"] >= params.min_citations
        ok &= table["disruption"] > params.min_disruption
    return ok


def select_candidates(table: pd.DataFrame,
                      params: Optional[SelectionParams] = None) -> pd.DataFrame:
    """One row per (paper, family) selected: ``id``, ``family``, ``metric``,
    ``value`` (the raw metric), ``score`` (oriented: higher = more),
    ``percentile`` within the papers the family could score, ``rank``, and
    ``n_scored``. Best first within each family."""
    params = params or SelectionParams()
    rows = []
    for name in params.families:
        fam = FAMILIES[name]
        scored = table[table[fam.metric].notna()]
        score_all = fam.sign * scored[fam.metric].astype(float)
        pct = score_all.rank(pct=True, method="average")
        pool = scored[_eligible(scored, name, params)].copy()
        pool["score"] = fam.sign * pool[fam.metric].astype(float)
        pool = pool.sort_values(["score", "id"], ascending=[False, True]
                                ).head(params.n_per_family)
        for rank, (idx, row) in enumerate(pool.iterrows(), start=1):
            rows.append({"id": row["id"], "family": name, "metric": fam.metric,
                         "value": float(row[fam.metric]), "score": float(row["score"]),
                         "percentile": float(pct.loc[idx]), "rank": rank,
                         "n_scored": int(len(scored))})
    return pd.DataFrame(rows, columns=["id", "family", "metric", "value", "score",
                                       "percentile", "rank", "n_scored"])
