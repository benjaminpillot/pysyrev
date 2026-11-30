"""
Actors × topics — which actors, and which collaboration communities, work on
which topics.

A paper has one topic (BERTopic, outliers left out) and several actors of each
level; it counts once for each of its actors (full counting). Three readings of
the resulting actor × topic counts ``n[i, t]``:

* **specialization** — ``(n[i, t] / n_i) / p_t``, with ``p_t`` the topic's
  share of the papers carrying the level: the activity index of scientometrics.
  1 is the corpus average; it does not depend on the actor's or the topic's size.
* **profile** — ``n[i, t] / n_i``: how the actor's papers spread over the topics.
* **topic share** — ``n[i, t] / N_t``: the share of the topic's papers the actor
  signs.

Grouping the actors (collaboration communities, say) counts each paper once per
group, however many members sign it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from pysyrev.core.actors import ACTORS


@dataclass
class ActorTopics:
    """Actor (or group) × topic paper counts, and their readings.

    ``counts[i, t]`` is the number of papers of row ``keys[i]`` in topic
    ``topics[t]``; ``row_papers`` the row's papers with a topic,
    ``topic_papers`` the papers of each topic carrying the level and
    ``n_papers`` all of those.
    """
    keys:         List
    names:        List[str]
    topics:       List[int]
    counts:       np.ndarray
    row_papers:   np.ndarray
    topic_papers: np.ndarray
    n_papers:     int

    def profile(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.row_papers[:, None] > 0,
                            self.counts / self.row_papers[:, None], 0.0)

    def topic_share(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.topic_papers[None, :] > 0,
                            self.counts / self.topic_papers[None, :], 0.0)

    def specialization(self) -> np.ndarray:
        p = self.topic_papers / self.n_papers if self.n_papers else self.topic_papers
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(p[None, :] > 0, self.profile() / p[None, :], 0.0)

    def focus(self) -> np.ndarray:
        """1 − normalised entropy of each row's profile: 1 = a single topic,
        0 = spread evenly over all of them."""
        P = self.profile()
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
        k = len(self.topics)
        return 1 - H / np.log(k) if k > 1 else np.ones(len(self.keys))

    def dominant(self) -> Dict:
        """Each row's topic with the most papers (ties: the lowest id)."""
        return {k: self.topics[int(np.argmax(row))]
                for k, row in zip(self.keys, self.counts) if row.sum() > 0}

    def subset(self, rows: Sequence[int]) -> "ActorTopics":
        rows = list(rows)
        return ActorTopics([self.keys[i] for i in rows], [self.names[i] for i in rows],
                           self.topics, self.counts[rows], self.row_papers[rows],
                           self.topic_papers, self.n_papers)


def _pairs(df, level: str, doc_topics: Sequence[int], col: str) -> pd.DataFrame:
    """(doc, key, name, topic) rows: each paper with a topic, once per actor."""
    from pysyrev.core.networks.collaboration import actor_frame

    long = actor_frame(df, level, col=col)
    if long.empty:
        return pd.DataFrame(columns=["doc", "key", "name", "topic"])
    topics = np.asarray(doc_topics, dtype=int)
    long = long.assign(topic=topics[long["doc"].to_numpy(dtype=int)])
    long = long[long["topic"] >= 0]
    return long[["doc", "key", "name", "topic"]].drop_duplicates(["doc", "key"])


def _tabulate(pairs: pd.DataFrame, row_col: str, names: Dict,
              all_pairs: pd.DataFrame) -> Optional[ActorTopics]:
    if pairs.empty:
        return None
    papers = all_pairs.drop_duplicates("doc")
    topics = sorted(int(t) for t in papers["topic"].unique())
    tpos = {t: j for j, t in enumerate(topics)}
    rows = (pairs.groupby(row_col)["doc"].nunique()
            .sort_values(ascending=False, kind="stable"))
    keys = rows.index.tolist()
    rpos = {k: i for i, k in enumerate(keys)}
    C = np.zeros((len(keys), len(topics)))
    for k, t in zip(pairs[row_col], pairs["topic"]):
        C[rpos[k], tpos[int(t)]] += 1
    tp = papers["topic"].value_counts()
    return ActorTopics(keys=keys, names=[names.get(k, str(k)) for k in keys],
                       topics=topics, counts=C, row_papers=C.sum(axis=1),
                       topic_papers=np.array([tp.get(t, 0) for t in topics], dtype=float),
                       n_papers=len(papers))


def actor_topics(df, level: str, doc_topics: Sequence[int],
                 col: str = ACTORS) -> Optional[ActorTopics]:
    """Actor × topic counts at *level*; rows sorted by papers with a topic.

    *doc_topics* gives each row of *df* its topic, ``-1`` for none. ``None``
    when no paper carries both the level and a topic.
    """
    pairs = _pairs(df, level, doc_topics, col)
    names = (pairs.groupby("key")["name"]
             .agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else None)
             .dropna().to_dict()) if not pairs.empty else {}
    return _tabulate(pairs, "key", names, pairs)


def group_topics(df, level: str, doc_topics: Sequence[int], groups: Dict,
                 names: Optional[Dict] = None, col: str = ACTORS) -> Optional[ActorTopics]:
    """Group × topic counts: *groups* maps an actor key to its group (actors
    left out belong to none). A paper counts once per group."""
    pairs = _pairs(df, level, doc_topics, col)
    grouped = pairs.assign(group=pairs["key"].map(groups)).dropna(subset=["group"])
    grouped = grouped.drop_duplicates(["doc", "group"])
    return _tabulate(grouped, "group", names or {}, pairs)
