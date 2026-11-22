"""
Direct citation — which corpus documents cite which.

Coupling and co-citation are similarities: symmetric, and blind to who came
first. A direct citation is an arrow from a citing document to a cited one, both
in the corpus, so it carries what they cannot: the direction of the debt, and
time. Three readings of it are offered here:

* :func:`build_citation` — the citation links themselves, with each document's
  **local citations** (how often the corpus cites it) and local references (how
  many corpus documents it cites).
* :func:`topic_citation_flows` — the topic × topic matrix of citation counts,
  rows citing and columns cited, scored against a null that keeps each topic's
  totals: which topics draw on which.
* :func:`flow_profiles` — per topic, the citations kept inside it, given to the
  other topics and received from them.

A reference matches a corpus document by OpenAlex id or by DOI, the two keys
both sources share; a free-text WoS reference without a DOI matches nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from pysyrev.core.bib import ID, REFS, split_references


@dataclass
class CitationResult:
    """The citation links between the documents of a corpus.

    ``edges`` holds one ``(citing, cited)`` row of node indices per link;
    ``node_ids[i]`` is the document behind index ``i``.
    """
    node_ids: List
    edges:    np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=int))

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def local_citations(self) -> np.ndarray:
        """How many corpus documents cite each document."""
        return np.bincount(self.edges[:, 1], minlength=self.n_nodes)

    @property
    def local_references(self) -> np.ndarray:
        """How many corpus documents each document cites."""
        return np.bincount(self.edges[:, 0], minlength=self.n_nodes)


def _keys(token) -> list:
    """The keys a document or a reference can be matched on."""
    from pysyrev.core.references import _as_doi_key, _as_openalex_id

    if not isinstance(token, str) or not token.strip():
        return []
    out = []
    for key in (_as_openalex_id(token), _as_doi_key(token)):
        if key:
            out.append(key)
    return out or [token.strip()]


def build_citation(df, ref_col: str = REFS) -> CitationResult:
    """The citation links between the documents of *df*.

    A document is known by its id and its DOI; a reference cites it when it
    carries either. Self-citations of a document and repeated references are
    dropped.
    """
    node_ids = list(df[ID])
    dois = df["doi"] if "doi" in df.columns else [None] * len(df)
    index = {}
    for i, (nid, doi) in enumerate(zip(node_ids, dois)):
        for key in _keys(nid) + _keys(doi):
            index.setdefault(key, i)

    edges = set()
    for i, val in enumerate(df[ref_col]):
        for tok in split_references(val):
            for key in _keys(tok):
                j = index.get(key)
                if j is not None:
                    if j != i:
                        edges.add((i, j))
                    break
    arr = (np.array(sorted(edges), dtype=int) if edges
           else np.zeros((0, 2), dtype=int))
    return CitationResult(node_ids=node_ids, edges=arr)


def topic_citation_flows(result: CitationResult, topics: Sequence[int]):
    """Citations between topics: counts and observed / expected.

    *topics* gives each node's topic (``-1`` = none, left out). Returns
    ``(C, R, ids)``: ``C[a, b]`` counts the citations from topic ``ids[a]`` to
    topic ``ids[b]``; ``R`` divides it by ``out_a * in_b / total``, what the
    count would be if every topic kept its totals but cited at random. ``1.0``
    is the expected level. The matrix is not symmetric: rows cite, columns are
    cited.
    """
    topics = np.asarray(topics)
    ids = sorted(int(t) for t in set(topics.tolist()) if t >= 0)
    pos = {t: k for k, t in enumerate(ids)}
    C = np.zeros((len(ids), len(ids)))
    for a, b in result.edges:
        ta, tb = int(topics[a]), int(topics[b])
        if ta in pos and tb in pos:
            C[pos[ta], pos[tb]] += 1
    total = C.sum()
    E = (np.outer(C.sum(axis=1), C.sum(axis=0)) / total if total
         else np.zeros_like(C))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(E > 0, C / E, 0.0)
    return C, R, ids


def flow_profiles(C: np.ndarray, min_support: int = 10,
                  lean: float = 1 / 3) -> List[dict]:
    """Per topic of a flow matrix *C*: what it keeps, gives and receives.

    ``given`` counts its citations to the other topics, ``received`` theirs to
    it, ``kept`` the citations inside it (``self_share`` of all it gives).
    ``balance`` = (received − given) / (received + given), in [-1, 1]. Its
    ``role``: ``source`` when the balance exceeds *lean* (the others build on
    it), ``importer`` below −*lean* (it builds on them), ``two-way`` in
    between, and ``insufficient`` under *min_support* exchanged citations.
    """
    out = []
    for a in range(C.shape[0]):
        kept = float(C[a, a])
        given = float(C[a].sum() - kept)
        received = float(C[:, a].sum() - kept)
        exchanged = given + received
        balance = (received - given) / exchanged if exchanged else 0.0
        if exchanged < min_support:
            role = "insufficient"
        elif balance > lean:
            role = "source"
        elif balance < -lean:
            role = "importer"
        else:
            role = "two-way"
        cites = kept + given
        out.append(dict(kept=int(kept), given=int(given), received=int(received),
                        self_share=(kept / cites if cites else None),
                        balance=balance, role=role))
    return out


def historiograph_nodes(result: CitationResult, top_n: int,
                        cited_by: Optional[Sequence[float]] = None) -> np.ndarray:
    """Indices of the *top_n* documents the corpus cites most, best first.

    Documents never cited inside the corpus are left out. Ties go to the more
    cited overall (*cited_by*), then to the node order.
    """
    lcs = result.local_citations
    glob = (np.zeros(result.n_nodes) if cited_by is None
            else np.nan_to_num(np.asarray(cited_by, dtype=float)))
    order = sorted((i for i in range(result.n_nodes) if lcs[i] > 0),
                   key=lambda i: (-lcs[i], -glob[i], i))
    return np.array(order[:top_n], dtype=int)
