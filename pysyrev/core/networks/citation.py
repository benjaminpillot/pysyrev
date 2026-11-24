"""
Direct citation — which corpus documents cite which.

Coupling and co-citation are similarities: symmetric, and blind to who came
first. A direct citation is an arrow from a citing document to a cited one, both
in the corpus, so it carries what they cannot: the direction of the debt, and
time. Three readings of it are offered here:

* :func:`build_citation` — the citation links themselves, with each document's
  **local citations** (how often the corpus cites it) and local references (how
  many corpus documents it cites).
* :func:`citation_flows` — the group × group matrix of citation counts, rows
  citing and columns cited, scored against a quasi-independence null: which
  topics, or which coupling communities, draw on which.
* :func:`flow_profiles` — per group, the citations kept inside it, given to the
  other groups and received from them.
* :func:`main_path` — the search path count of each link and the main path(s):
  the chains of citations most of the field's lineage runs through.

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


def quasi_independence(C: np.ndarray, max_iter: int = 1000,
                       tol: float = 1e-10) -> np.ndarray:
    """Expected off-diagonal counts of *C* under quasi-independence.

    ``E[a, b] = alpha_a * beta_b`` off the diagonal, 0 on it, fitted by
    iterative proportional fitting to the off-diagonal row and column totals
    of *C*. The diagonal plays no part.
    """
    C = np.asarray(C, dtype=float)
    off = C * (1 - np.eye(len(C)))
    given, received = off.sum(axis=1), off.sum(axis=0)
    E = 1 - np.eye(len(C))
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(max_iter):
            rs = E.sum(axis=1)
            E = E * np.where(rs > 0, given / rs, 0.0)[:, None]
            cs = E.sum(axis=0)
            E = E * np.where(cs > 0, received / cs, 0.0)[None, :]
            if np.abs(E.sum(axis=1) - given).max() <= tol * max(1.0, given.max()):
                break
    return E


def citation_flows(result: CitationResult, groups: Sequence[int]):
    """Citations between groups of documents: counts and observed / expected.

    *groups* gives each node's group, ``-1`` for none (left out). Returns
    ``(C, R, ids)``: ``C[a, b]`` counts the citations from group ``ids[a]`` to
    group ``ids[b]``; ``R = C / quasi_independence(C)``, NaN on the diagonal
    and where nothing is expected. Rows cite, columns are cited.
    """
    groups = np.asarray(groups)
    ids = sorted(int(g) for g in set(groups.tolist()) if g >= 0)
    pos = {g: k for k, g in enumerate(ids)}
    C = np.zeros((len(ids), len(ids)))
    for a, b in result.edges:
        ga, gb = int(groups[a]), int(groups[b])
        if ga in pos and gb in pos:
            C[pos[ga], pos[gb]] += 1
    E = quasi_independence(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(E > 0, C / E, np.nan)
    np.fill_diagonal(R, np.nan)
    return C, R, ids


def flow_profiles(C: np.ndarray, min_support: int = 10,
                  lean: float = 1 / 3) -> List[dict]:
    """Per group of a flow matrix *C*: what it keeps, gives and receives.

    ``given`` counts its citations to the other groups, ``received`` theirs to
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


# ---------------------------------------------------------------------------
# Main path analysis
# ---------------------------------------------------------------------------
#
# Knowledge flows against the citation: from the cited document to the citing
# one. Read that way, the citation network is a set of paths from *sources*
# (documents citing nothing in the corpus) to *sinks* (documents nothing in the
# corpus cites). The search path count (SPC) of a link is the number of those
# source-to-sink paths running through it — how much of the field's lineage
# depends on it. A main path follows the heaviest links from a source to a
# sink (Hummon & Doreian 1989; Batagelj 2003; Liu & Lu 2012 for key routes).


@dataclass
class MainPathResult:
    """Search path counts and the main path(s) of a citation network.

    ``arcs`` holds one ``(cited, citing)`` row of node indices per link kept —
    the direction knowledge flows — and ``spc`` the share of all source-to-sink
    paths through each (sums along a path are comparable across networks).
    ``global_path`` and ``paths`` list arc indices: the path with the largest
    total SPC, and the union of it with the best path through each key route.
    ``dropped`` counts the citations removed to break cycles.
    """
    arcs:        np.ndarray
    spc:         np.ndarray
    n_paths:     int
    global_path: List[int]
    paths:       List[int]
    dropped:     int = 0

    @property
    def nodes(self) -> List[int]:
        """Documents on the main path(s), each once."""
        return sorted({int(v) for e in self.paths for v in self.arcs[e]})

    @property
    def global_nodes(self) -> List[int]:
        """Documents on the global main path, from source to sink."""
        if not self.global_path:
            return []
        return [int(self.arcs[self.global_path[0], 0])] + [
            int(self.arcs[e, 1]) for e in self.global_path]


def _acyclic_arcs(result: CitationResult, years=None):
    """The citations as knowledge-flow arcs, with every cycle broken.

    A cycle — two documents citing each other, a preprint and its sources — has
    no source nor sink to count paths from. Inside each strongly connected
    component only the arcs running forward in time (year, then node order)
    are kept; arcs between components never close a cycle. Returns
    ``(arcs, n_dropped)``.
    """
    import igraph as ig

    arcs = result.edges[:, ::-1] if result.n_edges else np.zeros((0, 2), dtype=int)
    if not len(arcs):
        return arcs, 0
    g = ig.Graph(n=result.n_nodes, edges=arcs.tolist(), directed=True)
    comp = np.array(g.connected_components(mode="strong").membership)
    yrs = (np.zeros(result.n_nodes) if years is None
           else np.nan_to_num(np.asarray(years, dtype=float), nan=np.inf))
    rank = np.empty(result.n_nodes, dtype=int)
    rank[np.lexsort((np.arange(result.n_nodes), yrs))] = np.arange(result.n_nodes)
    keep = [(comp[u] != comp[v]) or (rank[u] < rank[v]) for u, v in arcs]
    keep = np.array(keep, dtype=bool)
    return arcs[keep], int((~keep).sum())


def main_path(result: CitationResult, years=None, key_routes: int = 5) -> Optional[MainPathResult]:
    """Search path counts and main path(s) of a citation network.

    The **global main path** is the source-to-sink path whose links carry the
    largest total SPC. Each of the *key_routes* links of highest SPC then adds
    the best source-to-sink path running through it (key-route main path), so a
    field with several lineages shows them all; ``0`` keeps the global path
    alone. *years* (aligned to the nodes) orders the documents when a cycle has
    to be broken. None when there is no citation.
    """
    import igraph as ig

    arcs, dropped = _acyclic_arcs(result, years)
    if not len(arcs):
        return None
    n = result.n_nodes
    g = ig.Graph(n=n, edges=arcs.tolist(), directed=True)
    order = g.topological_sorting(mode="out")
    succ = [[] for _ in range(n)]
    pred = [[] for _ in range(n)]
    for e, (u, v) in enumerate(arcs.tolist()):
        succ[u].append((v, e))
        pred[v].append((u, e))
    linked = [bool(succ[v] or pred[v]) for v in range(n)]

    # Paths from the sources to each node, and from each node to the sinks —
    # exact integers, since path counts grow combinatorially.
    n_in = [0] * n
    for v in order:
        n_in[v] = sum(n_in[u] for u, _ in pred[v]) if pred[v] else 1
    n_out = [0] * n
    for v in reversed(order):
        n_out[v] = sum(n_out[w] for w, _ in succ[v]) if succ[v] else 1
    total = sum(n_out[v] for v in range(n) if linked[v] and not pred[v])
    spc = np.array([n_in[u] * n_out[v] / total for u, v in arcs.tolist()])

    # Best total SPC from a source to each node, and from each node to a sink.
    best_to, back = np.zeros(n), [None] * n
    for v in order:
        for u, e in pred[v]:
            w = best_to[u] + spc[e]
            if back[v] is None or w > best_to[v]:
                best_to[v], back[v] = w, e
    best_from, fwd = np.zeros(n), [None] * n
    for v in reversed(order):
        for w_node, e in succ[v]:
            w = spc[e] + best_from[w_node]
            if fwd[v] is None or w > best_from[v]:
                best_from[v], fwd[v] = w, e

    def through(e):
        """The best source-to-sink path through arc *e*, as arc indices."""
        u, v = arcs[e]
        left, x = [], int(u)
        while back[x] is not None:
            left.append(back[x])
            x = int(arcs[back[x], 0])
        right, x = [], int(v)
        while fwd[x] is not None:
            right.append(fwd[x])
            x = int(arcs[fwd[x], 1])
        return left[::-1] + [e] + right

    value = np.array([best_to[u] + spc[e] + best_from[v]
                      for e, (u, v) in enumerate(arcs.tolist())])
    best = int(np.lexsort((np.arange(len(arcs)), -value))[0])
    global_path = through(best)
    paths = set(global_path)
    for e in np.lexsort((np.arange(len(arcs)), -spc))[:key_routes]:
        paths.update(through(int(e)))
    return MainPathResult(arcs=arcs, spc=spc, n_paths=total,
                          global_path=global_path, paths=sorted(paths),
                          dropped=dropped)
