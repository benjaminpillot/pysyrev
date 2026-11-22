"""Direct citation: links between corpus documents, topic flows, historiograph."""

import numpy as np
import pandas as pd
import pytest

from pysyrev.core.config import BibNetworkSectionConfig, PaperSelectionConfig
from pysyrev.core.networks import (
    CitationResult, build_citation, flow_profiles, historiograph_nodes,
    topic_citation_flows,
)


def _corpus():
    """Five documents: W1 and W2 cite W0; W3 cites W1 by DOI and W0 twice;
    W4 cites itself, a work outside the corpus and, as a WoS string, W2."""
    return pd.DataFrame({
        "id": [f"https://openalex.org/W{i}" for i in range(5)],
        "doi": [f"https://doi.org/10.1/{i}" for i in range(5)],
        "title": [f"Paper {i}" for i in range(5)],
        "author": ["Smith, John", "Jane Doe", "Lee K", "Ana Silva; Bo Li", None],
        "year": [2010, 2014, 2016, 2020, 2021],
        "cited_by": [100, 50, 40, 10, 2],
        "references": [
            None,
            "https://openalex.org/W0",
            "https://openalex.org/W0; https://openalex.org/W99",
            "https://doi.org/10.1/1; https://openalex.org/W0; https://openalex.org/W0",
            "https://openalex.org/W4; https://openalex.org/W77; "
            "Lee K, 2016, J ENERGY, V1, P2, DOI 10.1/2",
        ],
    })


class TestBuildCitation:

    def test_links_match_by_id_and_by_doi(self):
        r = build_citation(_corpus())
        assert sorted(map(tuple, r.edges.tolist())) == [
            (1, 0), (2, 0), (3, 0), (3, 1), (4, 2)]

    def test_self_citations_and_repeats_are_dropped(self):
        r = build_citation(_corpus())
        assert (4, 4) not in set(map(tuple, r.edges.tolist()))
        assert r.n_edges == 5

    def test_local_counts(self):
        r = build_citation(_corpus())
        assert r.local_citations.tolist() == [3, 1, 1, 0, 0]
        assert r.local_references.tolist() == [0, 1, 1, 2, 1]

    def test_no_reference_no_link(self):
        df = _corpus().assign(references=None)
        r = build_citation(df)
        assert r.n_edges == 0 and r.local_citations.tolist() == [0] * 5


class TestTopicFlows:

    def test_counts_are_directed(self):
        r = CitationResult(node_ids=list("abcd"),
                           edges=np.array([[2, 0], [3, 0], [3, 1], [1, 0]]))
        C, R, ids = topic_citation_flows(r, [0, 0, 1, 1])
        assert ids == [0, 1]
        assert C.tolist() == [[1, 0], [3, 0]]          # topic 1 cites topic 0, never back
        assert R[1, 0] > 0 and R[0, 1] == 0

    def test_nodes_without_topic_are_left_out(self):
        r = CitationResult(node_ids=list("abc"), edges=np.array([[1, 0], [2, 0]]))
        C, _, ids = topic_citation_flows(r, [0, 1, -1])
        assert ids == [0, 1] and C.sum() == 1

    def test_expected_keeps_the_totals(self):
        rng = np.random.default_rng(0)
        edges = rng.integers(0, 30, size=(200, 2))
        edges = edges[edges[:, 0] != edges[:, 1]]
        r = CitationResult(node_ids=list(range(30)), edges=edges)
        C, R, _ = topic_citation_flows(r, [i % 3 for i in range(30)])
        E = np.outer(C.sum(1), C.sum(0)) / C.sum()
        assert np.allclose(R * E, C)

    def test_roles(self):
        C = np.array([[5, 0, 1],
                      [12, 4, 6],
                      [1, 1, 0]])
        p = flow_profiles(C, min_support=10)
        assert p[0]["role"] == "source"       # receives 13, gives 1
        assert p[1]["role"] == "importer"     # gives 18, receives 1
        assert p[2]["role"] == "insufficient"  # 2 + 7 = 9 exchanged
        assert p[0]["kept"] == 5 and p[0]["self_share"] == pytest.approx(5 / 6)


class TestHistoriographNodes:

    def test_most_locally_cited_first_uncited_left_out(self):
        r = build_citation(_corpus())
        nodes = historiograph_nodes(r, top_n=10, cited_by=[100, 50, 40, 10, 2])
        assert nodes.tolist() == [0, 1, 2]     # 1 and 2 tie on local; 1 cited more

    def test_top_n(self):
        r = build_citation(_corpus())
        assert historiograph_nodes(r, top_n=1).tolist() == [0]


class TestCitationPanels:

    def _build(self, **cfg):
        from pysyrev.core.report.sections.networks import _build_citation_subsections
        df = _corpus()
        bt = pd.DataFrame({"id": df["id"], "Topic": [0, 0, 1, 1, -1]})
        return _build_citation_subsections(
            build_citation(df), df, bt, {0: "Solar", 1: "Wind"},
            BibNetworkSectionConfig(citation=cfg or None,
                                    connectivity={"min_support": 1}), None)

    def test_historiograph_and_flows(self):
        subs = self._build()
        assert [s["title"] for s in subs] == ["Citation historiograph",
                                             "Citation flows between topics"]
        hist = subs[0]["blocks"]
        fig = next(b for b in hist if b["type"] == "plotly")["figure"]
        names = {t.name for t in fig.data if t.showlegend is not False}
        assert {"Solar", "Wind"} <= names
        table = next(b for b in hist if b["type"] == "table")
        assert table["rows"][0][0] == "Paper 0" and table["rows"][0][3] == "3"

    def test_labels_follow_n_labels(self):
        fig = next(b for b in self._build(n_labels=1)[0]["blocks"]
                   if b["type"] == "plotly")["figure"]
        text = [t for t in fig.data if t.mode == "text"][0]
        assert list(text.text) == ["Smith 2010"]

    def test_flow_table_roles(self):
        flows = self._build()[1]
        table = next(b for b in flows["blocks"] if b["type"] == "table")
        roles = {r[0]: r[-1] for r in table["rows"]}
        assert roles == {"Solar": "source", "Wind": "importer"}

    def test_no_link_no_panel(self):
        from pysyrev.core.report.sections.networks import _build_citation_subsections
        empty = CitationResult(node_ids=["a"], edges=np.zeros((0, 2), dtype=int))
        assert _build_citation_subsections(empty, _corpus(), None, None,
                                           BibNetworkSectionConfig(), None) == []


def test_short_author():
    from pysyrev.core.report.sections.networks import _short_author
    assert _short_author("Smith, John; Doe, Jane") == "Smith"
    assert _short_author("Lee K") == "Lee"
    assert _short_author("Ana Silva; Bo Li") == "Silva"
    assert _short_author(None) == ""


class TestConfig:

    def test_defaults(self):
        cfg = BibNetworkSectionConfig()
        assert cfg.citation.top_n == 50 and cfg.citation.n_labels == 15

    @pytest.mark.parametrize("bad", [{"top_n": 0}, {"n_labels": -1}, {"top_n": "x"}])
    def test_validation(self, bad):
        with pytest.raises(ValueError):
            BibNetworkSectionConfig(citation=bad)


def test_reading_list_shows_local_citations():
    from pysyrev.core.report.sections.papers import _build_paper_selection_section
    df = _corpus()
    bt = df.assign(Topic=[0, 0, 1, 1, 1], document_type="article")
    cfg = PaperSelectionConfig(min_year=2000, proportion_per_topic=1.0,
                               export_annex=False)
    sec = _build_paper_selection_section(
        bt, None, None, cfg, None, 6,
        local_citations={i: n for i, n in zip(df["id"], [3, 1, 1, 0, 0])})
    table = next(b for b in sec["blocks"] if b["type"] == "table")
    k = table["headers"].index("Loc.")
    assert table["headers"][k - 1] == "Cit."
    loc = {r[2]: r[k] for r in table["rows"]}
    assert loc["Paper 0"] == "3" and loc["Paper 3"] == "0"
    assert len(table["col_widths"]) == len(table["headers"])
