"""Direct citation: links between corpus documents, topic flows, historiograph."""

import numpy as np
import pandas as pd
import pytest

from pysyrev.core.config import BibNetworkSectionConfig, PaperSelectionConfig
from pysyrev.core.networks import (
    CitationResult, build_citation, flow_profiles, historiograph_nodes,
    main_path, citation_flows, quasi_independence,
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
        C, R, ids = citation_flows(r, [0, 0, 1, 1])
        assert ids == [0, 1]
        assert C.tolist() == [[1, 0], [3, 0]]          # topic 1 cites topic 0, never back
        assert R[1, 0] == pytest.approx(1.0)              # 2 groups: saturated
        assert np.isnan(R[0, 1]) and np.isnan(np.diag(R)).all()

    def test_nodes_without_topic_are_left_out(self):
        r = CitationResult(node_ids=list("abc"), edges=np.array([[1, 0], [2, 0]]))
        C, _, ids = citation_flows(r, [0, 1, -1])
        assert ids == [0, 1] and C.sum() == 1

    def test_expected_keeps_the_totals(self):
        rng = np.random.default_rng(0)
        edges = rng.integers(0, 30, size=(200, 2))
        edges = edges[edges[:, 0] != edges[:, 1]]
        r = CitationResult(node_ids=list(range(30)), edges=edges)
        C, R, _ = citation_flows(r, [i % 4 for i in range(30)])
        E = quasi_independence(C)
        off = C * (1 - np.eye(4))
        assert np.allclose(np.diag(E), 0)
        assert np.allclose(E.sum(1), off.sum(1)) and np.allclose(E.sum(0), off.sum(0))
        mask = ~np.eye(4, dtype=bool)
        assert np.allclose((R * E)[mask], C[mask])

    def test_self_citation_does_not_deflate_the_flows(self):
        # Heavy internal citation, uniform flows between groups: every
        # off-diagonal ratio stays at 1 (the full-table null put them all below).
        C = np.full((4, 4), 5.0)
        np.fill_diagonal(C, 100.0)
        E = quasi_independence(C)
        mask = ~np.eye(4, dtype=bool)
        assert np.allclose(C[mask] / E[mask], 1.0)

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
                                             "Citation main path",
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

    def test_networks_guide_follows_the_main_path_settings(self):
        from pysyrev.core.report.sections.guides import networks_guide
        on = networks_guide(BibNetworkSectionConfig())["text"]
        alone = networks_guide(BibNetworkSectionConfig(citation={"key_routes": 0}))["text"]
        off = networks_guide(BibNetworkSectionConfig(citation={"main_path": False}))["text"]
        assert "search path count" in on and "5 citations of highest SPC" in on
        assert "search path count" in alone and "key routes" not in alone
        assert "main path" not in off

    def test_main_path_can_be_turned_off(self):
        titles = [s["title"] for s in self._build(main_path=False)]
        assert "Citation main path" not in titles and len(titles) == 2

    def test_main_path_table_is_chronological(self):
        sub = self._build()[1]
        table = next(b for b in sub["blocks"] if b["type"] == "table")
        years = [r[0] for r in table["rows"]]
        assert years == sorted(years)
        assert {r[5] for r in table["rows"]} <= {"global", "key route"}

    def test_flow_table_roles(self):
        flows = self._build()[2]
        table = next(b for b in flows["blocks"] if b["type"] == "table")
        roles = {r[0]: r[-1] for r in table["rows"]}
        assert roles == {"Solar": "source", "Wind": "importer"}
        years = {r[0]: r[2] for r in table["rows"]}          # median year
        assert years == {"Solar": "2012", "Wind": "2018"}

    @staticmethod
    def _coupling(labels):
        """A coupling result over the corpus, with the given communities.
        Community 1 = W0 and W1 (the old, cited papers); 0 = W2 and W3."""
        from pysyrev.core.networks.common import NetworkResult
        ids = list(_corpus()["id"])
        return NetworkResult(node_ids=ids, W=np.zeros((5, 5)), labels=np.array(labels),
                             coords=np.zeros((5, 2)), modularity=0.0)

    def _build_with_communities(self, labels, cluster_labels=None):
        from pysyrev.core.report.sections.networks import _build_citation_subsections
        df = _corpus()
        bt = pd.DataFrame({"id": df["id"], "Topic": [0, 0, 1, 1, -1]})
        return _build_citation_subsections(
            build_citation(df), df, bt, None,
            BibNetworkSectionConfig(connectivity={"min_support": 1}), None,
            coupling_result=self._coupling(labels), cluster_labels=cluster_labels)

    def test_community_flows(self):
        subs = self._build_with_communities([1, 1, 0, 0, -1],
                                            cluster_labels={1: "Energy needs"})
        assert subs[-1]["title"] == "Citation flows between coupling communities"
        table = next(b for b in subs[-1]["blocks"] if b["type"] == "table")
        assert table["headers"][0] == "Community"
        rows = {r[0]: r for r in table["rows"]}
        # The tail (-1) is left out; a labelled community carries its label.
        assert set(rows) == {"C0", "C1 · Energy needs"}
        assert rows["C1 · Energy needs"][-1] == "source"
        assert rows["C0"][-1] == "importer"
        text = " ".join(b["text"] for b in subs[-1]["blocks"] if b["type"] == "paragraph")
        assert "high by construction" in text

    def test_no_community_panel_without_two_communities(self):
        subs = self._build_with_communities([0, 0, 0, 0, -1])
        assert subs[-1]["title"] == "Citation flows between topics"

    def test_no_community_panel_without_coupling(self):
        assert self._build()[-1]["title"] == "Citation flows between topics"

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


class TestMainPath:
    """Knowledge flows from cited to citing; paths run from documents citing
    nothing in the corpus to documents nothing cites."""

    @staticmethod
    def _diamond():
        # 2 cites 0 and 1; 3 and 4 cite 2; 5 cites 3 and 4; 6 cites 5;
        # 6 and 7 cite each other (same year): a cycle to break.
        edges = np.array([[2, 0], [2, 1], [3, 2], [4, 2], [5, 3], [5, 4],
                          [6, 5], [7, 6], [6, 7]])
        years = [2000, 2000, 2001, 2002, 2002, 2003, 2004, 2004]
        return CitationResult(node_ids=list(range(8)), edges=edges), years

    def test_search_path_counts(self):
        r, years = self._diamond()
        mp = main_path(r, years=years, key_routes=0)
        assert mp.n_paths == 4                 # 2 sources x 2 branches
        spc = {tuple(a): round(s * mp.n_paths) for a, s in zip(mp.arcs.tolist(), mp.spc)}
        assert spc[(0, 2)] == 2 and spc[(2, 3)] == 2
        assert spc[(5, 6)] == 4 and spc[(6, 7)] == 4   # every path runs through them

    def test_cycles_are_broken_forward_in_time(self):
        r, years = self._diamond()
        mp = main_path(r, years=years)
        assert mp.dropped == 1
        assert (6, 7) in set(map(tuple, mp.arcs.tolist()))   # 6 before 7: kept
        assert (7, 6) not in set(map(tuple, mp.arcs.tolist()))

    def test_global_path_runs_source_to_sink(self):
        r, years = self._diamond()
        mp = main_path(r, years=years, key_routes=0)
        nodes = mp.global_nodes
        assert nodes[0] in (0, 1) and nodes[-1] == 7
        assert nodes[1:] in ([2, 3, 5, 6, 7], [2, 4, 5, 6, 7])
        assert mp.paths == sorted(mp.global_path)

    def test_key_routes_add_the_other_branches(self):
        r, years = self._diamond()
        alone = main_path(r, years=years, key_routes=0)
        routes = main_path(r, years=years, key_routes=8)
        assert set(alone.nodes) < set(routes.nodes) == set(range(8))

    def test_no_citation_no_path(self):
        r = CitationResult(node_ids=["a", "b"], edges=np.zeros((0, 2), dtype=int))
        assert main_path(r) is None


class TestConfig:

    def test_defaults(self):
        cfg = BibNetworkSectionConfig()
        assert cfg.citation.top_n == 50 and cfg.citation.n_labels == 15
        assert cfg.citation.main_path is True and cfg.citation.key_routes == 5

    @pytest.mark.parametrize("bad", [{"top_n": 0}, {"n_labels": -1}, {"top_n": "x"},
                                     {"key_routes": -1}, {"main_path": "yes"}])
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


class TestLocalRelevance:
    """Local citations as a second reading of the relevance axis."""

    @staticmethod
    def _rank(local_weight, local=(0, 0, 9, 0)):
        from pysyrev.core.paper_ranking import top_papers_3axis
        recs = [{"publication_year": 2015, "cited_by_count": c, "local": l,
                 "_text": "solar cooking stove"}
                for c, l in zip((90, 60, 30, 10), local)]
        out = top_papers_3axis(recs, [0] * 4, np.ones((4, 4)) - np.eye(4), n=10,
                               current_year=2024, typicality=[0.5] * 4,
                               local_key="local", local_weight=local_weight,
                               text_of=lambda r: r["_text"])
        return {r["index"]: r for r in out[0]}

    def test_zero_weight_is_global_only(self):
        rows = self._rank(0.0)
        assert rows[0]["relevance"] == 1.0 and rows[2]["relevance_local"] is None

    def test_local_citations_lift_a_paper(self):
        glob, mixed = self._rank(0.0), self._rank(0.5)
        assert mixed[2]["relevance"] > glob[2]["relevance"]
        assert mixed[2]["relevance_local"] == 1.0
        assert mixed[2]["relevance"] == pytest.approx(
            0.5 * mixed[2]["relevance_global"] + 0.5 * mixed[2]["relevance_local"])

    def test_full_weight_is_local_only(self):
        rows = self._rank(1.0)
        assert rows[2]["relevance"] == 1.0

    def test_composite_scores_take_the_local_citations(self, ):
        from pysyrev.core.report.sections.papers import _composite_scores
        from pysyrev.core.networks.common import NetworkResult
        ids = [f"W{i}" for i in range(4)]
        bt = pd.DataFrame({"id": ids, "Topic": [0] * 4, "year": [2015] * 4,
                           "cited_by": [90, 60, 30, 10], "Document": ["solar"] * 4})
        coup = NetworkResult(node_ids=ids, W=np.ones((4, 4)) - np.eye(4),
                             labels=np.zeros(4, dtype=int), coords=np.zeros((4, 2)),
                             modularity=0.0)
        loc = {"W2": 9}
        base = _composite_scores(coup, bt, current_year=2024, local_citations=loc)
        mixed = _composite_scores(coup, bt, current_year=2024, local_citations=loc,
                                  local_weight=0.5)
        assert base["W2"]["relevance_local"] is None
        assert mixed["W2"]["relevance"] > base["W2"]["relevance"]

    @pytest.mark.parametrize("bad", [-0.1, 1.5, "half", True])
    def test_weight_validation(self, bad):
        from pysyrev.core.config import CompositeConfig
        with pytest.raises(ValueError):
            CompositeConfig(local_weight=bad)

    def test_guide_says_so_only_when_used(self):
        from pysyrev.core.report.sections.guides import paper_selection_guide
        cfg = PaperSelectionConfig(selection_by="composite")
        on = paper_selection_guide(cfg, composite_used=True, local_used=True)["text"]
        off = paper_selection_guide(cfg, composite_used=True, local_used=False)["text"]
        assert "<i>local</i> ones" in on and "50% of the axis" in on
        assert "<i>local</i>" not in off
