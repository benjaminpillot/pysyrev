"""Actors × topics: counts, readings, schools, and the report panels."""

import json

import numpy as np
import pandas as pd
import pytest

from pysyrev.core.config import ActorsSectionConfig, ActorTopicsConfig
from pysyrev.core.networks import actor_topics, group_topics


def _paper(insts, pid):
    return {"id": pid, "year": 2020, "cited_by": 0, "actors": json.dumps({
        "authors": [], "countries": ["FR"],
        "institutions": [{"key": f"name:{i}", "name": i.upper(), "country": "FR"}
                         for i in insts]})}


@pytest.fixture
def small():
    # a: 3 papers in topic 0, 1 in topic 1; b: 2 in topic 1 (one with a); c: an
    # outlier paper only.
    rows = [_paper(["a"], "W0"), _paper(["a"], "W1"), _paper(["a"], "W2"),
            _paper(["a", "b"], "W3"), _paper(["b"], "W4"), _paper(["c"], "W5")]
    return pd.DataFrame(rows), [0, 0, 0, 1, 1, -1]


class TestActorTopics:
    def test_counts_and_readings(self, small):
        df, topics = small
        at = actor_topics(df, "institution", topics)
        assert at.keys == ["name:a", "name:b"]            # c: outlier only
        assert at.topics == [0, 1]
        assert at.counts.tolist() == [[3, 1], [0, 2]]
        assert at.topic_papers.tolist() == [3, 2] and at.n_papers == 5
        assert at.profile()[0].tolist() == [0.75, 0.25]
        assert at.topic_share()[0].tolist() == [1.0, 0.5]
        # a: 75 % of its papers in topic 0, which holds 60 % of the corpus.
        assert at.specialization()[0, 0] == pytest.approx(0.75 / 0.6)
        assert at.dominant() == {"name:a": 0, "name:b": 1}
        assert at.names == ["A", "B"]

    def test_focus(self, small):
        df, topics = small
        at = actor_topics(df, "institution", topics)
        assert at.focus()[1] == pytest.approx(1.0)        # b: a single topic
        assert 0 < at.focus()[0] < 1

    def test_a_paper_counts_once_per_group(self, small):
        df, topics = small
        gt = group_topics(df, "institution", topics, {"name:a": 7, "name:b": 7})
        assert gt.keys == [7]
        assert gt.counts.tolist() == [[3, 2]]             # W3 counted once

    def test_no_topic_no_table(self, small):
        df, _ = small
        assert actor_topics(df, "institution", [-1] * len(df)) is None


class TestConfig:
    def test_defaults(self):
        cfg = ActorsSectionConfig()
        assert cfg.topics.levels == ["institution", "author"]
        assert cfg.topics.metric == "specialization"
        assert cfg.network.color_by == "community"

    @pytest.mark.parametrize("kw", [dict(metric="lift"), dict(levels=["lab"]),
                                    dict(max_actors=0)])
    def test_refuses(self, kw):
        with pytest.raises(ValueError):
            ActorTopicsConfig(**kw)


def _schools():
    """Three groups of four institutions, each on its own topic(s)."""
    rng = np.random.default_rng(1)
    rows, topics = [], []
    for d in range(240):
        s = d % 3
        insts = rng.choice(range(s * 4, s * 4 + 4), size=2, replace=False)
        rows.append(_paper([f"i{i}" for i in insts], f"W{d}"))
        topics.append([0, 1, int(rng.choice([2, 3]))][s] if rng.random() > .15
                      else int(rng.integers(0, 4)))
    return pd.DataFrame(rows), pd.DataFrame({"id": [r["id"] for r in rows],
                                             "Topic": topics})


class TestSection:
    def _build(self, **topics):
        from pysyrev.core.report.sections.actors import _build_actors_section

        df, bt = _schools()
        cfg = ActorsSectionConfig(levels=["institution"])
        cfg.network.color_by = "topic"
        for k, v in topics.items():
            setattr(cfg.topics, k, v)
        return _build_actors_section(df, cfg, None, 1, network_cache={},
                                     bertopic_results=bt,
                                     topic_labels={i: f"T{i}" for i in range(4)})

    def _sub(self, section, title):
        return next(b for b in section["blocks"] if b.get("title") == title)

    def test_schools_are_found(self):
        sub = self._sub(self._build(levels=["institution"]), "Institutions and topics")
        figs = [b for b in sub["blocks"] if b["type"] == "plotly"]
        assert len(figs) == 2                            # actors, communities
        assert len(figs[0]["figure"].layout.updatemenus[0].buttons) == 3
        schools = next(b for b in sub["blocks"] if b.get("title", "").startswith("Schools"))
        main = sorted(r[4].split(" ")[0] for r in schools["rows"])
        assert main == ["T0", "T1", "T2"] or main == ["T0", "T1", "T3"]
        leading = next(b for b in sub["blocks"]
                       if b.get("title", "").startswith("Leading"))
        assert len(leading["rows"]) == 4

    def test_actor_rows_follow_the_communities(self):
        sub = self._sub(self._build(levels=["institution"]), "Institutions and topics")
        y = list(next(b for b in sub["blocks"] if b["type"] == "plotly")["figure"].data[0].y)
        comms = [label.rsplit("C", 1)[1] for label in y]
        assert comms == sorted(comms)

    def test_network_coloured_by_topic(self):
        sub = self._sub(self._build(levels=["institution"]), "Institutions")
        fig = next(b for b in sub["blocks"] if b["type"] == "plotly")["figure"]
        assert {t.name for t in fig.data if t.name} >= {"T0", "T1"}

    def test_a_level_outside_the_rankings_still_gets_its_panel(self):
        section = self._build(levels=["institution", "country"])
        titles = [b.get("title") for b in section["blocks"]]
        assert "Countries and topics" in titles and "Countries" not in titles

    def test_disabled(self):
        titles = [b.get("title") for b in self._build(enabled=False)["blocks"]]
        assert not any(t and t.endswith("and topics") for t in titles)

    def test_without_topics_the_section_is_unchanged(self):
        from pysyrev.core.report.sections.actors import _build_actors_section

        df, _ = _schools()
        section = _build_actors_section(df, ActorsSectionConfig(levels=["institution"]),
                                        None, 1)
        assert [b.get("title") for b in section["blocks"]
                if b.get("type") == "subsection"] == ["Institutions"]


def test_the_pdf_drops_the_buttons(tmp_path, monkeypatch):
    from pysyrev.core.report.engine import PlotlyAssetManager
    from pysyrev.core.report.figures import plot_actor_topic_matrix

    C = np.array([[3, 0], [1, 2]])
    fig = plot_actor_topic_matrix(C, {k: C / 2 for k in
                                      ("specialization", "profile", "topic_share")},
                                  ["a", "b"], ["t0", "t1"])
    seen = []
    monkeypatch.setattr(type(fig), "write_image",
                        lambda self, *a, **k: seen.append(self.layout.updatemenus))
    PlotlyAssetManager(str(tmp_path)).export_figure(fig)
    assert seen == [()] and fig.layout.updatemenus        # the HTML keeps them
