"""Tests for frontier papers: pySciSci metrics on a corpus, selection, LLM check.

OpenAlex and the LLM are fakes: nothing hits the network.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pysyrev.core import frontier_papers as FP
from pysyrev.core.frontier_papers import metrics as M
from pysyrev.core.frontier_papers import selection as S
from pysyrev.core.frontier_papers import verification as V
from pysyrev.core.frontier_papers import works as W


# ---------------------------------------------------------------------------
# disruption
# ---------------------------------------------------------------------------

def _cd_case():
    # F cites R1, R2. A1, A2 cite F alone; B cites F and R1; C cites R1 (after
    # F); D cites R2 but was published before F.
    ids = ["F", "A1", "A2", "B", "C", "D"]
    refs = [{"R1", "R2"}, {"F"}, {"F"}, {"F", "R1"}, {"R1"}, {"R2"}]
    years = {"F": 2010, "A1": 2012, "A2": 2013, "B": 2014, "C": 2015, "D": 2005}
    return ids, refs, years


def test_disruption_hand_computed():
    ids, refs, years = _cd_case()
    row = M.disruption(ids, refs, years).set_index("id").loc["F"]
    assert (row.cd_ni, row.cd_nj, row.cd_nk) == (2, 1, 1)     # D (earlier) and F left out
    assert row.disruption == pytest.approx((2 - 1) / 4)


def test_disruption_differs_from_pyscisci_as_documented():
    pytest.importorskip("pyscisci")
    from pyscisci.methods.disruption import disruption_index

    ids, refs, years = _cd_case()
    p2r = pd.DataFrame([(p, r) for p, rs in zip(ids, refs) for r in sorted(rs)],
                       columns=["CitingPublicationId", "CitedPublicationId"])
    theirs = disruption_index(p2r, focus_pub_ids=["F"]).set_index("PublicationId")
    # pySciSci counts F itself and the earlier D in n_k: (2 - 1) / (2 + 1 + 3)
    assert theirs.loc["F", "DisruptionIndex"] == pytest.approx(1 / 6)


def test_disruption_needs_citations_and_references():
    out = M.disruption(["X", "Y"], [set(), {"Z"}], {"X": 2000, "Y": 2001}).set_index("id")
    assert np.isnan(out.loc["X", "disruption"])     # cited by no one, cites nothing
    assert np.isnan(out.loc["Y", "disruption"])     # cited by no one


# ---------------------------------------------------------------------------
# corpus tables, Uzzi, diversity
# ---------------------------------------------------------------------------

def _works(n_refs=40, n_journals=6, n_fields=3, seed=0):
    rng = np.random.default_rng(seed)
    works = {}
    for k in range(n_refs):
        j, f = int(rng.integers(n_journals)), int(rng.integers(n_fields))
        works[f"W{1000 + k}"] = {"year": 2000 + k % 5, "source": f"S{j}",
                                 "source_name": f"Journal {j}", "subfield": f"F{f}",
                                 "subfield_name": f"Field {f}"}
    return works


def _docs(n_docs=12, refs_per_doc=8, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_docs):
        refs = rng.choice(40, size=refs_per_doc, replace=False)
        rows.append({"id": f"https://openalex.org/W{d + 1}", "year": 2010 + d % 4,
                     "title": f"Paper {d}", "abstract": f"Abstract {d}",
                     "references": "; ".join(f"https://openalex.org/W{1000 + r}"
                                             for r in refs)})
    return pd.DataFrame(rows)


def test_corpus_links_keeps_openalex_ids_only():
    docs = pd.DataFrame({"id": ["https://openalex.org/W1", "WOS:123"],
                         "year": [2001, 2002],
                         "references": ["https://openalex.org/W9; 10.1/x; W1", "W9"]})
    ids, refsets, years = M.corpus_links(docs)
    assert ids == ["W1"] and refsets == [{"W9"}] and years == {"W1": 2001}


def test_uzzi_scores_are_ordered():
    pytest.importorskip("pyscisci")
    docs, works = _docs(), _works()
    ids, refsets, years = M.corpus_links(docs)
    tables = M.build_tables(ids, refsets, years, works)
    out = M.uzzi(tables, set(ids), M.MetricParams(uzzi_samples=5)).dropna()
    assert set(out["id"]) <= set(ids) and len(out)
    assert (out["uzzi_novelty"] <= out["uzzi_conventionality"] + 1e-9).all()


def test_rao_stirling_matches_the_formula():
    pytest.importorskip("pyscisci")
    docs, works = _docs(), _works()
    ids, refsets, years = M.corpus_links(docs)
    tables = M.build_tables(ids, refsets, years, works)
    out = M.field_diversity(tables, set(ids), min_refs=3).set_index("id")

    p2r, p2f = tables["pub2ref"], tables["pub2field"]
    D = np.asarray(M.cocitation_field_distance(p2r, p2f))
    fields = sorted(p2f["FieldId"].unique())
    for pid, refs in zip(ids, refsets):
        counts = pd.Series([works[r]["subfield"] for r in refs]).value_counts()
        p = np.array([counts.get(f, 0) for f in fields], dtype=float)
        p /= p.sum()
        # pySciSci sums over the unordered pairs (i < j)
        assert out.loc[pid, "rao_stirling"] == pytest.approx(0.5 * p @ D @ p)


def test_topic_diversity():
    br = pd.DataFrame({"id": ["https://openalex.org/W1", "https://openalex.org/W2",
                              "https://openalex.org/W3", "https://openalex.org/W4"],
                       "Topic": [0, 1, 0, 1],
                       "topic#0": [1.0, 0.0, 0.5, 0.9],
                       "topic#1": [0.0, 1.0, 0.5, 0.1]})
    out = M.topic_diversity(br).set_index("id")
    assert out.loc["W1", "topic_rao_stirling"] == pytest.approx(0.0)
    assert out.loc["W3", "topic_rao_stirling"] > out.loc["W4", "topic_rao_stirling"] > 0


def test_frontier_metrics_table_and_evidence():
    pytest.importorskip("pyscisci")
    docs, works = _docs(), _works()
    br = pd.DataFrame({"id": docs["id"], "Topic": [0, 1] * 6,
                       "topic#0": np.linspace(0, 1, 12), "topic#1": np.linspace(1, 0, 12)})
    res = M.frontier_metrics(docs, works, br, M.MetricParams(uzzi_samples=3, min_refs=3))
    t = res.table
    assert len(t) == 12 and set(M.METRICS) <= set(t.columns)
    assert t["rao_stirling"].notna().all() and t["topic_rao_stirling"].notna().all()
    ev = res.evidence["W1"]
    assert ev["n_refs"] == 8 and ev["fields"] and ev["sources"] and ev["topics"]
    assert sum(s for _, s in ev["fields"]) == pytest.approx(1.0)


def test_evidence_order_is_stable():
    # ties broken by name, whatever the order the items come in
    assert M._shares(["b", "a", "c", "a", "b"], 3) == [("a", 0.4), ("b", 0.4), ("c", 0.2)]
    assert M._shares(["c", "b", "b", "a", "a"], 3) == M._shares(["a", "a", "b", "b", "c"], 3)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def _table():
    return pd.DataFrame({
        "id": ["W1", "W2", "W3", "W4"],
        "uzzi_novelty": [-5.0, 2.0, np.nan, -1.0],
        "disruption": [0.8, 0.9, -0.2, 0.5],
        "cd_citations": [10, 2, 30, 6],
        "rao_stirling": [0.1, 0.4, 0.3, np.nan],
        "topic_rao_stirling": [0.2, 0.1, 0.3, 0.0],
    })


def test_selection_orients_and_filters():
    c = S.select_candidates(_table(), S.SelectionParams(n_per_family=2))
    by = {f: g["id"].tolist() for f, g in c.groupby("family")}
    assert by[S.ORIGINAL] == ["W1", "W4"]               # lowest Uzzi novelty first
    assert by[S.DISRUPTIVE] == ["W1", "W4"]             # W2: 2 citations; W3: negative
    assert by[S.FIELDS] == ["W2", "W3"]
    assert by[S.TOPICS] == ["W3", "W1"]
    top = c[(c["family"] == S.ORIGINAL) & (c["id"] == "W1")].iloc[0]
    assert top["score"] == 5.0 and top["percentile"] == 1.0 and top["n_scored"] == 3


def test_selection_rejects_unknown_family():
    with pytest.raises(ValueError, match="unknown families"):
        S.SelectionParams(families=("nope",))


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------

def test_evidence_found():
    title, abstract = "Solar cooking", "We couple an energy model with a social survey, for the first time."
    assert V.evidence_found("we couple an energy model with a social survey", title, abstract)
    assert V.evidence_found("We couple ... for the first time", title, abstract)
    assert not V.evidence_found("we invent a new reactor", title, abstract)
    assert not V.evidence_found("", title, abstract)


def test_claims_carry_the_facts():
    row = {"rank": 1, "n_scored": 50, "cd_ni": 7, "cd_nj": 1, "cd_nk": 3,
           "cd_scope": "global"}
    ev = {"fields": [("Economics", 0.6), ("Ecology", 0.4)],
          "sources": [("Energy Policy", 0.5)], "topics": [(2, 0.6), (5, 0.3)]}
    ind, facts, _ = V.claim(S.DISRUPTIVE, row, ev, None)
    assert "ranked 1 of the 50" in ind and "7 cite it without" in facts
    assert "works (OpenAlex)" in facts
    _, facts, _ = V.claim(S.FIELDS, row, ev, None)
    assert "Economics (60%)" in facts
    _, facts, _ = V.claim(S.TOPICS, row, ev, {2: "Energy poverty"})
    assert "topic 2 «Energy poverty» (60%)" in facts
    msgs = V.build_messages(S.ORIGINAL, row, {"title": "T", "abstract": "A", "year": 2020},
                            ev, scope="energy services")
    assert "on energy services" in msgs[0]["content"] and "Title: T (2020)" in msgs[1]["content"]
    assert "inclusion criteria" not in msgs[0]["content"]
    # the criteria join the prompt, whitespace collapsed; nothing changes without them
    paper = {"title": "T", "abstract": "A", "year": 2020}
    crit = V.build_messages(S.ORIGINAL, row, paper, ev,
                            criteria="Studies MUST include\n   decent living.")[0]["content"]
    assert ('review. The review\'s inclusion criteria read: "Studies MUST include decent '
            'living." The indicator' in crit)
    bare = V.build_messages(S.ORIGINAL, row, paper, ev)[0]["content"]
    assert "systematic literature review. The indicator" in bare


def _llm_config():
    return SimpleNamespace(provider="openai", host=None, model_id="fake-model",
                           max_tokens=200, temperature=0.3, max_retries=1,
                           max_concurrent_requests=2, requests_per_minute=None, timeout=None)


def test_verify_candidates_with_a_fake_model(monkeypatch, tmp_path):
    from pysyrev.core.llm import labeling, providers

    calls = []

    async def fake_call(tag, what, messages, client, model_id, model_args, semaphore,
                        limiter, max_retries, schema=None):
        calls.append(messages)
        user = messages[1]["content"]
        if "Paper one" in user:
            return {"evidence": "we couple an energy model", "rationale": "r",
                    "verdict": "confirmed", "confidence": "high"}
        return {"evidence": "a sentence that is not there", "rationale": "r",
                "verdict": "partly", "confidence": "low"}

    monkeypatch.setattr(labeling, "_structured_call", fake_call)
    monkeypatch.setattr(providers, "_make_provider", lambda *a, **k: SimpleNamespace())

    metrics = pd.DataFrame({"id": ["W1", "W2"], "cd_ni": [3, 1], "cd_nj": [0, 0],
                            "cd_nk": [1, 1]})
    cands = pd.DataFrame({"id": ["W1", "W2"], "family": [S.DISRUPTIVE, S.FIELDS],
                          "metric": ["disruption", "rao_stirling"], "value": [0.5, 0.4],
                          "score": [0.5, 0.4], "percentile": [1.0, 1.0], "rank": [1, 1],
                          "n_scored": [10, 10]})
    papers = {"W1": {"title": "Paper one", "abstract": "Here we couple an energy model.",
                     "year": 2020},
              "W2": {"title": "Paper two", "abstract": "Something else.", "year": 2021}}
    cache = tmp_path / "v.json"
    out = V.verify_candidates(cands, metrics, papers, {}, _llm_config(),
                              cache_path=str(cache), show_progress=False)
    assert out["llm_verdict"].tolist() == ["confirmed", "partly"]
    assert out["verdict"].tolist() == ["confirmed", "undetermined"]   # unquoted
    assert out["evidence_found"].tolist() == [True, False]
    assert len(json.loads(cache.read_text())) == 2

    again = V.verify_candidates(cands, metrics, papers, {}, _llm_config(),
                                cache_path=str(cache), show_progress=False)
    assert len(calls) == 2 and again["verdict"].tolist() == out["verdict"].tolist()


# ---------------------------------------------------------------------------
# OpenAlex records
# ---------------------------------------------------------------------------

class FakeOpenAlex:
    def __init__(self, works):
        self.works, self.calls = works, []

    def _fetch_page(self, params):
        self.calls.append(params)
        asked = [v.rsplit("/", 1)[-1] for v in params["filter"].split(":", 1)[1].split("|")]
        return {"results": [{"id": f"https://openalex.org/{w}",
                             "publication_year": self.works[w]["year"],
                             "primary_location": {"source": {
                                 "id": f"https://openalex.org/{self.works[w]['source']}",
                                 "display_name": self.works[w]["source_name"]}},
                             "primary_topic": {
                                 "id": "https://openalex.org/T1", "display_name": "T",
                                 "subfield": {"id": f"https://openalex.org/subfields/"
                                                    f"{self.works[w]['subfield']}",
                                              "display_name": self.works[w]["subfield_name"]},
                                 "field": {"id": "https://openalex.org/fields/1",
                                           "display_name": "F"},
                                 "domain": {"id": "https://openalex.org/domains/1",
                                            "display_name": "D"}}}
                            for w in asked if w in self.works]}


def test_fetch_works_records_and_cache(tmp_path):
    works = _works(n_refs=3)
    client = FakeOpenAlex(works)
    cache = tmp_path / "works.json"
    got = W.fetch_works(["https://openalex.org/W1000", "W1001", "W77", "10.1/x"], client,
                        cache_path=str(cache), show_progress=False)
    assert got["W1000"]["source_name"] == works["W1000"]["source_name"]
    assert got["W1000"]["subfield"] == works["W1000"]["subfield"]
    assert got["W77"] is None and "10.1/x" not in got
    W.fetch_works(["W1000", "W77"], FakeOpenAlex(works), cache_path=str(cache),
                  show_progress=False)
    again = FakeOpenAlex(works)
    W.fetch_works(["W1000", "W77"], again, cache_path=str(cache), show_progress=False)
    assert again.calls == []


def test_background_strata():
    strata = W.background_strata([2010, 2012, 2015, None], ["A", "A", "B", "C"],
                                 size=100, coverage=0.7)
    assert strata == [("A", 2010, 2015, 67), ("B", 2010, 2015, 33)]


def test_find_frontier_papers_end_to_end(tmp_path):
    pytest.importorskip("pyscisci")
    docs, works = _docs(), _works()
    res = FP.find_frontier_papers(
        docs, FakeOpenAlex(works), llm_config=None, background=False,
        cache_dir=str(tmp_path), disruption_scope="local",
        metric_params=FP.MetricParams(uzzi_samples=3, min_refs=3),
        selection_params=FP.SelectionParams(n_per_family=3), show_progress=False)
    assert len(res.metrics.table) == 12
    assert set(res.candidates["family"]) >= {FP.ORIGINAL, FP.FIELDS}
    assert (tmp_path / "works.json").exists()
    assert set(res.metrics.table["cd_scope"]) == {"local"}
    assert res.metrics.table["disruption"].equals(res.metrics.table["disruption_local"])


# ---------------------------------------------------------------------------
# global disruption
# ---------------------------------------------------------------------------

class FakeCounts:
    """OpenAlex count queries, from a citation list ``{citing: (year, refs)}``."""

    def __init__(self, graph):
        self.graph, self.calls = graph, []

    def _fetch_page(self, params):
        self.calls.append(params["filter"])
        conds = params["filter"].split(",")
        def ok(year, refs, cond):
            key, val = cond.split(":", 1)
            if key == "openalex":
                return True             # checked by the caller, on the work's id
            if key == "publication_year":
                return year > int(val.lstrip(">"))
            if val.startswith("!"):
                return val[1:] not in refs
            return bool(set(val.split("|")) & refs)
        excluded = {c.split(":!", 1)[1] for c in conds if c.startswith("openalex:!")}
        n = sum(all(ok(y, r, c) for c in conds)
                for wid, (y, r) in self.graph.items() if wid not in excluded)
        return {"meta": {"count": n}, "results": []}


def test_global_disruption_counts(tmp_path):
    from pysyrev.core.frontier_papers.citations import global_disruption

    # F (2010) cites R1, R2; elsewhere: A1, A2 cite F alone; B cites F and R1;
    # C (2015) cites R1; D (2005) cites R2 — too early for n_k.
    graph = {"A1": (2012, {"F"}), "A2": (2013, {"F"}), "B": (2014, {"F", "R1"}),
             "C": (2015, {"R1"}), "D": (2005, {"R2"}), "F": (2010, {"R1", "R2"})}
    client = FakeCounts(graph)
    cache = tmp_path / "cd.json"
    out = global_disruption(["F", "BIG", "LONE"],
                            [{"R1", "R2"}, {f"R{k}" for k in range(150)}, set()],
                            {"F": 2010, "BIG": 2010, "LONE": 2011}, client,
                            cache_path=str(cache), show_progress=False).set_index("id")
    f = out.loc["F"]
    assert (f.cd_ni, f.cd_nj, f.cd_nk) == (2, 1, 1)       # F itself is not in n_k
    assert f.disruption == pytest.approx(0.25)
    assert "OR filter" in out.loc["BIG", "cd_reason"] and np.isnan(out.loc["BIG", "disruption"])
    assert np.isnan(out.loc["LONE", "disruption"])
    n_calls = len(client.calls)
    global_disruption(["F"], [{"R1", "R2"}], {"F": 2010}, client,
                      cache_path=str(cache), show_progress=False)
    assert len(client.calls) == n_calls                   # read from the cache


def test_frontier_metrics_uses_the_global_index():
    pytest.importorskip("pyscisci")
    docs, works = _docs(), _works()
    ids = [f"W{d + 1}" for d in range(12)]
    gcd = pd.DataFrame({"id": ids, "disruption": np.linspace(-0.5, 0.5, 12),
                        "cd_ni": 5, "cd_nj": 1, "cd_nk": 100, "cd_reason": ""})
    t = M.frontier_metrics(docs, works, None, M.MetricParams(uzzi_samples=3, min_refs=3),
                           global_cd=gcd).table.set_index("id")
    assert set(t["cd_scope"]) == {"global"}
    assert t.loc["W12", "disruption"] == pytest.approx(0.5)
    assert (t["cd_citations"] == 6).all() and "disruption_local" in t
    assert t["disruption_nok"].iloc[0] == pytest.approx(4 / 6)
