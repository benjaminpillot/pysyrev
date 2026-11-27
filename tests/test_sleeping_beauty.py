"""Tests for sleeping-beauty detection (Ke et al. 2015 beauty coefficient).

The coefficient is checked against hand-computed values and, where pyscisci's
own implementation is right (no citation-free year, peak after t = 0), against
pyscisci. The OpenAlex fetcher runs on a fake client, so nothing hits the
network.
"""

import json

import numpy as np
import pandas as pd
import pytest

from pysyrev.core import sleeping_beauty as SB


# ---------------------------------------------------------------------------
# beauty_coefficient
# ---------------------------------------------------------------------------

def test_linear_growth_has_zero_beauty():
    b = SB.beauty_coefficient([0, 1, 2, 3, 4])
    assert b.beauty == pytest.approx(0.0)
    assert b.peak == 4


def test_peak_at_publication_year_is_zero():
    assert SB.beauty_coefficient([9, 3, 2, 1]) == SB.Beauty(0.0, 0, 0)
    assert SB.beauty_coefficient([]) == SB.Beauty(0.0, 0, 0)


def test_hand_computed_sleeper():
    # line from (0,0) to (3,30): l = 0,10,20,30 ; c = 0,0,0,30
    # B = (0-0)/1 + (10-0)/1 + (20-0)/1 + 0 = 30
    b = SB.beauty_coefficient([0, 0, 0, 30])
    assert b.beauty == pytest.approx(30.0)
    assert b.peak == 3
    # distance to the line is largest at t = 2
    assert b.awakening == 2


def test_zeros_are_not_mutated_into_ones():
    """pyscisci turns every 0 into 1 in the numerator as well; we must not."""
    c = np.array([0, 0, 0, 1, 0, 0, 5, 30], dtype=float)
    b = SB.beauty_coefficient(c)
    assert (c == [0, 0, 0, 1, 0, 0, 5, 30]).all()   # input untouched
    assert b.beauty == pytest.approx(67.428571, rel=1e-6)
    assert b.awakening == 5


def test_concave_curve_is_negative():
    assert SB.beauty_coefficient([2, 8, 20, 21, 22]).beauty < 0


def test_matches_pyscisci_where_pyscisci_is_right():
    pytest.importorskip("pyscisci")
    from pyscisci.methods.sleepingbeauty import beauty_coefficient as ref

    class _Values:           # pyscisci reads `.values` and writes into it
        def __init__(self, c):
            self.values = np.array(c, dtype=float)

    for c in ([1, 1, 2, 1, 1, 3, 10, 20], [2, 8, 20, 10, 5], [3, 1, 1, 2, 9]):
        expected = ref(_Values(c))
        got = SB.beauty_coefficient(c)
        assert got.beauty == pytest.approx(expected["BeautyCoefficient"])
        assert got.awakening == int(expected["Awakening"])


# ---------------------------------------------------------------------------
# citation_series
# ---------------------------------------------------------------------------

def test_series_starts_at_publication_not_first_citation():
    s = SB.citation_series({2010: 1, 2012: 5}, publication_year=2005, last_year=2012)
    assert s.tolist() == [0, 0, 0, 0, 0, 1, 0, 5]


def test_series_folds_early_citations_and_drops_late_ones():
    s = SB.citation_series({2000: 2, 2012: 1, 2030: 9}, 2012, 2014)
    assert s.tolist() == [3, 0, 0]
    assert SB.citation_series({2012: 1}, 2015, 2014).size == 0


# ---------------------------------------------------------------------------
# sleeping_beauties
# ---------------------------------------------------------------------------

def _sleeper(pub, sleep, awake):
    """History: *sleep* quiet years at 0-1 citations, then *awake* growing ones."""
    hist = {pub + t: (1 if t % 4 == 3 else 0) for t in range(sleep)}
    hist.update({pub + sleep + t: 5 * (t + 1) for t in range(awake)})
    return hist


def test_ranking_and_flags():
    histories = {
        "W1": _sleeper(1990, 15, 5),                    # true sleeper
        "W2": {2000 + t: 30 - 2 * t for t in range(15)},  # instant hit
        "W3": _sleeper(2018, 3, 3),                      # too young
        "W4": {1990: 1},                                 # no year below
    }
    years = {"W1": 1990, "W2": 2000, "W3": 2018, "W4": None}
    out = SB.sleeping_beauties(histories, years, last_year=2024)

    assert list(out.columns) == SB.SB_COLUMNS
    assert out["id"].tolist()[0] == "W1"
    assert "W4" not in set(out["id"])
    flags = dict(zip(out["id"], out["is_sleeping_beauty"]))
    assert flags == {"W1": True, "W2": False, "W3": False}

    w1 = out.set_index("id").loc["W1"]
    assert w1["peak_year"] == 2009
    assert 2002 <= w1["awakening_year"] <= 2005
    assert w1["sleep_mean"] < 1
    assert w1["awakening_ratio"] >= 25


def test_min_peak_citations_filters_noise():
    hist = {"W1": {1990: 0, 2005: 1, 2006: 3}}
    out = SB.sleeping_beauties(hist, {"W1": 1990}, last_year=2010)
    assert not out["is_sleeping_beauty"].iloc[0]
    out = SB.sleeping_beauties(hist, {"W1": 1990}, last_year=2010, min_peak_citations=3)
    assert out["is_sleeping_beauty"].iloc[0]


def test_max_sleep_mean_rejects_steady_growth():
    """An old work cited more and more every year bends upward like a sleeper
    (positive B) without ever having been ignored."""
    hist = {"W1": {1960 + t: 10 + 3 * t + t * t // 4 for t in range(50)}}
    out = SB.sleeping_beauties(hist, {"W1": 1960}, last_year=2009)
    assert out["beauty"].iloc[0] > 0
    assert out["sleep_mean"].iloc[0] > 2
    assert not out["is_sleeping_beauty"].iloc[0]
    out = SB.sleeping_beauties(hist, {"W1": 1960}, last_year=2009, max_sleep_mean=None)
    assert out["is_sleeping_beauty"].iloc[0]


# ---------------------------------------------------------------------------
# local_citation_history
# ---------------------------------------------------------------------------

def test_local_history_counts_citing_documents_per_year():
    df = pd.DataFrame({
        "references": ["https://openalex.org/W1; https://doi.org/10.1/ABC",
                       "W1; W1; 10.1/abc",
                       "W2",
                       None],
        "year": [2010, 2010, 2015, 2016],
    })
    hist = SB.local_citation_history(df)
    assert hist == {"W1": {2010: 2}, "10.1/abc": {2010: 2}, "W2": {2015: 1}}
    assert SB.local_citation_history(df, targets=["https://openalex.org/W2"]) == {
        "W2": {2015: 1}}


# ---------------------------------------------------------------------------
# fetch_citation_history_openalex
# ---------------------------------------------------------------------------

class FakeClient:
    def __init__(self):
        self.calls = []

    def _fetch_page(self, params):
        self.calls.append(params)
        f = params["filter"]
        if f.startswith(("openalex_id:", "doi:")):
            results = []
            if "W1" in f:
                results.append({"id": "https://openalex.org/W1",
                                "doi": "https://doi.org/10.1/x", "publication_year": 1990,
                                "display_name": "A sleeping work",
                                "authorships": [{"author": {"display_name": "Ann Smith"}}]})
            if "10.2/y" in f:
                results.append({"id": "https://openalex.org/W2",
                                "doi": "https://doi.org/10.2/y", "publication_year": 2001,
                                "display_name": "Another", "authorships": []})
            return {"results": results}
        assert params["group_by"] == "publication_year"
        groups = {"cites:W1": [{"key": "2005", "count": 3}, {"key": "2006", "count": 9}],
                  "cites:W2": [{"key": "2002", "count": 1}]}[f]
        return {"group_by": groups}


def test_fetch_histories_and_cache(tmp_path):
    cache = tmp_path / "hist.json"
    client = FakeClient()
    works = SB.fetch_citation_history_openalex(
        ["W1", "10.2/y", "W9"], client, cache_path=str(cache), show_progress=False)
    assert set(works) == {"W1", "10.2/y"}
    w1 = works["W1"]
    assert (w1.openalex_id, w1.year, w1.doi, w1.title, w1.first_author) == (
        "W1", 1990, "10.1/x", "A sleeping work", "Ann Smith")
    assert w1.counts == {2005: 3, 2006: 9}
    assert works["10.2/y"].openalex_id == "W2"
    assert works["10.2/y"].first_author is None
    assert json.loads(cache.read_text())["W9"]["missing"]   # negative cached too

    client2 = FakeClient()
    again = SB.fetch_citation_history_openalex(
        ["W1", "10.2/y", "W9"], client2, cache_path=str(cache), show_progress=False)
    assert again == works
    assert client2.calls == []


def test_stale_and_old_layout_entries_are_refetched(tmp_path):
    cache = tmp_path / "hist.json"
    cache.write_text(json.dumps({
        "W1": {"fetched": "2000-01-01", "openalex_id": "W1", "year": 1990,
               "counts": {"2005": 1}},
        "10.2/y": {"fetched": "2100-01-01", "year": 2001, "counts": {}},  # old layout
        "W5": {"fetched": "2000-01-01", "missing": True},                 # not asked: kept
    }))
    client = FakeClient()
    works = SB.fetch_citation_history_openalex(
        ["W1", "10.2/y"], client, cache_path=str(cache), show_progress=False)
    assert works["W1"].counts == {2005: 3, 2006: 9}
    assert works["10.2/y"].counts == {2002: 1}
    assert "W5" in json.loads(cache.read_text())


# ---------------------------------------------------------------------------
# duplicate records
# ---------------------------------------------------------------------------

def _work(wid, doi=None, title="The Metabolism of Cities", year=1965,
          author="Abel Wolman", counts=None):
    return SB.CitedWork(wid, year, doi, title, author, counts or {})


def test_duplicate_groups_by_title_doi_and_id():
    works = {
        "W1":     _work("W1", doi="10.1038/sa"),
        "W2":     _work("W2", title="THE METABOLISM OF CITIES."),   # DOI-less twin
        "10.1038/sa": _work("W1", doi="10.1038/sa"),                 # same id, DOI key
        "W3":     _work("W3", year=1966),                            # another year
        "W4":     _work("W4", title="Introduction"),                 # too thin to match
        "W5":     _work("W5", title="Introduction"),
    }
    groups = sorted(sorted(g) for g in SB.duplicate_groups(works))
    assert groups == [["10.1038/sa", "W1", "W2"], ["W3"], ["W4"], ["W5"]]


def test_merge_histories_sums_by_year():
    assert SB.merge_histories([{2000: 1, 2001: 2}, {2001: 3}]) == {2000: 1, 2001: 5}
