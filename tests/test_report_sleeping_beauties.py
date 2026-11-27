"""Tests for the sleeping-beauties report section.

The citation histories come from a fake fetcher, so nothing hits the network.
"""

import os

import pandas as pd
import pytest

from pysyrev.core.config import (CitationHistoryConfig, ReportSectionsConfig,
                                 SleepingBeautiesSectionConfig)
from pysyrev.core.report.sections import sleeping_beauties as S
from pysyrev.core.sleeping_beauty import CitedWork

LAST_YEAR = 2024


def _sleeper(pub, sleep=20, awake=8):
    hist = {pub + t: (1 if t % 5 == 4 else 0) for t in range(sleep)}
    hist.update({pub + sleep + t: 6 * (t + 1) for t in range(awake)})
    return hist


#: OpenAlex as the fake fetcher knows it.
WORKS = {
    # a classic and its DOI-less twin, splitting the citations
    "W10": CitedWork("W10", 1965, "10.1/classic", "The Metabolism of Cities",
                     "Abel Wolman", _sleeper(1965, sleep=35, awake=10)),
    "W11": CitedWork("W11", 1965, None, "THE METABOLISM OF CITIES.",
                     "Abel Wolman", {2005: 2, 2010: 4}),
    # a steadily cited textbook: B > 0 but cited while asleep
    "W12": CitedWork("W12", 1970, None, "A steady textbook of everything",
                     "Jane Steady", {1970 + t: 10 + 3 * t + t * t // 4 for t in range(55)}),
    # corpus documents
    "W1": CitedWork("W1", 2000, "10.1/d1", "Old corpus paper", "Ann Old",
                    _sleeper(2000, sleep=12, awake=6)),
    "W2": CitedWork("W2", 2021, None, "Recent corpus paper", "Bob New",
                    {2022: 3, 2023: 8}),
}


def _corpus():
    cites = "https://openalex.org/W10; https://openalex.org/W12"
    return pd.DataFrame({
        "id":    ["https://openalex.org/W1", "https://openalex.org/W2",
                  "https://openalex.org/W3", "https://openalex.org/W4"],
        "doi":   ["https://doi.org/10.1/D1", None, None, None],
        "title": ["Old corpus paper", "Recent corpus paper", "Third", "Fourth"],
        "year":  [2000, 2021, 2015, 2022],
        "references": [cites, cites + "; https://openalex.org/W11",
                       "https://openalex.org/W11; 10.1/d1", "W1; W12"],
    })


class FakeFetch:
    def __init__(self):
        self.asked = None

    def __call__(self, keys):
        self.asked = list(keys)
        return {k: WORKS[k] for k in keys if k in WORKS}


def _bertopic():
    return pd.DataFrame({"id": ["https://openalex.org/W1", "https://openalex.org/W2",
                                "https://openalex.org/W3", "https://openalex.org/W4"],
                         "Topic": [0, 1, 1, -1]})


def _data(min_ref_freq=2):
    fetch = FakeFetch()
    data = S.collect_sleeping_beauty_data(_corpus(), "references", min_ref_freq,
                                          fetch, bertopic_results=_bertopic())
    return data, fetch


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------

def test_collect_picks_frequent_references_and_corpus_documents():
    data, fetch = _data()
    # W10 (2 citing docs), W11 (2), W12 (3) — W1 is a corpus doc, never a reference
    assert set(fetch.asked) == {"W10", "W11", "W12", "W1", "W2", "W3", "W4"}
    works = data.works.set_index("key")
    assert set(works.index) == {"W12", "W10", "W1", "W2"}     # W11 merged into W10
    assert data.n_documents == 4


def test_twins_are_merged_and_their_citations_added():
    works = _data()[0].works.set_index("key")
    classic = works.loc["W10"]
    assert classic["n_records"] == 2
    assert classic["doi"] == "10.1/classic"
    assert classic["corpus_cites"] == 3              # docs 0, 1 (both twins), 2
    assert classic["first_corpus_year"] == 2000
    assert classic["counts"][2005] == WORKS["W10"].counts[2005] + 2


def test_corpus_side_of_references_and_documents():
    works = _data()[0].works.set_index("key")
    assert works.loc["W12", "topic"] == 0            # cited by topics 0, 1 and an outlier: tie → lowest
    doc = works.loc["W1"]
    assert doc["population"] == S.DOCUMENT
    assert doc["corpus_cites"] == 2                  # by DOI (row 2) and by id (row 3)
    assert doc["first_corpus_year"] == 2015
    assert doc["topic"] == 0
    assert doc["doi"] == "10.1/d1"


def test_collect_returns_none_when_nothing_is_known():
    data = S.collect_sleeping_beauty_data(_corpus(), "references", 2, lambda keys: {})
    assert data is None


# ---------------------------------------------------------------------------
# section
# ---------------------------------------------------------------------------

def _section(cfg=None, export_to=None, labels=None):
    data, _ = _data()
    cfg = cfg or SleepingBeautiesSectionConfig(n_curves=2)
    return S._build_sleeping_beauties_section(data, cfg, labels or {0: "Urban metabolism"},
                                              export_to, 5, last_year=LAST_YEAR)


def _subsection(section, title):
    return next(b for b in section["blocks"]
                if b.get("type") == "subsection" and b["title"].startswith(title))


def _tables(sub, only="html"):
    return [b for b in sub["blocks"] if b["type"] == "table" and b.get("only") == only]


def test_section_layout():
    section = _section()
    assert section["title"] == "5. Sleeping beauties"
    assert section["blocks"][0]["type"] == "callout"
    refs = _subsection(section, "Intellectual base")
    flagged, missed = _tables(refs)
    assert flagged["rows"][0][1].startswith("Wolman (1965)")
    assert flagged["rows"][0][-2] == "1. Topic 1"     # cited from topics 0, 1, 1
    assert flagged["rows"][0][-1] == "10.1/classic"
    assert len(flagged["headers"]) == len(flagged["rows"][0]) == len(flagged["col_widths"])
    assert missed["headers"][-1] == "Not retained because"
    assert "cited while asleep" in missed["rows"][0][-1]
    assert any(b["type"] == "plotly" for b in refs["blocks"])
    pdf_flagged, pdf_missed = _tables(refs, only="pdf")
    assert pdf_flagged["rows"][0][:2] == flagged["rows"][0][:2]
    assert len(pdf_flagged["headers"]) == len(pdf_flagged["rows"][0]) == 9
    assert sum(pdf_flagged["col_widths"]) == pytest.approx(17.0)
    assert sum(pdf_missed["col_widths"]) == pytest.approx(17.0)
    assert pdf_missed["rows"][0][-1] == missed["rows"][0][-1]
    assert "1 duplicate records merged" in refs["blocks"][0]["text"]


def test_documents_subsection_explains_a_recent_corpus():
    docs = _subsection(_section(), "Corpus documents")
    summary = docs["blocks"][0]["text"]
    assert "2 of the 4 corpus documents" in summary
    flagged = _tables(docs)[0]
    assert flagged["rows"][0][1].startswith("Old (2000)")
    recent = _tables(docs)[1]
    assert "too recent" in recent["rows"][0][-1]


def test_thresholds_drive_the_flags():
    strict = SleepingBeautiesSectionConfig(min_peak_citations=10_000, n_curves=0)
    refs = _subsection(_section(strict), "Intellectual base")
    assert any(b["type"] == "paragraph" and b["text"].startswith("No reference")
               for b in refs["blocks"])
    assert not any(b["type"] == "plotly" for b in refs["blocks"])


def test_annex_export(tmp_path):
    section = _section(export_to=str(tmp_path))
    annex = pd.read_csv(tmp_path / "sleeping_beauties.csv")
    assert set(annex["population"]) == {S.REFERENCE, S.DOCUMENT}
    assert "counts" not in annex.columns
    assert {"beauty", "awakening_year", "not_retained_because"} <= set(annex.columns)
    assert "exported to" in section["blocks"][-1]["text"]


def test_section_renders_in_html():
    from pysyrev.core.report.html import HTMLReportEngine
    report = {"meta": {"title": "t", "subtitle": None, "author": "a", "date": "d",
                       "version": "1", "summary": None},
              "sections": [dict(_section(), key="sleeping_beauties")]}
    out = HTMLReportEngine().render(report)
    assert "Sleeping beauties" in out and "Wolman" in out


@pytest.mark.parametrize("name, expected", [
    ("Abel Wolman", "Wolman"),
    ("Raul F. C. Miranda", "Miranda"),
    ("United Nations Department of Economic and Social Affairs",
     "United Nations Department of Economic a…"),
    (None, "?"),
])
def test_author_in_work_labels(name, expected):
    assert S._surname(name) == expected


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_section_is_off_until_citation_history_is_declared():
    assert ReportSectionsConfig().sleeping_beauties.citation_history is None
    cfg = ReportSectionsConfig(sleeping_beauties={
        "citation_history": {"api_key": "k", "cache": "c.json"}})
    assert isinstance(cfg.sleeping_beauties.citation_history, CitationHistoryConfig)
    assert cfg.sleeping_beauties.citation_history.max_age_days == 90


@pytest.mark.parametrize("block, message", [
    ({"citation_history": {"cache": "c.json"}}, "api_key"),
    ({"citation_history": {"api_key": "k", "provider": "wos"}}, "openalex"),
    ({"min_age": 0}, "min_age"),
    ({"max_sleep_mean": -1}, "max_sleep_mean"),
])
def test_config_validation(block, message):
    with pytest.raises((ValueError, TypeError), match=message):
        ReportSectionsConfig(sleeping_beauties=block)


# ---------------------------------------------------------------------------
# build_report_data
# ---------------------------------------------------------------------------

def _report(report_cfg, tiny_best_results, tiny_topic_info, tiny_bertopic_results,
            dataset, rebuilders=None):
    from pysyrev.core.report import build_report_data
    return build_report_data(
        run_dir="/fake/run_dir", best_model_index=0, best_results=tiny_best_results,
        topic_info=tiny_topic_info, bertopic_results=tiny_bertopic_results,
        report_config=report_cfg, coupling_dataset=dataset, rebuilders=rebuilders)


def test_report_has_the_section_after_temporal(monkeypatch, tmp_path, report_cfg,
                                               tiny_best_results, tiny_topic_info,
                                               tiny_bertopic_results):
    dataset = tmp_path / "corpus.csv"
    _corpus().to_csv(dataset, index=False)
    report_cfg.sections.sleeping_beauties = SleepingBeautiesSectionConfig(
        min_ref_freq=2, citation_history={"api_key": "k"})
    monkeypatch.setattr(S, "citation_history_fetcher", lambda cfg: FakeFetch())

    rebuilders = {}
    keys = [s["key"] for s in _report(report_cfg, tiny_best_results, tiny_topic_info,
                                      tiny_bertopic_results, str(dataset),
                                      rebuilders)["sections"]]
    assert "sleeping_beauties" in keys
    assert keys.index("sleeping_beauties") == keys.index("temporal") + 1
    rebuilt = rebuilders["sleeping_beauties"](SleepingBeautiesSectionConfig(
        min_ref_freq=2, top_n=1))
    assert rebuilt["title"].endswith("Sleeping beauties")


def test_report_skips_the_section_without_citation_history(
        monkeypatch, tmp_path, report_cfg, tiny_best_results, tiny_topic_info,
        tiny_bertopic_results, capsys):
    dataset = tmp_path / "corpus.csv"
    _corpus().to_csv(dataset, index=False)
    called = []
    monkeypatch.setattr(S, "citation_history_fetcher", lambda cfg: called.append(cfg))
    keys = [s["key"] for s in _report(report_cfg, tiny_best_results, tiny_topic_info,
                                      tiny_bertopic_results, str(dataset))["sections"]]
    assert "sleeping_beauties" not in keys
    assert not called
    assert "citation_history" in capsys.readouterr().out
