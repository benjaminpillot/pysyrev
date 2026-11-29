"""Tests for the frontier-papers report section.

The pipeline's result is built by hand (no OpenAlex, no LLM).
"""

import numpy as np
import pandas as pd
import pytest

from pysyrev.core.config import (FrontierPapersSectionConfig, ReportSectionsConfig)
from pysyrev.core.frontier_papers import FrontierResult
from pysyrev.core.frontier_papers.metrics import MetricResult
from pysyrev.core.report.sections import frontier_papers as FPS


def _metrics():
    return pd.DataFrame({
        "id": ["W1", "W2", "W3", "W4"], "year": [2010, 2015, 2018, 2020],
        "topic": [0, 1, -1, 0],
        "uzzi_novelty": [-4.0, -1.0, 2.0, np.nan],
        "uzzi_conventionality": [5.0, 3.0, 8.0, np.nan],
        "disruption": [0.2, -0.1, 0.05, np.nan],
        "cd_ni": [10, 2, 6, 0], "cd_nj": [2, 5, 1, 0], "cd_nk": [30, 40, 80, 0],
        "cd_scope": "global",
        "rao_stirling": [0.1, 0.3, 0.2, np.nan],
        "topic_rao_stirling": [0.2, 0.1, 0.3, 0.0],
    })


def _evidence():
    return {pid: {"fields": [("Economics", 0.6), ("Ecology", 0.4)],
                  "sources": [("Energy Policy", 1.0)], "topics": [(0, 0.7), (1, 0.3)],
                  "n_refs": 10} for pid in ["W1", "W2", "W3", "W4"]}


def _candidates(verified=True):
    rows = [
        ("W1", "original", "uzzi_novelty", -4.0, 1, "confirmed", True),
        ("W2", "original", "uzzi_novelty", -1.0, 2, "refuted", True),
        ("W1", "disruptive", "disruption", 0.2, 1, "partly", True),
        ("W2", "interdisciplinary_fields", "rao_stirling", 0.3, 1, "undetermined", False),
        ("W3", "interdisciplinary_topics", "topic_rao_stirling", 0.3, 1, "refuted", True),
    ]
    df = pd.DataFrame(rows, columns=["id", "family", "metric", "value", "rank", "verdict",
                                     "evidence_found"])
    df["score"] = df["value"].abs()
    df["percentile"] = 1.0
    df["n_scored"] = 3
    if verified:
        df["llm_verdict"] = df["verdict"].where(df["evidence_found"], "confirmed")
        df["evidence"] = "We couple an energy model with a survey"
        df["rationale"] = "Because."
        df["confidence"] = "high"
    else:
        df = df.drop(columns=["verdict", "evidence_found"])
    return df


def _data(verified=True):
    result = FrontierResult(metrics=MetricResult(_metrics(), _evidence()),
                            candidates=_candidates(verified))
    papers = {f"W{k}": {"title": f"Paper {k}", "year": 2009 + k, "doi": f"10.1/p{k}"}
              for k in range(1, 5)}
    return FPS.FrontierData(result=result, papers=papers, n_documents=5,
                            verified=verified, families=list(FPS.FAMILY_TITLES))


def _cfg(**kw):
    return FrontierPapersSectionConfig(**kw)


def _section(data=None, cfg=None, export_to=None):
    return FPS._build_frontier_papers_section(data or _data(), cfg or _cfg(),
                                              {0: "Decent living", 1: "Energy poverty"},
                                              export_to, 8)


def _tables(blocks, only=None):
    return [b for b in blocks if b["type"] == "table" and b.get("only") == only]


def _sub(section, title):
    return next(b for b in section["blocks"]
                if b.get("type") == "subsection" and b["title"] == title)


def test_layout_and_summary():
    sec = _section()
    assert sec["title"] == "8. Frontier papers"
    assert sec["blocks"][0]["type"] == "callout"
    summary, confirmed = _tables(sec["blocks"])
    rows = {r[0]: r[1:] for r in summary["rows"]}
    assert rows["Original"] == ["3", "2", "1", "0", "0", "1", "0"]
    assert rows["Interdisciplinary (fields)"][2:] == ["0", "0", "1", "0", "0"]
    # W1: confirmed original, partly disruptive
    assert confirmed["rows"][0][0].startswith("Paper 1 (2010) — 10.1/p1")
    assert confirmed["rows"][0][2:] == ["Original", "Disruptive"]
    assert [s["title"] for s in sec["blocks"] if s.get("type") == "subsection"] == \
        list(FPS.FAMILY_TITLES.values())


def test_family_tables_html_and_pdf():
    sub = _sub(_section(), "Original")
    html = _tables(sub["blocks"], "html")[0]
    pdf = _tables(sub["blocks"], "pdf")[0]
    assert len(html["headers"]) == len(html["rows"][0]) == len(html["col_widths"])
    assert sum(pdf["col_widths"]) == pytest.approx(17.0)
    first = html["rows"][0]
    assert first[2] == "0. Decent living" and first[3] == "-4.00 (#1/3)"
    assert "Energy Policy (100%)" in first[4] and first[5] == "confirmed"
    assert any(b["type"] == "plotly" for b in sub["blocks"])
    # the unquoted verdict is flagged
    fields = _tables(_sub(_section(), "Interdisciplinary (fields)")["blocks"], "html")[0]
    assert fields["rows"][0][6].endswith("[not found in the abstract]")


def test_show_verdicts_filters_the_family_tables():
    sec = _section(cfg=_cfg(show_verdicts=["confirmed", "partly"]))
    orig = _tables(_sub(sec, "Original")["blocks"], "html")[0]
    assert [r[5] for r in orig["rows"]] == ["confirmed"]
    topics = _sub(sec, "Across topics")["blocks"]
    assert any(b["type"] == "paragraph" and b["text"].startswith("No candidate")
               for b in topics)


def test_unverified_candidates():
    sec = _section(_data(verified=False))
    summary = _tables(sec["blocks"])[0]
    assert all(r[-1] != "0" for r in summary["rows"])          # all unverified
    assert "No LLM checked" in sec["blocks"][0]["text"]
    orig = _tables(_sub(sec, "Original")["blocks"], "html")[0]
    assert orig["rows"][0][5] == "unverified"


def test_annex(tmp_path):
    sec = _section(export_to=str(tmp_path))
    m = pd.read_csv(tmp_path / "frontier_metrics.csv")
    c = pd.read_csv(tmp_path / "frontier_candidates.csv")
    assert len(m) == 4 and "title" in m and len(c) == 5 and "facts" in c
    assert "exported to" in sec["blocks"][-1]["text"]


def test_renders_in_html_and_pdf(tmp_path):
    from pysyrev.core.report.engine import PDFReportEngine
    from pysyrev.core.report.html import HTMLReportEngine
    report = {"meta": {"title": "t", "subtitle": None, "author": "a", "date": "d",
                       "version": "1", "summary": None},
              "sections": [dict(_section(), key="frontier_papers")]}
    assert "Frontier papers" in HTMLReportEngine().render(report)
    PDFReportEngine().generate(report, str(tmp_path / "r.pdf"))
    assert (tmp_path / "r.pdf").stat().st_size > 0


@pytest.mark.parametrize("scope, criteria, told, source", [
    ("energy services", "Must study  DLS", ("energy services", None), "the section's scope"),
    (None, "Must study\n  DLS", (None, "Must study DLS"), "inclusion criteria"),
    (None, None, (None, None), None),
])
def test_the_llm_is_told_the_scope_else_the_criteria(monkeypatch, scope, criteria, told,
                                                     source):
    from pysyrev.core import frontier_papers as FP
    seen = {}

    def fake_find(df, client, **kw):
        seen.update(scope=kw["scope"], criteria=kw["criteria"])
        return _data().result

    monkeypatch.setattr(FP, "find_frontier_papers", fake_find)
    cfg = _cfg(scope=scope, openalex={"api_key": "k"})
    data = FPS.collect_frontier_data(pd.DataFrame({"id": ["W1"]}), cfg, None, None, "LLM",
                                     "/run", review_criteria=criteria)
    assert (seen["scope"], seen["criteria"]) == told
    guide = _section(data, cfg)["blocks"][0]["text"]
    if source:
        assert source in data.subject_from and source in guide
        assert (scope or "Must study DLS") in guide
    else:
        assert data.subject is None and "nothing of the review's field" in guide


def test_topic_report_reads_the_review_criteria():
    from types import SimpleNamespace
    from pysyrev.topic_report import TopicReport
    cfg = SimpleNamespace(
        topic_report=SimpleNamespace(run_dir="/r", export=None), topic_model=None, llm=None,
        review=SimpleNamespace(inclusion_criteria="Must study DLS"))
    assert TopicReport.from_config(cfg).review_criteria == "Must study DLS"
    cfg.review = None
    assert TopicReport.from_config(cfg).review_criteria is None


# ---------------------------------------------------------------------------
# config and wiring
# ---------------------------------------------------------------------------

def test_section_is_off_until_openalex_is_declared():
    assert ReportSectionsConfig().frontier_papers.openalex is None
    cfg = ReportSectionsConfig(frontier_papers={"openalex": {"api_key": "k"}})
    assert cfg.frontier_papers.openalex.api_key == "k"


@pytest.mark.parametrize("block, message", [
    ({"openalex": {}}, "api_key"),
    ({"families": ["nope"]}, "families"),
    ({"show_verdicts": ["maybe"]}, "show_verdicts"),
    ({"disruption_scope": "galactic"}, "disruption_scope"),
    ({"field_level": "planet"}, "field_level"),
    ({"n_per_family": 0}, "n_per_family"),
])
def test_config_validation(block, message):
    with pytest.raises((ValueError, TypeError), match=message):
        ReportSectionsConfig(frontier_papers=block)


def _report(report_cfg, tiny_best_results, tiny_topic_info, tiny_bertopic_results,
            dataset, rebuilders=None, llm=None, criteria=None):
    from pysyrev.core.report import build_report_data
    return build_report_data(
        run_dir="/fake/run_dir", best_model_index=0, best_results=tiny_best_results,
        topic_info=tiny_topic_info, bertopic_results=tiny_bertopic_results,
        report_config=report_cfg, coupling_dataset=dataset, rebuilders=rebuilders,
        cluster_labeler_config=llm, review_criteria=criteria)


def _dataset(tmp_path):
    p = tmp_path / "corpus.csv"
    pd.DataFrame({"id": ["https://openalex.org/W1", "https://openalex.org/W2"],
                  "title": ["A", "B"], "abstract": ["a", "b"], "year": [2010, 2012],
                  "references": ["https://openalex.org/W9", "https://openalex.org/W1"]}
                 ).to_csv(p, index=False)
    return str(p)


def test_report_has_the_section_before_the_appendix(monkeypatch, tmp_path, report_cfg,
                                                     tiny_best_results, tiny_topic_info,
                                                     tiny_bertopic_results):
    seen = {}

    def fake_collect(df, cfg, br, labels, llm, run_dir, review_criteria=None,
                     show_progress=True):
        seen.update(run_dir=run_dir, llm=llm, n=len(df), criteria=review_criteria)
        return _data()

    monkeypatch.setattr(FPS, "collect_frontier_data", fake_collect)
    report_cfg.sections.frontier_papers = _cfg(openalex={"api_key": "k"})
    rebuilders = {}
    keys = [s["key"] for s in _report(report_cfg, tiny_best_results, tiny_topic_info,
                                      tiny_bertopic_results, _dataset(tmp_path),
                                      rebuilders, llm="LLM",
                                      criteria="Must study DLS")["sections"]]
    assert keys.index("frontier_papers") == keys.index("overview") - 1
    assert seen == {"run_dir": "/fake/run_dir", "llm": "LLM", "n": 2,
                    "criteria": "Must study DLS"}
    rebuilt = rebuilders["frontier_papers"](_cfg(show_verdicts=["refuted"]))
    assert rebuilt["title"].endswith("Frontier papers")


def test_report_skips_the_section_without_openalex(monkeypatch, tmp_path, report_cfg,
                                                   tiny_best_results, tiny_topic_info,
                                                   tiny_bertopic_results, capsys):
    called = []
    monkeypatch.setattr(FPS, "collect_frontier_data", lambda *a, **k: called.append(1))
    keys = [s["key"] for s in _report(report_cfg, tiny_best_results, tiny_topic_info,
                                      tiny_bertopic_results, _dataset(tmp_path))["sections"]]
    assert "frontier_papers" not in keys and not called
    assert "frontier_papers.openalex" in capsys.readouterr().out
