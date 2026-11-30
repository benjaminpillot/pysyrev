"""
Loading a topic-model run, and assembling the report from it.

:func:`build_report_data` is the single entry point: it reads one run\'s
outputs, computes the networks the sections share, and returns the declarative
``report_data`` dict the report engines render. Each section lives in :mod:`pysyrev.core.report.sections`.
"""

import glob
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import pandas as pd

from pysyrev.core.actors import ACTORS
from pysyrev.core.report.sections.actors import _build_actors_section
from pysyrev.core.report.sections.common import _FIXED_METRIC_COLS
from pysyrev.core.report.sections.guides import overview_guide
from pysyrev.core.report.sections.networks import (
    _build_networks_section, _cocitation_metadata,
    _label_cocitation_communities, _label_coupling_communities)
from pysyrev.core.report.sections.papers import _build_paper_selection_section
from pysyrev.core.report.sections.temporal import _build_temporal_section
from pysyrev.core.report.sections.topics import (
    _build_topic_characteristics_section, _build_topic_similarity_section,
    _build_topics_section, rank_topic_documents)


def find_best_results_csv(run_dir: str) -> Tuple[str, str]:
    """Locate the unique *_best_results.csv under run_dir/metrics/.

    Returns (csv_path, distance_name).
    """
    pattern = os.path.join(run_dir, "metrics", "*_best_results.csv")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(
            f"No best_results CSV found under {run_dir}/metrics/. "
            "Run TopicModel first."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple best_results CSVs found under {run_dir}/metrics/: "
            f"{matches}. Expected exactly one."
        )
    path = matches[0]
    distance_name = Path(path).stem.replace("_best_results", "")
    return path, distance_name


def build_file_prefix(hdbscan_params: str, umap_params: str,
                      distance_name: str) -> str:
    return f"hdbscan={hdbscan_params}_umap={umap_params}_distance={distance_name}"


def load_topic_info(run_dir: str, file_prefix: str) -> pd.DataFrame:
    path = os.path.join(run_dir, "topic_info", f"{file_prefix}.csv")
    return pd.read_csv(path)


def load_bertopic_results(run_dir: str, file_prefix: str) -> pd.DataFrame:
    path = os.path.join(run_dir, "bertopic_results", f"{file_prefix}.csv")
    return pd.read_csv(path)


def _build_overview_section(run_dir, best_model_index, best_results, section_n):
    row = best_results.iloc[best_model_index]
    coherence_col = next(
        (c for c in best_results.columns if c not in _FIXED_METRIC_COLS), None
    )
    kv_items = [
        {"key": "Run directory",         "value": run_dir},
        {"key": "Selected model (rank)", "value": best_model_index},
        {"key": "HDBSCAN parameters",    "value": row["hdbscan"]},
        {"key": "UMAP parameters",       "value": row["umap"]},
        {"key": "Number of topics",      "value": int(row["nb_topics"])},
        {"key": "Number of outliers",    "value": int(row["nb_outliers"])},
        {"key": "Entropy",               "value": f"{row['entropy']:.4f}"},
        {"key": "Diversity",             "value": f"{row['diversity']:.4f}"},
        {"key": "Purity",                "value": f"{row['purity']:.4f}"},
    ]
    if coherence_col:
        kv_items.insert(6, {
            "key":   f"Coherence ({coherence_col})",
            "value": f"{row[coherence_col]:.4f}",
        })
    return {
        "title": f"{section_n}. Topic model — Technical overview",
        "blocks": [overview_guide(), {"type": "key_value", "items": kv_items}],
    }


def _optional_section(name, build, *args, **kwargs):
    """Build one optional section, or warn and leave it out.

    Every section but the topic table and the technical appendix is an addition
    to the report, and each depends on things the corpus may not carry or the
    environment may not provide — a year column, a plotting backend, a network
    that came out empty. Losing one of them is a hole in the report; letting it
    raise loses the report, and with it a pipeline run that has already done all
    of its expensive work.
    """
    try:
        return build(*args, **kwargs)
    except Exception as e:
        print(f"[report] {name} section skipped: {e!r}")
        return None


def build_report_data(run_dir: str,
                      best_model_index: int,
                      best_results: pd.DataFrame,
                      topic_info: pd.DataFrame,
                      bertopic_results: pd.DataFrame,
                      report_config,
                      topic_labels: dict = None,
                      export_to: str = None,
                      coupling_dataset: str = None,
                      cluster_labeler_config=None,
                      rebuilders: dict = None,
                      topic_vectorizer: dict = None,
                      review_criteria: str = None) -> dict:
    """Build the declarative report_data dict the report engines render.

    Every section carries a ``key`` — the name of its block under
    ``topic_report.sections`` — beside its title and blocks.

    *rebuilders*, when a dict is passed, is filled with one
    ``key -> build(section_config)`` callable per section that can be built
    again from the data already loaded here (the networks are not recomputed).
    That is what the live report calls when a setting changes; such a rebuild
    writes no file.

    *topic_vectorizer* gives the topic model's ``n_gram_range``,
    ``bm25_weighting`` and ``reduce_frequent_words``, so the representative
    documents are ranked as BERTopic ranked them (defaults: the config's).

    *review_criteria*: the review stage's inclusion criteria, the field the
    frontier papers' LLM judges against when the section sets no ``scope``.
    """
    meta = report_config.meta
    sec  = report_config.sections
    nb_topics = int(best_results.iloc[best_model_index]["nb_topics"])

    report_data = {
        "meta": {
            "title":    meta.title,
            "subtitle": meta.subtitle,
            "author":   meta.author,
            "date":     datetime.now().strftime(meta.date_format),
            "version":  meta.version,
            "summary":  meta.summary,
        },
        "sections": [],
    }

    n = 1  # running section counter

    def _add(key, section, rebuild=None):
        section["key"] = key
        report_data["sections"].append(section)
        if rebuilders is not None and rebuild is not None:
            rebuilders[key] = rebuild

    # 1. Topics. Every document is ranked once; a rebuild only re-slices.
    try:
        _ranking = rank_topic_documents(bertopic_results, **(topic_vectorizer or {}))
    except Exception as e:
        print(f"[report] representative documents: ranking skipped, falling back "
              f"to the topic model's own few ({e!r})")
        _ranking = None

    def _topics(cfg, export_to=None, n=n):
        return _build_topics_section(
            topic_info, SimpleNamespace(topics=cfg), topic_labels, nb_topics, n,
            bertopic_results=bertopic_results, ranking=_ranking)

    _add("topics", _topics(sec.topics), _topics)
    n += 1

    # Compute the coupling, co-citation and citation networks once from the
    # reviewed dataset's raw references — shared by the networks section and by
    # the paper selection.
    _doc_df = _networks_df = _coupling_result = _cocitation_result = None
    _citation_result = None
    if not coupling_dataset:
        print("[report] networks skipped: no coupling dataset was provided "
              "(topic_model.doc_dataset is empty/unresolved) — the networks, "
              "connectivity, actors and composite sections will be absent.")
    if coupling_dataset:
        try:
            _doc_df = pd.read_csv(coupling_dataset, low_memory=False)
        except Exception as e:
            print(f"[report] networks skipped: cannot read {coupling_dataset!r} ({e!r})")
            _doc_df = None
        # The actors section reads the same reviewed dataset, references or not.
        _networks_df = _doc_df
        if _networks_df is not None and not {"references", "id"}.issubset(_networks_df.columns):
            print(f"[report] networks skipped: dataset has no 'references'/'id' "
                  f"columns (found {list(_networks_df.columns)}).")
            _networks_df = None
        if _networks_df is not None:
            from pysyrev.core.networks import build_coupling, build_cocitation
            nc = sec.bib_network
            # Prefer the canonical DOI-keyed references when available: they
            # unify references across merged sources (see reference_keys). Fall
            # back to the raw references column otherwise.
            ref_col = ("reference_keys"
                       if "reference_keys" in _networks_df.columns
                       else "references")
            n_with_refs = int(_networks_df[ref_col].apply(
                lambda v: isinstance(v, str) and bool(v.strip())).sum())
            if n_with_refs < 2:
                print(f"[report] networks likely empty: only {n_with_refs} document(s) "
                      f"carry references in column {ref_col!r}.")
            try:
                _coupling_result = build_coupling(
                    _networks_df, ref_col=ref_col,
                    resolution_range=nc.coupling.resolution_range,
                    resolution_step=nc.coupling.resolution_step,
                    min_size=nc.coupling.min_size)
            except Exception as e:
                print(f"[report] coupling network skipped: {e!r}")
                _coupling_result = None
            try:
                _cocitation_result = build_cocitation(
                    _networks_df, ref_col=ref_col, min_ref_freq=nc.cocitation.min_ref_freq,
                    resolution_range=nc.cocitation.resolution_range,
                    resolution_step=nc.cocitation.resolution_step,
                    min_size=nc.cocitation.min_size,
                    ref_meta=_cocitation_metadata(_networks_df, ref_col, nc.cocitation))
            except Exception as e:
                print(f"[report] co-citation network skipped: {e!r}")
                _cocitation_result = None
            try:
                from pysyrev.core.networks import build_citation
                _citation_result = build_citation(_networks_df, ref_col=ref_col)
            except Exception as e:
                print(f"[report] citation network skipped: {e!r}")
                _citation_result = None

    # Human-readable labels for the communities of both networks, via the same
    # LLM used for topics. Computed once and cached (keyed on a hash of the
    # community sub-theme terms), so the labeller never re-runs on an unchanged
    # partition. Co-citation only has terms when its metadata step ran.
    _cluster_labels = _label_coupling_communities(
        run_dir, _coupling_result, _networks_df, cluster_labeler_config)
    _cocitation_labels = _label_cocitation_communities(
        run_dir, _cocitation_result, cluster_labeler_config)

    # 2. Bibliographic networks (coupling + co-citation) — rendered whenever the
    # reviewed dataset yielded a coupling network (i.e. it carried references).
    if _coupling_result is not None:
        def _networks(cfg, export_to=None, n=n):
            return _build_networks_section(
                _networks_df, _coupling_result, _cocitation_result,
                bertopic_results, topic_labels, cfg, export_to, n,
                cluster_labels=_cluster_labels,
                cocitation_labels=_cocitation_labels,
                citation_result=_citation_result)

        section = _optional_section("networks", _networks, sec.bib_network, export_to)
        if section is not None:
            _add("bib_network", section, _networks)
            n += 1

    # 3. Actors — countries, institutions, authors (rankings + collaboration
    # networks), from the reviewed dataset's canonical `actors` column.
    if _doc_df is not None and ACTORS not in _doc_df.columns:
        print("[report] actors section skipped: the reviewed dataset has no "
              f"{ACTORS!r} column (rebuild it with the `bib` stage).")
    # The collaboration networks depend on a few of the section's settings
    # only: a rebuild that leaves those alone reuses them.
    _actor_networks = {}

    def _actors(cfg, export_to=None, n=n):
        return _build_actors_section(_doc_df, cfg, export_to, n,
                                     network_cache=_actor_networks,
                                     bertopic_results=bertopic_results,
                                     topic_labels=topic_labels)

    section = _optional_section("actors", _actors, sec.actors, export_to)
    if section is not None:
        _add("actors", section, _actors)
        n += 1

    # 4. Temporal dynamics
    section = _optional_section(
        "temporal", _build_temporal_section,
        bertopic_results, nb_topics, sec.temporal, n,
        topic_labels=topic_labels)
    if section is not None:
        _add("temporal", section)
        n += 1

    # 4b. Sleeping beauties — the reviewed dataset's references, scored on
    # global citation histories. The fetch runs once; a rebuild re-scores.
    sb_cfg = sec.sleeping_beauties
    if _networks_df is not None and sb_cfg.citation_history is None:
        print("[report] sleeping beauties section skipped: declare "
              "`topic_report.sections.sleeping_beauties.citation_history` to enable it.")
    if _networks_df is not None and sb_cfg.citation_history is not None:
        from pysyrev.core.report.sections.sleeping_beauties import (
            _build_sleeping_beauties_section, citation_history_fetcher,
            collect_sleeping_beauty_data)
        _sb_ref_col = ("reference_keys" if "reference_keys" in _networks_df.columns
                       else "references")
        _sb_data = _optional_section(
            "sleeping beauties", lambda: collect_sleeping_beauty_data(
                _networks_df, _sb_ref_col, sb_cfg.min_ref_freq,
                citation_history_fetcher(sb_cfg.citation_history),
                bertopic_results=bertopic_results))
        if _sb_data is None:
            print("[report] sleeping beauties section skipped: no work could be scored.")
        else:
            def _sleeping_beauties(cfg, export_to=None, n=n):
                return _build_sleeping_beauties_section(
                    _sb_data, cfg, topic_labels, export_to, n)

            section = _optional_section("sleeping beauties", _sleeping_beauties,
                                        sb_cfg, export_to)
            if section is not None:
                _add("sleeping_beauties", section, _sleeping_beauties)
                n += 1

    # 4. Topic characteristics
    section = _optional_section(
        "topic characteristics", _build_topic_characteristics_section,
        bertopic_results, topic_labels, sec.topic_characteristics, n
    )
    if section is not None:
        _add("topic_characteristics", section)
        n += 1

    # 5. Topic similarity
    section = _optional_section(
        "topic similarity", _build_topic_similarity_section,
        bertopic_results, topic_labels, sec.topic_similarity, n
    )
    if section is not None:
        _add("topic_similarity", section)
        n += 1

    # 6. Paper selection. Everything it ranks on is computed above, so a rebuild
    # only rescores; it writes no annex (export_to=None), like every live rebuild.
    _local_citations = (dict(zip(_citation_result.node_ids,
                                 _citation_result.local_citations.tolist()))
                        if _citation_result is not None else None)

    def _papers(cfg, export_to=None, n=n):
        return _build_paper_selection_section(
            bertopic_results, topic_info, topic_labels, cfg, export_to, n,
            coupling_result=_coupling_result,
            cocitation_result=_cocitation_result,
            ranking=_ranking,
            local_citations=_local_citations)

    section = _optional_section("paper selection", _papers, sec.paper_selection,
                                export_to)
    if section is not None:
        _add("paper_selection", section, _papers)
        n += 1

    # 6b. Frontier papers — publication metrics on the reviewed corpus and its
    # references (OpenAlex), each candidate checked by the LLM. Collected once;
    # a rebuild only redraws.
    fp_cfg = sec.frontier_papers
    if _doc_df is not None and fp_cfg.openalex is None:
        print("[report] frontier papers section skipped: declare "
              "`topic_report.sections.frontier_papers.openalex` to enable it.")
    if (_doc_df is not None and fp_cfg.openalex is not None
            and {"id", "references"}.issubset(_doc_df.columns)):
        from pysyrev.core.report.sections.frontier_papers import (
            _build_frontier_papers_section, collect_frontier_data)
        _fp_data = _optional_section(
            "frontier papers", collect_frontier_data, _doc_df, fp_cfg,
            bertopic_results, topic_labels, cluster_labeler_config, run_dir,
            review_criteria=review_criteria)
        if _fp_data is not None:
            def _frontier(cfg, export_to=None, n=n):
                return _build_frontier_papers_section(_fp_data, cfg, topic_labels,
                                                      export_to, n)

            section = _optional_section("frontier papers", _frontier, fp_cfg, export_to)
            if section is not None:
                _add("frontier_papers", section, _frontier)
                n += 1

    # 7. Technical appendix
    _add("overview", _build_overview_section(
        run_dir, best_model_index, best_results, n))

    # Extra user-defined sections
    if sec.extra:
        for extra_section in sec.extra:
            report_data["sections"].append(extra_section)

    return report_data
