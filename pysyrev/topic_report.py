"""
Runtime model for the topic-report pipeline.

TopicReport reads the pre-exported outputs of a TopicModel run and builds a
report for the selected model — a PDF and its interactive HTML twin. It
mirrors TopicModel/LLMReview: pure runtime, no YAML knowledge, built from
parsed configs via `from_config`.

Business logic lives in pysyrev/core/report/. This class only
coordinates the core functions and holds instance-level lazy-loaded state.

Typical usage
-------------
    cfg    = Config.load("config.yaml")
    report = TopicReport.from_config(cfg)
    report.generate_report()    # the PDF and the HTML page
    report.serve()              # the page, live, with a settings panel
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Union

import pandas as pd

from pysyrev.core.config import Config
from pysyrev.core.llm import label_topics
from pysyrev.core.report import (
    HTMLReportEngine,
    PDFReportEngine,
    build_file_prefix,
    build_report_data,
    find_best_results_csv,
    load_bertopic_results,
    load_topic_info,
)
from pysyrev.core.report.live import LiveReport
from pysyrev.core.topic_labels import (labels_are_cacheable,
                                       load_cached_labels, save_labels)


@dataclass
class TopicReport:

    run_dir:        str
    report_config:  object           # ReportConfig
    best_model_index:    int              = 0
    export_to:      Union[None, str] = None
    labeler_config: object           = None  # TopicLabelerConfig or None

    _best_results:     pd.DataFrame = field(default=None, init=False, repr=False)
    _topic_info:       pd.DataFrame = field(default=None, init=False, repr=False)
    _bertopic_results: pd.DataFrame = field(default=None, init=False, repr=False)
    _metrics_csv_path: str          = field(default=None, init=False, repr=False)
    _distance_name:    str          = field(default=None, init=False, repr=False)

    # ---- bridge from configuration ----------------------------------------

    coupling_dataset:   object           = None  # reviewed dataset (raw references) for the network panels
    topic_vectorizer:   object           = None  # n-grams / c-TF-IDF of the topic model, to rank representative docs
    review_criteria:    Union[None, str] = None  # review.inclusion_criteria: the field the frontier papers' LLM judges against

    @classmethod
    def from_config(cls, config: Config) -> 'TopicReport':
        if config.topic_report is None:
            raise ValueError(
                "Config has no 'topic_report' section. "
                "Add it to your YAML to enable report generation."
            )
        return cls(
            run_dir            = config.topic_report.run_dir,
            report_config      = config.topic_report,
            best_model_index        = config.topic_model.best_model_index if config.topic_model is not None else 0,
            export_to          = (config.topic_report.export.export_dir
                                  if config.topic_report.export is not None else None),
            labeler_config     = config.llm,
            # The network panels are recomputed from the reviewed dataset (they
            # need the raw references, which the bertopic outputs drop) — the same
            # reviewed_included.csv fed to the topic model.
            coupling_dataset   = (config.topic_model.doc_dataset
                                  if config.topic_model is not None else None),
            topic_vectorizer   = (dict(
                n_gram_range          = config.topic_model.bertopic.n_gram_range,
                bm25_weighting        = config.topic_model.ctfidf.bm25_weighting,
                reduce_frequent_words = config.topic_model.ctfidf.reduce_frequent_words)
                                  if config.topic_model is not None else None),
            review_criteria    = (config.review.inclusion_criteria
                                  if config.review is not None else None),
        )

    # ---- internals --------------------------------------------------------

    def _resolve_metrics_csv(self):
        """Locate best_results CSV once; cache path and distance name."""
        if self._metrics_csv_path is not None:
            return
        self._metrics_csv_path, self._distance_name = find_best_results_csv(
            self.run_dir
        )

    def _file_prefix(self) -> str:
        self._resolve_metrics_csv()
        row = self.selected_model_row
        return build_file_prefix(row["hdbscan"], row["umap"], self._distance_name)

    # ---- public properties ------------------------------------------------

    @property
    def best_results(self) -> pd.DataFrame:
        if self._best_results is None:
            self._resolve_metrics_csv()
            self._best_results = pd.read_csv(self._metrics_csv_path)
        return self._best_results

    @property
    def selected_model_row(self) -> pd.Series:
        n = len(self.best_results)
        if self.best_model_index >= n:
            raise IndexError(
                f"best_model_index={self.best_model_index} out of range "
                f"(only {n} result(s) available in best_results)."
            )
        return self.best_results.iloc[self.best_model_index]

    @property
    def topic_info(self) -> pd.DataFrame:
        if self._topic_info is None:
            self._topic_info = load_topic_info(self.run_dir, self._file_prefix())
        return self._topic_info

    @property
    def bertopic_results(self) -> pd.DataFrame:
        if self._bertopic_results is None:
            self._bertopic_results = load_bertopic_results(
                self.run_dir, self._file_prefix()
            )
        return self._bertopic_results

    @property
    def nb_topics(self) -> int:
        return int(self.selected_model_row["nb_topics"])

    @property
    def metrics(self) -> pd.Series:
        return self.selected_model_row

    # ---- public API -------------------------------------------------------

    def _topic_labels(self):
        """The topics' LLM labels — cached ones when the run has them."""
        topic_labels = None
        if self.labeler_config is not None:
            file_prefix = self._file_prefix()
            cached = load_cached_labels(self.run_dir, file_prefix)
            if cached is not None:
                topic_labels = cached
            else:
                # Same rule as the community labels: the LLM name is optional
                # enrichment. Any failure (provider down, quota, bad response)
                # degrades to the topics' numeric names — it never costs the
                # report.
                print("Generating human-readable topic labels via LLM…")
                try:
                    topic_labels = label_topics(self.topic_info, self.labeler_config)
                except Exception as e:
                    print(f"[report] topic labels skipped (report still "
                          f"generated): {e!r}")
                    topic_labels = None
                if labels_are_cacheable(topic_labels):
                    path = save_labels(self.run_dir, file_prefix, topic_labels)
                    print(f"Topic labels saved to: {path}")
                elif topic_labels:
                    print("[report] topic labels incomplete — used for this "
                          "report but not cached.")

        return topic_labels

    def _build_report_data(self, export_to, rebuilders: dict = None) -> dict:
        return build_report_data(
            self.run_dir,
            self.best_model_index,
            self.best_results,
            self.topic_info,
            self.bertopic_results,
            self.report_config,
            topic_labels          = self._topic_labels(),
            export_to             = export_to,
            coupling_dataset      = self.coupling_dataset,
            cluster_labeler_config = self.labeler_config,
            rebuilders            = rebuilders,
            topic_vectorizer      = self.topic_vectorizer,
            review_criteria       = self.review_criteria,
        )

    @property
    def formats(self) -> list:
        """The formats to write — ``topic_report.export.formats``, both by default."""
        export = getattr(self.report_config, "export", None)
        return list(getattr(export, "formats", None) or ("pdf", "html"))

    def generate_report(self, output_file: Union[None, str] = None) -> str:
        """Generate the report, once per configured format.

        *output_file* names the report; each format is written beside it under
        its own extension (``.pdf``, ``.html``). Returns the path of the PDF,
        or of the HTML page when no PDF was asked for.
        """
        if output_file is None:
            if self.export_to is None:
                raise ValueError(
                    "Provide output_file, or set topic_report.export.export_dir "
                    "(or a root-level output_dir) in the config."
                )
            ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            run_subdir = os.path.join(self.export_to, f"report_{ts}")
            output_file = os.path.join(run_subdir, f"topic_report_{ts}.pdf")

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        report_data = self._build_report_data(str(Path(output_file).parent))
        formats = self.formats
        written = []
        if "pdf" in formats:
            pdf_file = str(Path(output_file).with_suffix(".pdf"))
            PDFReportEngine().generate(report_data, pdf_file)
            written.append(pdf_file)
        if "html" in formats:
            html_file = str(Path(output_file).with_suffix(".html"))
            try:
                HTMLReportEngine().generate(report_data, html_file)
                written.append(html_file)
                print(f"Interactive report written to: {html_file}")
            except Exception as e:
                # Beside a PDF the page is an addition: losing it must not cost
                # the report. On its own it is the report.
                if not written:
                    raise
                print(f"[report] HTML report skipped (PDF still generated): {e!r}")
        return written[0]

    def live(self) -> LiveReport:
        """The report as a :class:`~pysyrev.core.report.live.LiveReport`: built
        once, in memory — no file is written — with the sections that have live
        settings ready to be rebuilt."""
        rebuilders = {}
        report_data = self._build_report_data(None, rebuilders)
        return LiveReport(report_data, self.report_config.sections, rebuilders)

    def serve(self, host: str = "127.0.0.1", port: int = 8765,
              open_browser: bool = True) -> None:
        """Serve the interactive report locally, with its settings panel, until
        interrupted."""
        self.live().serve(host=host, port=port, open_browser=open_browser)
