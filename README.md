<div align="center">
  <img src="docs/logo.png" alt="pysyrev" width="350"/>
</div>

<div align="center">

[![tests](https://github.com/benjaminpillot/pysyrev/actions/workflows/tests.yml/badge.svg)](https://github.com/benjaminpillot/pysyrev/actions/workflows/tests.yml)
[![docs](https://readthedocs.org/projects/pysyrev/badge/?version=latest)](https://pysyrev.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/pysyrev)](https://pypi.org/project/pysyrev/)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![python](https://img.shields.io/badge/python-≥3.10-blue)](https://www.python.org/)

</div>

**pysyrev** (PYthon SYstematic REView) is an automated, LLM-assisted PRISMA workflow for systematic literature reviews. It covers the full pipeline — from raw bibliographic records to screened, deduplicated, and thematically structured corpora — and produces a PDF report, and its interactive HTML twin, at the end.

---

## Features

- **Multi-source ingestion** — Web of Science (file or REST API), OpenAlex (file or REST API), Scopus, PubMed
- **Automatic deduplication** — fuzzy title matching across sources, with a configurable source priority (OpenAlex wins by default, keeping its stable IDs; duplicates are aliased so references still resolve)
- **Canonical reference keys** — optionally remap every reference onto a shared DOI key space so bibliographic coupling holds across merged sources regardless of merge order: intra-corpus and DOI-bearing references map for free, extra-corpus OpenAlex ids are resolved to DOIs via the OpenAlex API and cached (skipped automatically when there is no other-source DOI to bridge to)
- **LLM-based title/abstract screening** — multi-reviewer workflows with majority or mean voting, powered by any provider supported by LiteLLM (Anthropic, OpenAI, Ollama, LiteLLM proxy…) or by [Albert](https://albert.api.etalab.gouv.fr), the French State's sovereign gateway (`provider: albert`, key in `ALBERT_API_KEY`) — useful when the corpus may not leave French public infrastructure
- **Bibliographic network panels** — bibliographic coupling and co-citation networks (Salton similarity + Leiden communities, readable backbone layout) cross-coloured by BERTopic topic, plus an inter-topic connectivity matrix (mean coupling between topics) and, from the direct citations between corpus documents, a historiograph, a main path and citation flow matrices between topics and between coupling communities, all rendered in the report; the raw counts behind each link (shared references, co-citing documents) are in the edge hover of the interactive HTML
- **Actors: who drives the literature** — every record's authors, institutions and countries, read from whatever its source knows (OpenAlex authorships, WoS addresses and unified organisations, Scopus/PubMed addresses) and unified on shared identifiers (ORCID for people, ROR for institutions, ISO codes for countries); the report ranks the most involved actors (full and fractional counting, citations, active years) draws their collaboration networks, and crosses them with the topics (specialization heatmaps, schools: collaboration communities that share their topics)
- **Sleeping beauties** — find the works the field ignored for years, then rediscovered: the references the corpus cites most and the corpus documents are scored with the beauty coefficient of Ke et al. (PNAS 2015) on their whole citation history (OpenAlex, cached), duplicate OpenAlex records merged; the report lists them with their citation curves, their awakening year and when the corpus first cited them
- **Frontier papers** — original, disruptive and interdisciplinary papers pointed at by pySciSci's publication metrics (Uzzi novelty and conventionality, CD disruption index over OpenAlex, Rao-Stirling diversity over fields and over the review's topics), each checked by an LLM against its abstract: confirmed, partly, refuted or undetermined, with a verbatim quote
- **Topic modelling** — BERTopic-based clustering with UMAP + HDBSCAN grid search, ranked by coherence scores; each run keeps its document embeddings (`<run_dir>/embeddings/`, with the model and a hash of the encoded texts) for later semantic analyses
- **Reading-list selection** — rank the most relevant papers per topic by citations, network centrality, or a three-axis composite (coupling centrality + citation impact + thematic representativeness)
- **PDF report generation** — declarative, theme-aware PDF engine built on ReportLab
- **Interactive HTML report** — the same report as one self-contained page: sections in a sidebar, live Plotly figures (zoom, hover, legend toggling), sortable and filterable tables; written beside the PDF (`topic_report.export.formats: [pdf, html]`)
- **Live report** — `pysyrev serve config.yaml` serves that page locally with a settings panel: change a ranking criterion, a node size or an edge scale and the section is rebuilt in place; the changed settings are shown as YAML to paste back into the config
- **Download full-text PDFs** — retrieve full-text PDFs for a list of candidates, e.g. the reading-list selection
- **Token cost estimation** — price review stage before running it when calling external API (anthropic, OpenAI, etc.)
- **Deferred batch reviewing** — screen the corpus through the provider's batch endpoint (`review.use_batch_api`): same prompts, results within 24 h, half price on input and output; interrupted runs re-attach to the batch already paid for

---

## Pipeline stages

| Stage | Key | Description |
|---|---|---|
| Bibliography | `bib` | Fetch, clean, filter, deduplicate, and optionally resolve references; record each paper's authors, institutions and countries (`actors` column) |
| LLM review | `review` | Screen documents against inclusion/exclusion criteria with one or more LLM reviewers |
| Topic modelling | `topic-model` | Cluster documents into topics using BERTopic; rank configurations by coherence |
| Report | `topic-report` | Generate a PDF report from the selected topic model run, including the bibliographic coupling, co-citation and topic-connectivity network panels (recomputed from the reviewed corpus' references), the actors section (top countries, institutions, authors and their collaboration networks) and, with an OpenAlex key, the sleeping beauties section |

All sections are optional — only the stages declared in the config file are executed. Each stage auto-detects the most recent output of the previous one when run standalone.

---

## Installation

> **Prerequisite:** Python ≥ 3.10.

### From PyPI

```bash
pip install pysyrev
```

Optional extras:

```bash
pip install "pysyrev[citations]"   # BibDataset.fetch_citations (CrossRef, Semantic Scholar)
pip install "pysyrev[langdetect]"  # bib.clean.use_langdetect
```

Topic-model pre-processing also needs a spaCy English model, which is not a pip dependency:

```bash
python -m spacy download en_core_web_lg
```

### From source

```bash
git clone <repo-url>
cd pysyrev
pip install -e .
```

## Documentation
Documentation is available from [here](https://pysyrev.readthedocs.io/en/latest/)

## Quick start

### CLI

```bash
# Check the installed version
pysyrev --version

# Run all configured stages (only stages present in the config are executed)
pysyrev config.yaml

# Run a single stage
pysyrev config.yaml --stage bib
pysyrev config.yaml --stage topic-report

# Run multiple specific stages in one call (always executed in canonical order)
pysyrev config.yaml --stage topic-model topic-report

# Run from a given stage to the end (all configured stages from that point onwards)
pysyrev config.yaml --from topic-model
pysyrev config.yaml --from topic-report

# Explore the report live: the interactive page plus a settings panel (writes nothing)
pysyrev serve config.yaml
pysyrev serve config.yaml --port 8765 --no-browser

# Download full-text PDFs for a list of candidates (Unpaywall → OpenAlex → Elsevier TDM)
pysyrev download candidates.csv output_folder/
pysyrev download candidates.csv output_folder/ --config download_config.yaml

# Price the review stage before running it (counts tokens, calls no model)
pysyrev estimate config.yaml
pysyrev estimate config.yaml --sweep            # what other items_per_call would cost
pysyrev estimate config.yaml --calibrate previous_run/reviewed_total.csv

# List the mandatory sections/keys, and check which stages a config can run
pysyrev check
pysyrev check config.yaml
pysyrev check config.yaml --stage bib
```

Valid stage names: `bib` | `review` | `topic-model` | `topic-report`.
`--stage` and `--from` are mutually exclusive.

> If the `pysyrev` command is not available (e.g. editable install not yet registered), use `python -m pysyrev` as a drop-in replacement.

### Python API

```python
from pysyrev import Pipeline, ALL_STAGES

# Full pipeline in one call — runs only the stages declared in the config
pipeline = Pipeline.from_config("config.yaml")
pipeline.run()

# Run specific stages (always executed in canonical order)
pipeline.run(stages=["bib", "review"])
pipeline.run(stages=["topic-report"])  # generates the PDF report and its HTML twin

# Run from a given stage to the end
start = ALL_STAGES.index("topic-model")
pipeline.run(stages=ALL_STAGES[start:])

# Access results
df_all    = pipeline.bib.dataset          # pd.DataFrame — all collected documents
df_kept   = pipeline.review.included_docs # pd.DataFrame — LLM-screened inclusions
topic     = pipeline.topic                # TopicModel
report    = pipeline.report               # TopicReport (incl. coupling + co-citation panels)
```

### Report-only run

A config containing only the `topic_report` (and optionally `report` and `llm`) sections is valid. This lets you generate or regenerate a report from a previous topic-model run without re-running the full pipeline:

```yaml
# report_only.yaml
topic_report:
  run_dir: /path/to/topic_modeling/run_2026-05-01T120000/  # or leave blank to auto-detect
  export:
    export_dir: /path/to/output/report/
```

Which model configuration is rendered comes from `topic_model.best_model_index` (default `0`, the highest-ranked one), not from the `topic_report` section.

```bash
pysyrev report_only.yaml
```

### Actors: who drives the literature

The `bib` stage gives every record an `actors` column — its authors, institutions and countries, each keyed by the strongest identity its source offers (`orcid:` > OpenAlex/WoS id > normalised name for authors, `ror:` > OpenAlex id > name for institutions, ISO 3166 codes for countries). ORCID and ROR are shared across sources, so OpenAlex and WoS records of the same person or institution meet on them; after the merge, a name-only actor is re-keyed onto the identified one bearing the same unambiguous name.

The report's actors section renders whenever the reviewed corpus carries that column (tune it under `topic_report.sections.actors`). The same analyses are available from Python, whatever the source of the corpus:

```python
import pandas as pd
from pysyrev.core.networks import build_collaboration, collaboration_summary, rank_actors

df = pd.read_csv("reviewed_included.csv")

collaboration_summary(df)                               # coverage, team size, international share…
rank_actors(df, "country", top=15)                      # papers (full / fractional), citations, active years
rank_actors(df, "institution", sort_by="fractional")
collab = build_collaboration(df, "author", min_papers=2)  # Leiden communities + layout
collab.plot()
```

A corpus exported before the column existed has no actors section: re-run its `bib` stage.

### Sleeping beauties

A *sleeping beauty* is a work that went almost uncited for years, then was suddenly cited a lot — an idea the field rediscovered. The report scores two populations: the references cited by at least `min_ref_freq` corpus documents (the field's intellectual base) and the corpus documents themselves.

Each work's citations per year, over its whole life, come from OpenAlex (one request per work, cached). The **beauty coefficient B** (Ke et al., PNAS 2015) measures how far that curve sags below the straight line from publication to peak; the **awakening** is the year where it lies farthest from that line. B alone rewards any upward-bending curve — the growth of the literature bends nearly every old, steadily cited work's — so a work is flagged only when it is old enough, slept long and deeply enough (few citations a year), and drew a real peak. OpenAlex's duplicate records of a classic are merged and their citations added. The section is skipped until `citation_history` is declared:

```yaml
topic_report:
  sections:
    sleeping_beauties:
      min_ref_freq: 5          # references cited by at least 5 corpus documents are scored
      max_sleep_mean: 3.0      # most citations per year while asleep
      citation_history:
        api_key: ${OPENALEX_API_KEY}
        cache: cache/citation_histories.json
```

The thresholds can be tuned in the live report without a new request. Review corpora are mostly recent, so the sleepers usually show up among the references rather than the corpus documents. The building blocks work on their own:

```python
from pysyrev.core.api.openalex_client import OpenAlexClient
from pysyrev.core.sleeping_beauty import (beauty_coefficient, fetch_citation_history_openalex,
                                          sleeping_beauties)

client = OpenAlexClient(api_key="...")

beauty_coefficient([0, 0, 1, 0, 0, 2, 15, 40])          # Beauty(beauty=70.7..., awakening=5, peak=7)
works = fetch_citation_history_openalex(["W2020543838"], client, cache_path="histories.json")
sleeping_beauties({k: w.counts for k, w in works.items()},
                  {k: w.year for k, w in works.items()})  # one row per work, best sleepers first
```

The implementation is pysyrev's own: pyscisci's version fails on pandas 3 and, patched, turns citation-free years into one citation and starts the series at the first citation rather than at publication.

### Frontier papers

Which papers might push the field's frontier? Publication metrics point at candidates; an LLM reads them and says whether the metric is right. Four families, computed on the reviewed corpus and its references (completed from OpenAlex) with [pySciSci](https://github.com/SciSciCollective/pyscisci):

- **original** — Uzzi et al. (2013): the journal pairs of the reference list are z-scored against a null of shuffled references (widened with OpenAlex articles around the corpus); a low 10th percentile means atypical combinations;
- **disruptive** — the CD index of Funk & Owen-Smith (2017), counted over all of OpenAlex with three count requests per paper (on the corpus alone it is almost always negative). pysyrev's own implementation: pySciSci's counts the focal paper, and papers older than it, among those citing its references;
- **interdisciplinary fields** — Rao-Stirling diversity of the references over the OpenAlex subfields;
- **interdisciplinary topics** — the same diversity over the paper's BERTopic topic mix.

The best papers of each family are put to the LLM of the `llm` section as a claim, with the facts behind it (fields and journals cited, topic mix, citation counts). It answers from the title and abstract: `confirmed`, `partly`, `refuted` or `undetermined`, quoting the sentence its verdict rests on — a positive verdict whose quote is not in the abstract is set back to `undetermined`. Everything is cached. The metrics are computed from references and citations, never from content, so the refutation rate is itself a result: on one review of energy services, the LLM confirmed most interdisciplinary candidates and refuted every disruptive one.

```yaml
topic_report:
  sections:
    frontier_papers:
      scope: energy services and decent living standards   # the review's subject, for the LLM (default: review.inclusion_criteria)
      openalex:
        api_key: ${OPENALEX_API_KEY}
```

Install pySciSci with `pip install pysyrev[frontier]`. From Python: `pysyrev.core.frontier_papers.find_frontier_papers(docs, client, llm_config, bertopic_results=…)`.

---

## Configuration

A single YAML file controls all stages. Copy `pysyrev/templates/config.yaml` and fill in the sections you need — or start from one of the fuller, annotated files in `config_examples/`. Sections not present in the file are simply skipped.

Set a root-level `output_dir:` to keep every result of a project in one folder: each section then exports to `<output_dir>/<section>/` (`bib/`, `review/`, `topic_model/`, `topic_report/`), and its own `export.export_dir` becomes an optional override — relative to `output_dir`, or absolute.

### Mandatory sections and keys

Each stage reads its own section, and only its own: an incomplete `topic_model:` cannot stop `--stage bib`. Loading reports such a section and keeps going; the error is raised when a stage that needs it runs. Run `pysyrev check` for the authoritative, always-current list, and `pysyrev check config.yaml` to see which stages your file can run.

| Stage | Needs | Mandatory keys | Also reads when valid |
|---|---|---|---|
| `bib` | `bib:` | at least one source among `wos:` / `open_alex:` / `scopus:` / `pubmed:` | — |
| `review` | `review:` | `export.export_dir` (or a root `output_dir`), `text_inputs`, `inclusion_criteria`, `exclusion_criteria`, `reviewers[]` (`name`, `model_id`, `provider`, `backstory`), `workflow` | `topic_model:` |
| `topic-model` | `topic_model:` | `export.export_dir` (or a root `output_dir`) | `llm:`, `topic_report:` |
| `topic-report` | `topic_report:` | none | `topic_model:`, `llm:` |

The `llm:` section (topic labelling) is optional everywhere, but needs `provider` and `model_id` once declared.

Key auto-detection rules (when fields are left blank):

| Blank field | Auto-detected from |
|---|---|
| `review.doc_dataset` | latest run in `bib.export.export_dir` |
| `topic_model.doc_dataset` | latest run in `review.export.export_dir` (also the source the report's network panels are recomputed from) |
| `topic_report.run_dir` | latest run in `topic_model.export.export_dir` |

### LLM providers

Each reviewer (and the optional `llm:` labelling section) names a `provider`. Credentials never live in the YAML: every provider reads its own environment variable, resolved from the `env:` file the config points at.

| `provider` | Key | Default endpoint |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | Anthropic API |
| `openai` | `OPENAI_API_KEY` | OpenAI API |
| `albert` | `ALBERT_API_KEY` | `https://albert.api.etalab.gouv.fr/v1` |
| `ollama` | — | `http://localhost:11434/v1` |
| `litellm` (default) | provider-dependent | LiteLLM routing |

`provider: albert` targets the French State's sovereign gateway (Etalab / DINUM), where access is granted to public-sector users rather than purchased — reported cost is therefore always 0. It fronts open-weight models served by vLLM, so structured output depends on the deployment: pysyrev asks for a strict `json_schema` first and, if the endpoint refuses, falls back to `json_object` and then to plain JSON parsing, keeping the level that worked for the rest of the run. List the model ids your key can reach with:

```bash
curl -H "Authorization: Bearer $ALBERT_API_KEY" https://albert.api.etalab.gouv.fr/v1/models
```

### Reasoning models and `max_tokens`

Some models draft their reasoning before writing the answer. Those tokens come out of `max_tokens` and are billed as output like any other.

- **Does not reason** — `claude-haiku-4-5` and earlier Claude models. The whole budget goes to the answer.
- **Reasons** — `claude-sonnet-5`, `claude-opus-5` and later, and Albert's `openai/gpt-oss-*`.

**Watch out:** with a reasoning model, `max_tokens` has to cover the thinking *as well as* the answer, and the same review costs more output tokens per article. Set it too low and the answer is cut off mid-sentence. Albert's gpt-oss makes this hard to see — its thinking is returned nowhere and counted in no usage figure, so nothing in the response tells you where the budget went; `reasoning_effort: low` keeps it short.

---

## Getting started

See the `tutorials/` folder for step-by-step Jupyter notebooks and annotated configuration examples covering each pipeline stage.

---


## Contributing

### Development and improvement

- Benjamin Pillot
- Théo Chamarande
- Kevin Chapuis

### Conceptualization and Coordination

- Benjamin Pillot

---

<div align="center">
  <img src="docs/espace-dev-ird.png" alt="organizations" width="600"/>
</div>

---