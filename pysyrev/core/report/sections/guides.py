"""
"How to read this section" boxes — one at the top of each report section.

Each says what the section's results are and how they were computed, in a few
sentences, and follows the settings the section was built with so it never
describes a computation that did not run.
"""

from html import escape

_TITLE = "How to read this section"


def _box(*sentences) -> dict:
    return {"type": "callout", "title": _TITLE,
            "text": " ".join(s for s in sentences if s)}


def topics_guide(ranked: bool, labelled: bool) -> dict:
    repr_docs = (
        "<br/><b>Representative documents</b> are those whose wording is closest to "
        "the topic's: the cosine similarity (<b>Sim.</b>) between the document's "
        "c-TF-IDF vector and the topic's — BERTopic's own measure, computed here "
        "on every document of the topic, most typical first. It is a lexical "
        "measure: it says nothing about citations or influence, which the paper "
        "selection section weighs."
        if ranked else
        "<br/><b>Representative documents</b> are the few the topic model kept: "
        "those whose c-TF-IDF vector is closest to the topic's, picked by "
        "BERTopic from a sample of the topic's documents and listed unordered."
    )
    return _box(
        "Topics are found by BERTopic: each document's title and abstract is "
        "embedded by a language model, the embeddings are reduced with UMAP and "
        "clustered with HDBSCAN. Documents that fit no cluster are outliers and "
        "are left out of every topic table.",
        "<b>Keywords</b> are the topic's top n-grams by c-TF-IDF — frequent in "
        "this topic, rare in the others.",
        ("<b>Labels</b> are written by an LLM from those keywords and a few "
         "representative documents." if labelled else ""),
        repr_docs,
    )


def networks_guide(cfg) -> dict:
    return _box(
        "Three views of the corpus' reference lists.",
        "<br/>• <b>Bibliographic coupling</b> links two corpus documents that cite the "
        "same works — strength = shared references / √(references of each). It "
        "groups papers that build on the same basis today: research fronts.",
        "<br/>• <b>Co-citation</b> links two cited works that corpus documents cite "
        f"together (works cited by at least {cfg.cocitation.min_ref_freq} "
        "documents) — strength = co-citing documents / √(citations of each). It "
        "reveals the intellectual base the field stands on.",
        "<br/>• <b>Direct citation</b> links a corpus document to the corpus "
        "documents it cites. It has a direction and a date: the "
        f"<b>historiograph</b> draws the {cfg.citation.top_n} documents the "
        "corpus cites most along time and topics, "
        + ("the <b>main path</b> the chain of citations most of the field's "
           "lineage runs through — a citation's <b>search path count</b> (SPC) "
           "is the share of all chains from the oldest documents to the newest "
           "passing through it"
           + (f", the {cfg.citation.key_routes} citations of highest SPC adding "
              "their own best chains (key routes)" if cfg.citation.key_routes else "")
           + " — " if cfg.citation.main_path else "")
        + "and the <b>citation flows</b> show which topics, and which coupling "
        "communities, draw on which. A "
        "document's <b>local citations</b> count the corpus documents citing it.",
        "<br/>In the coupling and co-citation networks, communities are found with the Leiden algorithm "
        "(resolutions swept, the partition with the best modularity kept); "
        "communities too small to report form an unassigned tail. A node's "
        "<b>strength</b> is the sum of its link weights. The layout is "
        "force-directed on the same weights, and only each node's "
        "k strongest links are drawn (backbone).",
        "<br/><b>Community sub-themes</b> are the TF-IDF terms that set each "
        "community apart. The <b>community × topic mapping</b> crosses coupling "
        "communities with BERTopic topics, and the <b>connectivity</b> panels "
        "score how strongly topics and communities are coupled to each other, "
        "against what chance would give.",
    )


def actors_guide(cfg, topics: bool = False) -> dict:
    sort_text = {
        "papers": "the number of papers they sign (full counting: a paper counts "
                  "once for each of its actors)",
        "fractional": "fractional counting (each paper is worth 1, split equally "
                      "among its actors of the same level)",
        "citations": "the citations received by the papers they sign",
    }[cfg.sort_by]
    net = cfg.network
    network_text = (
        "In each <b>collaboration network</b>, two actors are linked when they "
        "sign papers together; the link strength is normalised "
        f"({net.normalize}) for the layout and the Leiden communities, so that "
        "big producers do not attract every link. Only actors with at least "
        f"{net.min_papers} papers are drawn (the {net.max_nodes} most productive "
        f"at most); node area follows {net.size_by}, edge width the number of "
        "co-signed papers."
        if net.enabled else "")
    tc = cfg.topics
    topics_text = (
        "The <b>… and topics</b> panels cross the actors with the topics: which "
        "topics each actor works on, who signs each topic, and the "
        "<b>schools</b> — collaboration communities that also share their "
        "topics. <b>Specialization</b> compares an actor's share of papers in a "
        "topic with the topic's share of the corpus (1× = average)."
        if topics and tc.enabled and tc.levels else "")
    return _box(
        f"Rankings order actors by {sort_text}; the table also gives the other "
        "counts, the share of the papers they sign and their active years. A "
        "country or institution is credited once per paper, however many of its "
        "authors sign it.",
        network_text,
        topics_text,
    )


def temporal_guide() -> dict:
    return _box(
        "How each topic's output evolves over the years. The per-year curves "
        "count the documents a topic publishes each year; a rolling mean "
        "smooths them, and the share of the year shows a topic's weight in the "
        "field's output regardless of the field's overall growth.",
        "The cumulative views add the years up: in absolute numbers, as a share "
        "of the topic's own documents (when each topic took off), and weighted "
        "by BERTopic's topic probabilities (a document counts towards every "
        "topic it partly belongs to).",
    )


def sleeping_beauties_guide(cfg) -> dict:
    return _box(
        "Sleeping beauties are works that went almost uncited for years, then "
        "were suddenly cited a lot — ideas the field rediscovered. Two "
        "populations are scored: the references cited by at least "
        f"{cfg.min_ref_freq} corpus documents (the field's intellectual base), "
        "and the corpus documents themselves.",
        "<br/>Each work's citations per year, over its whole life, come from "
        "OpenAlex. The <b>beauty coefficient B</b> (Ke et al., PNAS 2015) "
        "compares that curve, up to its peak year, with the straight line from "
        "the publication year to the peak: the further the curve sags below "
        "the line — a long quiet spell, then a late surge — the larger B. A "
        "work cited at once scores B ≤ 0. The <b>awakening</b> is the year, "
        "before the peak, where the curve lies farthest from that line; the "
        "years before it are the <b>sleep</b>.",
        "<br/>B alone rewards any curve that bends upward, and the growth of "
        "the literature bends the curve of almost every old, steadily cited "
        "work. A work is therefore flagged only when it is at least "
        f"{cfg.min_age} years old, slept at least {cfg.min_sleep_years} years "
        f"at no more than {cfg.max_sleep_mean:g} citations a year (van Raan's "
        f"depth of sleep), and drew at least {cfg.min_peak_citations} citations "
        f"in its peak year" + (f", with B ≥ {cfg.min_beauty:g}" if cfg.min_beauty else "")
        + ". The years counted end with the last complete year.",
        "<br/>In the tables: <b>Awake</b> is the awakening year, <b>Sleep (y)</b> "
        "the years asleep, <b>Cit./y</b> the citations per year while asleep, "
        "<b>Peak (cit.)</b> the peak year and its citations, <b>Corpus cit.</b> "
        "the corpus documents citing the work, <b>1st corpus</b> the year one "
        "first did, and <b>Citing topic</b> the topic most of them belong to.",
        "<br/>OpenAlex keeps duplicate records of some classics and splits "
        "their citations between them: records sharing an id, a DOI, or the "
        "same title, year and first author are merged and their citations "
        "added. Compare <b>1st corpus</b> with the awakening to see whether "
        "this field took part in the rediscovery or followed it. The "
        "<b>candidates not retained</b> tables list the highest B that missed "
        "a threshold, and which one.",
    )


def frontier_papers_guide(cfg, verified: bool, scope_label: str,
                          subject: str = None, subject_from: str = None) -> dict:
    field = (
        f" The LLM is told the review's field, from {subject_from}: "
        f"<i>{escape(subject)}</i>." if verified and subject else
        " The LLM is told nothing of the review's field (no <i>scope</i>, no "
        "inclusion criteria): it judges each paper in absolute terms."
        if verified else "")
    llm = (
        "<br/>Each candidate is then put to the LLM as a claim — the family's "
        "conclusion and the facts behind it — and the LLM answers from the title "
        "and abstract alone: <b>confirmed</b>, <b>partly</b>, <b>refuted</b> (the "
        "abstract shows the opposite, or a contribution of another kind, such as a "
        "review or a routine application) or <b>undetermined</b>. It must first "
        "copy, word for word, the sentence its verdict rests on: a positive "
        "verdict whose quote is not in the abstract is set back to undetermined. "
        "The metrics are computed from references and citations, never from what "
        "a paper says — a high refutation rate is information about the metric, "
        "not a failure of the section." + field
        if verified else
        "<br/>No LLM checked these candidates (no <i>llm</i> section, or "
        "<i>verify: false</i>): they are what the metrics point at, "
        "unconfirmed."
    )
    return _box(
        "Papers that may push the field's frontier, pointed at by publication "
        "metrics (pySciSci, Gates &amp; Barabási 2023) computed on the corpus and "
        "its references, completed from OpenAlex. Four families, the "
        f"{cfg.n_per_family} best papers of each are the candidates:",
        "<br/>• <b>Original</b> — Uzzi et al. (2013): the pairs of journals in "
        "the reference list are z-scored against a null where the cited journals "
        "are shuffled among references of the same year"
        + (", widened by OpenAlex articles around the corpus" if cfg.background else "")
        + ". The 10th percentile is the novelty (low: atypical combinations), the "
        "median the conventionality.",
        "<br/>• <b>Disruptive</b> — the CD index of Funk &amp; Owen-Smith (2017), "
        "(n<sub>i</sub> - n<sub>j</sub>) / (n<sub>i</sub> + n<sub>j</sub> + "
        "n<sub>k</sub>): n<sub>i</sub> works cite the paper but none of its "
        "references, n<sub>j</sub> cite both, n<sub>k</sub> cite its references "
        "but not it, "
        + ("over all of OpenAlex" if cfg.disruption_scope == "global"
           else "within the corpus")
        + f"; ranked among papers cited at least {cfg.min_citations} times, and "
        "only when positive. It is dominated by n<sub>k</sub>: a paper whose "
        "references are rarely cited scores high by construction.",
        f"<br/>• <b>Interdisciplinary (fields)</b> — Rao-Stirling diversity of "
        f"the references over the OpenAlex {scope_label}s, the distance between "
        "two of them being 1 - the cosine of their citation profiles over the "
        "corpus.",
        "<br/>• <b>Across topics</b> — the same diversity over the paper's "
        "BERTopic topic mix, the distance between two topics being 1 - the "
        "cosine of their columns.",
        llm,
    )


def topic_characteristics_guide() -> dict:
    return _box(
        "The size and the citation impact of each topic. Citations are raw "
        "counts from the bibliographic sources: they favour older papers, which "
        "had more time to be cited. Mean citations correct for the topic's "
        "size; the sum over a topic's most cited documents shows whether its "
        "impact rests on a few landmark papers; and the topic distribution of "
        "the corpus' most cited documents shows which topics hold the field's "
        "most visible work.",
    )


def topic_similarity_guide() -> dict:
    return _box(
        "How close the topics are in content. Every document carries a "
        "probability for each topic (BERTopic's approximate topic "
        "distribution); two topics are similar when they claim the same "
        "documents — the cosine similarity of their probability columns. A "
        "dendrogram, when shown, groups the topics by Ward hierarchical "
        "clustering and sets the order of the heatmap.",
    )


def paper_selection_guide(cfg, composite_used: bool, local_used: bool = False) -> dict:
    budget = (
        f"A reading budget of {cfg.budget} papers is shared among the topics "
        f"({'by the square root of' if cfg.allocation == 'sqrt' else 'in proportion to'} "
        f"their number of eligible papers, at least {cfg.min_per_topic} each)."
        if cfg.budget else
        f"Each topic contributes {cfg.proportion_per_topic:.0%} of its papers.")
    scope = f"Only papers published from {cfg.min_year} on are eligible. {budget}"

    if composite_used:
        comp = cfg.composite
        relevance = ("citations per year" if comp.relevance_mode == "cpy" else
                     "the mean of citations per year and raw citations")
        local = (
            " Citations are counted twice and blended: those from anywhere, and "
            "the <i>local</i> ones, from the documents of the corpus (column "
            f"Loc.), which weigh {comp.local_weight:.0%} of the axis — a paper "
            "widely cited elsewhere but seldom by this field ranks lower than "
            "its global count suggests." if local_used else "")
        aggregate = {
            "mean": "their (weighted) mean — a weak axis can be made up by "
                    "strong ones",
            "gmean": "their geometric mean — a weak axis drags the score down",
            "chebyshev": "their minimum (Chebyshev) — a paper scores only as "
                         "high as its weakest axis, so all-round papers win",
        }[comp.aggregate]
        weights = (f" Axes are weighted {list(comp.weights)} (centrality, "
                   "typicality, relevance)." if comp.weights else "")
        ranking = (
            "Papers are ranked by a <b>three-axis score</b>, each axis a "
            "percentile (0–1) within the paper's topic, so a paper is compared "
            "with the papers it competes with for the topic's reading slots:",
            "<br/>• <b>Centrality (Cent.)</b> — the paper's position in the whole "
            "bibliographic-coupling network: mean of the percentiles of its "
            "PageRank and of its weighted degree. High = it shares many "
            "references with the rest of the corpus.",
            f"<br/>• <b>Relevance (Rel.)</b> — citation impact: {relevance}, counted "
            "over complete years only, so a recent paper is not penalised for "
            f"the year still running.{local} Papers of the current year have no "
            "complete year: their relevance is n.d. and they are scored on the "
            "two other axes.",
            "<br/>• <b>Typicality (Typ.)</b> — how prototypical the paper's wording is "
            "of its topic: the same c-TF-IDF similarity that ranks the "
            "representative documents of section 1.",
            f"<br/>The <b>Score</b> combines the three axes by {aggregate}.{weights} "
            "A paper outside the coupling network (no reference shared with the "
            "corpus) has no score and comes last.",
        )
    else:
        ranking = ({
            "citations": "Papers are ranked by their raw citation count.",
            "random": "Papers are drawn at random (a baseline to compare "
                      "the other rankings with).",
            "coupling": "Papers are ranked by their strength in the "
                        "bibliographic-coupling network: how much of their "
                        "references they share with the rest of the corpus.",
            "co_citation": "Papers are ranked by their strength in the "
                           "co-citation network: how often the corpus cites "
                           "them together with other works.",
            "composite": "The three-axis score needs the coupling network, "
                         "which could not be built: papers are ranked by their "
                         "raw citation count instead.",
        }[cfg.selection_by],)

    reviews = (
        "<br/><b>Reviews</b> are added beside the ranking, detected by their "
        "document type and/or title and ranked on citations alone; the most "
        "recent ones keep a guaranteed place, since they have had no time to be "
        "cited. The <b>Selection</b> column says why each paper is listed."
        if cfg.review.enabled else "")
    return _box(
        "A reading list: the papers of each topic most worth reading first.",
        scope, *ranking, reviews,
        "<br/><b>Cit.</b> counts a paper's citations anywhere; <b>Loc.</b>, when "
        "shown, the corpus documents citing it — its weight in this field.",
    )


def overview_guide() -> dict:
    return _box(
        "The topic model is chosen among many fits (UMAP and HDBSCAN parameter "
        "grid). Each fit is scored on four criteria — <b>entropy</b> (how evenly "
        "documents spread over the topics), <b>coherence</b> (how often a "
        "topic's top words occur together in the documents), the number of "
        "documents assigned to a topic (the rest are <b>outliers</b>) and "
        "<b>diversity</b> (the share of distinct words among the topics' top "
        "words). The fits are ranked by their distance to the ideal on all "
        "four, and the selected one is described below. <b>Purity</b> = "
        "coherence × diversity. <b>HDBSCAN parameters</b> read "
        "min_topic_size_min_samples: the smallest number of documents a topic "
        "may hold, then how conservative the clustering is.",
    )
