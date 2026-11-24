"""
The actors section: who drives the literature — countries, institutions, authors.

Built from the reviewed dataset's canonical ``actors`` column only (see
:mod:`pysyrev.core.actors`), so it reads the same whatever the source. Per
level: the most involved actors, then their collaboration network.

Like the other optional sections it degrades rather than propagates: a level
whose network cannot be built (too few actors, too sparse) keeps its ranking
and says why the graph is missing.
"""

from collections import Counter

import numpy as np
import pandas as pd

from pysyrev.core.actors import ACTORS, level_entities
from pysyrev.core.bib import ID
from pysyrev.core.report.sections.common import _topic_label
from pysyrev.core.report.sections.networks import (_export_network_html,
                                                   _topic_of_nodes)

_LEVEL_TITLES = {"country": "Countries", "institution": "Institutions", "author": "Authors"}
_LEVEL_NOUNS = {"country": "country", "institution": "institution", "author": "author"}
_PLURAL = {"country": "countries", "institution": "institutions", "author": "authors"}

_SORT_TEXT = {
    "papers":     "number of papers (full counting)",
    "fractional": "fractional count (each paper split among its {plural})",
    "citations":  "citations received by their papers",
}


_SIZE_TEXT = {
    "citations":  "the citations its papers received",
    "papers":     "its number of papers",
    "fractional": "its fractional paper count",
}


_EDGE_TEXT = {
    "count":  "the number of papers co-signed",
    "weight": "the {norm}-normalised link strength",
}


def _pct(x) -> str:
    return "-" if pd.isna(x) else f"{x:.0%}"


def _identity_share(df, level):
    """Share of a level's distinct actors keyed by an identifier rather than a
    name — the reliability of every count below. ``None`` for countries."""
    if level == "country":
        return None
    keys = {e["key"] for cell in df[ACTORS] for e in level_entities(cell, level)}
    if not keys:
        return None
    schemes = Counter(k.split(":", 1)[0] for k in keys)
    return 1 - schemes.get("name", 0) / len(keys), schemes


def _summary_blocks(df):
    from pysyrev.core.networks import collaboration_summary

    s = collaboration_summary(df)
    n = s["n_papers"] or 1
    items = [
        {"key": "Papers", "value": s["n_papers"]},
        {"key": "With authors", "value": f"{s['with_author']} ({s['with_author'] / n:.0%})"},
        {"key": "With institutions", "value": f"{s['with_institution']} ({s['with_institution'] / n:.0%})"},
        {"key": "With countries", "value": f"{s['with_country']} ({s['with_country'] / n:.0%})"},
        {"key": "Distinct authors / institutions / countries",
         "value": f"{s['n_author']} / {s['n_institution']} / {s['n_country']}"},
        {"key": "Mean authors per paper",
         "value": "-" if np.isnan(s["mean_authors"]) else f"{s['mean_authors']:.1f}"},
        {"key": "Single-author papers", "value": _pct(s["single_author_share"])},
        {"key": "Multi-institution papers", "value": _pct(s["multi_institution_share"])},
        {"key": "International papers (>= 2 countries)", "value": _pct(s["international_share"])},
    ]
    blocks = [
        {"type": "paragraph", "text": (
            "Who writes this literature, and with whom. Each paper's authors, "
            "institutions and countries come from the bibliographic sources "
            "(OpenAlex, Web of Science…) and are unified on shared identifiers "
            "(ORCID for people, ROR for institutions, ISO codes for countries). "
            "Shares below are computed among the papers that carry the level, "
            "not the whole corpus.")},
        {"type": "key_value", "items": items},
    ]
    notes, by_name = [], False
    for level in ("author", "institution"):
        share = _identity_share(df, level)
        if share is not None:
            ident, _ = share
            by_name |= ident < 1
            notes.append(f"{ident:.0%} of {_PLURAL[level]} are identified by "
                         f"{'ORCID or a source id' if level == 'author' else 'ROR or a source id'}")
    if notes:
        tail = (" The others are matched on their normalised name (surname + "
                "first initial for authors), so homonyms may be merged and "
                "spelling variants split — read their counts as indicative."
                if by_name else "")
        blocks.append({"type": "callout", "title": "Identity of actors",
                       "text": "; ".join(notes) + "." + tail})
    return blocks


def _ranking_table(df, level, cfg):
    from pysyrev.core.networks import rank_actors

    r = rank_actors(df, level, top=cfg.top_n, sort_by=cfg.sort_by)
    if r.empty:
        return None
    headers = ["#", "Name"] + (["Country"] if level == "institution" else []) + [
        "Papers", "Fractional", "Share", "Citations", "Cit./paper", "Active"]
    rows = []
    for i, row in enumerate(r.itertuples(index=False), 1):
        span = "-" if pd.isna(row.first_year) else f"{row.first_year}–{row.last_year}"
        line = [str(i), str(row.name)[:60]]
        if level == "institution":
            line.append(row.country or "-")
        line += [str(int(row.papers)), f"{row.fractional:.1f}", _pct(row.share),
                 str(int(row.citations)), f"{row.citations_per_paper:.1f}", span]
        rows.append(line)
    # cm, summing to the 17 cm text width; the numeric columns are sized to
    # their header (9 pt bold + 2 × 6 pt padding).
    widths = (([0.9, 3.1, 1.7] if level == "institution" else [0.9, 4.8]) +
              [1.5, 2.1, 1.4, 1.9, 2.0, 2.4])
    sort_text = _SORT_TEXT[cfg.sort_by].format(plural=_PLURAL[level])
    return {
        "type": "table",
        "title": f"Top {len(rows)} {_PLURAL[level]} by {sort_text}",
        "headers": headers, "rows": rows, "col_widths": widths,
    }


def _collaboration(df, level, net, cache):
    """The collaboration network of *level*, built once per set of the
    settings it depends on when a *cache* dict is given."""
    from pysyrev.core.networks import build_collaboration

    params = dict(min_papers=net.min_papers, max_nodes=net.max_nodes,
                  normalize=net.normalize, resolution_range=net.resolution_range,
                  resolution_step=net.resolution_step, min_size=net.min_size)
    if cache is None:
        return build_collaboration(df, level, **params)
    key = (level, repr(sorted(params.items())))
    if key not in cache:
        cache[key] = build_collaboration(df, level, **params)
    return cache[key]


def _network_blocks(df, level, cfg, export_to, network_cache=None,
                    topic_info=None):
    """The collaboration network of *level*. *topic_info*, a
    ``(dominant topic by actor key, topic names)`` pair, colours the nodes by
    topic when ``network.color_by`` asks for it."""
    from pysyrev.core.networks import plot_network, backbone_edges

    net = cfg.network
    try:
        result = _collaboration(df, level, net, network_cache)
    except Exception as e:
        return [{"type": "paragraph",
                 "text": f"No {_LEVEL_NOUNS[level]} collaboration network: {e}."}]
    if int((result.W > 0).sum()) == 0:
        return [{"type": "paragraph", "text": (
            f"No {_LEVEL_NOUNS[level]} collaboration network: none of the "
            f"{result.n_nodes} most productive {_PLURAL[level]} share a paper.")}]

    meta = result.node_meta
    papers = np.array([float(meta.get(k, {}).get("papers", 0) or 0) for k in result.node_ids])
    size = np.array([float(meta.get(k, {}).get(net.size_by, 0) or 0) for k in result.node_ids])
    names = [str(meta.get(k, {}).get("name") or k) for k in result.node_ids]
    # Name the largest nodes — the ones the eye goes to first.
    top = set(np.argsort(-size)[:net.n_labels].tolist())
    node_text = [names[i][:28] if i in top else "" for i in range(result.n_nodes)]
    dominant, topic_names = topic_info or ({}, {})
    by_topic = net.color_by == "topic" and bool(dominant)
    node_topics = np.array([int(dominant.get(k, -1)) for k in result.node_ids])
    hover = []
    for i, k in enumerate(result.node_ids):
        m = meta.get(k, {})
        comm = int(result.labels[i])
        hover.append(
            f"<b>{names[i]}</b><br>"
            + (f"Country: {m.get('country')}<br>" if m.get("country") else "")
            + f"Papers: {int(papers[i])} (fractional {float(m.get('fractional') or 0):.1f})<br>"
            f"Citations: {int(m.get('citations') or 0)}<br>"
            f"Community: {'C%d' % comm if comm >= 0 else 'tail'}"
            + (f"<br>Main topic: {topic_names.get(int(node_topics[i]), '—')}"
               if dominant else ""))
    counts = result.counts

    def _edge_hover(a, b, w):
        n = f"Co-signed papers: {int(counts[a, b])}<br>" if counts is not None else ""
        return (f"<b>{names[a]}</b> ↔ <b>{names[b]}</b><br>{n}"
                f"{net.normalize.capitalize()} strength: {w:.3g}")

    fig = plot_network(result.coords, result.labels, result.W, k=net.backbone_k,
                       color_by=node_topics if by_topic else None,
                       color_labels=topic_names if by_topic else None,
                       edge_hover=_edge_hover, node_opacity=net.node_opacity,
                       hover_text=hover, size_by=size, node_text=node_text,
                       size_scale="sqrt", size_range=tuple(net.size_range),
                       edge_values=(result.counts if net.edge_width_by == "count" else None),
                       edge_scale="sqrt", edge_width_range=tuple(net.edge_width_range))

    connected = int((result.W.sum(axis=1) > 0).sum())
    kv = [
        {"key": f"{_LEVEL_TITLES[level]} drawn",
         "value": f"{result.n_nodes} (>= {net.min_papers} papers, at most {net.max_nodes})"},
        {"key": "Connected", "value": f"{connected} ({connected / result.n_nodes:.0%})"},
        {"key": "Collaboration links", "value": int((result.W > 0).sum() // 2)},
        {"key": f"Backbone edges (k={net.backbone_k})",
         "value": len(backbone_edges(result.W, result.labels, k=net.backbone_k))},
        {"key": "Leiden communities", "value": result.n_communities},
        {"key": "Modularity", "value": f"{result.modularity:.3f}"},
    ]
    if result.resolution is not None:
        kv.append({"key": "Leiden resolution", "value": f"{result.resolution:.2f}"})
    blocks = [{"type": "key_value", "items": kv}]

    comm_rows = []
    for c in sorted({int(x) for x in result.labels if x >= 0}):
        idx = [i for i in range(result.n_nodes) if int(result.labels[i]) == c]
        idx.sort(key=lambda i: -papers[i])
        comm_rows.append([f"C{c}", str(len(idx)), str(int(papers[idx].sum())),
                          ", ".join(names[i] for i in idx[:6])])
    if comm_rows:
        blocks.append({
            "type": "table",
            "title": f"Collaboration communities (most productive {_PLURAL[level]} first)",
            "headers": ["Community", "Members", "Papers*", "Main members"],
            "rows": comm_rows, "col_widths": [2.3, 2.1, 1.8, 10.8],
        })
    title = f"{_LEVEL_TITLES[level]} collaboration"
    blocks.append({
        "type": "plotly", "figure": fig, "filename_prefix": f"actors_{level}_network",
        "caption": (f"Two {_PLURAL[level]} are linked when they sign papers together; "
                    f"layout, communities and the {net.backbone_k} links drawn per node "
                    f"follow the {net.normalize}-normalised link strength. Colour is the "
                    + ("dominant topic (the topic of most of its papers)" if by_topic
                       else "Leiden community") + ", node area is proportional to "
                    f"{_SIZE_TEXT[net.size_by]} (the {net.n_labels} largest are named), "
                    f"and edge width grows with the square root of "
                    f"{_EDGE_TEXT[net.edge_width_by].format(norm=net.normalize)}. "
                    f"*Papers summed over members: a co-signed paper counts once per member."),
    })
    html = _export_network_html(fig, export_to, title)
    if html is not None:
        blocks.append(html)
    return blocks


_METRIC_TEXT = {
    "specialization": "specialization",
    "profile": "share of the row's papers",
    "topic_share": "share of the topic's papers",
}


def _short(text, n=32) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n - 1] + "…"


def _communities(df, level, cfg, network_cache):
    """Actor key → collaboration community (the tail left out); ``{}`` when
    the network cannot be built."""
    try:
        result = _collaboration(df, level, cfg.network, network_cache)
    except Exception:
        return {}
    return {k: int(c) for k, c in zip(result.node_ids, np.asarray(result.labels))
            if int(c) >= 0}


def _topic_blocks(df, level, cfg, at, doc_topics, communities, topic_names):
    """Actors × topics at *level*: the actor heatmap, the collaboration
    communities × topics with their table ("schools"), the leading actors of
    each topic. *at* is the level's :class:`ActorTopics`, *doc_topics* the
    topic of each row of *df*."""
    from pysyrev.core.networks import group_topics
    from pysyrev.core.report.figures import plot_actor_topic_matrix

    tc = cfg.topics
    plural, noun = _PLURAL[level], _LEVEL_NOUNS[level]
    blocks = []

    def _matrix(sub, labels, row_title, prefix, caption):
        cols = [j for j in range(len(sub.topics)) if sub.counts[:, j].sum() > 0]
        readings = {k: getattr(sub, k)()[:, cols]
                    for k in ("specialization", "profile", "topic_share")}
        fig = plot_actor_topic_matrix(
            sub.counts[:, cols], readings, labels,
            [_short(topic_names.get(sub.topics[j], sub.topics[j]), 30) for j in cols],
            metric=tc.metric, row_title=row_title)
        return {"type": "plotly", "figure": fig, "filename_prefix": prefix,
                "caption": caption}

    # 1. The most active actors, grouped by collaboration community.
    eligible = [i for i in range(len(at.keys)) if at.row_papers[i] >= tc.min_papers]
    rows = eligible[:tc.max_actors]
    if rows:
        dom = {i: int(np.argmax(at.counts[i])) for i in rows}
        far = 10 ** 9
        rows.sort(key=lambda i: (communities.get(at.keys[i], far), dom[i],
                                 -at.row_papers[i]))
        sub = at.subset(rows)
        labels = [_short(n or k) + (f" · C{communities[k]}" if k in communities else "")
                  for k, n in zip(sub.keys, sub.names)]
        blocks.append({"type": "paragraph", "text": (
            f"The {len(rows)} {plural} with the most papers in a topic (at least "
            f"{tc.min_papers}), grouped by collaboration community (· C<i>n</i>), "
            f"against the topics. A paper counts once for each of its {plural}; "
            "topic outliers are left out. <b>Specialization</b> = the share of the "
            f"{noun}'s papers in the topic / the topic's share of all papers: "
            "1× is the corpus average, whatever the sizes. The buttons switch to "
            f"the <b>{noun}'s profile</b> (its papers across the topics) or its "
            "<b>share of the topic</b> (the topic's papers it signs). Cells give "
            "the papers; the hover gives every reading.")})
        blocks.append(_matrix(
            sub, labels, _LEVEL_TITLES[level], f"actors_{level}_topics",
            f"{_LEVEL_TITLES[level]} × topics, coloured by "
            f"{_METRIC_TEXT[tc.metric]}; cells count papers."))

    # 2. Schools: collaboration communities × topics.
    if communities:
        members = {}
        for i, k in enumerate(at.keys):
            if k in communities:
                members.setdefault(communities[k], []).append(i)
        for c in communities.values():
            members.setdefault(c, [])
        heads = {c: [_short(at.names[i] or at.keys[i], 24)
                     for i in sorted(idx, key=lambda i: -at.row_papers[i])[:4]]
                 for c, idx in members.items()}
        names = {c: f"C{c} · " + ", ".join(heads[c][:2]) if heads[c] else f"C{c}"
                 for c in members}
        gt = group_topics(df, level, doc_topics, communities, names)
        if gt is not None and len(gt.keys) >= 2:
            order = sorted(range(len(gt.keys)), key=lambda i: gt.keys[i])
            gt = gt.subset(order)
            blocks.append({"type": "paragraph", "text": (
                f"<b>Schools</b>: the communities of the {noun} collaboration "
                "network against the topics — a school is a community that works "
                "together <i>and</i> on the same topics. A paper counts once per "
                "community, however many of its members sign it.")})
            blocks.append(_matrix(
                gt, [_short(n, 40) for n in gt.names], "Collaboration community",
                f"actors_{level}_schools",
                f"Collaboration communities × topics, coloured by "
                f"{_METRIC_TEXT[tc.metric]}; cells count papers."))
            P, focus = gt.profile(), gt.focus()
            table = []
            for i, c in enumerate(gt.keys):
                top = np.argsort(-P[i], kind="stable")[:2]
                tops = [f"{_short(topic_names.get(gt.topics[j], gt.topics[j]), 28)} "
                        f"({P[i, j]:.0%})" for j in top if P[i, j] > 0]
                table.append([f"C{c}", str(len(members.get(c, []))),
                              str(int(gt.row_papers[i])), ", ".join(heads[c]) or "—",
                              tops[0] if tops else "—", tops[1] if len(tops) > 1 else "—",
                              f"{focus[i]:.2f}"])
            blocks.append({
                "type": "table", "title": f"Schools — {noun} collaboration communities",
                "headers": ["Community", "Members", "Papers", "Main members",
                            "Main topic", "Second topic", "Focus"],
                "rows": table, "col_widths": [1.6, 1.6, 1.4, 4.6, 3.3, 3.3, 1.2]})
            blocks.append({"type": "paragraph", "text": (
                "<b>Members</b> counts the community's " + plural + " in the "
                "network; <b>Papers</b> its papers with a topic; the topics come "
                "with their share of those papers. <b>Focus</b> = 1 − the "
                "normalised entropy of that distribution: 1 for a single topic, "
                "0 for papers spread evenly over all of them.")})

    # 3. The leading actors of each topic.
    share = at.topic_share()
    table = []
    for j, t in enumerate(at.topics):
        order = [i for i in np.argsort(-at.counts[:, j], kind="stable")[:tc.leading_per_topic]
                 if at.counts[i, j] > 0]
        if not order:
            continue
        table.append([_short(topic_names.get(t, t), 40), str(int(at.topic_papers[j])),
                      "; ".join(f"{_short(at.names[i] or at.keys[i], 30)} "
                                f"({int(at.counts[i, j])} · {share[i, j]:.0%})"
                                for i in order)])
    if table:
        blocks.append({
            "type": "table",
            "title": f"Leading {plural} per topic (papers · share of the topic)",
            "headers": ["Topic", "Papers", f"Leading {plural}"],
            "rows": table, "col_widths": [4.2, 1.4, 11.4]})
    return blocks


def _level_topics(df, level, doc_topics, cache):
    """The level's :class:`ActorTopics`, computed once when a *cache* is kept."""
    from pysyrev.core.networks import actor_topics

    if cache is None:
        return actor_topics(df, level, doc_topics)
    key = ("topics", level)
    if key not in cache:
        cache[key] = actor_topics(df, level, doc_topics)
    return cache[key]


def _build_actors_section(df, section_cfg, export_to, section_n,
                          network_cache=None, bertopic_results=None,
                          topic_labels=None):
    """Section — authors, institutions and countries of the literature.

    *df* is the reviewed dataset; returns ``None`` when it has no ``actors``
    column (a corpus built before the column existed) or no actor at all.
    *network_cache*, a dict the caller keeps, spares rebuilding a collaboration
    network when the section is built again with the same network settings.
    With *bertopic_results*, each level of ``topics.levels`` gets an
    "<level> and topics" subsection, and the networks can be coloured by topic.
    """
    if df is None or ACTORS not in df.columns or df[ACTORS].isna().all():
        return None
    cfg = section_cfg
    from pysyrev.core.report.sections.guides import actors_guide

    tc = cfg.topics
    doc_topics = None
    if bertopic_results is not None and ID in df.columns:
        doc_topics = _topic_of_nodes(df[ID].tolist(), bertopic_results)
        if not (doc_topics >= 0).any():
            doc_topics = None
    topic_names = ({} if doc_topics is None else
                   {int(t): _topic_label(int(t), topic_labels)
                    for t in set(doc_topics.tolist()) if t >= 0})

    blocks = [actors_guide(cfg, topics=doc_topics is not None)] + _summary_blocks(df)
    levels = list(cfg.levels) + [lv for lv in (tc.levels if tc.enabled else [])
                                 if lv not in cfg.levels]
    for level in levels:
        at = (_level_topics(df, level, doc_topics, network_cache)
              if doc_topics is not None else None)
        if level in cfg.levels:
            sub = []
            table = _ranking_table(df, level, cfg)
            if table is None:
                continue
            sub.append(table)
            if cfg.network.enabled:
                info = (at.dominant(), topic_names) if at is not None else None
                sub.extend(_network_blocks(df, level, cfg, export_to, network_cache,
                                           topic_info=info))
            blocks.append({"type": "subsection", "title": _LEVEL_TITLES[level],
                           "blocks": sub})
        if tc.enabled and level in tc.levels and at is not None:
            sub = _topic_blocks(df, level, cfg, at, doc_topics,
                                _communities(df, level, cfg, network_cache),
                                topic_names)
            if sub:
                blocks.append({"type": "subsection",
                               "title": f"{_LEVEL_TITLES[level]} and topics",
                               "blocks": sub})
    return {"title": f"{section_n}. Actors: countries, institutions, authors",
            "blocks": blocks}
