"""
An LLM reads each candidate and confirms or refutes what its metric says.

The metrics are computed from references and citations, never from what a
paper says: a review cited by everyone looks disruptive, a paper citing an
odd mix of journals looks original. So each (paper, family) the selection
kept is put to the model as a claim — the family's conclusion and the facts
behind it (the fields and journals of its references, its topic mix, its CD
counts) — with one question, to be answered from the title and abstract:

* ``confirmed`` — the abstract clearly shows it;
* ``partly`` — it shows it in part, or weakly;
* ``refuted`` — it shows the opposite, or a contribution of another kind;
* ``undetermined`` — it says too little to tell.

A guard against a lenient model: it first copies, word for word, the passage
its verdict rests on. A ``confirmed`` or ``partly`` whose quote is not in the
title or abstract is set back to ``undetermined`` (``evidence_found`` False).

Answers are cached (JSON), keyed on the model and the exact prompt: a rerun,
or the same question in another report, costs nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Dict, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from pysyrev.core.frontier_papers.selection import DISRUPTIVE, FIELDS, ORIGINAL, TOPICS
from pysyrev.core.frontier_papers.works import load_cache, save_cache

Verdict = Literal["confirmed", "partly", "refuted", "undetermined"]
VERDICTS = ("confirmed", "partly", "refuted", "undetermined")


class FrontierJudgement(BaseModel):
    evidence: str = Field(description=(
        "One sentence or clause of the title or abstract, copied character for "
        "character ('...' between non-adjacent parts) — the passage your verdict "
        "rests on. Not a description or a paraphrase. Empty if none."))
    rationale: str = Field(description=(
        "At most two sentences: what the abstract shows, and why this verdict "
        "rather than a stronger or a weaker one."))
    verdict: Verdict
    confidence: Literal["low", "medium", "high"]


SYSTEM_PROMPT = (
    "You check what a bibliometric indicator says about a scientific paper, for a "
    "systematic literature review{scope}.{criteria} The indicator was computed from the "
    "paper's references and citations, not from its content, and it is often "
    "wrong. Decide from the title and abstract alone whether they support the "
    "indicator's conclusion; do not give it the benefit of the doubt.\n"
    "Verdicts:\n"
    "- confirmed: the abstract clearly shows it;\n"
    "- partly: it shows it in part, or only weakly;\n"
    "- refuted: it shows the opposite, or a contribution of another kind (for "
    "instance a review or synthesis, or a routine application of known methods);\n"
    "- undetermined: it says too little to tell.\n"
    "First copy into `evidence` the sentence or clause of the title or abstract "
    "your verdict rests on, exactly as written, character for character. A "
    "description or a paraphrase of the abstract is not evidence and voids a "
    "positive verdict.\n"
    "Answer with a JSON object with the keys evidence, rationale, verdict and "
    "confidence."
)


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _list(pairs, fmt) -> str:
    return "; ".join(fmt(a, b) for a, b in pairs) or "unknown"


def _topic_name(tid: int, topic_labels: Optional[dict]) -> str:
    label = (topic_labels or {}).get(tid)
    return f"topic {tid} «{label}»" if label else f"topic {tid}"


def claim(family: str, row: dict, evidence: dict, topic_labels: Optional[dict]) -> tuple:
    """``(indicator, facts, question)`` put to the model for one candidate."""
    top = f"ranked {int(row['rank'])} of the {int(row['n_scored'])} corpus papers it could score"
    fields = _list(evidence.get("fields", []), lambda n, s: f"{n} ({_pct(s)})")
    sources = _list(evidence.get("sources", []), lambda n, s: f"{n} ({_pct(s)})")
    if family == ORIGINAL:
        return (
            "ORIGINAL — Uzzi et al. (2013) novelty: the pairs of journals in its "
            "reference list are, at their most atypical, combinations the "
            f"surrounding literature rarely makes ({top}).",
            f"Journals it cites most: {sources}. Fields of its references: {fields}.",
            "Does the abstract show an original contribution — knowledge, methods or "
            "data from different bodies of work brought together in a new way, or a "
            "new idea — rather than an incremental or routine study?")
    if family == DISRUPTIVE:
        where = ("works (OpenAlex)" if row.get("cd_scope") == "global"
                 else "papers of the review")
        return (
            f"DISRUPTIVE — CD index (Funk & Owen-Smith 2017): the {where} that cite "
            f"it tend not to cite the works it builds on ({top}).",
            f"Of the {where} citing it, {int(row['cd_ni'])} cite it without any "
            f"of its references and {int(row['cd_nj'])} together with some of them; "
            f"{int(row['cd_nk'])} later {where} cite its references but not it.",
            "Does the abstract show a contribution that breaks from or redirects the "
            "work it builds on — a new approach, framing, problem or kind of data — "
            "rather than one that extends, applies or synthesises it?")
    if family == FIELDS:
        return (
            "INTERDISCIPLINARY — Rao-Stirling diversity of its references over the "
            f"OpenAlex fields: they span distant fields ({top}).",
            f"Fields of its references: {fields}.",
            "Does the abstract show the paper actually combining several disciplines "
            "— their concepts, methods or data — rather than working within one?")
    if family == TOPICS:
        topics = _list(evidence.get("topics", []),
                       lambda t, s: f"{_topic_name(t, topic_labels)} ({_pct(s)})")
        return (
            "ACROSS TOPICS — the review's topic model splits the paper between "
            f"distant topics ({top}).",
            f"Its topic mix: {topics}.",
            "Does the abstract actually address and connect the subjects of these "
            "topics, rather than belonging mainly to one of them?")
    raise ValueError(f"unknown family {family!r}")


def _criteria(text: Optional[str]) -> str:
    """The review's inclusion criteria as a sentence of the system prompt."""
    text = " ".join((text or "").split())
    return f' The review\'s inclusion criteria read: "{text}"' if text else ""


def build_messages(family: str, row: dict, paper: dict, evidence: dict,
                   topic_labels: Optional[dict] = None, scope: Optional[str] = None,
                   criteria: Optional[str] = None) -> List[dict]:
    indicator, facts, question = claim(family, row, evidence, topic_labels)
    year = f" ({paper['year']})" if paper.get("year") else ""
    user = (f"Title: {paper.get('title') or '(none)'}{year}\n"
            f"Abstract: {paper.get('abstract') or '(none)'}\n\n"
            f"Indicator: {indicator}\nFacts behind it: {facts}\n\n"
            f"Question: {question}\n"
            "Start from the verbatim quote.")
    system = SYSTEM_PROMPT.format(scope=f" on {scope}" if scope else "",
                                  criteria=_criteria(criteria))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Checking the quote
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[^\w%'\"]+", " ", text)
    return " ".join(text.split())


def evidence_found(quote: str, title: str, abstract: str) -> bool:
    """Whether every part of *quote* (split on ``...``) is in the title or
    abstract, case, punctuation and spacing aside."""
    haystack = _norm(f"{title or ''} {abstract or ''}")
    parts = [_norm(p) for p in re.split(r"\.\.\.|…", quote or "")]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in haystack for p in parts)


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------

def _key(model_id: str, messages: List[dict]) -> str:
    h = hashlib.sha256(model_id.encode())
    for m in messages:
        h.update(b"\x1f" + m["content"].encode())
    return h.hexdigest()


async def _ask_all(jobs: List[tuple], config, show_progress: bool,
                   min_tokens: int = 4000) -> Dict[str, dict]:
    """``{key: answer}`` for ``(key, messages)`` jobs; a failed call is left out."""
    from tqdm.asyncio import tqdm

    from pysyrev.core.llm.labeling import _labeler_limiter, _structured_call
    from pysyrev.core.llm.providers import _make_provider

    client = _make_provider(config.provider, config.host, getattr(config, "timeout", None))
    # A reasoning model spends most of its budget before it answers: the
    # labelling budget of the config is often too short for a judgement.
    model_args = {"max_tokens": max(config.max_tokens or 0, min_tokens), "temperature": 0.0}
    semaphore = asyncio.Semaphore(config.max_concurrent_requests)
    limiter = _labeler_limiter(config)
    client.limiter = limiter

    async def one(key, messages):
        try:
            raw = await _structured_call("frontier", f"candidate {key[:8]}", messages,
                                         client, config.model_id, model_args, semaphore,
                                         limiter, config.max_retries, FrontierJudgement)
            return key, FrontierJudgement.model_validate(raw).model_dump()
        except Exception as exc:
            print(f"[frontier] a candidate was left unverified: {exc}")
            return key, None

    out = {}
    tasks = [one(k, m) for k, m in jobs]
    async for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks),
                           desc="[frontier] LLM verification", unit="paper",
                           disable=not show_progress):
        key, answer = await coro
        if answer is not None:
            out[key] = answer
    close = getattr(client, "aclose", None)
    if close is not None:
        await close()
    return out


def verify_candidates(candidates: pd.DataFrame, metrics: pd.DataFrame,
                      papers: Dict[str, dict], evidence: Dict[str, dict], config,
                      topic_labels: Optional[dict] = None, scope: Optional[str] = None,
                      criteria: Optional[str] = None,
                      cache_path: Optional[str] = None, show_progress: bool = True,
                      min_tokens: int = 4000) -> pd.DataFrame:
    """The candidates with the model's judgement: ``verdict`` (checked:
    an unquoted positive verdict becomes ``undetermined``), ``llm_verdict``
    (as answered), ``evidence``, ``evidence_found``, ``rationale``,
    ``confidence`` and ``model``. A candidate whose call failed keeps empty
    columns.

    *papers*: ``{id: {"title", "abstract", "year"}}``; *config*: the LLM
    settings (the ``llm`` config section, or any object with ``provider``,
    ``model_id``, ``host``, ``max_tokens``, ``max_retries``,
    ``max_concurrent_requests``…). *scope* (the review's subject, in a few
    words) and *criteria* (its inclusion criteria) tell the model which field
    the paper is judged against. *min_tokens*: the least output budget per
    answer, whatever the config says.
    """
    cache = load_cache(cache_path)
    by_id = metrics.set_index("id")
    jobs, keys = [], []
    for row in candidates.to_dict("records"):
        merged = {**by_id.loc[row["id"]].to_dict(), **row}
        messages = build_messages(row["family"], merged, papers.get(row["id"], {}),
                                  evidence.get(row["id"], {}), topic_labels, scope,
                                  criteria)
        key = _key(config.model_id, messages)
        keys.append(key)
        if key not in cache:
            jobs.append((key, messages))
    if jobs:
        try:
            cache.update(asyncio.run(_ask_all(jobs, config, show_progress, min_tokens)))
        finally:
            save_cache(cache, cache_path)

    out = candidates.copy()
    cols = {c: [] for c in ("llm_verdict", "verdict", "evidence", "evidence_found",
                            "rationale", "confidence")}
    for row, key in zip(candidates.to_dict("records"), keys):
        answer = cache.get(key)
        if answer is None:
            for c in cols:
                cols[c].append(None)
            continue
        paper = papers.get(row["id"], {})
        found = evidence_found(answer["evidence"], paper.get("title"), paper.get("abstract"))
        verdict = answer["verdict"]
        if verdict in ("confirmed", "partly") and not found:
            verdict = "undetermined"
        cols["llm_verdict"].append(answer["verdict"])
        cols["verdict"].append(verdict)
        cols["evidence"].append(answer["evidence"])
        cols["evidence_found"].append(found)
        cols["rationale"].append(answer["rationale"])
        cols["confidence"].append(answer["confidence"])
    for c, values in cols.items():
        out[c] = values
    out["model"] = config.model_id
    return out
