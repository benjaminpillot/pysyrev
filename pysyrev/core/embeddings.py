"""
Document embeddings of a topic-model run, kept on disk.

The topic stage encodes every document (title + abstract, cleaned) with its
sentence transformer, then only feeds the vectors to UMAP. They are written to
``<run_dir>/embeddings/`` so that later analyses (distances to a topic's
centre, say) read the very vectors the topics were built on.

A run made before they were kept, or whose texts or model no longer match, has
them computed again — with the topic stage's own cleaning — and written, once.

The same is done, on demand, for the documents' **sentences** (title and each
sentence of the abstract, in ``<run_dir>/embeddings/sentences/``): what a
paper says, piece by piece, for the analyses that need more than one vector
per paper.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

_DIR = "embeddings"
_VECTORS = "embeddings.npy"
_META = "meta.json"


def texts_fingerprint(texts: Sequence[str]) -> str:
    """A hash of the encoded texts, in order: what the vectors stand for."""
    h = hashlib.sha256()
    for t in texts:
        h.update(str(t).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def save_embeddings(run_dir: str, embeddings: np.ndarray, ids: Sequence,
                    model_name: str, texts: Sequence[str],
                    subdir: Optional[str] = None) -> str:
    """Write *embeddings* (one row per entry of *ids*) under *run_dir*
    (``embeddings/``, or ``embeddings/<subdir>/``)."""
    out = os.path.join(run_dir, _DIR, *([subdir] if subdir else []))
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, _VECTORS), np.asarray(embeddings, dtype=np.float32))
    meta = {"model": model_name, "ids": [str(i) for i in ids],
            "n": int(len(ids)), "dim": int(np.asarray(embeddings).shape[1]),
            "texts_sha256": texts_fingerprint(texts)}
    with open(os.path.join(out, _META), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return out


def load_embeddings(run_dir: str, model_name: Optional[str] = None,
                    texts: Optional[Sequence[str]] = None,
                    subdir: Optional[str] = None
                    ) -> Optional[Tuple[np.ndarray, List[str]]]:
    """``(vectors, ids)`` kept for *run_dir*, or ``None`` when there are none,
    or when they were made with another model or from other texts."""
    path = os.path.join(run_dir, _DIR, *([subdir] if subdir else []))
    try:
        with open(os.path.join(path, _META), encoding="utf-8") as f:
            meta = json.load(f)
        vectors = np.load(os.path.join(path, _VECTORS))
    except (OSError, ValueError):
        return None
    if model_name is not None and meta.get("model") != model_name:
        print(f"[embeddings] kept vectors come from {meta.get('model')!r}, "
              f"not {model_name!r}: computed again.")
        return None
    if texts is not None and meta.get("texts_sha256") != texts_fingerprint(texts):
        print("[embeddings] the documents changed since the vectors were kept: "
              "computed again.")
        return None
    if len(vectors) != len(meta.get("ids", [])):
        return None
    return vectors, meta["ids"]


def load_or_compute_embeddings(run_dir: str, dataset, model_name: str,
                               allow_abbrev: bool = False,
                               encode: Optional[Callable[[List[str]], np.ndarray]] = None,
                               show_progress: bool = True
                               ) -> Tuple[np.ndarray, List[str]]:
    """The run's embeddings, aligned to the ids of *dataset*'s documents that
    survive the topic stage's cleaning.

    Read from *run_dir* when they match *model_name* and the cleaned texts;
    otherwise encoded (with *encode*, else the sentence transformer
    *model_name*) and written there.
    """
    from pysyrev.core.topic import clean_dataset

    texts, surviving = clean_dataset(dataset, allow_abbrev, show_progress)
    ids = ([str(i) for i in dataset["id"].iloc[list(surviving)]]
           if "id" in dataset.columns else [str(i) for i in surviving])
    kept = load_embeddings(run_dir, model_name, texts)
    if kept is not None and kept[1] == ids:
        return kept
    if encode is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)

        def encode(docs):
            return model.encode(docs, show_progress_bar=show_progress)
    print(f"[embeddings] encoding {len(texts)} documents with {model_name}…")
    vectors = np.asarray(encode(list(texts)), dtype=np.float32)
    save_embeddings(run_dir, vectors, ids, model_name, texts)
    return vectors, ids


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

_SENTENCES = "sentences"
# A sentence ends at . ! or ? followed by a space and a capital, a digit or an
# opening quote/bracket — not at "e.g. the" or "Fig. 2" in most cases.
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])")


_ABBREV = re.compile(r"(?:\b(?:e\.g|i\.e|cf|vs|al|fig|figs|eq|eqs|no|approx|"
                     r"ca|resp|incl|etc|st|dr|mr|ms|prof)\.|\b[A-Z]\.)$", re.IGNORECASE)


def split_sentences(text) -> List[str]:
    """The sentences of *text* (not cut after "e.g.", "Fig.", "et al." or an
    initial)."""
    text = " ".join(str(text or "").split())
    out = []
    for piece in (_SPLIT.split(text) if text else []):
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return [s.strip() for s in out if s.strip()]


def clean_texts(texts: Sequence[str], allow_abbrev: bool = False,
                min_tokens: int = 4) -> Tuple[List[str], List[int]]:
    """The topic stage's cleaning (HTML, contractions, case, punctuation,
    lemmas, stopwords), without its 10-token floor — a sentence is short;
    *min_tokens* is the floor here. ``(cleaned, kept indices)``."""
    from functools import partial

    from pysyrev.core.berteley.preprocessing import (expand_contractions, lemmatize,
                                                     remove_extraspace, remove_html,
                                                     remove_punctuation,
                                                     remove_stopwords)

    steps = [remove_html, expand_contractions, str.lower, remove_punctuation,
             remove_extraspace, lemmatize,
             partial(remove_stopwords, allow_abbrev=allow_abbrev)]
    out, kept = [], []
    for i, t in enumerate(texts):
        for f in steps:
            t = f(t)
        if len(t.split()) >= min_tokens:
            out.append(t)
            kept.append(i)
    return out, kept


def load_or_compute_sentence_embeddings(
        run_dir: str, dataset, model_name: str, allow_abbrev: bool = False,
        min_tokens: int = 4,
        encode: Optional[Callable[[List[str]], np.ndarray]] = None,
        show_progress: bool = True) -> Tuple[np.ndarray, List[str], List[str]]:
    """The sentences of *dataset*'s papers — the title, then each sentence of
    the abstract — cleaned as the topic stage cleans, encoded with
    *model_name*, kept in ``<run_dir>/embeddings/sentences/``.

    ``(vectors, paper ids, raw sentences)``, one entry per sentence kept
    (*min_tokens* cleaned tokens at least).
    """
    raw, owners = [], []
    ids = dataset["id"].astype(str) if "id" in dataset.columns else dataset.index.astype(str)
    for pid, title, abstract in zip(ids, dataset["title"], dataset["abstract"]):
        parts = ([str(title)] if isinstance(title, str) and title.strip() else []) \
            + split_sentences(abstract if isinstance(abstract, str) else "")
        raw += parts
        owners += [pid] * len(parts)
    texts, kept = clean_texts(raw, allow_abbrev, min_tokens)
    raw = [raw[i] for i in kept]
    keys = [f"{owners[i]}#{k}" for k, i in enumerate(kept)]
    have = load_embeddings(run_dir, model_name, texts, subdir=_SENTENCES)
    if have is not None and have[1] == keys:
        return have[0], [owners[i] for i in kept], raw
    if encode is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)

        def encode(docs):
            return model.encode(docs, show_progress_bar=show_progress)
    print(f"[embeddings] encoding {len(texts)} sentences with {model_name}…")
    vectors = np.asarray(encode(list(texts)), dtype=np.float32)
    save_embeddings(run_dir, vectors, keys, model_name, texts, subdir=_SENTENCES)
    return vectors, [owners[i] for i in kept], raw
