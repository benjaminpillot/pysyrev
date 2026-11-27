"""
Global disruption: the CD index on the whole citation graph of OpenAlex.

On the corpus alone the CD index is mostly negative: a review corpus is
dense, and a paper's citers in it nearly always cite its references too. The
field's whole literature tells more. The three counts of Funk & Owen-Smith
(2017) are three OpenAlex count queries per paper — nothing is downloaded:

* ``n_i + n_j`` — works citing it: ``cites:F``;
* ``n_j`` — works citing it and at least one of its references:
  ``cites:F,cites:R1|…|Rm``;
* ``n_k`` — works citing its references but not it, published from its year
  on, the paper itself left out (it cites its references and not itself):
  ``cites:R1|…|Rm,cites:!F,openalex:!F,publication_year:>y−1``.

OpenAlex takes at most 100 values in one OR filter: a paper citing more than
100 works gets no global index (``NaN``, ``cd_reason`` says why).
"""

from __future__ import annotations

from datetime import date
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from pysyrev.core.frontier_papers.works import load_cache, save_cache

MAX_OR = 100


def _count(client, flt: str) -> int:
    page = client._fetch_page({"filter": flt, "per-page": 1, "select": "id"})
    return int(page.get("meta", {}).get("count", 0))


def global_disruption(ids: Sequence[str], refsets: Sequence[set], years: Dict[str, int],
                      client, cache_path: Optional[str] = None,
                      max_age_days: int = 90, show_progress: bool = True) -> pd.DataFrame:
    """``id``, ``disruption``, ``cd_ni``, ``cd_nj``, ``cd_nk``, ``cd_reason``
    of every paper, from OpenAlex counts (cached for *max_age_days*: the counts
    grow with new citations)."""
    from tqdm import tqdm

    cache = load_cache(cache_path)
    today = date.today()
    rows = []
    try:
        for k, (f, refs) in enumerate(tqdm(list(zip(ids, refsets)), desc="Global CD index",
                                           disable=not show_progress)):
            refs = sorted(refs)
            y = years.get(f)
            if not refs or y is None:
                rows.append((f, np.nan, np.nan, np.nan, np.nan, "no references or year"))
                continue
            if len(refs) > MAX_OR:
                rows.append((f, np.nan, np.nan, np.nan, np.nan,
                             f"{len(refs)} references (OpenAlex OR filter: {MAX_OR} max)"))
                continue
            key = f"{f}|{y}|{'|'.join(refs)}"
            entry = cache.get(key)
            fresh = entry and (today - date.fromisoformat(entry["fetched"])).days <= max_age_days
            if not fresh:
                r = "|".join(refs)
                cited = _count(client, f"cites:{f}")
                nj = _count(client, f"cites:{f},cites:{r}") if cited else 0
                nk = _count(client, f"cites:{r},cites:!{f},openalex:!{f},"
                                    f"publication_year:>{y - 1}")
                entry = {"fetched": today.isoformat(), "ni": cited - nj, "nj": nj, "nk": nk}
                cache[key] = entry
                if k % 50 == 49:
                    save_cache(cache, cache_path)
            ni, nj, nk = entry["ni"], entry["nj"], entry["nk"]
            total = ni + nj + nk
            d = (ni - nj) / total if ni + nj and total else np.nan
            rows.append((f, d, ni, nj, nk, "" if ni + nj else "never cited"))
    finally:
        save_cache(cache, cache_path)
    return pd.DataFrame(rows, columns=["id", "disruption", "cd_ni", "cd_nj", "cd_nk",
                                       "cd_reason"])
