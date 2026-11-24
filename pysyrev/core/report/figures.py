"""
Shared figure builders for the report.

:func:`matrix_heatmap` is the single layout every matrix panel of the report
goes through — inter-group connectivity, community × topic crosstab, topic
similarity. They differ only in what a cell means (mean coupling, a document
count, a cosine) and therefore in how it is formatted, hovered and labelled;
everything else — colour scale, annotated cells, labels on top, size derived
from the matrix shape — is decided here so the panels read as one family.

Add a new matrix panel by writing a thin wrapper below rather than a fresh
``go.Heatmap``: that is what keeps the report visually coherent.

Kept out of :mod:`pysyrev.core.networks` on purpose — a heatmap of topic
similarity is not a network figure, and sections that draw one should not have
to import from the networks package.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# House style, shared by every matrix panel.
_COLORSCALE     = "Blues"
_ANNOTATION_PT  = 10
_COLORBAR_WIDTH = 12

# Default size rule for a square matrix: a per-cell allowance plus room for the
# labels, floored so a 2×2 matrix is still readable.
_SQUARE_CELL    = (90, 80)
_SQUARE_PAD     = (220, 180)
_SQUARE_MINIMUM = (460, 420)


def matrix_heatmap(z: np.ndarray,
                   x_labels: Sequence[str],
                   y_labels: Sequence[str],
                   *,
                   text_format: Optional[Callable[[float], str]] = None,
                   text_values: Optional[np.ndarray] = None,
                   hovertemplate: Optional[str] = None,
                   colorbar_title: str = "",
                   title: Optional[str] = None,
                   x_title: str = "",
                   y_title: str = "",
                   colorscale: str = _COLORSCALE,
                   zmin: Optional[float] = 0.0,
                   zmax: Optional[float] = None,
                   colorbar_ticks: Optional[Tuple[Sequence[float], Sequence[str]]] = None,
                   cell: Tuple[int, int] = _SQUARE_CELL,
                   pad: Tuple[int, int] = _SQUARE_PAD,
                   minimum: Tuple[int, int] = _SQUARE_MINIMUM):
    """Annotated Plotly heatmap in the report's house style.

    Parameters
    ----------
    z : array-like
        The matrix, ``z[i][j]`` at row *i* (``y_labels[i]``) and column *j*.
        Non-finite cells are drawn as gaps and left unannotated — blanking a
        diagonal that would otherwise flatten the colour scale is a legitimate
        use (see :func:`plot_similarity_matrix`).
    x_labels, y_labels : sequence of str
        Column and row labels. Columns are labelled along the **top** edge and
        rows run top-to-bottom, so a matrix reads like a table.
    text_format : callable, optional
        ``value -> str`` used to annotate each cell; ``None`` leaves cells bare.
        Non-finite values never reach it.
    text_values : array-like, optional
        Matrix the annotations are formatted from, when it differs from *z* —
        colour by a transform (a log, say) while the cells read as the quantity
        itself. Same shape as *z*; ``%{text}`` in *hovertemplate* then shows
        this value rather than ``%{z}``.
    hovertemplate : str, optional
        Plotly hover template. Give one whenever the raw number needs a unit or
        more precision than the annotation shows.
    colorbar_title, title, x_title, y_title : str, optional
        Labels. ``title`` is usually left to the report section, which puts the
        explanation in a paragraph above the figure instead.
    zmin, zmax : float, optional
        Colour-scale bounds. ``zmax=None`` lets the data set the upper bound, so
        contrast covers the range the matrix actually occupies rather than a
        theoretical maximum.
    colorbar_ticks : (values, labels), optional
        Where the colour bar is graduated and what it reads there — for a
        scale on a transform of the quantity (a log, say), the quantity itself.
    cell, pad, minimum : (int, int)
        Size rule, as ``(width, height)`` pairs: the figure is
        ``max(minimum, cell * n + pad)`` on each axis, with *n* the number of
        columns (width) or rows (height). The defaults suit a square matrix;
        a rectangular one passes its own.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go

    z = np.asarray(z, dtype=float)
    n_rows, n_cols = z.shape

    annotate = z if text_values is None else np.asarray(text_values, dtype=float)
    text = None
    if text_format is not None:
        text = [["" if not np.isfinite(v) else text_format(v) for v in row]
                for row in annotate]

    colorbar = dict(title=colorbar_title, thickness=_COLORBAR_WIDTH)
    if colorbar_ticks is not None:
        colorbar.update(tickvals=list(colorbar_ticks[0]),
                        ticktext=list(colorbar_ticks[1]))
    heatmap_kwargs = dict(
        z=z, x=list(x_labels), y=list(y_labels),
        colorscale=colorscale, zmin=zmin, zmax=zmax, colorbar=colorbar,
    )
    if text is not None:
        heatmap_kwargs.update(text=text, texttemplate="%{text}",
                              textfont=dict(size=_ANNOTATION_PT))
    if hovertemplate is not None:
        heatmap_kwargs['hovertemplate'] = hovertemplate

    fig = go.Figure(go.Heatmap(**heatmap_kwargs))
    fig.update_layout(
        title=title,
        xaxis=dict(side="top", tickangle=-30, automargin=True, title=x_title),
        yaxis=dict(autorange="reversed", automargin=True, title=y_title),
        width  = max(minimum[0], cell[0] * n_cols + pad[0]),
        height = max(minimum[1], cell[1] * n_rows + pad[1]),
        margin=dict(l=20, r=20, t=70, b=20),
        plot_bgcolor="white",
    )
    return fig


def _ratio_text(v: float) -> str:
    """Annotation for an enrichment ratio, which spans orders of magnitude:
    two significant digits below 10, a plain integer above."""
    if v <= 0:
        return "0"
    return f"{v:.0f}" if v >= 10 else f"{v:.2g}"


def _ratio_ticks(lo: float, hi: float):
    """Colour-bar graduation for a log10 scale running from *lo* to *hi*:
    ratios on the 1-2-5 sequence (decades alone when those are too many),
    placed at their log10 and labelled as ratios — ``0.1×``, ``1×``, ``20×``.
    """
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    eps = 1e-9
    decades = range(int(np.floor(lo)) - 1, int(np.ceil(hi)) + 1)
    pick = [m * 10.0 ** d for d in decades for m in (1, 2, 5)]
    pick = [v for v in pick if lo - eps <= np.log10(v) <= hi + eps]
    if len(pick) > 7:
        pick = [v for v in pick if np.isclose(v, 10.0 ** np.round(np.log10(v)))]
    if not pick:                       # a range narrower than one 1-2-5 step
        pick = [10.0 ** lo, 10.0 ** hi] if hi > lo + eps else [10.0 ** lo]
    return ([float(np.log10(v)) for v in pick],
            [f"{v:.2g}×" if v < 1 or not float(v).is_integer() else f"{v:.0f}×"
             for v in pick])


def plot_connectivity_matrix(M: np.ndarray, labels: List[str],
                             baseline: Optional[float] = None,
                             title: Optional[str] = None,
                             colorbar_title: str = "mean coupling",
                             ratio: bool = False, directed: bool = False):
    """Inter-group connectivity matrix.

    ``M[i,j]`` is the weight between groups *i* and *j* (diagonal = internal
    cohesion) — bibliographic coupling by default, hence the colorbar default,
    but the same figure serves any weighted network (co-citation, say): pass
    *colorbar_title* to name the metric. *baseline* is the line against which a
    block reads high or low, appended to the title.

    With ``ratio=True``, ``M`` holds an observed/expected enrichment (see
    :func:`~pysyrev.core.networks.connectivity.inter_cluster_enrichment`), which
    spans orders of magnitude around a baseline of 1: colour then runs on
    ``log10(M)`` so a modest block stays distinguishable beside an extreme one,
    while the cells, the hover and the colour bar keep showing the ratio itself.

    With ``directed=True`` the matrix is not symmetric: rows act on columns
    (rows cite, columns are cited), which the axis titles and the hover say.
    """
    arrow = "→" if directed else "↔"
    axes = (dict(y_title="Citing", x_title="Cited") if directed else {})
    subtitle = f"  (corpus baseline {baseline:.2f})" if baseline is not None else ""
    heading  = (title + subtitle) if title else (subtitle.strip() or None)
    if not ratio:
        return matrix_heatmap(
            M, labels, labels,
            text_format=lambda v: f"{v:.1f}",
            hovertemplate=f"%{{y}} {arrow} %{{x}}: %{{z:.2f}}<extra></extra>",
            colorbar_title=colorbar_title,
            title=heading, **axes,
        )

    M = np.asarray(M, dtype=float)
    positive = M[np.isfinite(M) & (M > 0)]
    if positive.size == 0:
        z, floor = np.where(np.isnan(M), np.nan, 0.0), None
    else:
        floor = float(np.log10(positive.min()))
        # A block of exactly 0 is not missing data — it is the most depleted a
        # block can be, so it takes the bottom of the scale. A NaN *is* missing
        # data (a value the caller withheld) and must stay a gap.
        z = np.where(M > 0, np.log10(np.where(M > 0, M, 1.0)), floor)
        z = np.where(np.isnan(M), np.nan, z)
    ticks = (_ratio_ticks(floor, float(np.nanmax(z)))
             if floor is not None else None)
    return matrix_heatmap(
        z, labels, labels,
        text_format=_ratio_text,
        text_values=M,
        hovertemplate=f"%{{y}} {arrow} %{{x}}: %{{text}}× expected<extra></extra>",
        colorbar_title=colorbar_title,
        zmin=floor,
        colorbar_ticks=ticks,
        title=heading, **axes,
    )


# Below 1× a pale red, above it a blue that deepens: over-representation is
# what tells a school, under-representation stays visible but quiet.
_DIVERGING = [[0.0, "#f4a582"], [0.5, "#f7f7f7"], [0.75, "#4393c3"], [1.0, "#053061"]]

_READINGS = {
    "specialization": ("specialization (obs/exp)", "Specialization"),
    "profile":        ("share of the row's papers", "Row profile"),
    "topic_share":    ("share of the topic's papers", "Share of topic"),
}


def plot_actor_topic_matrix(counts: np.ndarray, readings: dict,
                            row_labels: List[str], col_labels: List[str],
                            metric: str = "specialization",
                            row_title: str = "", col_title: str = "Topic"):
    """Actor (or group) × topic matrix, with a button per reading.

    *counts* are the papers behind each cell, written in it; *readings* maps
    ``specialization`` / ``profile`` / ``topic_share`` to a matrix of the same
    shape, *metric* is the one shown first. Specialization runs on a diverging
    log₁₀ scale centred on 1× (the corpus average: blue above, pale red
    below); the
    shares on a linear one. Cells
    without a paper are gaps. The hover gives every reading; the buttons (HTML
    only — the PDF keeps the first reading) switch the colour.
    """
    counts = np.asarray(counts, dtype=float)
    empty = counts <= 0

    def _colour(key):
        M = np.where(empty, np.nan, np.asarray(readings[key], dtype=float))
        if key != "specialization":
            hi = float(np.nanmax(M)) if np.isfinite(M).any() else 1.0
            return dict(z=M, zmin=0.0, zmax=hi, tickvals=None, ticktext=None,
                        tickformat=".0%", colorscale=_COLORSCALE)
        pos = M[np.isfinite(M) & (M > 0)]
        if not pos.size:
            return dict(z=M, zmin=None, zmax=None, tickvals=None, ticktext=None,
                        tickformat="", colorscale=_DIVERGING)
        # Symmetric about 1×, sized on the strongest over-representation: what
        # tells a school. Rarer under-representation saturates in red.
        m = max(float(np.log10(pos.max())), 0.1)
        ticks = _ratio_ticks(-m, m)
        return dict(z=np.clip(np.log10(M), -m, m), zmin=-m, zmax=m,
                    tickvals=ticks[0] if ticks else None,
                    ticktext=ticks[1] if ticks else None, tickformat="",
                    colorscale=_DIVERGING)

    first = _colour(metric)
    fig = matrix_heatmap(
        first["z"], col_labels, row_labels,
        text_format=lambda v: f"{int(v)}", text_values=np.where(empty, np.nan, counts),
        colorbar_title=_READINGS[metric][0], zmin=first["zmin"], zmax=first["zmax"],
        colorbar_ticks=((first["tickvals"], first["ticktext"])
                        if first["tickvals"] is not None else None),
        x_title=col_title, y_title=row_title, colorscale=first["colorscale"],
        cell=(62, 24), pad=(320, 230), minimum=(620, 380),
    )
    custom = np.dstack([counts] + [np.asarray(readings[k], dtype=float)
                                   for k in ("specialization", "profile", "topic_share")])
    fig.update_traces(
        customdata=custom, hoverongaps=False,
        hovertemplate=("%{y} × %{x}<br>Papers: %{customdata[0]:.0f}<br>"
                       "Specialization: %{customdata[1]:.2f}×<br>"
                       "Share of the row's papers: %{customdata[2]:.0%}<br>"
                       "Share of the topic's papers: %{customdata[3]:.0%}"
                       "<extra></extra>"))
    if first["tickformat"]:
        fig.update_traces(colorbar_tickformat=first["tickformat"])

    buttons = []
    for key in readings:
        c = _colour(key)
        buttons.append(dict(label=_READINGS[key][1], method="restyle", args=[{
            "z": [c["z"].tolist()], "zmin": [c["zmin"]], "zmax": [c["zmax"]],
            "colorscale": [c["colorscale"]],
            "colorbar.title.text": [_READINGS[key][0]],
            "colorbar.tickvals": [c["tickvals"]], "colorbar.ticktext": [c["ticktext"]],
            "colorbar.tickformat": [c["tickformat"]],
        }]))
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="right", showactive=True,
                          active=list(readings).index(metric), buttons=buttons,
                          x=0, xanchor="left", y=-0.02, yanchor="top",
                          pad=dict(t=4), font=dict(size=11))],
        margin=dict(l=20, r=20, t=70, b=60),
    )
    return fig


def plot_similarity_matrix(M: np.ndarray, labels: List[str],
                           title: Optional[str] = None,
                           colorbar_title: str = "cosine"):
    """Square similarity matrix — cosine between topic distributions, say.

    Cells holding ``NaN`` are drawn as gaps: callers blank the diagonal, whose
    self-similarity of 1 is uninformative and would flatten the colour scale.
    """
    return matrix_heatmap(
        M, labels, labels,
        text_format=lambda v: f"{v:.2f}",
        hovertemplate="%{y} ↔ %{x}: %{z:.3f}<extra></extra>",
        colorbar_title=colorbar_title,
        title=title,
    )


def plot_crosstab_heatmap(M: np.ndarray, row_labels: List[str],
                          col_labels: List[str], title: Optional[str] = None,
                          row_title: str = "", col_title: str = "",
                          colorbar_title: str = "docs"):
    """Rectangular contingency table — Leiden community × BERTopic topic, say.

    ``M[i,j]`` is a document count, annotated as an integer with empty cells
    left blank. Sizing is tuned for a wide, short matrix rather than a square one.
    """
    return matrix_heatmap(
        M, col_labels, row_labels,
        text_format=lambda v: f"{int(v)}" if v else "",
        hovertemplate="%{y} × %{x}: %{z:.0f} docs<extra></extra>",
        colorbar_title=colorbar_title,
        title=title, x_title=col_title, y_title=row_title,
        cell=(80, 70), pad=(240, 160), minimum=(520, 360),
    )
