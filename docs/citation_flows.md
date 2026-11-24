# Citation flows between topics and between coupling communities

Code: `pysyrev/core/networks/citation.py` (`build_citation`, `quasi_independence`,
`citation_flows`, `flow_profiles`); report panel in
`pysyrev/core/report/sections/networks.py` (`_citation_flow_subsection`).

## 1. Citation links

A link `i → j` exists when corpus document *i* cites corpus document *j*. A
reference matches a document by OpenAlex id or DOI; a WoS free-text reference
without a DOI matches nothing. Self-citations of a document and repeated
references are dropped.

## 2. Groups and count matrix

Each document gets a group: its BERTopic topic, or its coupling community.
Topic outliers (−1) and documents in the unassigned community tail are left
out, together with every link touching them.

`C[a, b]` = number of links from a document of group *a* to a document of
group *b*. Rows cite, columns are cited; `C` is not symmetric. The diagonal
`C[a, a]` counts the citations internal to *a*.

## 3. Expected counts: quasi-independence

Off the diagonal, define for each group

- `given_a    = Σ_{b≠a} C[a, b]` — citations *a* gives the other groups,
- `received_b = Σ_{a≠b} C[a, b]` — citations *b* receives from them.

The expected matrix is

```
E[a, b] = α_a · β_b    for a ≠ b
E[a, a] = 0
```

with `α`, `β` chosen so that `E` has the same off-diagonal row and column
totals as `C` (`Σ_b E[a,b] = given_a`, `Σ_a E[a,b] = received_b`). They are
found by iterative proportional fitting: start from 1 off the diagonal, then
alternately rescale rows to `given` and columns to `received` until stable.

Reading: each group keeps its volume of outgoing and incoming citations with
the others, but its outgoing citations are spread over the other groups in
proportion to their "attractiveness" `β`, with no preference.

## 4. Ratio

```
R[a, b] = C[a, b] / E[a, b]     for a ≠ b
```

- `R = 1`: *a* cites *b* as much as their totals predict.
- `R > 1`: *a* draws on *b* more than predicted (preferential link).
- `R < 1`: less than predicted.
- Diagonal and cells with `E = 0` (a group that gives or receives nothing):
  blank.

The heatmap colour runs on `log₁₀ R`; cells show `R`.

**Why not `out_a · in_b / T`?** That null (the previous one) includes the
diagonal in the totals. Since groups cite themselves far more than chance,
the diagonal absorbs the excess and almost every off-diagonal cell falls
below 1, so `1.00` was no reference for flows between groups. The
quasi-independence null excludes the diagonal entirely.

**Limit.** The null has `(n−1)² − n` degrees of freedom for *n* groups. With
2 groups every ratio is 1; with 3 there is a single degree of freedom. The
report says so under 4 groups: read the balance instead.

## 5. Per-group table

| Column | Formula |
|---|---|
| Kept | `C[a, a]` |
| Self share | `Kept / (Kept + Given)` |
| Given | `given_a` |
| Received | `received_a` |
| Balance | `(Received − Given) / (Received + Given)`, in [−1, 1] |
| Role | *source* if Balance > +1/3, *importer* if < −1/3, *two-way* otherwise; *insufficient* if Given + Received < `connectivity.min_support` (default 10) |

These are raw counts, not normalised by group size; Balance, a ratio, is
size-independent. Older groups lean towards *source* by construction (a
document can only cite earlier work): read roles with the median year.

`R` and Balance answer different questions. Balance says whether a group is a
net giver or receiver overall; `R` says **to whom** it is preferentially tied,
once those volumes are accounted for.

## 6. Worked example

Four groups A–D:

```
        A    B    C    D
A      40    6    2    2
B      12   30    4    4
C       3    2   20    5
D       1    1    9   15
```

Expected counts `E` (quasi-independence):

```
        A     B     C     D
A       —   3.06  4.00  2.93
B     7.66    —   7.12  5.22
C     4.18  2.97    —   2.85
D     4.16  2.96  3.87    —
```

Ratios `R`, with the old null for comparison:

```
          quasi-independence           old null (out·in/T)
        A     B     C     D          A     B     C     D
A       —   1.96  0.50  0.68       2.23  0.48  0.18  0.24
B     1.57    —   0.56  0.77       0.67  2.40  0.36  0.48
C     0.72  0.67    —   1.76       0.28  0.27  2.97  1.00
D     0.24  0.34  2.32    —        0.11  0.15  1.54  3.46
```

The new ratios show two pairs, A↔B and C↔D, each tied more than chance. The
old null put A→B at 0.48 and B→A at 0.67, i.e. "under-cited", only because
the diagonal was absorbing the excess.

Table:

| Group | Kept | Self share | Given | Received | Balance | Role |
|---|---|---|---|---|---|---|
| A | 40 | 80 % | 10 | 16 | +0.23 | two-way |
| B | 30 | 60 % | 20 | 9 | −0.38 | importer |
| C | 20 | 67 % | 10 | 15 | +0.20 | two-way |
| D | 15 | 58 % | 11 | 11 | 0.00 | two-way |

B is a net importer (it gives 20 citations to the others, receives 9), and
`R` says where it imports from: mostly A (1.57).
