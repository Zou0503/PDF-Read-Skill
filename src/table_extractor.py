#!/usr/bin/env python3
"""
table_extractor.py — table detection and structure restoration (v2).

Design informed by MonkeyOCR v1.5 (TechRxiv/arXiv, 2025):
  * its Type-Guided Table Merging (sec. 2.4) motivates the fragment-merging
    rules implemented here (Pattern 1: repeated header; Pattern 2: headerless
    continuation; Pattern 3: row-split — flagged, not auto-merged);
  * its Image-Decoupled Table Parsing (sec. 2.3) motivates the embedded-image
    bookkeeping (images inside a table region are recorded and referenced with
    placeholder <img> tags in the HTML, never silently dropped);
  * its HTML output convention (<thead>/<tbody>, rowspan) is adopted here.

Two detection paths, both coordinate-based (no vision model, no GPU):
  1. ruled grids  — clustered vertical rules give column boundaries, word-centre
     y-clustering gives rows (handles data rows without separating rules);
  2. booktabs     — full-width horizontal rules only: header zone between the
     first two rules gives column anchors, body rows come from y-clustering,
     sparse group columns are restored as rowspan cells.

Every table carries page/bbox provenance, a `verified_by_caption` flag (True
when a "Table N:" caption is found nearby), and explicit uncertainty notes
instead of silently guessed structure.
"""
from __future__ import annotations

import html
import re
from typing import Any

# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #

def cluster_1d(values, tol):
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return []
    bins = [[values[0]]]
    for v in values[1:]:
        if v - bins[-1][-1] <= tol:
            bins[-1].append(v)
        else:
            bins.append([v])
    return [sum(b) / len(b) for b in bins]


def _norm_text(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def _hrules(page):
    """Horizontal rules as (y, x0, x1), clustered on y."""
    raw = [
        (obj["top"], obj["x0"], obj["x1"])
        for obj in page.lines
        if abs(obj["x1"] - obj["x0"]) > abs(obj["top"] - obj["bottom"])
    ]
    if not raw:
        return []
    ys = cluster_1d([r[0] for r in raw], 2.0)
    out = []
    for y in ys:
        seg = [r for r in raw if abs(r[0] - y) <= 2.0]
        out.append((y, min(s[1] for s in seg), max(s[2] for s in seg)))
    return out


def _vrules(page):
    raw = [
        obj["x0"]
        for obj in page.lines
        if abs(obj["top"] - obj["bottom"]) > abs(obj["x1"] - obj["x0"])
    ]
    return cluster_1d(raw, 3.0)


def _words(page, exclude_above: float = 0.0):
    return [
        w for w in page.extract_words(extra_attrs=["fontname"])
        if w["text"].strip() and w["bottom"] > exclude_above
    ]


# --------------------------------------------------------------------------- #
# path 1: ruled grid
# --------------------------------------------------------------------------- #

def _ruled_table(page, page_no, vx, words):
    hors = _hrules(page)
    x0, x1 = min(vx), max(vx)
    cells_words = [
        w for w in words
        if x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= x1 + 2
    ]
    if not cells_words:
        return None
    full_h = [h[0] for h in hors if h[1] <= x0 + 2 and h[2] >= x1 - 2]
    hy = cluster_1d(full_h, 3.0)
    y_top = min(hy) if hy else min(w["top"] for w in cells_words)
    y_bot = max(hy) if hy else max(w["bottom"] for w in cells_words)
    cells_words = [
        w for w in cells_words if w["top"] >= y_top - 2 and w["bottom"] <= y_bot + 2
    ]
    if not cells_words:
        return None
    cols = [(vx[i], vx[i + 1]) for i in range(len(vx) - 1)]
    yc = cluster_1d([(w["top"] + w["bottom"]) / 2 for w in cells_words], 5.0)
    if len(yc) < 2 or len(cols) < 2:
        return None
    grid = [["" for _ in cols] for _ in yc]
    for w in cells_words:
        cx = (w["x0"] + w["x1"]) / 2
        cy = (w["top"] + w["bottom"]) / 2
        ci = next((i for i, (a, b) in enumerate(cols) if a - 1 <= cx <= b + 1), None)
        if ci is None:
            continue
        ri = min(range(len(yc)), key=lambda i: abs(yc[i] - cy))
        grid[ri][ci] = (grid[ri][ci] + " " + w["text"]).strip()
    grid = [r for r in grid if any(c.strip() for c in r)]
    if len(grid) < 2:
        return None
    return {
        "kind": "ruled",
        "bbox": [x0, y_top, x1, y_bot],
        "columns": grid[0],
        "rows": grid[1:],
        "column_anchors": [{"x0": a, "x1": b, "align": "left"} for a, b in cols],
        "header_rows": 1,
        "rowspans": [],
    }


# --------------------------------------------------------------------------- #
# path 2: booktabs (horizontal rules only)
# --------------------------------------------------------------------------- #

def _group_rules(rules, max_gap=120.0):
    """Group full-width rules into per-table rule sets by vertical proximity."""
    groups = [[rules[0]]]
    for r in rules[1:]:
        if r[0] - groups[-1][-1][0] <= max_gap:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def _column_anchors(header_words):
    """Cluster header words by x-centre into column anchors."""
    if not header_words:
        return []
    pts = sorted(header_words, key=lambda w: (w["x0"] + w["x1"]) / 2)
    cols = [[pts[0]]]
    for w in pts[1:]:
        prev = cols[-1][-1]
        gap = w["x0"] - prev["x1"]
        if gap > 6.0:
            cols.append([w])
        else:
            cols[-1].append(w)
    anchors = []
    for c in cols:
        # group words into visual lines (top), then order words left-to-right
        # within each line; this keeps superscript arrows (↑/↓) after their
        # metric name instead of floating to the front
        lines = {}
        for w in c:
            key = round(w["top"] / 3.0)
            lines.setdefault(key, []).append(w)
        parts = []
        for key in sorted(lines):
            parts.extend(w["text"] for w in sorted(lines[key], key=lambda w: w["x0"]))
        label = " ".join(parts)
        label = re.sub(r"\s+([↑↓▲▼])$", r"\1", label)  # "Overall ↑" -> "Overall↑"
        anchors.append(
            {
                "x0": min(w["x0"] for w in c),
                "x1": max(w["x1"] for w in c),
                "label": label,
            }
        )
    return anchors


def _assign_col(anchors, w):
    cx = (w["x0"] + w["x1"]) / 2
    for i, a in enumerate(anchors):
        if a["x0"] - 4 <= cx <= a["x1"] + 4:
            return i
    return min(range(len(anchors)), key=lambda i: abs((anchors[i]["x0"] + anchors[i]["x1"]) / 2 - cx))


def _detect_alignment(anchors, col_values):
    """left/right/center from how body words align inside each column."""
    out = []
    for i, a in enumerate(anchors):
        xs0 = [w["x0"] for w in col_values[i]]
        xs1 = [w["x1"] for w in col_values[i]]
        if len(xs0) < 2:
            out.append("left")
            continue
        var0 = max(xs0) - min(xs0)
        var1 = max(xs1) - min(xs1)
        if var1 < 3.0 and var0 > 5.0:
            out.append("right")
        elif var0 < 3.0:
            out.append("left")
        else:
            out.append("center")
    return out


def _restore_rowspans(grid):
    """Sparse group columns (fill < 50%) are restored as vertical spans.

    Each empty row is assigned to the nearest non-empty label in the same
    column; consecutive rows mapped to the same label form one rowspan cell.
    Adjacent fragments of one multi-line label (<=2 rows apart) are joined.
    Returns (rowspans, covered) where covered marks cells to blank out.
    """
    if not grid:
        return [], set()
    n_rows, n_cols = len(grid), len(grid[0])
    rowspans = []
    covered = set()
    for c in range(n_cols):
        col = [grid[r][c] for r in range(n_rows)]
        nz = [i for i, v in enumerate(col) if v.strip()]
        if not nz or len(nz) >= 0.5 * n_rows or len(nz) < 2 and n_rows > 4:
            continue
        if len(nz) < 2:
            continue
        # join multi-line labels: non-empty entries <=2 rows apart are one label
        labels = []
        cur = [nz[0]]
        for i in nz[1:]:
            if i - cur[-1] <= 2:
                cur.append(i)
            else:
                labels.append(cur)
                cur = [i]
        labels.append(cur)
        label_rows = [sorted(g)[len(g) // 2] for g in labels]  # median row
        label_text = [" ".join(col[i] for i in g).strip() for g in labels]
        # assign every row to the nearest label
        assign = [
            min(range(len(label_rows)), key=lambda k: (abs(label_rows[k] - r), k))
            for r in range(n_rows)
        ]
        # build spans
        r = 0
        while r < n_rows:
            k = assign[r]
            r2 = r
            while r2 + 1 < n_rows and assign[r2 + 1] == k:
                r2 += 1
            span = r2 - r + 1
            if span > 1:
                rowspans.append({"col": c, "start_row": r, "span": span, "text": label_text[k]})
                for rr in range(r, r2 + 1):
                    covered.add((rr, c))
                grid[r][c] = label_text[k]
                for rr in range(r + 1, r2 + 1):
                    grid[rr][c] = ""
            r = r2 + 1
    return rowspans, covered


def _median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    return vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2


def _booktabs_table(page, page_no, rule_group, words):
    top_y = rule_group[0][0]
    bot_y = rule_group[-1][0]
    x0 = min(r[1] for r in rule_group)
    x1 = max(r[2] for r in rule_group)
    region = [
        w for w in words
        if top_y - 1 <= w["top"] and w["bottom"] <= bot_y + 1
        and x0 - 6 <= (w["x0"] + w["x1"]) / 2 <= x1 + 6
    ]
    if len(region) < 6:
        return None

    header_inferred = False
    header_rows = 1
    group_labels = []
    if len(rule_group) >= 3:
        header_rule_y = rule_group[1][0]
        header_words = [w for w in region if w["bottom"] <= header_rule_y + 0.5]
        anchors = _column_anchors(header_words)

        # multi-row header (MonkeyOCR-style grouped tables, e.g. a group label
        # row "Cross-page Table Merging" over a sub-header "RpHdrCont. ..."):
        # the zone between rule[1] and rule[2] is a second header row when it
        # is short and predominantly non-numeric
        if len(rule_group) >= 4:
            sub_zone = [
                w for w in region
                if w["top"] > header_rule_y + 0.5 and w["bottom"] <= rule_group[2][0] + 0.5
            ]
            if sub_zone:
                n_num = sum(1 for w in sub_zone if re.search(r"\d", w["text"]))
                sub_rows = cluster_1d([(w["top"] + w["bottom"]) / 2 for w in sub_zone], 4.0)
                if len(sub_rows) <= 3 and n_num <= 0.3 * len(sub_zone):
                    # most granular header row defines the columns
                    sub_anchors = _column_anchors(sub_zone)
                    if len(sub_anchors) >= len(anchors):
                        group_labels = header_words
                        anchors = sub_anchors
                        header_rule_y = rule_group[2][0]
                        header_rows = 2

        body_words = [w for w in region if w["top"] > header_rule_y + 0.5]
        if len(anchors) < 2:
            header_inferred = True
    else:
        header_inferred = True

    if header_inferred:
        body_words = region
        anchors = []
        group_labels = []
    if not body_words:
        return None

    # --- column anchors ---------------------------------------------------- #
    if not anchors:
        # strategy A: infer anchors from gaps in dense rows (rows whose word
        # count is >= 60% of the maximum); empty cells make sparse rows
        # misleading, so they are excluded
        row_ys = cluster_1d([(w["top"] + w["bottom"]) / 2 for w in body_words], 4.0)
        by_row = []
        for y in row_ys:
            by_row.append(
                [w for w in body_words if abs((w["top"] + w["bottom"]) / 2 - y) <= 4.0]
            )
        max_n = max(len(r) for r in by_row)
        dense = [sorted(r, key=lambda w: w["x0"]) for r in by_row if len(r) >= max(2, 0.6 * max_n)]
        bounds = None
        for row in dense:
            cuts = []
            for a, b in zip(row, row[1:]):
                gap = b["x0"] - a["x1"]
                if gap > 6.0:
                    cuts.append((a["x1"] + b["x0"]) / 2)
            if bounds is None:
                bounds = cuts
            else:
                bounds = [c for c in bounds if any(abs(c - d) < 12.0 for d in cuts)]
        if bounds:
            edges = [x0] + bounds + [x1]
            anchors = [{"x0": edges[i], "x1": edges[i + 1], "label": ""} for i in range(len(edges) - 1)]
        else:
            # strategy B: generic x0/x1 edge clustering
            edges = sorted(
                set(cluster_1d([w["x0"] for w in body_words], 8.0))
                | set(cluster_1d([w["x1"] for w in body_words], 8.0))
            )
            edges = [e for e in edges if x0 - 2 <= e <= x1 + 2]
            if len(edges) >= 3:
                anchors = [{"x0": edges[i], "x1": edges[i + 1], "label": ""} for i in range(len(edges) - 1)]
        anchors = [a for a in anchors if a["x1"] - a["x0"] > 6.0]
        if len(anchors) < 2:
            return None

    # --- cell assignment ---------------------------------------------------- #
    n_cols = len(anchors)
    # Row centres come from the *densest column* only. Clustering every word's
    # y-centre lets tall/offset words (group labels, wrapped citations) bridge
    # adjacent rows and merge them; a single dense column keeps one anchor per
    # logical row.
    col_buckets = [[] for _ in range(n_cols)]
    for w in body_words:
        col_buckets[_assign_col(anchors, w)].append(w)
    densest = max(range(n_cols), key=lambda i: len(col_buckets[i]))
    anchor_cy = [
        (w["top"] + w["bottom"]) / 2
        for w in col_buckets[densest]
        if (w["bottom"] - w["top"]) <= 1.8 * _median([v["bottom"] - v["top"] for v in col_buckets[densest]])
    ]
    row_ys = cluster_1d(anchor_cy, 2.5)
    if len(row_ys) < 2:
        return None

    rows_y = []
    for y in row_ys:
        ws = [
            w for w in body_words
            if abs((w["top"] + w["bottom"]) / 2 - y) <= 4.5
        ]
        cells = [[] for _ in range(n_cols)]
        for w in ws:
            # a word spanning multiple column anchors is split per character
            inside = [i for i, a in enumerate(anchors)
                      if (w["x0"] + w["x1"]) / 2 >= a["x0"] - 4 and (w["x0"] + w["x1"]) / 2 <= a["x1"] + 4]
            if not inside:
                inside = [_assign_col(anchors, w)]
            if len(inside) > 1:
                pieces = _split_word_by_columns(page, w, anchors, inside)
            else:
                pieces = [(w, inside[0])]
            for piece, ci in pieces:
                cells[ci].append(piece)
        rows_y.append((y, cells))

    grid = []
    grid_y = []
    for y, cells in rows_y:
        grid.append([
            " ".join(p["text"] for p in sorted(c, key=lambda p: p["x0"])).strip()
            for c in cells
        ])
        grid_y.append(y)

    # merge continuation lines (wrapped cell content) into the row above.
    # A row is a continuation only when column 0 is empty and all its content
    # sits in the identifier column(s) — group labels (content in column 0)
    # must stay on their own row for rowspan restoration.
    merged = []
    merged_y = []
    for row, y in zip(grid, grid_y):
        nonempty_cols = [ci for ci, c in enumerate(row) if c]
        if (
            merged
            and nonempty_cols
            and 0 not in nonempty_cols
            and len(nonempty_cols) <= max(1, n_cols // 3)
        ):
            merged[-1] = [
                (p + " " + c).strip() if c else p
                for p, c in zip(merged[-1], row)
            ]
            continue
        merged.append(row)
        merged_y.append(y)
    grid = [r for r in merged if any(c.strip() for c in r)]
    grid_y = [y for r, y in zip(merged, merged_y) if any(c.strip() for c in r)]
    if len(grid) < 2:
        return None

    if header_inferred:
        columns = grid[0]
        rows = grid[1:]
        rows_y_final = grid_y[1:]
        if not rows:
            return None
    else:
        columns = [a["label"] for a in anchors]
        if group_labels:
            # prefix each column with its group label: group words are first
            # clustered into group anchors, then matched by centre overlap
            group_anchors = _column_anchors(group_labels)
            prefixed = []
            for a in anchors:
                ac = (a["x0"] + a["x1"]) / 2
                ga = next(
                    (g for g in group_anchors if g["x0"] - 10 <= ac <= g["x1"] + 10),
                    None,
                )
                if ga and ga["label"] and ga["label"] != a["label"]:
                    prefixed.append(f"{ga['label']} / {a['label']}" if a["label"] else ga["label"])
                else:
                    prefixed.append(a["label"])
            columns = prefixed
        rows = grid
        rows_y_final = grid_y

    # group-label restoration: rule bands give exact boundaries when the table
    # has group separators (MonkeyOCR Pattern: repeated rule bands per group);
    # otherwise fall back to nearest-label assignment on sparse columns.
    col0_words = col_buckets[0]
    rowspans = _band_rowspans(rows, rows_y_final, header_rule_y if not header_inferred else None,
                              rule_group, col0_words)
    if not rowspans:
        rowspans, _ = _restore_rowspans(rows)
    col_words = [[] for _ in anchors]
    for w in body_words:
        col_words[_assign_col(anchors, w)].append(w)
    aligns = _detect_alignment(anchors, col_words)
    for a, al in zip(anchors, aligns):
        a["align"] = al

    return {
        "kind": "booktabs",
        "bbox": [x0, top_y, x1, bot_y],
        "columns": columns,
        "rows": rows,
        "column_anchors": [{"x0": a["x0"], "x1": a["x1"], "align": a["align"]} for a in anchors],
        "header_rows": header_rows,
        "header_inferred": header_inferred,
        "rowspans": rowspans,
    }


def _band_rowspans(rows, rows_y, header_rule_y, rule_group, col0_words):
    """Restore group-column rowspans using rule bands as exact boundaries.

    Bands are the zones between consecutive full-width rules below the header.
    A band whose column-0 words are fewer than its rows carries one group
    label (vertically centred); that label becomes a rowspan cell covering all
    rows of the band. Returns [] when no band is sparse, letting the caller
    fall back to nearest-label assignment.
    """
    if header_rule_y is None or not rule_group:
        return []
    band_rules = [r[0] for r in rule_group if r[0] >= header_rule_y - 0.5]
    if len(band_rules) < 2:
        return []
    bands = [(band_rules[i], band_rules[i + 1]) for i in range(len(band_rules) - 1)]
    rowspans = []
    for b0, b1 in bands:
        idx = [i for i, y in enumerate(rows_y) if b0 + 0.5 < y <= b1 + 0.5]
        if not idx:
            continue
        labels = [
            w for w in col0_words
            if b0 + 0.5 < (w["top"] + w["bottom"]) / 2 <= b1 + 0.5
        ]
        if not labels or len(labels) >= len(idx):
            continue  # dense column in this band: real per-row values
        text = " ".join(w["text"] for w in sorted(labels, key=lambda w: (w["top"], w["x0"]))).strip()
        if not text:
            continue
        first = idx[0]
        rows[first][0] = text
        for i in idx[1:]:
            rows[i][0] = ""
        if len(idx) > 1:
            rowspans.append({"col": 0, "start_row": first, "span": len(idx), "text": text})
    return rowspans


def _split_word_by_columns(page, word, anchors, inside):
    """Split a multi-column word using character-level coordinates.

    pdfplumber merges chars into a word when gaps are small; in dense numeric
    tables adjacent cells can end up in one 'word'. Chars are reassigned to
    columns by their own x-centre, yielding (piece_word, col_index) pairs.
    """
    x0, x1 = word["x0"], word["x1"]
    top, bottom = word["top"], word["bottom"]
    chars = [
        c for c in page.chars
        if c["x0"] >= x0 - 0.6 and c["x1"] <= x1 + 0.6
        and c["top"] >= top - 0.6 and c["bottom"] <= bottom + 0.6
    ]
    if not chars:
        return [(word, inside[0])]
    buckets = {}
    for c in chars:
        cx = (c["x0"] + c["x1"]) / 2
        ci = min(inside, key=lambda i: abs((anchors[i]["x0"] + anchors[i]["x1"]) / 2 - cx))
        buckets.setdefault(ci, []).append(c)
    pieces = []
    for ci, cs in sorted(buckets.items()):
        text = "".join(c["text"] for c in sorted(cs, key=lambda c: c["x0"]))
        piece = dict(word)
        piece["text"] = text
        piece["x0"] = min(c["x0"] for c in cs)
        piece["x1"] = max(c["x1"] for c in cs)
        pieces.append((piece, ci))
    return pieces

    # body rows by y-clustering of word centres
    ys = cluster_1d([(w["top"] + w["bottom"]) / 2 for w in body_words], 4.0)
    if len(ys) < 2:
        return None
    grid = [["" for _ in anchors] for _ in ys]
    col_words = [[] for _ in anchors]
    for w in body_words:
        cy = (w["top"] + w["bottom"]) / 2
        ri = min(range(len(ys)), key=lambda i: abs(ys[i] - cy))
        ci = _assign_col(anchors, w)
        grid[ri][ci] = (grid[ri][ci] + " " + w["text"]).strip()
        col_words[ci].append(w)

    # drop fully empty rows (band padding from centred group labels)
    grid = [r for r in grid if any(c.strip() for c in r)]
    if len(grid) < 2:
        return None

    if header_inferred:
        # treat the first body row as the header, flagged as inferred
        columns = grid[0]
        rows = grid[1:]
        if len(rows) < 1:
            return None
    else:
        columns = [a["label"] for a in anchors]
        rows = grid

    rowspans, _ = _restore_rowspans(rows)
    aligns = _detect_alignment(anchors, col_words)
    for a, al in zip(anchors, aligns):
        a["align"] = al

    return {
        "kind": "booktabs",
        "bbox": [x0, top_y, x1, bot_y],
        "columns": columns,
        "rows": rows,
        "column_anchors": [{"x0": a["x0"], "x1": a["x1"], "align": a["align"]} for a in anchors],
        "header_rows": 1,
        "header_inferred": header_inferred,
        "rowspans": rowspans,
    }


# --------------------------------------------------------------------------- #
# HTML serialisation (<thead>/<tbody>, rowspan; MonkeyOCR-style)
# --------------------------------------------------------------------------- #

def grid_to_html(table: dict) -> str:
    cols = table.get("columns", [])
    rows = table.get("rows", [])
    spans = {(s["start_row"], s["col"]): s["span"] for s in table.get("rowspans", [])}
    covered = set()
    for (r, c), span in spans.items():
        for rr in range(r + 1, r + span):
            covered.add((rr, c))
    parts = ["<table>"]
    if table.get("caption"):
        parts.append(f"<caption>{html.escape(table['caption'])}</caption>")
    if cols:
        parts.append("<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead>")
    body = []
    for ri, row in enumerate(rows):
        tds = []
        for ci, cell in enumerate(row):
            if (ri, ci) in covered:
                continue
            attr = f' rowspan="{spans[(ri, ci)]}"' if (ri, ci) in spans else ""
            tds.append(f"<td{attr}>{html.escape(cell)}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    if body:
        parts.append("<tbody>" + "".join(body) + "</tbody>")
    parts.append("</table>")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# embedded images (Image-Decoupled Table Parsing, bookkeeping only)
# --------------------------------------------------------------------------- #

def _embedded_images(page, bbox):
    found = []
    for i, im in enumerate(page.images):
        cx = (im["x0"] + im["x1"]) / 2
        cy = (im["top"] + im["bottom"]) / 2
        if bbox[0] - 2 <= cx <= bbox[2] + 2 and bbox[1] - 2 <= cy <= bbox[3] + 2:
            found.append(
                {
                    "id": f"img_p{page.page_number}_{i}",
                    "bbox": [round(im["x0"], 1), round(im["top"], 1), round(im["x1"], 1), round(im["bottom"], 1)],
                    "note": "embedded image inside table region; kept as placeholder, not OCR'd as text",
                }
            )
    return found


# --------------------------------------------------------------------------- #
# per-page entry point
# --------------------------------------------------------------------------- #

def _vsegments(page):
    """Raw vertical segments with their y-extent: (x, y0, y1)."""
    segs = []
    for obj in page.lines:
        if abs(obj["top"] - obj["bottom"]) > abs(obj["x1"] - obj["x0"]):
            segs.append((obj["x0"], min(obj["top"], obj["bottom"]), max(obj["top"], obj["bottom"])))
    return segs


def _aligned_with_columns(vxs, page_cols):
    """Vertical rules that coincide with text-column boundaries are margins,
    not table separators (common in single-column booktabs layouts)."""
    if not page_cols:
        return False
    hits = 0
    for vx in vxs:
        for c in page_cols:
            if abs(vx - c[0]) < 8.0 or abs(vx - c[1]) < 8.0:
                hits += 1
                break
    return hits >= max(1, len(vxs) - 1)


def _ruled_regions(segs, words):
    """Group vertical segments into candidate table regions by x-clustering
    and overlapping y-extent, then sanity-check each against word content."""
    if len(segs) < 2:
        return []
    segs = sorted(segs, key=lambda s: (s[0], s[1]))
    clusters = []
    for s in segs:
        placed = False
        for cl in clusters:
            if abs(s[0] - cl["x"]) <= 4.0 and s[1] <= cl["y1"] + 6.0 and s[2] >= cl["y0"] - 6.0:
                cl["segs"].append(s)
                cl["x"] = sum(x[0] for x in cl["segs"]) / len(cl["segs"])
                cl["y0"] = min(cl["y0"], s[1])
                cl["y1"] = max(cl["y1"], s[2])
                placed = True
                break
        if not placed:
            clusters.append({"x": s[0], "y0": s[1], "y1": s[2], "segs": [s]})
    # build regions: need >=2 vertical clusters with overlapping y-extent
    clusters = sorted(clusters, key=lambda c: c["x"])
    regions = []
    i = 0
    while i < len(clusters) - 1:
        group = [clusters[i]]
        j = i + 1
        while j < len(clusters) and clusters[j]["y0"] <= group[-1]["y1"] + 30.0:
            group.append(clusters[j])
            j += 1
        if len(group) >= 2:
            x0 = group[0]["x"]
            x1 = group[-1]["x"]
            y0 = min(c["y0"] for c in group)
            y1 = max(c["y1"] for c in group)
            regions.append({"vx": [c["x"] for c in group], "bbox": (x0, y0, x1, y1)})
        i = j
    # sanity: enough words inside, forming >=2 rows of table-like pitch.
    # Schematic boxes (flowcharts, algorithm panels) are tall: their rows are
    # far apart, so a median row gap above 30 pt rejects them.
    ok = []
    for r in regions:
        x0, y0, x1, y1 = r["bbox"]
        inside = [
            w for w in words
            if x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= x1 + 2
            and y0 - 6 <= (w["top"] + w["bottom"]) / 2 <= y1 + 6
        ]
        ys = cluster_1d([(w["top"] + w["bottom"]) / 2 for w in inside], 5.0)
        if len(inside) >= 4 and len(ys) >= 2:
            gaps = [b - a for a, b in zip(ys, ys[1:])]
            if not gaps or _median(gaps) <= 30.0:
                ok.append((r, inside))
    return ok


def extract_tables_on_page(page, page_no, page_cols=None, exclude_above: float = 0.0):
    # exclude_above: running-head band bottom — header words must not be
    # swallowed into grids that span the full page
    words = _words(page, exclude_above)
    tables = []
    hors = _hrules(page)
    segs = _vsegments(page)

    ruled_ok = False
    if len(segs) >= 2:
        vxs = [s[0] for s in segs]
        vx_span = max(vxs) - min(vxs)
        full_h = [r for r in hors if (r[2] - r[1]) >= 0.45 * page.width]
        h_span = _median([r[2] - r[1] for r in full_h]) if full_h else 0.0
        # vertical rules covering only part of the horizontal-rule span are
        # column-group separators inside a booktabs table, not a full grid
        looks_like_grid = not full_h or vx_span >= 0.5 * h_span
        if looks_like_grid and not _aligned_with_columns(vxs, page_cols or []):
            for region, inside_words in _ruled_regions(segs, words):
                t = _ruled_table(page, page_no, region["vx"], inside_words)
                if t is not None:
                    tables.append(t)
                    ruled_ok = True

    if not ruled_ok:
        # booktabs: full-width rules only (span >= 45% of page width)
        full = [r for r in hors if (r[2] - r[1]) >= 0.45 * page.width]
        if len(full) >= 2:
            for group in _group_rules(full):
                if len(group) < 2:
                    continue
                t = _booktabs_table(page, page_no, group, words)
                if t is not None:
                    tables.append(t)

    for i, t in enumerate(tables):
        t["id"] = f"table_p{page_no}_{i + 1}"
        t["page"] = page_no
        t["bbox"] = [round(v, 1) for v in t["bbox"]]
        t["n_rows"] = len(t["rows"])
        t["n_cols"] = len(t["columns"])
        t["embedded_images"] = _embedded_images(page, t["bbox"])
        # schematic grids drawn inside figures (e.g. illustrative mini-tables)
        # are flagged, not silently trusted
        t["inside_figure"] = any(
            t["bbox"][0] >= im["x0"] - 10 and t["bbox"][2] <= im["x1"] + 10
            and t["bbox"][1] >= im["top"] - 10 and t["bbox"][3] <= im["bottom"] + 10
            for im in page.images
        )
        t["caption"] = None
        t["label"] = None
        t["verified_by_caption"] = False
        t["provenance"] = {"page": page_no, "method": t["kind"]}
    return tables


# --------------------------------------------------------------------------- #
# caption linking (document level, uses caption blocks)
# --------------------------------------------------------------------------- #

_CAPTION_RE = re.compile(r"^table\s*([0-9ivx]+)\b", re.I)


def link_captions(tables, caption_blocks):
    """Attach nearby 'Table N:' captions (within 140pt above/below, x-overlap)."""
    for t in tables:
        best, best_d = None, 1e9
        for b in caption_blocks:
            if b["page"] != t["page"]:
                continue
            m = _CAPTION_RE.match(b["text"].strip())
            if not m:
                continue
            below = b["bbox"][1] - t["bbox"][3]
            above = t["bbox"][1] - b["bbox"][3]
            d = below if 0 <= below <= 140 else (above if 0 <= above <= 140 else None)
            if d is None:
                continue
            ox = min(t["bbox"][2], b["bbox"][2]) - max(t["bbox"][0], b["bbox"][0])
            if ox < 0:
                continue
            if d < best_d:
                best, best_d = b, d
        if best is not None:
            t["caption"] = best["text"]
            m = _CAPTION_RE.match(best["text"].strip())
            t["label"] = f"Table {m.group(1)}" if m else None
            t["verified_by_caption"] = True
    return tables


# --------------------------------------------------------------------------- #
# type-guided fragment merging (MonkeyOCR v1.5 sec. 2.4, Patterns 1 & 2)
# --------------------------------------------------------------------------- #

def _header_match(header_a, row_b, thresh=0.8):
    ta = {_norm_text(x) for x in header_a if _norm_text(x)}
    tb = {_norm_text(x) for x in row_b if _norm_text(x)}
    if not ta or not tb:
        return False
    return len(ta & tb) / max(1, len(ta | tb)) >= thresh


def merge_fragments(tables):
    """Merge table fragments in reading order.

    Pattern 1 (repeated header): the next fragment's first row matches the
    previous table's header -> drop it, append body rows.
    Pattern 2 (headerless continuation): same column count, no caption, first
    row is not header-like -> append rows.
    Pattern 3 (row-split): flagged as `possible_row_split` in merge notes, NOT
    auto-merged (needs a continuation classifier per MonkeyOCR v1.5).
    """
    ordered = sorted(tables, key=lambda t: (t["page"], t["bbox"][1], t["bbox"][0]))
    for t in ordered:
        t["merge"] = {"pattern": None, "continues": None, "note": None}

    i = 0
    while i < len(ordered) - 1:
        prev, nxt = ordered[i], ordered[i + 1]
        same_page = prev["page"] == nxt["page"]
        adjacent_page = nxt["page"] == prev["page"] + 1
        if not (same_page or adjacent_page):
            i += 1
            continue

        first_row = nxt["rows"][0] if nxt["rows"] else []
        merged = False
        if first_row and _header_match(prev["columns"], first_row):
            # Pattern 1
            prev["rows"].extend(nxt["rows"][1:])
            nxt["merge"] = {
                "pattern": 1,
                "continues": prev["id"],
                "note": "repeated header removed; body concatenated with column alignment",
            }
            prev.setdefault("merged_fragments", []).append(nxt["id"])
            merged = True
        elif (
            len(prev["columns"]) == len(nxt["columns"])
            and not nxt["verified_by_caption"]
            and prev["kind"] == nxt["kind"]
            and first_row
        ):
            # Pattern 2 (schema-compatible headerless continuation)
            prev["rows"].extend(nxt["rows"])
            note = "headerless continuation concatenated under existing column schema"
            # Pattern 3 heuristic: boundary row looks truncated
            last_txt = " ".join(prev["rows"][-len(nxt["rows"]) - 1] if prev["rows"] else "")
            if last_txt and not re.search(r"[.!?:;%)\]]$", last_txt.strip()):
                note += "; possible_row_split at boundary (flagged, not auto-merged)"
            nxt["merge"] = {"pattern": 2, "continues": prev["id"], "note": note}
            prev.setdefault("merged_fragments", []).append(nxt["id"])
            merged = True

        if merged:
            nxt["absorbed"] = True
            prev["n_rows"] = len(prev["rows"])
            ordered.pop(i + 1)
        else:
            i += 1
    return tables


# --------------------------------------------------------------------------- #
# caption-without-table honesty check
# --------------------------------------------------------------------------- #

def orphan_table_captions(tables, caption_blocks):
    """Captions like 'Table 1:' with no extracted grid nearby are reported
    (e.g. image-based tables) instead of being silently dropped."""
    orphans = []
    for b in caption_blocks:
        m = _CAPTION_RE.match(b["text"].strip())
        if not m:
            continue
        hit = any(
            t["page"] == b["page"] and abs(t["bbox"][3] - b["bbox"][1]) <= 140
            or t["page"] == b["page"] and abs(b["bbox"][3] - t["bbox"][1]) <= 140
            for t in tables
        )
        if not hit:
            orphans.append(
                {
                    "label": f"Table {m.group(1)}",
                    "page": b["page"],
                    "caption": b["text"],
                    "reason": "caption found but no ruled/booktabs grid nearby; likely an image-based table",
                }
            )
    return orphans
