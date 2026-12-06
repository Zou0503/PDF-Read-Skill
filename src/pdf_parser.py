#!/usr/bin/env python3
"""
scientific_pdf_parser.py — structure-aware parser for scientific PDFs.

Coordinates are the core signal: word-level (x0, top, x1, bottom) plus font/size
give us multi-column reading order, ruled-table grid reconstruction, heading
detection and formula isolation without any vision model or GPU.

Only `pdfplumber` is required (the same library the Neutrino paper itself uses).

Output JSON top-level keys:
  meta, layout, headers_footers, sections, blocks, tables, figures, formulas,
  references, warnings.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import pdfplumber
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pdfplumber is required: python -m pip install pdfplumber") from exc

try:
    import table_extractor
    import ocr_pipeline
    import formula_engine
except ImportError:  # allow running as a module from another cwd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import table_extractor
    import ocr_pipeline
    import formula_engine


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def cluster_1d(values, tol):
    """Greedy 1-D clustering of sorted numbers into bins (returns bin means)."""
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


_MATH_GLYPHS = set("∑∏∫√∂∇∞≈≠≤≥±×·←→∈∉⊂⊆∪∩∅∀∃∧∨¬≡‖θΘλΛ")


def is_math_heavy(text: str) -> bool:
    """Display-math heuristic: many math glyphs or long non-alphanumeric runs."""
    letters = sum(ch.isalpha() for ch in text)
    syms = sum(ch in _MATH_GLYPHS for ch in text)
    if letters == 0 and syms >= 1:
        return True
    if syms >= 2 and syms / max(1, letters) > 0.05:
        return True
    # long run of sub/superscript digits/letters or heavy punctuation
    if re.search(r"(cid:|\\[a-zA-Z]{2,}|\u00d7|\u2211|\u222b)", text):
        return True
    return False


_RE_FOOTER = re.compile(
    r"posted\s+on|not\s+been\s+peer\s+reviewed|CC-BY|creativecommons|\bcopyright\b",
    re.I,
)
_RE_PAGENUM = re.compile(r"^\d{1,3}$")
_RE_HEADING = re.compile(
    r"^(?:(?:[IVX]+\.(?!\s?[A-Z]\.)|[A-Z]\.(?!\s?[A-Z]\.)|\d+(?:\.\d+)*\.)\s*[A-Z]|abstract\b|keywords\b|references?\b)",
    re.I,
)
# journal-style lowercase bold section titles (Nature/Cell/Science family):
# matched full-line only, combined with a bold-font check in _classify
_EN_SECTION_TERMS = {
    "abstract", "keywords", "references", "results", "discussion", "methods",
    "introduction", "conclusion", "conclusions", "background",
    "data availability", "code availability", "acknowledgements",
    "acknowledgments", "author contributions", "competing interests",
    "additional information", "materials and methods", "methods and materials",
    "supporting information", "supplementary information", "funding",
    "ethics declarations", "extended data",
}


# --------------------------------------------------------------------------- #
# ruled-table reconstruction
# --------------------------------------------------------------------------- #

def extract_ruled_table(page):
    """Reconstruct a ruled table from line geometry + word coordinates.

    Columns come from clustered vertical rules; rows come from clustering word
    y-centres (so data rows separated by whitespace, not rules, are still split).
    Returns (grid, bbox) or None.
    """
    verts, hors = [], []
    for obj in page.lines:
        dy = abs(obj["bottom"] - obj["top"])
        dx = abs(obj["x1"] - obj["x0"])
        if dy > dx:
            verts.append(obj["x0"])
        elif dx > dy:
            hors.append((obj["top"], obj["x0"], obj["x1"]))

    vx = cluster_1d(verts, 3.0)
    if len(vx) < 2:
        return None
    x0, x1 = min(vx), max(vx)

    words = [
        w for w in page.extract_words()
        if w["text"].strip() and x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= x1 + 2
    ]
    if not words:
        return None

    # full-width horizontal rules anchor the vertical extent; word extent otherwise
    full_h = [h[0] for h in hors if h[1] <= x0 + 2 and h[2] >= x1 - 2]
    hy = cluster_1d(full_h, 3.0)
    y_top = min(hy) if hy else min(w["top"] for w in words)
    y_bot = max(hy) if hy else max(w["bottom"] for w in words)

    words = [w for w in words if w["top"] >= y_top - 2 and w["bottom"] <= y_bot + 2]
    if not words:
        return None

    cols = [(vx[i], vx[i + 1]) for i in range(len(vx) - 1)]
    yc = cluster_1d([(w["top"] + w["bottom"]) / 2 for w in words], 5.0)
    if len(yc) < 2:
        return None

    grid = [["" for _ in cols] for _ in yc]
    for w in words:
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
    return grid, [x0, y_top, x1, y_bot]


# --------------------------------------------------------------------------- #
# main parser
# --------------------------------------------------------------------------- #

class ScientificPDFParser:
    def __init__(self, pdf_path):
        self.path = Path(pdf_path)
        self.warnings: list[str] = []
        self._hf: list[dict] = []
        self._hf_seen: set = set()

    def parse(self) -> dict:
        doc: dict[str, Any] = {
            "meta": {"source": str(self.path), "parser": "scientific-pdf-parser v3.0"},
            "layout": {},
            "headers_footers": [],
            "sections": [],
            "blocks": [],
            "tables": [],
            "figures": [],
            "formulas": [],
            "references": [],
            "ocr_pages": [],
            "ocr_corrections": [],
            "warnings": [],
        }
        with pdfplumber.open(self.path) as pdf:
            n = len(pdf.pages)
            doc["meta"]["pages"] = n
            doc["meta"]["page_size"] = {
                "width": round(pdf.pages[0].width, 1),
                "height": round(pdf.pages[0].height, 1),
            }

            pages = []
            for i, page in enumerate(pdf.pages):
                lp = self._build_page(page, i + 1)
                pages.append(lp)

            self._remove_margins(pages)
            for lp in pages:
                self._extract_tables(lp, doc)

            # document-level table post-processing: type-guided fragment merging
            # (MonkeyOCR v1.5 sec. 2.4, Patterns 1 & 2; Pattern 3 is flagged only)
            table_extractor.merge_fragments(doc["tables"])
            doc["tables"] = [t for t in doc["tables"] if not t.get("absorbed")]

            # v3: OCR pages — numeric-cell pattern repair + lexicon voting
            ocr_page_nos = {lp["no"] for lp in pages if lp.get("ocr")}
            doc["ocr_pages"] = sorted(ocr_page_nos)
            if ocr_page_nos:
                for t in doc["tables"]:
                    if t["page"] in ocr_page_nos:
                        t["ocr"] = True
                        doc["ocr_corrections"].extend(
                            ocr_pipeline.repair_numeric_cells(t, t["page"])
                        )
                for lp in pages:
                    if lp.get("ocr"):
                        lex = ocr_pipeline.build_lexicon(lp["words"])
                        prot = ocr_pipeline.build_protected(lp["words"])
                        doc["ocr_corrections"].extend(
                            ocr_pipeline.repair_concatenations(lp["words"], lp["no"], lex, prot)
                        )
                        doc["ocr_corrections"].extend(
                            ocr_pipeline.repair_confusables(lp["words"], lp["no"], lex, prot)
                        )
                        doc["ocr_corrections"].extend(
                            ocr_pipeline.repair_text_tokens(lp["words"], lp["no"], lex, protected=prot)
                        )

            self._build_blocks(pages, doc)
            for b in doc["blocks"]:
                if b["page"] in ocr_page_nos:
                    b["ocr"] = True
            # drop-cap reattachment: the enlarged first letter was detached
            # in _build_page; restore it to its paragraph and mark the block
            for lp in pages:
                for dc in lp.get("drop_caps", []):
                    cand = [
                        b for b in doc["blocks"]
                        if b["page"] == lp["no"]
                        and abs(b["bbox"][1] - dc["top"]) <= dc["size"]
                        and dc["x0"] - 6 <= b["bbox"][0] <= dc["x1"] + dc["size"]
                    ]
                    if cand:
                        b = min(cand, key=lambda b: (b["bbox"][0], b["bbox"][1]))
                        b["text"] = dc["text"] + b["text"]
                        b["drop_cap"] = {"char": dc["text"], "size": round(dc["size"], 1)}
                        b["bbox"][0] = min(b["bbox"][0], dc["x0"])
            self._assemble(pages, doc)
            doc["headers_footers"] = self._hf
            doc["warnings"] = self.warnings
        return doc

    # -- page model ----------------------------------------------------------- #
    def _build_page(self, page, no):
        words = []
        # x_tolerance 1.5pt: TeX interword glue can shrink to ~2.2pt, so the
        # 3pt default glues words together ("foreveryfractionalorder...")
        for w in page.extract_words(x_tolerance=1.5, extra_attrs=["size", "fontname"]):
            try:
                size = float(w.get("size") or 0.0)
            except (TypeError, ValueError):
                size = 0.0
            words.append(
                {
                    "text": w["text"],
                    "x0": float(w["x0"]),
                    "top": float(w["top"]),
                    "x1": float(w["x1"]),
                    "bottom": float(w["bottom"]),
                    "size": size,
                    "font": str(w.get("fontname") or ""),
                }
            )
        # v3: low-resolution / scanned pages have no usable text layer;
        # fall back to OCR (RapidOCR on an upscaled render) and wrap the
        # result in a VirtualPage so downstream code runs unchanged
        ocr_info = None
        if ocr_pipeline.needs_ocr(
            words, float(page.width) * float(page.height), ocr_pipeline.images_cover(page)
        ):
            try:
                ocr_words, ocr_lines = ocr_pipeline.ocr_page(
                    str(self.path), no - 1, float(page.width), float(page.height)
                )
                if ocr_words:
                    words = [
                        {
                            "text": w["text"], "x0": w["x0"], "top": w["top"],
                            "x1": w["x1"], "bottom": w["bottom"],
                            "size": w.get("size", 0.0), "font": "ocr",
                            "conf": w.get("conf", 1.0),
                        }
                        for w in ocr_words
                    ]
                    page = ocr_pipeline.VirtualPage(
                        float(page.width), float(page.height), words, ocr_lines
                    )
                    ocr_info = {"engine": "rapidocr-onnxruntime", "n_words": len(words)}
                    self.warnings.append(
                        f"page {no}: no usable text layer; OCR fallback applied "
                        f"({len(words)} words, see ocr_corrections)"
                    )
            except Exception as exc:  # OCR unavailable: keep empty, say so
                self.warnings.append(f"page {no}: text layer unusable and OCR failed ({exc}); page skipped")
        for w in words:
            w["cy"] = (w["top"] + w["bottom"]) / 2
        words.sort(key=lambda w: (round(w["cy"], 1), w["x0"]))
        # drop caps (首字母放大): a single uppercase letter at >=2.2x the
        # page's median body size — detach from the word stream here and
        # reattach to its paragraph after blocks are built
        sizes = sorted(w["size"] for w in words if w["size"] > 0)
        med = sizes[len(sizes) // 2] if sizes else 0.0
        drop_caps = []
        if med > 0 and not ocr_info:
            kept = []
            for w in words:
                if (
                    len(w["text"]) == 1
                    and w["text"].isalpha()
                    and w["text"].isupper()
                    and w["size"] >= 2.2 * med
                ):
                    drop_caps.append({k: w[k] for k in ("text", "x0", "x1", "top", "bottom", "size")})
                else:
                    kept.append(w)
            words = kept
        lp = {"page": page, "no": no, "words": words, "drop_caps": drop_caps}
        if ocr_info:
            lp["ocr"] = ocr_info
        return lp

    # -- header/footer -------------------------------------------------------- #
    def _remove_margins(self, pages):
        """Strip running headers/footers at the *line* level, two passes.

        Unconditional: lines in the outer 6%/94% bands, footer banners, page
        numbers. Conditional: lines between 6% and 8.5% of page height are
        stripped only when the same (case-insensitive) text repeats on >=2
        pages — running heads like Nature's small-caps 'NATUre BiomediCAL
        eNgiNeeriNg' sit at ~50pt and recur, while one-off content (DOI
        lines, first-page front matter) is kept."""
        cands = []  # (lp, row, row_text, y0, y1, kind)
        top_texts = {}
        for lp in pages:
            page, no = lp["page"], lp["no"]
            h = page.height
            for row in self._group_rows(lp["words"]):
                row_text = " ".join(w["text"] for w in row if w["text"].strip()).strip()
                if not row_text:
                    continue
                y0 = min(w["top"] for w in row)
                y1 = max(w["bottom"] for w in row)
                if y1 < h * 0.085:
                    key = re.sub(r"\s+", " ", row_text.lower())
                    top_texts[key] = top_texts.get(key, 0) + 1
                cands.append((lp, no, row, row_text, y0, y1, h))
        repeated_tops = {k for k, c in top_texts.items() if c >= 2}
        for lp, no, row, row_text, y0, y1, h in cands:
            # a top-zone line is a running head only if it repeats on >=2
            # pages, or is a fragment of a repeated head (a row that the
            # gutter split off, e.g. the trailing 'Articles' of Nature's
            # banner); one-off content near the top must not be stripped
            key = re.sub(r"\s+", " ", row_text.lower())
            top_repeat = y1 < h * 0.085 and (
                key in repeated_tops
                or (len(key) >= 4 and any(key in rk for rk in repeated_tops))
            )
            bot_band = y0 > h * 0.94
            banner = _RE_FOOTER.search(row_text) and y0 > h * 0.5
            page_num = _RE_PAGENUM.fullmatch(row_text) and (y1 < h * 0.085 or bot_band)
            is_header = top_repeat
            is_footer = bot_band or banner
            if is_header or is_footer or page_num:
                side = "footer" if is_footer else "header"
                key = (no, side, row_text)
                if key not in self._hf_seen:
                    self._hf_seen.add(key)
                    self._hf.append(
                        {"page": no, "side": side, "text": row_text,
                         "bbox": [min(w["x0"] for w in row), y0, max(w["x1"] for w in row), y1]}
                    )
                if side == "header":
                    lp["margin_top"] = max(lp.get("margin_top", 0.0), y1)
                for w in row:
                    w["text"] = ""

    # -- tables --------------------------------------------------------------- #
    def _extract_tables(self, lp, doc):
        """v2: table_extractor handles ruled grids AND booktabs tables, rowspan
        restoration, embedded-image bookkeeping and caption flagging. The
        original ruled-grid function is kept as a fallback."""
        tables = table_extractor.extract_tables_on_page(
            lp["page"], lp["no"], exclude_above=lp.get("margin_top", 0.0)
        )
        if not tables and not lp.get("ocr"):
            res = extract_ruled_table(lp["page"])  # legacy fallback (v1)
            if res is not None:
                grid, bbox = res
                tables = [
                    {
                        "id": f"table_{lp['no']}_{len(doc['tables']) + 1}",
                        "page": lp["no"],
                        "bbox": [round(v, 1) for v in bbox],
                        "columns": grid[0],
                        "rows": grid[1:],
                        "n_rows": len(grid) - 1,
                        "n_cols": len(grid[0]),
                        "kind": "ruled",
                        "caption": None,
                        "label": None,
                        "verified_by_caption": False,
                        "embedded_images": [],
                        "provenance": {"page": lp["no"], "method": "ruled-grid + word-y-clustering (v1 fallback)"},
                    }
                ]
        doc["tables"].extend(tables)

    # -- blocks --------------------------------------------------------------- #
    def _build_blocks(self, pages, doc):
        for lp in pages:
            width = float(lp["page"].width)
            words = [w for w in lp["words"] if w["text"].strip()]

            # group into y-rows, then split each row at the column gutter.
            rows = self._group_rows(words)
            boundary = self._detect_boundary(words, width, rows)
            if boundary is None:
                # fallback 1: widest zero-ink band in the word-interval union
                boundary = self._detect_boundary_union(words, width)
            if boundary is None:
                # fallback 2: emptiest window of the x0 histogram (tolerates
                # OCR jitter: noisy words fill incidental gaps, leaving the
                # gutter as the only wide empty band)
                boundary = self._detect_boundary_histogram(words, width)
            lines = []  # list of (words, colkey), colkey in {full, left, right}
            for row in rows:
                row.sort(key=lambda w: w["x0"])
                if boundary is None:
                    lines.append((row, "full"))
                    continue
                left = [w for w in row if w["x0"] < boundary]
                right = [w for w in row if w["x0"] >= boundary]
                if not left:
                    lines.append((right, "right"))
                elif not right:
                    lines.append((left, "left"))
                else:
                    gap = min(w["x0"] for w in right) - max(w["x1"] for w in left)
                    if gap > 10.0:
                        lines.append((left, "left"))
                        lines.append((right, "right"))
                    else:
                        lines.append((left + right, "full"))

            # column x-ranges for the layout report
            lp["cols"] = self._col_ranges(lines, width)

            for colkey in ("full", "left", "right"):
                subset = [wlist for wlist, ck in lines if ck == colkey]
                if subset:
                    self._emit_blocks(lp, subset, colkey, doc)

    def _detect_boundary(self, words, width, rows):
        """Locate the column gutter by row-level gap voting.

        Every row casts one vote at the centre of its widest internal gap in
        the mid zone (gaps >=6pt only; justified inter-word gaps are <6pt).
        Two column lines sharing a baseline vote the true gutter; a
        full-width line (abstract, caption, title) votes a random spot. The
        gutter is the histogram bin with the most votes, requiring at least
        max(3, 25% of rows) and 20% of word x0 on each side. Single-column
        pages scatter their votes and yield None."""
        xs = [w["x0"] for w in words]
        if len(xs) < 8 or len(rows) < 6:
            return None
        lo, hi = width * 0.28, width * 0.72
        nbins = 60
        votes = [0] * nbins
        voted = []  # (bin, row)
        for row in rows:
            segs = sorted((w["x0"], w["x1"]) for w in row)
            best_gap = None
            prev = None
            for a, b in segs:
                if prev is not None:
                    gw = a - prev
                    gc = (prev + a) / 2
                    if gw >= 6.0 and lo < gc < hi and (best_gap is None or gw > best_gap[0]):
                        best_gap = (gw, gc)
                prev = max(prev or b, b)
            if best_gap is not None:
                bini = min(nbins - 1, int(best_gap[1] / width * nbins))
                votes[bini] += 1
                voted.append((bini, row))
        bi = max(range(nbins), key=lambda i: votes[i])
        # the winning cluster: the best bin plus its neighbours (a gutter
        # 1-2pt off the bin edge splits its votes across two bins)
        cluster = {bi - 1, bi, bi + 1}
        n_votes = sum(votes[i] for i in cluster if 0 <= i < nbins)
        if n_votes < max(3, 0.10 * len(rows)):
            return None
        boundary = (bi + 0.5) / nbins * width
        # balance over the words of the rows that voted for this gutter —
        # figure-heavy pages can have globally lopsided word counts
        left_n = right_n = 0
        for bini, row in voted:
            if bini not in cluster:
                continue
            for w in row:
                if w["x0"] < boundary:
                    left_n += 1
                else:
                    right_n += 1
        if min(left_n, right_n) < max(3, 0.12 * (left_n + right_n)):
            return None
        return boundary

    def _detect_boundary_union(self, words, width):
        """Fallback gutter estimate: widest uncovered band >=6pt in the union
        of word intervals, with a 20% x0 balance check. More tolerant of OCR
        jitter than per-row gap voting, but full-width rows can close the
        union — hence only a fallback."""
        xs = [w["x0"] for w in words]
        if len(xs) < 8:
            return None
        lo, hi = width * 0.28, width * 0.72
        ivs = sorted((w["x0"], w["x1"]) for w in words if w["x1"] > lo and w["x0"] < hi)
        if not ivs:
            return None
        merged = []
        for a, b in ivs:
            if merged and a <= merged[-1][1] + 1.0:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        best = None
        prev_x1 = None
        for a, b in merged:
            if prev_x1 is not None and a - prev_x1 >= 6.0:
                gw = a - prev_x1
                gc = (prev_x1 + a) / 2
                left_n = sum(1 for x in xs if x < gc)
                right_n = sum(1 for x in xs if x >= gc)
                if min(left_n, right_n) >= max(4, 0.20 * len(xs)):
                    if best is None or gw > best[0]:
                        best = (gw, gc)
            prev_x1 = max(prev_x1 or b, b)
        return best[1] if best else None

    def _detect_boundary_histogram(self, words, width):
        """Fallback 2: emptiest 3-bin sliding window of the word-x0 histogram
        with a 20% balance check. Brittle on clean digital text (incidental
        empty windows inside a column win ties) but robust on OCR pages
        where jittered words fill them."""
        xs = [w["x0"] for w in words]
        if len(xs) < 8:
            return None
        nbins = 120
        hist = [0] * nbins
        for x in xs:
            hist[min(nbins - 1, int(x / width * nbins))] += 1
        lo, hi = int(nbins * 0.28), int(nbins * 0.72)
        if lo >= hi:
            return None
        win = 3
        best = None
        for i in range(lo, hi - win + 1):
            s = sum(hist[i:i + win])
            if best is None or s < best[0]:
                best = (s, i)
        if best[0] > 1:
            return None
        boundary = (best[1] + win / 2) / nbins * width
        left_n = sum(1 for x in xs if x < boundary)
        right_n = sum(1 for x in xs if x >= boundary)
        if min(left_n, right_n) < max(4, 0.20 * len(xs)):
            return None
        return boundary

    @staticmethod
    def _kmeans2(values):
        values = sorted(values)
        if len(values) < 2:
            return None, None
        c0, c1 = values[0], values[-1]
        for _ in range(30):
            g0 = [v for v in values if abs(v - c0) <= abs(v - c1)]
            g1 = [v for v in values if abs(v - c0) > abs(v - c1)]
            if not g0 or not g1:
                return None, None
            n0 = sum(g0) / len(g0)
            n1 = sum(g1) / len(g1)
            if abs(n0 - c0) < 0.3 and abs(n1 - c1) < 0.3:
                c0, c1 = n0, n1
                break
            c0, c1 = n0, n1
        if c0 > c1:
            c0, c1 = c1, c0
        return c0, c1

    @staticmethod
    def _group_rows(words, y_tol=3.0):
        rows = []
        for w in sorted(words, key=lambda w: (round(w["cy"], 1), w["x0"])):
            if rows and abs(w["cy"] - sum(x["cy"] for x in rows[-1]) / len(rows[-1])) <= y_tol:
                rows[-1].append(w)
            else:
                rows.append([w])
        return rows

    @staticmethod
    def _col_ranges(lines, width):
        left = [w for wlist, ck in lines if ck == "left" for w in wlist]
        right = [w for wlist, ck in lines if ck == "right" for w in wlist]
        if left and right:
            return [
                [min(w["x0"] for w in left), max(w["x1"] for w in left)],
                [min(w["x0"] for w in right), max(w["x1"] for w in right)],
            ]
        if left:
            return [[min(w["x0"] for w in left), max(w["x1"] for w in left)]]
        if right:
            return [[min(w["x0"] for w in right), max(w["x1"] for w in right)]]
        return [[0.0, width]]

    # unnumbered section headings common in German clinical letters; a line
    # matching one of these (or a compound with these suffixes) is a heading
    _SECTION_TERMS = {
        "vorgeschichte", "befund", "aufnahmebefund", "entlassbefund", "verlauf",
        "diagnose", "diagnosen", "nebenddiagnosen", "hauptdiagnose", "therapie",
        "medikation", "medikamente", "anamnese", "prozedere", "empfehlung",
        "empfehlungen", "zusammenfassung", "histologie", "labor", "radiologie",
        "körperlicher untersuchungsbefund", "untersuchungsbefund",
        "intensivmedizinischer krankheitsverlauf", "krankheitsverlauf",
        "operationsverlauf", "op-verlauf", "epikrise", "behandlungsverlauf",
        "wiederbestellung", "follow-up", "kontrolle", "nachsorge",
    }
    _SECTION_SUFFIXES = ("befund", "verlauf", "diagnose", "therapie", "anamnese",
                         "geschichte", "medikation", "empfehlung", "kontrolle")

    @classmethod
    def _is_section_term(cls, text: str) -> bool:
        t = text.strip().lower().rstrip(":")
        if t in cls._SECTION_TERMS:
            return True
        parts = t.split()
        if 1 <= len(parts) <= 4 and all(p in cls._SECTION_TERMS for p in parts):
            return True
        if len(parts) <= 3 and any(
            p.endswith(cls._SECTION_SUFFIXES) and len(p) > 8 for p in parts
        ):
            return True
        return False

    @classmethod
    def _is_heading_line(cls, words, med_size: float = 0.0):
        text = " ".join(w["text"] for w in words).strip()
        if not text or len(text) > 220:
            return False
        # OCR pages carry no font/numbering cues: a heading is a short,
        # alphabetic, standalone line set larger than the body median, or a
        # known clinical section term
        if words and words[0].get("font") == "ocr":
            if len(text) > 60 or not text[0].isalpha():
                return False
            alpha = sum(ch.isalpha() for ch in text)
            if alpha < 0.6 * len(text.replace(" ", "")):
                return False
            if cls._is_section_term(text):
                return True
            # size-based heading: the line must consist mostly of recognised
            # words and contain no digits (a glued garbage line is prominent
            # but not a heading; dosage lines carry digits)
            if any(re.search(r"\d", w["text"]) for w in words):
                return False
            try:
                import ocr_pipeline as _ocp

                known = sum(1 for w in words if _ocp._known_word(w["text"], set()))
                if known < 0.5 * len(words):
                    return False
            except Exception:
                pass
            sizes = [w.get("size", 0.0) for w in words]
            return bool(sizes) and med_size > 0 and min(sizes) >= 1.12 * med_size
        fonts = [w["font"] for w in words]
        bold = any(re.search(r"medi|bold|semi", f, re.I) for f in fonts)
        # author/affiliation lines ('and Olivier Couture 1', 'J. Doe 1,2 ✉')
        # are front matter, not headings
        if re.search(r"[A-Z][a-zà-ÿ]+\s+\d(,|$)", text) or "✉" in text or "@" in text:
            return False
        # journal-style lowercase bold section title on its own line
        # ('results', 'discussion', 'methods', …) — no numbering, same size
        # as body text, so font weight is the only cue
        if bold and text.lower() in _EN_SECTION_TERMS:
            return True
        # numbered bibliography entries ('2. Macé, E. et al. …') are not
        # headings even though they match the numbered-heading pattern
        if re.match(r"^\d{1,3}\.\s+[A-Z][A-Za-zÀ-ÿ-]+,\s", text):
            return False
        if not _RE_HEADING.match(text):
            return False
        return bold or re.match(r"^[IVX]+\.", text)

    def _emit_blocks(self, lp, lines, colkey, doc):
        lines = sorted(lines, key=lambda ln: sum(w["cy"] for w in ln) / max(1, len(ln)))
        if not lines:
            return
        # body-text median size, used for size-based heading detection on
        # OCR pages (no font information available there)
        sizes = sorted(w.get("size", 0.0) for ln in lines for w in ln if w.get("size"))
        med_size = sizes[len(sizes) // 2] if sizes else 0.0
        blocks, current = [], []
        heading_flags = []  # parallel to blocks: line was detected as heading
        for ln in lines:
            if self._is_heading_line(ln, med_size):
                if current:
                    blocks.append(current)
                    heading_flags.append(False)
                    current = []
                blocks.append([ln])
                heading_flags.append(True)
                continue
            if not current:
                current = [ln]
                continue
            # list items (•, -, numbered) start a new block — diagnoses and
            # medication lists in clinical letters are per-item blocks
            first = ln[0]["text"].strip() if ln else ""
            if first[:1] in "•●◦▪·" or re.match(r"^[a-z]\)\s|^\d+\)\s", " ".join(w["text"] for w in ln)):
                blocks.append(current)
                heading_flags.append(False)
                current = [ln]
                continue
            y = sum(w["cy"] for w in ln) / len(ln)
            prev_y = sum(w["cy"] for w in current[-1]) / len(current[-1])
            h = max((w["bottom"] - w["top"]) for w in ln) or 9.0
            if y - prev_y > 1.7 * h:
                blocks.append(current)
                heading_flags.append(False)
                current = [ln]
            else:
                current.append(ln)
        if current:
            blocks.append(current)
            heading_flags.append(False)

        for bi, blk in enumerate(blocks):
            words = [w for ln in blk for w in ln if w["text"].strip()]
            if not words:
                continue
            # v4: region-based math reconstruction — blocks with >=8%
            # math-font chars are rebuilt from the char layer: base rows by
            # vertical centre, scripts assigned to the NEAREST base row and
            # anchored by x (_{}/^{}, recursive, diagonal script fractions),
            # fraction bars spliced as (num)/(den), spaces repaired from
            # x-gaps. Pure-prose blocks keep the word layer.
            text = None
            if getattr(lp["page"], "chars", None):
                bbox0 = [
                    min(w["x0"] for w in words), min(w["top"] for w in words),
                    max(w["x1"] for w in words), max(w["bottom"] for w in words),
                ]
                pad = 0.45 * max((w["size"] for w in words), default=9.0)
                chars = formula_engine.chars_in_bbox(
                    lp["page"], [bbox0[0], bbox0[1] - pad, bbox0[2], bbox0[3] + pad]
                )
                if formula_engine.block_math_ratio_chars(chars) >= 0.04:
                    rows = formula_engine.reconstruct_region(
                        chars, formula_engine.fraction_rules(lp["page"], bbox0)
                    )
                    if rows:
                        text = " ".join(rows)
            if text is None:
                text = " ".join(w["text"] for w in words)
            text = re.sub(r"-\s+", "", text)
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            bbox = [
                min(w["x0"] for w in words),
                min(w["top"] for w in words),
                max(w["x1"] for w in words),
                max(w["bottom"] for w in words),
            ]
            fonts = Counter(w["font"] for w in words)
            font = fonts.most_common(1)[0][0]
            size = max(w["size"] for w in words)
            btype = "heading" if heading_flags[bi] else self._classify(text, font, size)
            doc["blocks"].append(
                {
                    "id": f"b{lp['no']}_{colkey}_{bi}",
                    "page": lp["no"],
                    "column": colkey,
                    "bbox": [round(v, 1) for v in bbox],
                    "type": btype,
                    "font": font,
                    "size": round(size, 1),
                    "text": text,
                }
            )

    def _classify(self, text, font, size):
        # theorem-like environments are prose even when formula-dense
        if re.match(r"^(theorem|lemma|proof|proposition|corollary|definition|remark|conjecture)\b", text, re.I):
            return "body"
        if is_math_heavy(text) and len(text) < 500:
            return "formula"
        # figure/table captions: a caption number is followed by a separator
        # or capitalized text ('Fig. 1 | …', 'Table 2 Accuracy…'); an inline
        # citation ('Fig. 3 shows…') has a lowercase verb and stays body.
        # Journal captions run to ~2000 chars — no length gate.
        if re.match(r"^(fig(ure)?\.?|table)\s?[0-9IVXL]+[a-z]?\s*(?:[|•:·]|\s+[A-Z(])", text, re.I):
            return "caption"
        bold = bool(re.search(r"medi|bold|semi", font, re.I))
        # numbered bibliography entries ("1. Tanter, M. & Fink, ...") and
        # author/affiliation lines are not section headings
        if re.match(r"^\d{1,3}\.\s+[A-Z][A-Za-zÀ-ÿ-]+,\s", text):
            return "body"
        if "✉" in text or "@" in text and len(text) < 200:
            return "body"
        if re.search(r"[A-Z][a-zà-ÿ]+\s+\d(,|$)", text) and len(text) < 200:
            return "body"
        if re.search(r"\b(University|Universit|Institut|Laborator|CNRS|Inserm|Department|Hospital|Sorbonne)\b", text) and len(text) < 200:
            return "body"
        # journal-style lowercase bold section titles (results, discussion…)
        if bold and text.strip().lower() in _EN_SECTION_TERMS:
            return "heading"
        if _RE_HEADING.match(text) and len(text) < 250:
            return "heading"
        if bold and size >= 11.0 and len(text) < 250:
            return "heading"
        return "body"

    # -- assembly ------------------------------------------------------------- #
    def _assemble(self, pages, doc):
        blocks = doc["blocks"]
        # title: largest-font block(s) on page 1 — a title set over several
        # lines yields several same-size blocks; join them in reading order
        p1 = [b for b in blocks if b["page"] == 1]
        if p1:
            biggest = max(p1, key=lambda b: b["size"])
            tsize = biggest["size"]
            peers = [
                b for b in p1
                if b["size"] >= 0.94 * tsize and b["type"] != "caption"
                and abs(b["bbox"][0] - biggest["bbox"][0]) < 80
            ]
            peers.sort(key=lambda b: b["bbox"][1])
            doc["meta"]["title"] = re.sub(r"\s+", " ", " ".join(b["text"] for b in peers)).strip()
            if len(peers) > 1:
                for b in peers:
                    b["type"] = "heading"
                    b.setdefault("part_of_title", True)
        # abstract / keywords / doi (first occurrence only, to avoid the arXiv
        # re-print of the abstract on page 2 overwriting the page-1 version)
        for i, b in enumerate(blocks):
            low = b["text"].lower()
            if b["type"] == "heading" and low.startswith("abstract") and "abstract" not in doc["meta"]:
                doc["meta"]["abstract"] = self._grab_after(blocks, i)
            elif low.startswith("keywords") and "keywords" not in doc["meta"]:
                doc["meta"]["keywords"] = self._grab_after(blocks, i)
        # DOI: the article's own DOI sits in the page-1 top band (journal
        # header); dataset/repo DOIs appear later in the body. Prefer the
        # topmost page-1 candidate across blocks and stripped headers.
        doi_cands = []
        for b in blocks:
            for m in re.finditer(r"doi\.org/(10\.\d{4,9}/[\w./\-]+)", b["text"]):
                doi_cands.append((0 if b["page"] == 1 else 1, b["bbox"][1], m.group(1).rstrip(".,;)")))
        for hf in self._hf:
            for m in re.finditer(r"doi\.org/(10\.\d{4,9}/[\w./\-]+)", hf["text"]):
                doi_cands.append((0 if hf["page"] == 1 else 1, hf["bbox"][1], m.group(1).rstrip(".,;)")))
        if doi_cands:
            doi_cands.sort(key=lambda c: (c[0], c[1]))
            doc["meta"]["doi"] = "https://doi.org/" + doi_cands[0][2]
        # journals without an 'Abstract' label (Nature family): the first
        # full-width body block after the title block is the abstract
        if "abstract" not in doc["meta"]:
            for b in blocks:
                if b["page"] != 1:
                    break
                if (
                    b["type"] == "body"
                    and b.get("column") == "full"
                    and 100 <= len(b["text"]) <= 1500
                    and "✉" not in b["text"]
                    and not re.search(r"doi\.org|©|arxiv|received:|accepted:", b["text"][:120], re.I)
                    and not re.search(r"[A-Z][a-zà-ÿ]+\s+\d(,|$)", b["text"])  # author+affil
                    and not re.search(r"\b(University|Universit|Institut|Laborator|CNRS|Inserm|Department|Hospital)\b", b["text"])
                ):
                    doc["meta"]["abstract"] = b["text"]
                    break
        # sections
        for b in blocks:
            if b["type"] == "heading" and not b.get("part_of_title"):
                doc["sections"].append(
                    {"id": b["id"], "title": b["text"], "page": b["page"],
                     "level": self._level(b["text"]), "bbox": b["bbox"]}
                )
        # references: locate the "References" heading, then split [N] entries even
        # when several of them share one block
        ref_i = next(
            (i for i, b in enumerate(blocks)
             if b["type"] == "heading" and re.search(r"\breferences?\b", b["text"], re.I)),
            None,
        )
        if ref_i is not None:
            # end-matter sections (Acknowledgements etc.) follow the
            # bibliography in journal layouts — stop there
            end_re = re.compile(
                r"^(acknowledg|author contributions|competing interests|additional information|ethics|funding|data availability|code availability|publisher)",
                re.I,
            )
            ref_blocks = []
            for b in blocks[ref_i + 1:]:
                if end_re.match(b["text"].strip()):
                    break
                ref_blocks.append(b)
            # join in reading order so entries spanning column breaks stay
            # whole; support both [N] and numbered "N." journal styles, and
            # split mid-block (a column block holds several entries).
            # offsets map every joined character back to its block for page
            # attribution.
            joined = ""
            spans = []  # (start, end, block)
            for b in ref_blocks:
                if joined:
                    joined += "\n"
                spans.append((len(joined), len(joined) + len(b["text"]), b))
                joined += b["text"]
            parts = [p for p in re.split(r"(?=\[\d+\]\s*\S)", joined) if p.strip()]
            if len(parts) < 2:
                parts = [
                    p for p in re.split(r"(?<=\S)\s+(?=\d{1,2}\.\s+[A-Z][a-zà-ÿ])|^(?=\d{1,2}\.\s+[A-Z])", joined, flags=re.M)
                    if p.strip()
                ]
            cursor = 0
            for seg in parts:
                seg = seg.strip()
                if not seg:
                    continue
                start = joined.find(seg[:30], cursor)
                if start < 0:
                    start = joined.find(seg[:30])
                cursor = max(start, 0)
                blk = next((b for s, e, b in spans if s <= start < e), ref_blocks[0] if ref_blocks else None)
                if blk is not None:
                    doc["references"].append(
                        {"id": blk["id"], "page": blk["page"], "text": " ".join(seg.split()), "bbox": blk["bbox"]}
                    )
        # figures / formulas
        img_pages = {}
        for lp in pages:
            if lp["page"].images:
                img_pages[lp["no"]] = len(lp["page"].images)
        for b in blocks:
            if b["type"] == "caption" and re.match(r"^fig", b["text"], re.I):
                doc["figures"].append(
                    {"id": b["id"], "caption": b["text"], "page": b["page"], "bbox": b["bbox"]}
                )
            if b["type"] == "formula":
                doc["formulas"].append(
                    {"id": b["id"], "page": b["page"], "bbox": b["bbox"],
                     "raw": b["text"], "latex_hint": self._latex_hint(b["text"])}
                )
        seen = {f["page"] for f in doc["figures"]}
        for pg, cnt in img_pages.items():
            if pg not in seen:
                doc["figures"].append(
                    {"id": f"fig_{pg}_img", "caption": None, "page": pg, "bbox": None,
                     "note": f"{cnt} raster image(s) without detected text caption"}
                )
        # table captions + HTML serialisation + orphan-caption honesty check
        caption_blocks = [
            b for b in blocks
            if b["type"] == "caption" and re.match(r"^table", b["text"], re.I)
        ]
        table_extractor.link_captions(doc["tables"], caption_blocks)
        for t in doc["tables"]:
            t["html"] = table_extractor.grid_to_html(t)
        for orphan in table_extractor.orphan_table_captions(doc["tables"], caption_blocks):
            self.warnings.append(
                f"{orphan['label']} (page {orphan['page']}): {orphan['reason']}"
            )
        # v4: formula-number ledger (definitions vs in-text references) and
        # symbol-preservation audit (Greek, cid glyphs, script annotations)
        ref_start = next(
            (i for i, b in enumerate(blocks)
             if b["type"] == "heading" and re.search(r"\breferences?\b", b["text"], re.I)),
            None,
        )
        doc["formula_refs"] = formula_engine.build_formula_ledger(pages, blocks, ref_start)
        all_text = " ".join(b["text"] for b in blocks) + " " + " ".join(
            f.get("raw", "") for f in doc["formulas"]
        )
        doc["math_audit"] = formula_engine.math_audit(pages, all_text)
        if doc["math_audit"]["cid_glyphs"]:
            self.warnings.append(
                f"{doc['math_audit']['cid_glyphs']} unmappable (cid:) glyphs in document"
            )
        if doc["math_audit"]["greek_missing_in_output"]:
            self.warnings.append(
                f"Greek letters lost in output: {sorted(doc['math_audit']['greek_missing_in_output'])}"
            )
        # column layout summary
        doc["layout"] = {
            f"page_{p['no']}": {
                "columns": [[round(a, 1), round(b, 1)] for a, b in p["cols"]],
                "n_columns": len(p["cols"]),
            }
            for p in pages
        }

    def _grab_after(self, blocks, i):
        out = []
        for b in blocks[i + 1:]:
            if b["type"] == "heading":
                break
            out.append(b["text"])
        return " ".join(out)

    def _level(self, text):
        if re.match(r"^[IVX]+\.", text):
            return 1
        if re.match(r"^[A-Z]\.", text):
            return 2
        if re.match(r"^\d", text):
            return 3
        return 1

    def _latex_hint(self, text):
        mapping = {
            "←": "\\leftarrow", "∅": "\\emptyset", "∈": "\\in", "·": "\\cdot",
            "∑": "\\sum", "‖": "\\|", "±": "\\pm", "≤": "\\le", "≥": "\\ge",
            "≠": "\\neq", "×": "\\times", "∂": "\\partial", "√": "\\sqrt",
            "θ": "\\theta", "λ": "\\lambda", "Λ": "\\Lambda",
        }
        for k, v in mapping.items():
            text = text.replace(k, v)
        return text


def main(argv):
    if len(argv) != 2:
        print("usage: pdf_parser.py <input.pdf>", file=sys.stderr)
        return 2
    doc = ScientificPDFParser(argv[1]).parse()
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
