#!/usr/bin/env python3
"""
ocr_pipeline.py — low-resolution / scanned page support and OCR-typo repair
(scientific-pdf-parser skill, v3 module).

Design
  * The module is imported lazily by pdf_parser only when a page fails the
    text-layer check, so digital-born PDFs pay no OCR cost.
  * OCR engine: RapidOCR (ONNX, bundled models, no system deps). Pages are
    rendered with PyMuPDF; low-resolution rasters are upscaled so glyph
    heights reach the detector's operating range.
  * Output words mimic pdfplumber's schema (x0/top/x1/bottom/text/size) plus
    `conf`, so the existing layout/table pipeline runs unchanged.
  * Typo repair is conservative and fully logged:
      - numeric cells are repaired against the column's majority pattern;
      - text tokens are corrected by same-document lexicon voting
        (high-confidence frequent tokens), only when unambiguous;
      - everything unrepaired keeps `low_confidence` / `uncertainty` flags.
    Every correction lands in doc["ocr_corrections"] with the original text.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

# --------------------------------------------------------------------------- #
# text-layer quality gate
# --------------------------------------------------------------------------- #

_GARBAGE_RE = re.compile(r"\(cid:\d+\)|[\ufffd�]")


def needs_ocr(words, page_area: float, images_area: float) -> bool:
    """True when the page has no usable text layer.

    Triggers: almost no words while images cover most of the page (scanned),
    or a high fraction of garbage tokens (broken CMaps)."""
    if not words:
        return images_area > 0.3 * page_area
    if len(words) < 10 and images_area > 0.5 * page_area:
        return True
    garbage = sum(1 for w in words if _GARBAGE_RE.search(w.get("text", "")))
    return garbage > 0.2 * len(words)


def images_cover(page) -> float:
    area = 0.0
    for im in getattr(page, "images", []) or []:
        try:
            area += max(0.0, (im["x1"] - im["x0"])) * max(0.0, (im["bottom"] - im["top"]))
        except Exception:
            continue
    return area


# --------------------------------------------------------------------------- #
# OCR engine wrapper
# --------------------------------------------------------------------------- #

_OCR = None


def _engine():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR()
    return _OCR


def _column_bands(gray, width: int):
    """Vertical-projection gutter detection on the binarised page image.
    Returns list of (x0, x1) pixel bands (one band = single column)."""
    import cv2
    import numpy as np

    bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    col_ink = (bw > 0).sum(axis=0).astype(float)
    if col_ink.max() == 0:
        return [(0, width)]
    col_ink /= col_ink.max()
    inked = col_ink > 0.02
    # find the widest continuous near-empty band in the central 20-80% region
    best = None
    x = int(0.20 * width)
    while x < int(0.80 * width):
        if not inked[x]:
            x0 = x
            while x < int(0.80 * width) and not inked[x]:
                x += 1
            band = x - x0
            if band >= 0.02 * width and (best is None or band > best[1] - best[0]):
                best = (x0, x)
        else:
            x += 1
    if best is None or (best[1] - best[0]) < 0.03 * width:
        return [(0, width)]
    left_ink = col_ink[: best[0]].sum()
    right_ink = col_ink[best[1]:].sum()
    if min(left_ink, right_ink) < 0.15 * max(left_ink, right_ink):
        return [(0, width)]  # margin gap, not a column gutter
    return [(0, best[0]), (best[1], width)]


def ocr_page(pdf_path: str, page_index: int, page_w: float, page_h: float,
             min_render_px: int = 1800):
    """OCR one page; returns (words, lines).

    Pipeline: text detection per column band, then batched recognition with
    char-level boxes. CTC recognizers drop spaces stochastically, so word
    boundaries are restored from char-x gaps (>1.65x median pitch). Word
    confidence is the mean of its char confidences.
    """
    import cv2
    import fitz  # PyMuPDF
    import numpy as np

    doc = fitz.open(pdf_path)
    pg = doc[page_index]
    base_dpi = 72.0
    scale = max(1.0, min_render_px / max(page_w, 1.0))
    pix = pg.get_pixmap(dpi=int(round(base_dpi * scale)))
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    # upscale when the source raster is coarse (low-resolution scan)
    if gray.shape[1] < 1600:
        f = 1600 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    sx = page_w / gray.shape[1]  # px -> pt
    sy = page_h / gray.shape[0]
    ocr = _engine()

    # Binarisation helps noisy scans (measured known-token ratio 0.24 -> 0.47
    # on clinical letters) but destroys thin features (i-dots) in small text.
    # Detection runs on the binarised image (better recall); the recognition
    # crop is taken from the binarised image for lines >= 25 px and from
    # grayscale for smaller lines (table cells, captions, footnotes).
    raw_gray = gray
    bin_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    words = []
    line_crops = []  # (crop_bgr, alt_crop_bgr|None, page_cx0, page_cy0)
    for bx0, bx1 in _column_bands(bin_gray, bin_gray.shape[1]):
        band = cv2.cvtColor(bin_gray[:, bx0:bx1], cv2.COLOR_GRAY2BGR)
        boxes, _ = ocr.text_det(band)
        if boxes is None:
            continue
        for box in boxes:
            xs = [int(p[0]) for p in box]
            ys = [int(p[1]) for p in box]
            pad_x, pad_y = (6, 4) if (max(ys) - min(ys)) < 40 else (3, 3)
            x0, x1 = max(min(xs) - pad_x, 0), min(max(xs) + pad_x, band.shape[1])
            y0, y1 = max(min(ys) - pad_y, 0), min(max(ys) + pad_y, band.shape[0])
            if x1 - x0 < 8 or y1 - y0 < 6:
                continue
            region = (slice(y0, y1), slice(bx0 + x0, bx0 + x1))
            small = (y1 - y0) < 40
            # small text (table cells, captions): binarisation is lossy, so
            # recognise both sources and vote by confidence
            primary_src = raw_gray if small else bin_gray
            alt_src = bin_gray if small else None
            crop = cv2.cvtColor(primary_src[region], cv2.COLOR_GRAY2BGR)
            alt = cv2.cvtColor(alt_src[region], cv2.COLOR_GRAY2BGR) if alt_src is not None else None
            line_crops.append((crop, alt, bx0 + x0, y0))
    if line_crops:
        rec_res, _ = ocr.text_rec([c[0] for c in line_crops], return_word_box=True)
        alt_idx = [i for i, c in enumerate(line_crops) if c[1] is not None]
        alt_res = []
        if alt_idx:
            alt_res, _ = ocr.text_rec([line_crops[i][1] for i in alt_idx], return_word_box=True)
        alt_map = dict(zip(alt_idx, alt_res))
        for i, ((crop, alt, page_cx0, page_cy0), item) in enumerate(zip(line_crops, rec_res)):
            other = alt_map.get(i)
            if other is not None and _item_conf(other) > _item_conf(item):
                item = other
            words.extend(_line_item_to_words(item, crop, page_cx0, page_cy0, sx, sy))
    lines = detect_rules_image(raw_gray, sx, sy)
    doc.close()
    return words, lines


def _item_conf(item) -> float:
    try:
        return float(item[1])
    except Exception:
        return 0.0


def _line_item_to_words(item, crop, page_cx0, page_cy0, sx, sy):
    """Convert one text_rec(return_word_box=True) result to word dicts.

    item = (text, conf, aux); aux carries per-char lists (chars, x-centres in
    model-input coords, char confs). Word boundaries are restored from
    char-x gaps (>1.65x median pitch). (page_cx0, page_cy0) is the crop's
    origin in page-pixel coordinates. Falls back to proportional splitting
    of the raw text when aux is missing."""
    crop_h, crop_w = crop.shape[:2]
    line_h_pt = crop_h * sy
    try:
        text, conf, aux = item[0], float(item[1]), item[2]
        chars, centers, cconfs = _parse_char_aux(aux)
        if not chars:
            raise ValueError("no char info")
    except Exception:
        out = []
        raw = item[0] if isinstance(item, (list, tuple)) else ""
        c = float(item[1]) if isinstance(item, (list, tuple)) else 0.0
        for piece in _split_line_words(raw, page_cx0 * sx, (page_cx0 + crop_w) * sx):
            piece.update({"top": page_cy0 * sy, "bottom": (page_cy0 + crop_h) * sy,
                          "size": round(line_h_pt * 0.82, 1), "fontname": "ocr",
                          "conf": round(c, 3)})
            out.append(piece)
        return out

    # model-input width: recognizer resizes to height 48, width <= 320
    model_w = min(320.0, 48.0 * crop_w / max(crop_h, 1))
    to_px = crop_w / model_w

    gaps = [centers[i + 1] - centers[i] for i in range(len(chars) - 1)
            if chars[i] != " " and chars[i + 1] != " "]
    pitch = sorted(gaps)[len(gaps) // 2] if gaps else 6.0
    space_gap = _otsu_gap(gaps, pitch)

    runs = []
    run = []
    for i, ch in enumerate(chars):
        if ch == " ":
            if run:
                runs.append(run)
                run = []
            continue
        if run and centers[i] - centers[run[-1]] > space_gap:
            runs.append(run)
            run = []
        run.append(i)
    if run:
        runs.append(run)

    # over-splitting repair: merge-DP over run boundaries. A merge is only
    # allowed when it contains at least one lexicon-unknown fragment, so
    # valid word sequences are never touched; numeric runs merge freely.
    texts = ["".join(chars[i] for i in runs_i) for runs_i in runs]
    merged_texts = _merge_runs(texts)

    out = []
    pos = 0  # run cursor
    for txt in merged_texts:
        # find how many runs this token spans
        acc = ""
        k = pos
        while k < len(runs) and len(acc) < len(txt):
            acc += texts[k]
            k += 1
        span = runs[pos:k]
        pos = k
        idxs = [i for r in span for i in r]
        if not txt.strip():
            continue
        x0 = page_cx0 + (centers[idxs[0]] - 0.55 * pitch) * to_px
        x1 = page_cx0 + (centers[idxs[-1]] + 0.55 * pitch) * to_px
        wconf = sum(cconfs[i] for i in idxs) / len(idxs) if cconfs else conf
        out.append({
            "text": txt,
            "x0": x0 * sx, "x1": x1 * sx,
            "top": page_cy0 * sy, "bottom": (page_cy0 + crop_h) * sy,
            "size": round(line_h_pt * 0.82, 1),
            "fontname": "ocr",
            "conf": round(float(wconf), 3),
        })
    return out


_NUMERIC_TOKEN_RE = re.compile(r"^[\d.,/:%()+\-]+$")


def _tok_score(t: str) -> float:
    if not t:
        return -99.0
    if _NUMERIC_TOKEN_RE.match(t):
        return 2.0 * len(t)
    if len(t) <= 2:
        return 1.0 if t.lower() in {"a", "i", "z", "u", "x", "y"} else -(4.0 + len(t))
    if _known_word(t, set()):
        return float(len(t) ** 2)
    return -(4.0 + len(t))


def _merge_runs(texts):
    """DP over run boundaries; merges must include an unknown fragment."""
    n = len(texts)
    if n <= 1:
        return texts
    # free pass: glue adjacent numeric runs (dates, dosages split by gaps)
    glued = []
    i = 0
    while i < n:
        if _NUMERIC_TOKEN_RE.match(texts[i]):
            j = i
            while j + 1 < n and _NUMERIC_TOKEN_RE.match(texts[j + 1]):
                j += 1
            glued.append("".join(texts[i:j + 1]))
            i = j + 1
        else:
            glued.append(texts[i])
            i += 1
    texts = glued
    n = len(texts)
    NEG = float("-inf")
    dp = [(0.0, [])] + [(NEG, None)] * n
    for i in range(1, n + 1):
        for j in range(max(0, i - 4), i):
            if dp[j][1] is None:
                continue
            tok = "".join(texts[j:i])
            has_unknown = any(_tok_score(texts[k]) < 0 for k in range(j, i))
            if i - j > 1 and not has_unknown:
                continue  # never merge a sequence of valid tokens
            sc = dp[j][0] + _tok_score(tok)
            if sc > dp[i][0]:
                dp[i] = (sc, dp[j][1] + [tok])
    return dp[n][1] if dp[n][1] is not None else texts


def _parse_char_aux(aux):
    """Extract (chars, centers, confs) from the recognizer's aux structure,
    tolerating nesting variations across rapidocr versions."""
    chars = centers = confs = None
    if isinstance(aux, (list, tuple)):
        for el in aux:
            if isinstance(el, (list, tuple)) and el and isinstance(el[0], (list, tuple)):
                inner = el[0]
                if inner and all(isinstance(c, str) for c in inner):
                    chars = list(inner)
                elif inner and all(isinstance(v, (int, float)) for v in inner):
                    if centers is None:
                        centers = list(inner)
                    else:
                        confs = list(inner)
        if chars is not None and centers is None:
            # alternative flat layout: [w, chars, centers, lang, confs]
            seq = [el for el in aux if isinstance(el, (list, tuple))]
            if len(seq) >= 2:
                centers = list(seq[1])
            if len(seq) >= 4:
                confs = list(seq[-1])
    if chars and centers and len(chars) == len(centers):
        if confs is None or len(confs) != len(chars):
            confs = [0.9] * len(chars)
        return chars, centers, confs
    return [], [], []


def _split_line_words(text: str, x0: float, x1: float):
    """Split an OCR line into word dicts, distributing the box width across
    tokens proportional to their character length."""
    tokens = text.split()
    if not tokens:
        return []
    total = sum(len(t) for t in tokens) + (len(tokens) - 1) * 0.6  # gaps
    width = max(x1 - x0, 1.0)
    out = []
    cursor = x0
    for t in tokens:
        w = width * len(t) / total
        out.append({"text": t, "x0": cursor, "x1": cursor + w})
        cursor += w + width * 0.6 / total
    return out


def _otsu_gap(gaps, pitch: float) -> float:
    """Bimodal split of char gaps into intra-word vs inter-word (Otsu).
    Falls back to 1.5x median pitch when the distribution is unimodal."""
    if len(gaps) < 8:
        return 1.5 * pitch
    lo, hi = min(gaps), max(gaps)
    if hi - lo < 1e-6:
        return 1.5 * pitch
    bins = 24
    hist = [0] * bins
    for g in gaps:
        hist[min(int((g - lo) / (hi - lo) * bins), bins - 1)] += 1
    total = len(gaps)
    sum_all = sum(i * h for i, h in enumerate(hist))
    best_t, best_var = 0, -1.0
    w0 = s0 = 0
    for t in range(bins):
        w0 += hist[t]
        s0 += t * hist[t]
        if w0 == 0 or w0 == total:
            continue
        m0 = s0 / w0
        m1 = (sum_all - s0) / (total - w0)
        var = w0 * (total - w0) * (m0 - m1) ** 2
        if var > best_var:
            best_var, best_t = var, t
    thr = lo + (best_t + 0.5) / bins * (hi - lo)
    # conservative floor: the merge-DP repairs over-splitting, but splits
    # tighter than 1.5x pitch fragment words faster than the DP can rebuild
    return min(max(thr, 1.5 * pitch), 2.2 * pitch)


def detect_rules_image(gray, sx: float, sy: float, min_hlen_px: int = 60, min_vlen_px: int = 12):
    """Detect ruled-table lines in a raster page (OpenCV morphology).

    Vertical segments are only accepted when they intersect a horizontal
    rule — glyph strokes (l, I, 1, T) are vertical segments too, and this
    single constraint removes nearly all of them. Returns pdfplumber-like
    line dicts in PDF points."""
    import cv2
    import numpy as np

    bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    hlines = []
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (min_hlen_px, 1))
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hl)
    for i in range(1, n):
        x, y, w, h = stats[i][:4]
        if w >= min_hlen_px and h <= 6:
            hlines.append((x * sx, (x + w) * sx, (y + h / 2) * sy))
    if not hlines:
        return []
    lines = [
        {"x0": x0, "x1": x1, "top": y, "bottom": y} for x0, x1, y in hlines
    ]

    # group horizontal rules into candidate table bands (y-sorted, gap <= 80 pt)
    hlines.sort(key=lambda h: h[2])
    bands = []
    for h in hlines:
        if bands and h[2] - bands[-1][-1][2] <= 80.0:
            bands[-1].append(h)
        else:
            bands.append([h])
    bands = [b for b in bands if len(b) >= 2]
    if not bands:
        return lines

    # vertical segments: morphology first, then a coverage test — a genuine
    # column rule covers most of its band's height, a glyph stroke never does
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_vlen_px))
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(vl)
    vsegs = []  # (x_pt, y0_pt, y1_pt)
    for i in range(1, n):
        x, y, w, h = stats[i][:4]
        if h >= min_vlen_px and w <= 6:
            vsegs.append(((x + w / 2) * sx, y * sy, (y + h) * sy))
    for band in bands:
        bx0 = min(h[0] for h in band)
        bx1 = max(h[1] for h in band)
        by0, by1 = band[0][2], band[-1][2]
        band_h = by1 - by0
        if band_h < 8.0:
            continue
        ink = {}
        for x, y0, y1 in vsegs:
            if not (bx0 - 3 <= x <= bx1 + 3):
                continue
            lo, hi = max(y0, by0), min(y1, by1)
            if hi <= lo:
                continue
            key = round(x / 3.0)  # 3 pt x-clustering
            entry = ink.setdefault(key, {"cover": 0.0, "segs": []})
            entry["cover"] += hi - lo
            entry["segs"].append((y0, y1))
        # two tests: ink covers most of the band height (a glyph in 3 of 4
        # rows reaches ~75%), and the stroke actually crosses the band's
        # horizontal rules (glyph strokes sit *between* rules)
        need_cross = max(2, -(-6 * len(band) // 10))
        for key, e in ink.items():
            if e["cover"] < 0.85 * band_h:
                continue
            xmid = key * 3.0
            crossings = sum(
                1 for h in band
                if any(y0 - 2.0 <= h[2] <= y1 + 2.0 for y0, y1 in e["segs"])
            )
            if crossings >= need_cross:
                lines.append({"x0": xmid, "x1": xmid, "top": by0, "bottom": by1})
    return lines


class VirtualPage:
    """pdfplumber-Page duck type for OCR'd pages: the rest of the pipeline
    (margins, table_extractor, blocks) consumes it unchanged."""

    def __init__(self, width: float, height: float, words, lines):
        self.width = width
        self.height = height
        self._words = words
        self.lines = lines
        self.images = []
        self.chars = []  # no char layer: char-splitting falls back gracefully

    def extract_words(self, extra_attrs=None):
        return list(self._words)


# --------------------------------------------------------------------------- #
# OCR typo repair
# --------------------------------------------------------------------------- #

NUM_RE = re.compile(r"^-?\d[\d.,]*%?$")


def _col_patterns(rows):
    """Majority numeric pattern per column: (#int_digits, #dec_digits, pct).
    A pattern is only trusted when at least 3 cells exhibit it and they cover
    >=75% of the well-formed decimals in the column."""
    from collections import Counter

    pats = {}
    n_cols = max((len(r) for r in rows), default=0)
    for ci in range(n_cols):
        shapes = []
        for r in rows:
            v = r[ci].strip() if ci < len(r) else ""
            m = re.match(r"^(-?)(\d+)\.(\d+)(%?)$", v)
            if m:
                shapes.append((len(m.group(2)), len(m.group(3)), bool(m.group(4))))
        if len(shapes) >= 2:
            shape, cnt = Counter(shapes).most_common(1)[0]
            if cnt >= 2 and cnt >= (2 * len(shapes)) // 3 + (1 if len(shapes) % 3 else 0):
                pats[ci] = shape
    return pats


_CONFUSABLE_NUM = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8", "'": "", "`": "", ",": "."})


def repair_numeric_cells(table: dict, page_no: int):
    """Repair numeric OCR typos against the column's majority decimal pattern.
    Returns a list of correction records (also flags unrepaired cells)."""
    rows = table.get("rows", [])
    if not rows:
        return []
    pats = _col_patterns(rows)
    corrections = []
    # inconsistency flag: in a table with trusted numeric columns, a numeric
    # column whose cells show >=2 distinct shapes and no majority is suspect
    # as a group — flag every such cell instead of letting it pass silently
    if pats:
        n_cols = max((len(r) for r in rows), default=0)
        for ci in range(n_cols):
            if ci in pats:
                continue
            shapes = set()
            cells = []
            for ri, r in enumerate(rows):
                v = r[ci].strip() if ci < len(r) else ""
                m = re.match(r"^-?(\d+)(?:\.(\d+))?(%?)$", v)
                if m:
                    shapes.add((len(m.group(1)), len(m.group(2) or ""), bool(m.group(3))))
                    cells.append((ri, v))
            if len(cells) >= 2 and len(shapes) >= 2:
                for ri, v in cells:
                    corrections.append({
                        "page": page_no, "table": table.get("id"), "cell": [ri, ci],
                        "original": v, "corrected": None,
                        "method": "flagged-inconsistent-column",
                    })
    for ri, r in enumerate(rows):
        for ci, (n_int, n_dec, pct) in pats.items():
            if ci >= len(r):
                continue
            v = r[ci].strip()
            if not v:
                continue
            if re.match(rf"^-?\d{{{n_int}}}\.\d{{{n_dec}}}{'%' if pct else ''}$", v):
                continue  # already conforms
            if re.match(r"^-?\d+\.\d+%?$", v):
                continue  # well-formed decimal of another shape: never touch
            fixed = _try_numeric_repair(v, n_int, n_dec, pct)
            # digit preservation: repair may move/insert the decimal point,
            # fix confusables, or restore a truncated leading zero ('.92' ->
            # '0.92'), but must never otherwise change the digit sequence
            digit_ok = re.sub(r"\D", "", fixed or "") in (
                re.sub(r"\D", "", v.translate(_CONFUSABLE_NUM)),
                "0" + re.sub(r"\D", "", v.translate(_CONFUSABLE_NUM)),
            )
            # range plausibility: a repair must stay within the column's
            # observed value envelope — OCR glyph loss can make a structurally
            # valid repair factually wrong ('491' -> '4.91' for true 0.91)
            if digit_ok and fixed is not None:
                trusted = []
                for r2 in rows:
                    v2 = r2[ci].strip() if ci < len(r2) else ""
                    m2 = re.match(rf"^-?(\d+\.\d+)%?$", v2)
                    if m2:
                        trusted.append(float(v2.rstrip("%")))
                if len(trusted) >= 2:
                    fv = float(fixed.rstrip("%"))
                    lo, hi = min(trusted), max(trusted)
                    span = max(hi - lo, 0.5)
                    if not (lo - 2 * span <= fv <= hi + 2 * span):
                        digit_ok = False
            if fixed is not None and fixed != v and digit_ok:
                corrections.append({
                    "page": page_no, "table": table.get("id"), "cell": [ri, ci],
                    "original": v, "corrected": fixed, "method": "column-pattern",
                })
                r[ci] = fixed
            elif fixed is not None and fixed != v:
                # a structural repair existed but failed digit/range checks:
                # flag rather than let the cell pass silently
                corrections.append({
                    "page": page_no, "table": table.get("id"), "cell": [ri, ci],
                    "original": v, "corrected": None, "method": "flagged-unrepaired",
                })
            elif any(ch.isdigit() for ch in v) and not re.match(r"^-?\d+\.?\d*%?$", v):
                # looks numeric but unrepairable: flag, keep original
                corrections.append({
                    "page": page_no, "table": table.get("id"), "cell": [ri, ci],
                    "original": v, "corrected": None, "method": "flagged-unrepaired",
                })
    return corrections


def _try_numeric_repair(v: str, n_int: int, n_dec: int, pct: bool):
    t = v.translate(_CONFUSABLE_NUM)
    has_pct = t.endswith("%")
    if pct and not has_pct:
        t += "%"
        has_pct = True
    if not pct and has_pct:
        return None
    core = t[:-1] if has_pct else t
    neg = core.startswith("-")
    if neg:
        core = core[1:]
    # leading-zero exception: '.92' is the OCR-truncated form of '0.92'
    if re.match(r"^\.\d+$", core):
        core = "0" + core
    digits = core.replace(".", "")
    if not digits.isdigit():
        return None
    # exact digit count with missing/extra decimal point
    if len(digits) == n_int + n_dec:
        fixed = f"{digits[:n_int]}.{digits[n_int:]}"
    else:
        # try relocating the existing decimal point
        m = re.match(r"^(\d*)\.?(\d*)$", core)
        if not m:
            return None
        joined = (m.group(1) + m.group(2))
        if len(joined) != n_int + n_dec:
            return None
        fixed = f"{joined[:n_int]}.{joined[n_int:]}"
    if neg:
        fixed = "-" + fixed
    return fixed + ("%" if has_pct else "")


def build_lexicon(words, min_conf: float = 0.95, min_count: int = 2):
    """High-confidence repeated alphabetic tokens form the document lexicon."""
    from collections import Counter

    cnt = Counter()
    for w in words:
        t = w.get("text", "")
        if w.get("conf", 1.0) >= min_conf and re.match(r"^[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß\-]{3,}$", t):
            cnt[t.lower()] += 1
    return {t for t, c in cnt.items() if c >= min_count}


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# umlaut folding: the bundled recogniser weakly supports German diacritics
# (ü->u/0, ö->o, ß->B/s), so candidates are also compared after folding
_UMLAUT_FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss", "Ä": "A", "Ö": "O", "Ü": "U"})

_DE_SPELL = None


def _de_spell():
    """Lazy German lexicon (pyspellchecker); None when unavailable."""
    global _DE_SPELL
    if _DE_SPELL is None:
        try:
            from spellchecker import SpellChecker

            _DE_SPELL = SpellChecker(language="de")
        except Exception:
            _DE_SPELL = False
    return _DE_SPELL or None


_TOKEN_RE = re.compile(r"^[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß\-]{3,}$")


def _de_candidates(token_lower: str):
    """German dictionary candidates for a token, fold-aware.

    Returns list of (candidate, distance, frequency)."""
    sp = _de_spell()
    if sp is None:
        return []
    fold = token_lower.translate(_UMLAUT_FOLD)
    out = {}
    # direct candidates (edit distance <= 2, known words)
    for cand in sp.candidates(token_lower) or set():
        d = _edit_distance(token_lower, cand, 2)
        if d <= 2:
            out[cand] = min(out.get(cand, 9), d)
    # fold candidates: OCR dropped/confused the umlaut entirely
    if fold != token_lower or True:
        for cand in sp.candidates(fold) or set():
            if cand.translate(_UMLAUT_FOLD) == fold and _edit_distance(fold, cand.translate(_UMLAUT_FOLD), 1) <= 1:
                out[cand] = min(out.get(cand, 9), 0.5)  # umlaut restore is near-free
    return [(c, d, sp.word_frequency[c]) for c, d in out.items()]


def _edit_distance(a: str, b: str, cap: int = 2) -> int:
    """Levenshtein with early exit beyond cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        row_min = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            row_min = min(row_min, v)
        if row_min > cap:
            return cap + 1
        prev = cur
    return prev[-1]


# --------------------------------------------------------------------------- #
# space restoration (CTC recognisers drop spaces even when chars are confident)
# --------------------------------------------------------------------------- #

def _known_word(form: str, doc_lexicon) -> bool:
    """Membership test: document lexicon, German dictionary (as-given and
    lowercased), fold variants, and capitalised variants (German nouns)."""
    sp = _de_spell()
    lf = form.lower()
    if lf in doc_lexicon:
        return True
    if sp is None or len(lf) < 3:
        return False
    if sp.known([form]) or sp.known([lf]):
        return True
    folded = lf.translate(_UMLAUT_FOLD)
    if folded != lf and sp.known([folded]):
        return True
    return False


# closed-class words that never occur as verb prefixes; a lowercase split
# must contain one of these (otherwise the token is likely a valid compound)
_FUNCTION_WORDS = {
    "sich", "die", "der", "das", "dem", "den", "und", "oder", "im", "am",
    "zu", "zur", "zum", "vom", "ins", "wurde", "wurden", "war", "ist",
    "sind", "nicht", "auch", "er", "sie", "es", "wir", "man", "je", "ihm",
    "ihn", "uns", "euch", "des", "so", "ob", "da", "dass", "wenn", "weil",
    "noch", "schon", "nur", "sehr", "hier", "dort", "dann", "was", "wer",
    "kein", "keine", "mehr", "alle", "alles", "jede", "jeder", "dieser",
    "diese", "dieses", "sein", "seine", "ihre", "mein", "dein",
}


_EDGE_SPLIT_RE = re.compile(r"^([^A-Za-zÄÖÜäöüß]*)([A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß\-]*[A-Za-zÄÖÜäöüß])([^A-Za-zÄÖÜäöüß]*)$")


def repair_concatenations(words, page_no: int, doc_lexicon, protected=None):
    """Split concatenated tokens into lexicon-verified parts.

    CTC space loss is invisible to char confidence, so every long alpha token
    unknown to both lexicons is a candidate. Two safe rules:
      (1) inner-uppercase token: boundaries are forced to the uppercase
          positions, and an uppercase-starting unknown part of >=6 chars is
          tolerated as a noun compound ("Defektdeckung", "Formenkreis");
      (2) all-lowercase token: a split is applied only when the parts include
          a closed-class function word — valid compounds are left alone.
    Applied at any confidence; originals are preserved."""
    protected = protected or set()
    corrections = []
    for w in words:
        t = w.get("text", "")
        m = _EDGE_SPLIT_RE.match(t)
        if not m:
            continue
        pre, core, post = m.groups()
        if len(core) < 8:
            continue
        if core.lower() in protected or core.lower() in doc_lexicon:
            continue
        if _known_word(core, doc_lexicon):
            continue
        has_inner_upper = any(ch.isupper() for ch in core[1:])
        if has_inner_upper:
            split = _word_break_cased(core, doc_lexicon)
            if not split:
                continue
        else:
            split = _word_break(core, doc_lexicon)
            if not split or not any(p.lower() in _FUNCTION_WORDS for p in split):
                continue  # probably a compound, not a concatenation
        fixed = pre + " ".join(split) + post
        corrections.append({
            "page": page_no, "original": t, "corrected": fixed,
            "confidence": w.get("conf"), "method": "space-restore",
        })
        w["orig_text"] = t
        w["text"] = fixed
    return corrections


def _confuse_variants(t: str, cap: int = 24):
    """Variants for the dominant binarisation confusions: l->i (lost i-dots),
    rn->m, c->o, m->n, plus single-char deletions (inserted stray glyphs).
    At most `cap` variants, longest first."""
    from itertools import combinations

    outs = []
    lpos = [i for i, ch in enumerate(t) if ch == "l"]
    for r in range(1, min(3, len(lpos)) + 1):
        for combo in combinations(lpos, r):
            v = list(t)
            for i in combo:
                v[i] = "i"
            outs.append("".join(v))
    start = 0
    while True:
        i = t.find("rn", start)
        if i < 0:
            break
        outs.append(t[:i] + "m" + t[i + 2:])
        start = i + 2
    for i in [i for i, ch in enumerate(t) if ch == "c"][:3]:
        outs.append(t[:i] + "o" + t[i + 1:])
    for i in [i for i, ch in enumerate(t) if ch == "m"][:3]:
        outs.append(t[:i] + "n" + t[i + 1:])
    # inserted stray glyphs: delete one char
    if len(t) >= 5:
        for i in range(1, len(t)):
            outs.append(t[:i] + t[i + 1:])
    outs.sort(key=len, reverse=True)
    return outs[:cap]


def repair_confusables(words, page_no: int, doc_lexicon, protected=None):
    """Fix binarisation character confusions (l/i, rn/m, c/o) on tokens that
    are unknown to every lexicon — these errors are invisible to char
    confidence, so all confidence levels are eligible. A variant is applied
    only when exactly one substitution yields a lexicon-known word."""
    protected = protected or set()
    corrections = []
    for w in words:
        t = w.get("text", "")
        m = _EDGE_SPLIT_RE.match(t)
        if not m:
            continue
        pre, core, post = m.groups()
        if len(core) < 3 or "-" in core:
            continue
        if re.fullmatch(r"[IVXLCDMilm]+", core):
            continue  # roman numerals: l<->i variants corrupt them (VIll)
        if core.lower() in protected or core.lower() in doc_lexicon:
            continue
        if _known_word(core, doc_lexicon):
            continue
        hits = []
        for v in _confuse_variants(core):
            if _known_word(v, doc_lexicon):
                hits.append(v)
        if len(set(h.lower() for h in hits)) == 1 and hits:
            fixed = hits[0]
            corrections.append({
                "page": page_no, "original": t, "corrected": pre + fixed + post,
                "confidence": w.get("conf"), "method": "confusables-restore",
            })
            w["orig_text"] = t
            w["text"] = pre + fixed + post
    return corrections


def _word_break_cased(token: str, doc_lexicon):
    """Split an inner-uppercase token: boundaries only at uppercase letters;
    each part must be known, except an uppercase-starting part of >=6 chars
    which is tolerated as a noun compound."""
    bounds = [i for i, ch in enumerate(token) if ch.isupper() and (i == 0 or token[i - 1] != "-")]
    if not bounds or bounds[0] != 0:
        return None
    bounds.append(len(token))
    parts = [token[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    if len(parts) < 2:
        return None
    out = []
    for p in parts:
        pl = p.lower()
        if _known_word(p, doc_lexicon):
            out.append(p if not p[:1].isupper() or _de_spell() is None or _de_spell().known([p]) else p)
        elif p[:1].isupper() and len(p) >= 6:
            out.append(p)  # noun-compound tolerance
        elif pl in _FUNCTION_WORDS or _known_word(pl, doc_lexicon):
            out.append(pl)
        else:
            return None
    return out


def _word_break(token: str, doc_lexicon, max_parts: int = 3):
    """DP segmentation of token into known parts; returns the unique best
    split (>=2 parts) or None."""
    t = token
    n = len(t)
    # dp[i] = list of candidate splits for t[:i]; keep best per length
    dp = [None] * (n + 1)
    dp[0] = []
    for i in range(1, n + 1):
        best = None
        for j in range(max(0, i - 24), i):
            part = t[j:i]
            if len(part) < 3 or dp[j] is None:
                continue
            if not _known_word(part, doc_lexicon):
                continue
            cand = dp[j] + [part]
            if len(cand) > max_parts:
                continue
            if best is None or len(cand) < len(best):
                best = cand
        dp[i] = best
    if dp[n] and len(dp[n]) >= 2:
        parts = dp[n]
        # case: keep the token's capitalisation on part 1; capitalise later
        # parts when their capitalised form is dictionary-known (nouns)
        out = []
        for k, p in enumerate(parts):
            if k == 0 and token[:1].isupper():
                out.append(p.capitalize())
            elif _de_spell() is not None and _de_spell().known([p.capitalize()]) and not _de_spell().known([p]):
                out.append(p.capitalize())
            else:
                out.append(p)
        return out
    return None


def build_protected(words, min_conf: float = 0.85, min_count: int = 2):
    """Tokens recurring with decent confidence are treated as document-specific
    vocabulary (patient names, clinic names) and are never 'corrected' to
    dictionary words."""
    from collections import Counter

    cnt = Counter()
    best = {}
    for w in words:
        t = w.get("text", "")
        if _TOKEN_RE.match(t):
            key = t.lower()
            cnt[key] += 1
            best[key] = max(best.get(key, 0.0), w.get("conf", 1.0))
    return {t for t, c in cnt.items() if c >= min_count and best[t] >= min_conf}


def repair_text_tokens(words, page_no: int, lexicon, low_conf: float = 0.90,
                       use_de_lexicon: bool = True, protected=None):
    """Correct low-confidence tokens.

    Order of evidence: (1) same-document lexicon vote (unambiguous only);
    (2) German dictionary, fold-aware, only when the best candidate is unique
    at its distance and clearly frequent. Tokens in `protected` (recurring
    names) are never dictionary-corrected. Everything unrepaired is kept
    as-is and flagged. Returns correction records; originals are preserved."""
    protected = protected or set()
    corrections = []
    for w in words:
        t = w.get("text", "")
        m = _EDGE_SPLIT_RE.match(t)
        core = m.group(2) if m else ""
        if not core:
            continue
        if w.get("conf", 1.0) >= low_conf:
            # confident chars can still be wrong: flag long tokens unknown
            # to every lexicon (never changed, only reported)
            if len(core) >= 6 and core.lower() not in protected and not _known_word(core, lexicon):
                corrections.append({
                    "page": page_no, "original": t, "corrected": None,
                    "confidence": w.get("conf"), "method": "unknown-token",
                })
            continue
        tl = core.lower()
        if tl in lexicon or tl in protected:
            continue
        tol = 1 if len(tl) <= 6 else 2
        cands = [c for c in lexicon if abs(len(c) - len(tl)) <= tol and _sim(tl, c) >= 1 - tol / max(len(c), 1)]
        fixed = None
        method = None
        if len(cands) == 1:
            fixed, method = cands[0], "lexicon-vote"
        elif use_de_lexicon:
            de = _de_candidates(tl)
            if de:
                best_d = min(d for _, d, _ in de)
                best = [(c, f) for c, d, f in de if d == best_d]
                if len(best) == 1 and best_d <= (0.5 if len(tl) <= 7 else 1 if len(tl) <= 10 else 2):
                    fixed, method = best[0][0], "de-lexicon"
        if fixed is not None:
            if core[:1].isupper():
                fixed = fixed.capitalize()
            if m:
                fixed = m.group(1) + fixed + m.group(3)
            corrections.append({
                "page": page_no, "original": t, "corrected": fixed,
                "confidence": w.get("conf"), "method": method,
            })
            w["orig_text"] = t
            w["text"] = fixed
        else:
            w["low_confidence"] = True
            corrections.append({
                "page": page_no, "original": t, "corrected": None,
                "confidence": w.get("conf"), "method": "low-confidence",
            })
    return corrections
