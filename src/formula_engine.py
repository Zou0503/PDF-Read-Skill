#!/usr/bin/env python3
"""
formula_engine.py — math-aware text reconstruction for scientific PDFs (v4).

Design: region-based two-pass reconstruction.
  1. Chars of dominant size form base rows (clustered by vertical centre);
     smaller chars are scripts and are assigned to the *nearest* base row
     (script rows of adjacent text lines can align vertically, so a script
     must not be captured by whichever line happens to reconstruct first).
  2. Within a row, scripts anchor to the nearest base char to their left as
     _{sub} (centre below base centre) or ^{sup}; second-order scripts
     attach recursively; a diagonal script fraction ('1' sup, '/', 'a' sub
     at increasing x) is merged into ^{1/a}.
  3. Horizontal fraction bars (page.lines / thin rects) pair the base row
     directly above (numerator) and below (denominator); the pair is
     emitted inline as (num)/(den) at the bar's x position in the owner row.

Also: inter-word spaces repaired from x-gaps (TeX interword glue shrinks to
~2.2pt at 10pt while kerns stay below 1.5pt), Greek/symbol audit, and the
formula-number ledger (right-margin labels vs inline references).
"""
from __future__ import annotations

import re
from statistics import median

MATH_FONT_RE = re.compile(
    r"CMMI|CMSY|CMEX|CMBSY|MSBM|MSAM|EUFM|EUSM|Math|Symbol", re.I
)
GREEK_RE = re.compile(r"[α-ωΑ-Ω]")

_SIZE_RATIO = 0.85
_SPACE_GAP = 1.9      # pt; TeX glue floor ~2.2pt at 10pt
_ROW_Y_TOL = 3.0      # pt; base-row clustering


def is_math_font(fontname: str) -> bool:
    return bool(MATH_FONT_RE.search(fontname or ""))


def _cy(c):
    return (c["top"] + c["bottom"]) / 2


def _render_char(c, ann):
    """Char text plus its own script slots (recursive for 2nd-order scripts)."""
    out = [c["text"]]
    a = ann.get(id(c))
    if a:
        if a.get("sup"):
            out.append("^{" + "".join(_render_char(s, ann) for s in a["sup"]) + "}")
        if a.get("sub"):
            out.append("_{" + "".join(_render_char(s, ann) for s in a["sub"]) + "}")
    return "".join(out)


def _attach_scripts(base_chars, script_chars):
    """Anchor script chars to base chars; returns ann map id -> slots.
    Anchors must be scanned in x order (left[-1] = rightmost candidate), so
    the base list is sorted here — row char lists arrive in (cy, x0) order
    which is not x-sorted within a line."""
    ann = {}
    tiers = {}
    for s in script_chars:
        tiers.setdefault(round(s["size"], 1), []).append(s)
    prev_anchors = sorted(base_chars, key=lambda c: c["x0"])
    for ts in sorted(tiers, reverse=True):
        tier = sorted(tiers[ts], key=lambda c: c["x0"])
        for s in tier:
            scx = (s["x0"] + s["x1"]) / 2
            left = [a for a in prev_anchors if a["x0"] <= scx + 0.3 * s["size"]]
            anchor = left[-1] if left else (
                min(prev_anchors, key=lambda a: abs((a["x0"] + a["x1"]) / 2 - scx))
                if prev_anchors else None
            )
            if anchor is None:
                continue
            slot = "sub" if _cy(s) > _cy(anchor) + 0.05 * anchor["size"] else "sup"
            ann.setdefault(id(anchor), {}).setdefault(slot, []).append(s)
        prev_anchors = sorted(prev_anchors + tier, key=lambda c: c["x0"])
    # diagonal script fraction: sup group containing '/' absorbs the sub
    # chars that follow the slash in x order -> ^{1/a} instead of ^{1/}_{a}
    for a in ann.values():
        sup, sub = a.get("sup"), a.get("sub")
        if sup and sub and any(s["text"] == "/" for s in sup):
            slash_x = min(s["x0"] for s in sup if s["text"] == "/")
            moved = [s for s in sub if s["x0"] > slash_x]
            if moved:
                a["sup"] = sorted(sup + moved, key=lambda c: c["x0"])
                a["sub"] = [s for s in sub if s["x0"] <= slash_x]
                if not a["sub"]:
                    a.pop("sub")
    return ann


def _render_row(base_chars, script_chars, dom, inserts=None):
    """Render one base row; inserts = sorted [(x, text)] spliced before the
    first base char whose x0 passes x (fraction tokens at their bars' x)."""
    ann = _attach_scripts(base_chars, script_chars)
    inserts = inserts or []
    out = []
    prev = None
    k = 0
    for c in sorted(base_chars, key=lambda c: (c["x0"], c["top"])):
        while k < len(inserts) and c["x0"] > inserts[k][0]:
            out.append(" " + inserts[k][1] + " ")
            k += 1
        gap = None if prev is None else c["x0"] - prev["x1"]
        if gap is not None and gap > max(_SPACE_GAP, 0.19 * dom):
            out.append(" ")
        out.append(_render_char(c, ann))
        prev = c
    while k < len(inserts):
        out.append(" " + inserts[k][1])
        k += 1
    return "".join(out)


def reconstruct_region(chars, rules=None):
    """Reconstruct a region (block) of chars into row texts, cy-ordered.

    rules: iterable of (x0, y, x1) horizontal fraction bars in the region."""
    if not chars:
        return []
    dom = median([c["size"] for c in chars]) or 9.0
    base = [c for c in chars if c["size"] >= _SIZE_RATIO * dom]
    scripts = [c for c in chars if c["size"] < _SIZE_RATIO * dom]

    rows = []
    for c in sorted(base, key=lambda c: (_cy(c), c["x0"])):
        cy = _cy(c)
        if rows and abs(cy - rows[-1]["cy"]) <= _ROW_Y_TOL:
            rows[-1]["chars"].append(c)
            rows[-1]["cy"] = median([_cy(x) for x in rows[-1]["chars"]])
        else:
            rows.append({"cy": cy, "chars": [c]})
    for r in rows:
        r["x0"] = min(c["x0"] for c in r["chars"])
        r["x1"] = max(c["x1"] for c in r["chars"])
        r["h"] = max((c["bottom"] - c["top"]) for c in r["chars"]) or dom
        r["scripts"] = []
    for s in scripts:
        best = min(rows, key=lambda r: abs(_cy(s) - r["cy"])) if rows else None
        if best is not None and abs(_cy(s) - best["cy"]) <= 1.1 * best["h"]:
            best["scripts"].append(s)

    # fraction bars: numerator/denominator are the char SEGMENTS directly
    # above/below the bar within its x-range (several bars may share one
    # visual row, e.g. 'logR/R ≤ δ ≤ 2logR/R'); consumed chars leave their rows
    consumed_chars = set()
    inserts = {}  # owner row idx -> list of (x_center, "(num)/(den)")
    for (rx0, ry, rx1) in sorted(rules or [], key=lambda r: (r[1], r[0])):
        rcx = (rx0 + rx1) / 2

        def segment(above: bool):
            seg_b, seg_s = [], []
            for r in rows:
                vdist = (ry - r["cy"]) if above else (r["cy"] - ry)
                if not (2 < vdist <= 1.3 * r["h"]):
                    continue
                for c in r["chars"]:
                    if id(c) not in consumed_chars and c["x1"] >= rx0 - 2 and c["x0"] <= rx1 + 2:
                        seg_b.append(c)
                for s in r["scripts"]:
                    if id(s) not in consumed_chars and s["x1"] >= rx0 - 2 and s["x0"] <= rx1 + 2:
                        seg_s.append(s)
            return seg_b, seg_s

        num_b, num_s = segment(True)
        den_b, den_s = segment(False)
        if not num_b or not den_b:
            continue
        # owner = the row on the bar's math axis: fraction bars sit on the
        # base line's axis, so the vertically closest row wins regardless
        # of x-extent (a leading fraction's bar lies left of the row's
        # first base char); rows whose chars are consumed are ineligible
        owners = [i for i, r in enumerate(rows)
                  if r["chars"] and abs(r["cy"] - ry) <= 1.3 * r["h"]]
        if not owners:
            continue
        oi = min(owners, key=lambda i: abs(rows[i]["cy"] - ry))
        num = _render_row(num_b, num_s, dom)
        den = _render_row(den_b, den_s, dom)
        if not num.strip() or not den.strip():
            continue
        for c in num_b + den_b + num_s + den_s:
            consumed_chars.add(id(c))
        for r in rows:
            r["chars"] = [c for c in r["chars"] if id(c) not in consumed_chars]
            r["scripts"] = [s for s in r["scripts"] if id(s) not in consumed_chars]
        inserts.setdefault(oi, []).append((rcx, f"({num.strip()})/({den.strip()})"))

    texts = []
    for i, r in enumerate(rows):
        ins = sorted(inserts.get(i, []))
        if not r["chars"] and not r["scripts"] and not ins:
            continue
        row_text = _render_row(r["chars"], r["scripts"], dom, inserts=ins)
        if row_text.strip():
            texts.append(re.sub(r"\s+", " ", row_text).strip())
    return texts


def fraction_rules(page, bbox, pad: float = 3.0):
    """Horizontal bars inside bbox from page.lines and thin rects."""
    x0, top, x1, bottom = bbox
    out = []
    for ln in getattr(page, "lines", []):
        if abs(ln["top"] - ln["bottom"]) < 1.0 and 6 <= ln["x1"] - ln["x0"] <= 90:
            if x0 - pad <= ln["x0"] and ln["x1"] <= x1 + pad and top - pad <= ln["top"] <= bottom + pad:
                out.append((ln["x0"], (ln["top"] + ln["bottom"]) / 2, ln["x1"]))
    for r in getattr(page, "rects", []):
        if r["bottom"] - r["top"] <= 2.0 and 6 <= r["x1"] - r["x0"] <= 90:
            if x0 - pad <= r["x0"] and r["x1"] <= x1 + pad and top - pad <= r["top"] <= bottom + pad:
                out.append((r["x0"], (r["top"] + r["bottom"]) / 2, r["x1"]))
    return out


def block_math_ratio_chars(chars) -> float:
    if not chars:
        return 0.0
    return sum(1 for c in chars if is_math_font(c["fontname"])) / len(chars)


def chars_in_bbox(page, bbox, y_pad: float = 0.0, x_pad: float = 2.0):
    x0, top, x1, bottom = bbox
    return [
        c for c in page.chars
        if c["x0"] >= x0 - x_pad and c["x1"] <= x1 + x_pad
        and c["top"] >= top - y_pad and c["bottom"] <= bottom + y_pad
    ]


# --------------------------------------------------------------------------- #
# formula numbers
# --------------------------------------------------------------------------- #

_NUM_WORD_RE = re.compile(r"^\((\d+(?:\.\d+)?)\)$")


def defined_numbers(pages, width_frac: float = 0.70, edge: float = 30.0):
    """Display-equation labels: standalone (N.M)/(N) tokens at a margin —
    right third of the page (zeros-paper style), OR within `edge` points of
    a column band edge (Nature puts them at the LEFT margin in methods).
    A label's line must be sparse or math-heavy; a (N) inside a prose line
    is an inline reference, not a definition.
    Returns {number: {"page": n, "top": y}}."""
    defined = {}
    for lp in pages:
        page = lp["page"]
        if not hasattr(page, "extract_words"):
            continue
        w_limit = float(page.width) * width_frac
        cols = lp.get("cols") or []
        words = page.extract_words(extra_attrs=["fontname"]) if page.chars else page.extract_words()
        lines = {}
        for w in words:
            lines.setdefault(round(w["top"] / 3.0), []).append(w)
        candidates = []  # (word, number, is_left_edge, gap_ok)
        for w in words:
            m = _NUM_WORD_RE.match(w["text"].strip())
            if not m:
                continue
            band = next((bnd for bnd in cols if bnd[0] - 5 <= w["x0"] <= bnd[1] + 5), None)
            at_right = w["x0"] >= w_limit
            at_left = (band and w["x0"] <= band[0] + 5) or (
                not cols and w["x0"] <= float(page.width) * 0.12
            )
            at_right_edge = band and w["x0"] >= band[1] - edge
            if not (at_right or at_left or at_right_edge):
                continue
            others = [o for o in lines.get(round(w["top"] / 3.0), [])
                      if o is not w and abs(o["top"] - w["top"]) <= 2.5]
            # label vs inline reference: labels are separated from the math
            # by >=1em (>=4.5pt); in-text references by a normal word space
            gap_ok = False
            if others:
                right_n = [o for o in others if o["x0"] >= w["x1"]]
                left_n = [o for o in others if o["x1"] <= w["x0"]]
                gaps = []
                if right_n:
                    gaps.append(min(o["x0"] - w["x1"] for o in right_n))
                if left_n:
                    gaps.append(min(w["x0"] - o["x1"] for o in left_n))
                gap_ok = bool(gaps) and min(gaps) >= 4.5
            else:
                gap_ok = True  # label alone on its line
            candidates.append((w, m.group(1), bool(at_left), gap_ok))
        # hang-indent pattern (Nature metrics: '(1) The error…' run-in):
        # left-edge candidates with a small gap are labels only when >=2 of
        # them share the same x0 — a lone one is a wrapped inline reference
        from collections import Counter
        left_xs = Counter(round(w["x0"]) for w, _, is_left, g in candidates if is_left and not g)
        for w, num, is_left, gap_ok in candidates:
            if gap_ok or (is_left and left_xs[round(w["x0"])] >= 2):
                defined.setdefault(num, {"page": lp["no"], "top": round(w["top"], 1)})
    return defined


_REF_RE = re.compile(r"\((\d+\.\d+)\)")


def reference_occurrences(blocks, ref_start_idx=None, defined=None):
    """Inline dotted-number references in block texts.
    External when inside the bibliography, or followed (within 70 chars) by
    an external anchor: 'of [N]', 'in [N]', 'of the preprint'.
    A match that is the trailing token of a block at a page where the same
    number is defined IS the equation's label (display equations can sort
    after the References heading in reading order), not a reference.
    Returns [{"number": n, "page": p, "external": bool}]."""
    refs = []
    for i, b in enumerate(blocks):
        in_bibliography = ref_start_idx is not None and i >= ref_start_idx
        tail = b["text"].rstrip()
        for m in _REF_RE.finditer(b["text"]):
            if defined and m.group(1) in defined and tail.endswith(m.group(0)):
                dpg = defined[m.group(1)]["page"]
                if dpg == b["page"]:
                    continue  # this is the definition label, not a reference
            after = b["text"][m.end(): m.end() + 70]
            external = in_bibliography or bool(
                re.search(r"of\s*\[\d+\]|in\s*\[\d+\]|of the preprint|preprint by", after, re.I)
            )
            refs.append({"number": m.group(1), "page": b["page"], "external": external})
    return refs


def build_formula_ledger(pages, blocks, ref_start_idx=None):
    """Match display-equation labels against inline references."""
    defined = defined_numbers(pages)
    refs = reference_occurrences(blocks, ref_start_idx, defined)
    internal = [r for r in refs if not r["external"]]
    refd = {}
    for r in internal:
        refd.setdefault(r["number"], []).append(r["page"])
    return {
        "defined": {k: v for k, v in sorted(defined.items(), key=lambda kv: [int(x) for x in kv[0].split(".")])},
        "references": refs,
        "resolved": {n: ps for n, ps in refd.items() if n in defined},
        "undefined_references": sorted(n for n in refd if n not in defined),
        "unreferenced_formulas": sorted(n for n in defined if n not in refd),
        "external_references": sorted({r["number"] for r in refs if r["external"]}),
    }

# --------------------------------------------------------------------------- #
# audits
# --------------------------------------------------------------------------- #

def greek_inventory(pages):
    """Greek codepoints present in the char layer: {char: count}."""
    inv = {}
    for lp in pages:
        for c in lp["page"].chars:
            for ch in c["text"]:
                if GREEK_RE.match(ch):
                    inv[ch] = inv.get(ch, 0) + 1
    return inv


def math_audit(pages, doc_text: str):
    """Verify symbol preservation end-to-end."""
    inv = greek_inventory(pages)
    missing = {g: n for g, n in inv.items() if g not in doc_text}
    cid = 0
    for lp in pages:
        for c in lp["page"].chars:
            if "(cid:" in c["text"] or "�" in c["text"]:
                cid += 1
    return {
        "greek_in_chars": inv,
        "greek_missing_in_output": missing,
        "greek_preserved": not missing,
        "cid_glyphs": cid,
        "scripts_annotated": doc_text.count("_{") + doc_text.count("^{"),
        "fractions_rendered": len(re.findall(r"\([^()]*\)/\([^()]*\)", doc_text)),
    }
