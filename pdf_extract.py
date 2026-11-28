"""PDF extraction with automatic structure detection.

The graph label unit ("chapter" or "section") is chosen from the document itself:
  1. outline   - the PDF bookmarks (level 1, or level 2 if level 1 has fewer than 2 usable entries)
  2. headings  - bold / larger lines found by font analysis (for PDFs without bookmarks)
  3. single    - the whole document as one unit (number from page labels like "9-1", title from file name)
Tables and figures are assigned to the unit active at their position on the page.
"""
import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

import config

CAPTION_RE = re.compile(r"^\s*(Figure|Table)\s+([A-Z]?\d+-\d+|[A-Z]-\d+)\s*[.:]\s*(.*)", re.S)
CHAPTER_RE = re.compile(r"^(Chapter|Appendix)\s+([0-9A-Z]+)\s*[-\u2013\u2014:]\s*(.+)$", re.I)
PAGE_NO_RE = re.compile(r"^\s*(\d+|[A-Z]?-?\d+-\d+|[ivxlc]+)\s*$", re.I)

MIN_SECTIONS_PREFERRED = 4   # heading level choice: largest style class with at least this many headings
MAX_RUNNING_HEADER_SHARE = 0.3


@dataclass
class Chapter:
    id: str
    num: str        # "4", "A", "-" when the unit has no number
    title: str
    label: str      # Neo4j-safe label, e.g. Ch4_Approaches or S2_Aircraft_Documents
    short: str      # citation tag, e.g. Ch4, S2, Glossary
    kind: str       # "Chapter" | "Appendix" | "Section"
    display: str    # e.g. "Chapter 4 - Approaches"
    start: int = 1
    end: int = 1


@dataclass
class TableItem:
    id: str
    chapter_id: str
    page: int
    caption_label: str
    caption_title: str
    markdown: str
    csv_path: str = ""


@dataclass
class FigureItem:
    id: str
    chapter_id: str
    page: int
    caption_label: str
    caption_title: str
    image_path: str  # relative to STORE


@dataclass
class Extracted:
    title: str = ""
    strategy: str = ""
    chapters: list = field(default_factory=list)
    pages: dict = field(default_factory=dict)    # chapter_id -> [(page, text)]
    tables: list = field(default_factory=list)
    figures: list = field(default_factory=list)


# ───────────────────────── helpers ─────────────────────────
def book_title(path: str) -> str:
    stem = re.sub(r"_?\d+_pages?$", "", Path(path).stem, flags=re.I)
    return re.sub(r"[_\-]+", " ", stem).strip().title()


def _slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")[:n].strip("_")
    return s if s and s[0].isalpha() else f"S_{s}"


def _unit(kind, num, title, label, short, start=1, end=1, cid=None) -> Chapter:
    display = f"{kind} {num} - {title}" if num != "-" else title
    return Chapter(cid or f"{kind[:3].lower()}{num}", num, title, label, short, kind, display, start, end)


# ───────────────────────── structure detection ─────────────────────────
def _from_outline(doc):
    toc = doc.get_toc()
    for level in (1, 2):
        entries = [(t, p) for lvl, t, p in toc if lvl == level and t.strip().lower() not in config.SKIP_SECTIONS]
        if len(entries) >= 2:
            break
    else:
        return None
    units, bounds, seq = [], [], 0
    for i, (title, page) in enumerate(entries):
        title = title.strip()
        end = max(page, (entries[i + 1][1] - 1) if i + 1 < len(entries) else doc.page_count)
        m = CHAPTER_RE.match(title)
        if m:
            kind, num, name = m.group(1).title(), m.group(2).upper(), m.group(3).strip()
            prefix = "Ch" if kind == "Chapter" else "App"
            u = _unit(kind, num, name, f"{prefix}{num}_{_slug(name)}", f"{prefix}{num}", page, end,
                      cid=f"ch{num}" if kind == "Chapter" else f"app{num}")
        else:
            seq += 1
            u = _unit("Section", "-", title, _slug(title), title[:24], page, end, cid=f"s{seq}_{_slug(title, 12).lower()}")
        units.append(u)
        bounds.append((page, 0.0, u.id))
    return "outline", units, bounds


def _style_lines(doc):
    """All text lines with page, y, text, font size, bold flag."""
    lines, sizes = [], Counter()
    for pno, page in enumerate(doc, 1):
        for bi, b in enumerate(page.get_text("dict")["blocks"]):
            if b["type"] != 0:
                continue
            for li, ln in enumerate(b["lines"]):
                spans = ln["spans"]
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                s0 = max(spans, key=lambda s: len(s["text"]))
                font = s0["font"].lower()
                bold = bool(s0["flags"] & 16) or any(k in font for k in ("bold", "black", "heavy"))
                size = round(s0["size"] * 2) / 2
                sizes[size] += len(text)
                lines.append({"page": pno, "y": ln["bbox"][1], "text": text, "size": size, "bold": bold,
                              "bi": bi, "li": li})
    return lines, (sizes.most_common(1)[0][0] if sizes else 10.0)


def _is_heading_text(t: str) -> bool:
    letters = sum(c.isalpha() for c in t)
    if not (3 <= len(t) <= 90) or letters < 3 or letters / len(t.replace(" ", "")) < 0.7:
        return False
    if CAPTION_RE.match(t) or re.match(r"^(Figure|Table)\s", t, re.I) or PAGE_NO_RE.match(t):
        return False
    return not t.endswith((".", ",", ";"))


def _from_headings(doc):
    lines, body = _style_lines(doc)
    cands = [l for l in lines
             if _is_heading_text(l["text"]) and body * 0.99 <= l["size"] <= body * 2.6
             and (l["bold"] or l["size"] >= body * 1.1)]
    # merge consecutive heading lines of one block with the same style
    heads = []
    for l in cands:
        p = heads[-1] if heads else None
        if p and p["page"] == l["page"] and p["bi"] == l["bi"] and l["li"] == p["li"] + 1 \
                and (p["size"], p["bold"]) == (l["size"], l["bold"]):
            p["text"] += " " + l["text"]
            p["li"] = l["li"]
        else:
            heads.append(dict(l))
    # drop running headers (same title on many pages)
    n_pages = doc.page_count
    pages_per_title = Counter()
    for t in {(h["text"], h["page"]) for h in heads}:
        pages_per_title[t[0]] += 1
    if n_pages >= 6:
        heads = [h for h in heads if pages_per_title[h["text"]] / n_pages <= MAX_RUNNING_HEADER_SHARE]
    classes = Counter((h["size"], h["bold"]) for h in heads)
    pages_of = {c: {h["page"] for h in heads if (h["size"], h["bold"]) == c} for c in classes}
    ranked = sorted(classes, key=lambda c: (-c[0], not c[1]))
    # a heading style must recur (>=2 headings) on >=2 pages; text inside one figure/form is not a heading
    usable = [c for c in ranked if classes[c] >= 2 and len(pages_of[c]) >= 2]
    # take styles from the largest down until there are enough units for the document length
    target = max(MIN_SECTIONS_PREFERRED, min(n_pages // 3, 12))
    keep, total = [], 0
    for c in usable:
        keep.append(c)
        total += classes[c]
        if total >= target:
            break
    if not keep:
        return None
    keep = set(keep)
    picked = sorted((h for h in heads if (h["size"], h["bold"]) in keep), key=lambda h: (h["page"], h["y"]))
    if len(picked) < 2:
        return None
    units, bounds = [], []
    for k, h in enumerate(picked, 1):
        title = re.sub(r"\s+", " ", h["text"])
        u = _unit("Section", str(k), title, f"S{k}_{_slug(title)}", f"S{k}", h["page"], h["page"], cid=f"s{k}")
        if units:
            units[-1].end = h["page"]
        units.append(u)
        bounds.append((h["page"], h["y"] - 1.0, u.id))
    units[-1].end = doc.page_count
    return "headings", units, bounds


def _single(doc):
    labels = Counter(m.group(1) for p in doc
                     for m in (re.match(r"^\s*(\d+)-\d+\s*$", ln) for ln in p.get_text("text").splitlines()) if m)
    num = labels.most_common(1)[0][0] if labels else "1"
    title = book_title(doc.name)
    u = _unit("Chapter", num, title, f"Ch{num}_{_slug(title)}", f"Ch{num}", 1, doc.page_count, cid=f"ch{num}")
    return "single", [u], [(1, 0.0, u.id)]


def detect_structure(doc):
    return _from_outline(doc) or _from_headings(doc) or _single(doc)


def make_locator(units, bounds):
    by_id = {u.id: u for u in units}
    bounds = sorted(bounds)

    def at(page: int, y: float) -> Chapter:
        cur = bounds[0][2]
        for bp, by, cid in bounds:
            if (bp, by) <= (page, y):
                cur = cid
            else:
                break
        return by_id[cur]
    return at


# ───────────────────────── page content ─────────────────────────
def clean_page_text(text: str) -> str:
    lines = [ln.rstrip() for ln in text.splitlines() if not PAGE_NO_RE.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"-\n(?=[a-z])", "", text)        # de-hyphenate line wraps
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _captions(page) -> list:
    caps = []
    for x0, y0, x1, y1, txt, *_ in page.get_text("blocks"):
        m = CAPTION_RE.match(txt.strip())
        if m:
            title = re.sub(r"\s+", " ", m.group(3)).strip()
            caps.append({"kind": m.group(1), "label": f"{m.group(1)} {m.group(2)}",
                         "title": title, "bbox": fitz.Rect(x0, y0, x1, y1)})
    return caps


def _nearest_caption(caps, kind, bbox, used, max_gap=90):
    best, best_d = None, None
    for c in caps:
        if c["kind"] != kind or c["label"] in used:
            continue
        r = c["bbox"]
        d = r.y0 - bbox.y1 if r.y0 >= bbox.y1 - 5 else (bbox.y0 - r.y1 if r.y1 <= bbox.y0 + 5 else None)
        if d is None or d > max_gap:
            continue
        if best_d is None or d < best_d:
            best, best_d = c, d
    return best


def _to_markdown(rows) -> str:
    rows = [[re.sub(r"\s+", " ", (c or "")).strip() for c in r] for r in rows]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _extract_tables(page, pno, chap_at, caps, seq_start):
    items, used = [], set()
    try:
        found = page.find_tables().tables
    except Exception:
        return items
    for t in found:
        rows = t.extract()
        if not rows or len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        cells = [c for r in rows for c in r]
        if sum(1 for c in cells if c and c.strip()) / max(1, len(cells)) < 0.4:
            continue
        cap = _nearest_caption(caps, "Table", fitz.Rect(t.bbox), used)
        if cap:
            used.add(cap["label"])
        tid = f"table_p{pno}_{seq_start + len(items)}"
        csv_path = config.TABLES_DIR / f"{tid}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([[(c or "").replace("\n", " ") for c in r] for r in rows])
        items.append(TableItem(tid, chap_at(pno, t.bbox[1]).id, pno, cap["label"] if cap else "",
                               cap["title"] if cap else "", _to_markdown(rows),
                               str(csv_path.relative_to(config.STORE))))
    return items


def _save_clip(page, clip, name) -> str:
    pix = page.get_pixmap(clip=clip, dpi=130)
    path = config.IMAGES_DIR / f"{name}.png"
    pix.save(str(path))
    return str(path.relative_to(config.STORE))


def _extract_figures(page, pno, chap_at, caps, seq_start):
    items, used, rects = [], set(), []
    pr = page.rect
    # 1) raster images
    for info in page.get_image_info(xrefs=True):
        r = fitz.Rect(info["bbox"]) & pr
        if r.is_empty or r.width < 80 or r.height < 60:
            continue
        rects.append(r)
    # 2) vector drawings placed right above a "Figure x-y." caption that has no raster image
    for cap in caps:
        if cap["kind"] != "Figure":
            continue
        if any(abs(r.y1 - cap["bbox"].y0) < 120 and r.y1 <= cap["bbox"].y0 + 5 for r in rects):
            continue
        near = [fitz.Rect(d["rect"]) for d in page.get_drawings()
                if fitz.Rect(d["rect"]).y1 <= cap["bbox"].y0 + 5
                and fitz.Rect(d["rect"]).y0 >= cap["bbox"].y0 - 450
                and fitz.Rect(d["rect"]).width < pr.width * 0.98]
        if len(near) >= 5:
            u = fitz.Rect(near[0])
            for n in near[1:]:
                u.include_rect(n)
            if u.height > 60 and u.width > 80:
                rects.append(u & pr)
    merged = []
    for r in sorted(rects, key=lambda x: (x.y0, x.x0)):
        for m in merged:
            if r.intersects(m):
                m.include_rect(r)
                break
        else:
            merged.append(fitz.Rect(r))
    for r in merged:
        cap = _nearest_caption(caps, "Figure", r, used, max_gap=120)
        if cap:
            used.add(cap["label"])
        fid = f"fig_p{pno}_{seq_start + len(items)}"
        clip = fitz.Rect(r)
        if cap:
            clip.include_rect(cap["bbox"])
        clip = fitz.Rect(clip.x0 - 4, clip.y0 - 4, clip.x1 + 4, clip.y1 + 4) & pr
        items.append(FigureItem(fid, chap_at(pno, r.y0).id, pno, cap["label"] if cap else "",
                                cap["title"] if cap else "", _save_clip(page, clip, fid)))
    return items


def extract_pdf(pdf_path: str, limit_pages: int | None = None, progress=None) -> Extracted:
    doc = fitz.open(pdf_path)
    strategy, units, bounds = detect_structure(doc)
    chap_at = make_locator(units, bounds)
    ex = Extracted(title=book_title(pdf_path), strategy=strategy, chapters=units)
    for u in units:
        ex.pages[u.id] = []
    last = min(doc.page_count, limit_pages) if limit_pages else doc.page_count
    first = min(u.start for u in units) if strategy == "outline" else 1
    for pno in range(first, last + 1):
        page = doc[pno - 1]
        per_unit = {}
        for x0, y0, x1, y1, txt, _bn, btype in page.get_text("blocks", sort=True):
            if btype == 0 and txt.strip():
                per_unit.setdefault(chap_at(pno, y0).id, []).append(txt)
        for cid, parts in per_unit.items():
            text = clean_page_text("\n".join(parts))
            if text:
                ex.pages[cid].append((pno, text))
        caps = _captions(page)
        ex.tables += _extract_tables(page, pno, chap_at, caps, 0)
        ex.figures += _extract_figures(page, pno, chap_at, caps, 0)
        if progress:
            progress(pno, last)
    ex.chapters = [u for u in units if ex.pages[u.id]]
    return ex
