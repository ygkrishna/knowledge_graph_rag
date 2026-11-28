"""Build the knowledge graph + vector index from extracted PDF content."""
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import networkx as nx
from tqdm import tqdm

import config
import llm
from embeddings import embed_docs
from ontology import (CONCEPT_PROMPT, CONCEPT_SYSTEM, CONCEPT_TYPES, RELATION_TYPES)

ITEM_TYPES = ("Chunk", "Table", "Figure")
REF_RE = re.compile(r"\b(Figure|Table)\s+([A-Z]?\d+-\d+)")
CHAP_REF_RE = re.compile(r"\bChapter\s+(\d+)\b")


# ───────────────────────── caching helper ─────────────────────────
class JsonCache:
    def __init__(self, name):
        self.path = config.CACHE_DIR / f"{name}.json"
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}
        self.lock = threading.Lock()

    def get(self, k):
        return self.data.get(k)

    def set(self, k, v):
        with self.lock:
            self.data[k] = v

    def save(self):
        with self.lock:
            self.path.write_text(json.dumps(self.data, ensure_ascii=False), "utf-8")


def _run_parallel(jobs: dict, fn, workers: int, desc: str, cache: JsonCache):
    """jobs: key -> arg. Runs fn(arg) for keys with no cached result or a cached failure (retried on rebuild)."""
    todo = {k: a for k, a in jobs.items() if cache.get(k) is None or cache.get(k).get("_failed")}
    if not todo:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, a): k for k, a in todo.items()}
        for n, f in enumerate(tqdm(as_completed(futs), total=len(futs), desc=desc), 1):
            k = futs[f]
            try:
                cache.set(k, f.result())
            except Exception as e:  # keep building; record an empty result
                tqdm.write(f"[{desc}] {k} failed: {e}")
                cache.set(k, {"_failed": True})
            if n % 25 == 0:
                cache.save()
    cache.save()


# ───────────────────────── chunking ─────────────────────────
def chunk_pages(pages: list, size: int, overlap: int) -> list:
    words, wp = [], []
    for pno, text in pages:
        for w in text.split():
            words.append(w)
            wp.append(pno)
    out, i = [], 0
    while i < len(words):
        j = min(i + size, len(words))
        out.append((" ".join(words[i:j]), wp[i], wp[j - 1]))
        if j == len(words):
            break
        i = j - overlap
    return out


# ───────────────────────── LLM enrichment ─────────────────────────
def _read_image_jpeg(rel_path: str) -> bytes:
    import fitz
    pix = fitz.Pixmap(str(config.STORE / rel_path))
    if pix.alpha or pix.n > 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    return pix.tobytes("jpeg")  # clips are rendered at 130 dpi, so already a moderate size


def describe_figure(fig) -> dict:
    prompt = (
        "This figure comes from an aviation manual. "
        + (f"Its caption is: '{fig.caption_label}. {fig.caption_title}'. " if fig.caption_label else
           "It has no caption. ")
        + "Describe only what is visible. Return JSON: "
          '{"title": "<short descriptive title, max 12 words>", '
          '"description": "<2-3 factual sentences>"}'
    )
    reply = llm.chat_with_image(prompt, _read_image_jpeg(fig.image_path),
                                system="You describe aviation figures accurately and concisely.", json_mode=True)
    return llm.parse_json(reply)


def describe_table(tab) -> dict:
    prompt = (
        "This table comes from an aviation manual. "
        + (f"Caption: '{tab.caption_label}. {tab.caption_title}'. " if tab.caption_label else
           "It has no caption. ")
        + "Return JSON: "
          '{"title": "<short descriptive title, max 12 words>", '
          '"summary": "<1-2 factual sentences on what the table lists>"}\n\n'
        + tab.markdown[:3000]
    )
    return llm.chat_json(prompt, system="You summarise aviation tables accurately and concisely.")


def extract_concepts(arg: dict) -> dict:
    prompt = CONCEPT_PROMPT.format(ctypes=", ".join(CONCEPT_TYPES), rtypes=", ".join(RELATION_TYPES),
                                   where=arg["where"], text=arg["text"][:3500])
    return llm.chat_json(prompt, CONCEPT_SYSTEM)


def norm_concept(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", name.lower())).strip()


# ───────────────────────── graph assembly ─────────────────────────
def build_graph(ex, workers: int = 4, use_vision: bool = True) -> nx.DiGraph:
    chap = {c.id: c for c in ex.chapters}

    # 1) chunks
    chunks = []  # (node_id, chapter, text, p0, p1)
    for c in ex.chapters:
        for n, (text, p0, p1) in enumerate(chunk_pages(ex.pages[c.id], config.CHUNK_WORDS,
                                                       config.CHUNK_OVERLAP_WORDS)):
            chunks.append((f"chunk:{c.id}:{n:04d}", c, text, p0, p1))

    # 2) figure / table titles + descriptions (LLM). Existing captions are kept as the title.
    fig_cache, tab_cache = JsonCache("figures"), JsonCache("tables")
    if use_vision:
        _run_parallel({f.id: f for f in ex.figures}, describe_figure, workers, "figures", fig_cache)
    _run_parallel({t.id: t for t in ex.tables}, describe_table, workers, "tables", tab_cache)

    G = nx.DiGraph()
    G.add_node("book", type="Book", name=ex.title or "Book")

    for c in ex.chapters:
        nid = f"ch:{c.id}"
        G.add_node(nid, type="Chapter", name=c.display, kind=c.kind, chapter_short=c.short,
                   chapter_id=c.id, chapter_num=c.num, chapter_title=c.title, chapter_label=c.label,
                   page=c.start)
        G.add_edge("book", nid, rel="HAS_CHAPTER")

    def ctx(c):
        return dict(chapter_id=c.id, chapter_num=c.num, chapter_title=c.title, chapter_label=c.label,
                    chapter_short=c.short, chapter_kind=c.kind)

    prev = {}
    for nid, c, text, p0, p1 in chunks:
        G.add_node(nid, type="Chunk", name=f"{c.label} p{p0}", label=f"p. {p0}", title="", text=text,
                   index_text=text, page=p0, page_end=p1, **ctx(c))
        G.add_edge(f"ch:{c.id}", nid, rel="HAS_CHUNK")
        if c.id in prev:
            G.add_edge(prev[c.id], nid, rel="NEXT")
        prev[c.id] = nid

    label_to_node = {}
    for t in ex.tables:
        c = chap[t.chapter_id]
        meta = tab_cache.get(t.id) or {}
        title = t.caption_title or meta.get("title") or "Untitled table"
        label = t.caption_label or f"Table (p. {t.page})"
        summary = meta.get("summary", "")
        nid = f"table:{t.id}"
        G.add_node(nid, type="Table", name=f"{label}: {title}"[:80], label=label, title=title,
                   title_source="caption" if t.caption_title else "llm", summary=summary,
                   text=t.markdown, csv_path=t.csv_path, page=t.page,
                   index_text=f"{label}. {title}. {summary}\n{t.markdown[:1200]}", **ctx(c))
        G.add_edge(f"ch:{c.id}", nid, rel="HAS_TABLE")
        if t.caption_label:
            label_to_node[t.caption_label] = nid

    for f in ex.figures:
        c = chap[f.chapter_id]
        meta = fig_cache.get(f.id) or {}
        title = f.caption_title or meta.get("title") or "Untitled figure"
        label = f.caption_label or f"Figure (p. {f.page})"
        desc = meta.get("description", "")
        nid = f"fig:{f.id}"
        G.add_node(nid, type="Figure", name=f"{label}: {title}"[:80], label=label, title=title,
                   title_source="caption" if f.caption_title else "llm", description=desc,
                   image_path=f.image_path, page=f.page, text=f"{label}: {title}. {desc}",
                   index_text=f"{label}. {title}. {desc}", **ctx(c))
        G.add_edge(f"ch:{c.id}", nid, rel="HAS_FIGURE")
        if f.caption_label:
            label_to_node[f.caption_label] = nid

    # 3) in-text references (chunk -> figure/table/chapter)
    num_to_ch = {c.num: f"ch:{c.id}" for c in ex.chapters if c.kind == "Chapter"}
    for nid, c, text, *_ in chunks:
        for kind, num in set(REF_RE.findall(text)):
            tgt = label_to_node.get(f"{kind} {num}")
            if tgt:
                G.add_edge(nid, tgt, rel="REFERENCES")
        for num in set(CHAP_REF_RE.findall(text)):
            tgt = num_to_ch.get(num)
            if tgt and tgt != f"ch:{c.id}":
                G.add_edge(nid, tgt, rel="REFERENCES")

    # 4) LLM concept extraction for every chunk/table/figure
    con_cache = JsonCache("concepts_v1")
    jobs, keys = {}, {}
    for nid, d in G.nodes(data=True):
        if d["type"] in ITEM_TYPES:
            key = f"{nid}|{hashlib.md5(d['index_text'].encode()).hexdigest()[:8]}"  # cache invalidates if text changes
            keys[nid] = key
            jobs[key] = {"where": f"{d['chapter_label']} ({d['type']})", "text": d["index_text"]}
    _run_parallel(jobs, extract_concepts, workers, "concepts", con_cache)

    for nid in keys:
        res = con_cache.get(keys[nid]) or {}
        local = {}
        for cn in res.get("concepts", []) or []:
            name = norm_concept(str(cn.get("name", "")))
            if len(name) < 3:
                continue
            ctype = cn.get("type") if cn.get("type") in CONCEPT_TYPES else "Concept"
            cid = f"con:{name}"
            if not G.has_node(cid):
                G.add_node(cid, type="Concept", name=name, concept_type=ctype)
            local[name] = cid
            G.add_edge(nid, cid, rel="MENTIONS")
        for r in res.get("relations", []) or []:
            a, b = local.get(norm_concept(str(r.get("source", "")))), local.get(norm_concept(str(r.get("target", ""))))
            rel = r.get("relation") if r.get("relation") in RELATION_TYPES else "RELATED_TO"
            if a and b and a != b and not G.has_edge(a, b):
                G.add_edge(a, b, rel="RELATED_TO", relation=rel)
    return G


# ───────────────────────── persistence ─────────────────────────
def save_graph(G: nx.DiGraph):
    data = nx.node_link_data(G, edges="edges")
    config.GRAPH_PATH.write_text(json.dumps(data, ensure_ascii=False), "utf-8")


def load_graph(path=None) -> nx.DiGraph:
    data = json.loads((path or config.GRAPH_PATH).read_text("utf-8"))
    return nx.node_link_graph(data, edges="edges", directed=True)


# ───────────────────────── vector index (ChromaDB) ─────────────────────────
def index_vectors(G: nx.DiGraph):
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    for name in (config.ITEMS_COLLECTION, config.CONCEPTS_COLLECTION):
        try:
            client.delete_collection(name)
        except Exception:
            pass
    items = client.create_collection(config.ITEMS_COLLECTION, metadata={"hnsw:space": "cosine"})
    concepts = client.create_collection(config.CONCEPTS_COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for nid, d in G.nodes(data=True):
        if d["type"] in ITEM_TYPES:
            ids.append(nid)
            docs.append(d["index_text"])
            metas.append({"type": d["type"], "chapter_id": d["chapter_id"], "chapter_num": str(d["chapter_num"]),
                          "chapter_title": d["chapter_title"], "page": int(d["page"])})
    for i in range(0, len(ids), 256):
        items.add(ids=ids[i:i + 256], documents=docs[i:i + 256], metadatas=metas[i:i + 256],
                  embeddings=embed_docs(docs[i:i + 256]))

    cids = [n for n, d in G.nodes(data=True) if d["type"] == "Concept"]
    names = [G.nodes[n]["name"] for n in cids]
    for i in range(0, len(cids), 256):
        concepts.add(ids=cids[i:i + 256], documents=names[i:i + 256],
                     metadatas=[{"concept_type": G.nodes[n]["concept_type"]} for n in cids[i:i + 256]],
                     embeddings=embed_docs(names[i:i + 256]))
    return len(ids), len(cids)


# ───────────────────────── Neo4j-importable export ─────────────────────────
def _q(v) -> str:
    return json.dumps(v, ensure_ascii=True)  # valid Cypher literal (\n, \", \uXXXX escapes)


def export_cypher(G: nx.DiGraph, path=config.CYPHER_PATH):
    """One statement per line. Every node has label :Node (unique id) + its type + a chapter label."""
    lines = ["CREATE CONSTRAINT node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.id IS UNIQUE;"]
    keep = ("name", "label", "title", "title_source", "summary", "description", "chapter_num",
            "chapter_title", "page", "concept_type", "image_path", "csv_path")
    for nid, d in G.nodes(data=True):
        labels = ["Node", d["type"]]
        if d.get("chapter_label") and d["type"] != "Book":
            labels.append(d["chapter_label"])
        if d["type"] == "Concept":
            labels.append(d["concept_type"])
        props = {"id": nid}
        props.update({k: d[k] for k in keep if d.get(k) not in (None, "")})
        if d.get("text"):
            props["text"] = d["text"][:3000]
        body = ", ".join(f"{k}: {_q(v)}" for k, v in props.items())
        lines.append(f"CREATE (:{':'.join(labels)} {{{body}}});")
    for a, b, d in G.edges(data=True):
        extra = f" {{relation: {_q(d['relation'])}}}" if d.get("relation") else ""
        lines.append(f"MATCH (a:Node {{id: {_q(a)}}}), (b:Node {{id: {_q(b)}}}) "
                     f"CREATE (a)-[:{d['rel']}{extra}]->(b);")
    path.write_text("\n".join(lines), "utf-8")
    return path
