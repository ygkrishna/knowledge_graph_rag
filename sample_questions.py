"""Generate multi-chapter sample questions for an index, grounded in its own graph.

Picks the concepts that link the most chapters/sections, shows the LLM a short excerpt from each
linked unit, and asks for questions that need several units to answer.
Saved to <store>/sample_questions.json.
"""
import json
from pathlib import Path

import networkx as nx

import llm
from graph_builder import ITEM_TYPES, load_graph

FILE = "sample_questions.json"

PROMPT = """You write test questions for comparing GraphRAG with traditional RAG on the document "{book}".
Each question must need information from at least two different chapters/sections listed below,
and must be answerable only from the excerpts given. Do not use outside knowledge.
Write {n} varied questions (relationships, comparisons, how topics connect). Keep each under 30 words.
Do not mention chapter or section numbers in the question text.

Return JSON: {{"questions": [{{"question": "...", "units": ["<unit tag>", "..."]}}]}}

{material}
"""


def _cross_unit_concepts(G: nx.DiGraph, top: int = 8):
    rows = []
    for c, d in G.nodes(data=True):
        if d["type"] != "Concept":
            continue
        units = {}
        for item in G.predecessors(c):
            di = G.nodes[item]
            if di["type"] in ITEM_TYPES:
                units.setdefault(di["chapter_id"], item)
        if len(units) >= 2:
            rows.append((len(units), G.in_degree(c), c, units))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    return rows[:top]


def _fallback(G, concepts, n):
    out = []
    for _, _, c, units in concepts[:n]:
        titles = [G.nodes[f"ch:{u}"]["chapter_title"] for u in list(units)[:3]]
        out.append({"question": f"How is {G.nodes[c]['name']} addressed across {', '.join(titles)}?",
                    "units": [G.nodes[f"ch:{u}"].get("chapter_short", u) for u in units]})
    return out


def generate(store_dir: Path, n: int = 4) -> list:
    G = load_graph(Path(store_dir) / "graph.json")
    book = next((d["name"] for _, d in G.nodes(data=True) if d["type"] == "Book"), "the document")
    concepts = _cross_unit_concepts(G)
    if not concepts:
        return []
    blocks = []
    for _, _, c, units in concepts:
        lines = [f"Concept: {G.nodes[c]['name']}"]
        for uid, item in list(units.items())[:3]:
            ch = G.nodes[f"ch:{uid}"]
            lines.append(f"  [{ch.get('chapter_short', uid)} - {ch['chapter_title']}] "
                         f"{G.nodes[item]['index_text'][:350]}")
        blocks.append("\n".join(lines))
    try:
        res = llm.chat_json(PROMPT.format(book=book, n=n, material="\n\n".join(blocks)))
        qs = [q for q in res.get("questions", []) if isinstance(q, dict) and q.get("question")][:n]
    except Exception:
        qs = []
    qs = qs or _fallback(G, concepts, n)
    (Path(store_dir) / FILE).write_text(json.dumps(qs, ensure_ascii=False, indent=2), "utf-8")
    return qs


def load(store_dir: Path, create: bool = True) -> list:
    path = Path(store_dir) / FILE
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    return generate(store_dir) if create else []
