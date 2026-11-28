"""Two retrievers over the SAME indexed items:

  TraditionalRAG - dense (Chroma) + BM25 -> RRF -> rerank. Ignores relationships.
  GraphRAG       - the same seed retrieval, then expands through the ontology
                   (shared Concept nodes, RELATED_TO, REFERENCES) to reach items in
                   every associated chapter, reranks, and guarantees chapter coverage.
"""
import math
import re
from collections import defaultdict

import chromadb

import config
import llm
from embeddings import embed_query
from graph_builder import ITEM_TYPES, load_graph
from ontology import QUERY_CONCEPT_PROMPT

CONCEPT_MATCH_MIN = 0.55   # cosine similarity for matching a question concept to a graph concept


def _tok(t: str) -> list:
    return re.sub(r"[^\w\s]", " ", t.lower()).split()


def rrf(rank_lists: list, k: int = 60) -> list:
    score = defaultdict(float)
    for lst in rank_lists:
        for r, nid in enumerate(lst):
            score[nid] += 1.0 / (k + r + 1)
    return sorted(score.items(), key=lambda x: -x[1])


class Store:
    """Loads the graph, Chroma collections, BM25 index and reranker once."""

    def __init__(self, store_dir=None):
        from pathlib import Path
        from rank_bm25 import BM25Okapi
        self.dir = Path(store_dir or config.STORE)
        self.G = load_graph(self.dir / "graph.json")
        client = chromadb.PersistentClient(path=str(self.dir / "chroma"))
        self.items = client.get_collection(config.ITEMS_COLLECTION)
        self.concepts = client.get_collection(config.CONCEPTS_COLLECTION)
        self.item_ids = [n for n, d in self.G.nodes(data=True) if d["type"] in ITEM_TYPES]
        self.bm25 = BM25Okapi([_tok(self.G.nodes[n]["index_text"]) for n in self.item_ids])
        self._reranker = None
        self._reranker_failed = False
        self.rerank_mode = "not used yet"
        self._qc_cache = {}

    # ---- primitives ----
    def dense(self, q: str, k: int) -> list:
        res = self.items.query(query_embeddings=[embed_query(q)], n_results=min(k, self.items.count()))
        return list(res["ids"][0])

    def sparse(self, q: str, k: int) -> list:
        scores = self.bm25.get_scores(_tok(q))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.item_ids[i] for i in top if scores[i] > 0]

    def seeds(self, q: str, k: int = config.TOP_K) -> list:
        return [nid for nid, _ in rrf([self.dense(q, k), self.sparse(q, k)])][:k]

    def rerank(self, q: str, ids: list) -> list:
        """Return [(id, score)] sorted best-first.

        Uses the cross-encoder when it is cached locally (never downloads at query time, so it
        cannot hang on a blocked network). Otherwise scores by embedding cosine similarity.
        Both retrievers use the same method, so the comparison stays fair.
        """
        if not ids:
            return []
        if self._reranker is None and not self._reranker_failed and config.RERANK_MODEL:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(config.RERANK_MODEL, local_files_only=True)
            except Exception:
                self._reranker_failed = True
        if self._reranker is not None:
            self.rerank_mode = "cross-encoder"
            scores = self._reranker.predict([(q, self.G.nodes[n]["index_text"][:1500]) for n in ids])
            return sorted(zip(ids, map(float, scores)), key=lambda x: -x[1])
        self.rerank_mode = "embedding-cosine"
        qv = embed_query(q)
        got = self.items.get(ids=ids, include=["embeddings"])
        sims = {i: float(sum(a * b for a, b in zip(qv, e))) for i, e in zip(got["ids"], got["embeddings"])}
        return sorted(((n, sims.get(n, 0.0)) for n in ids), key=lambda x: -x[1])

    def hit(self, nid: str, score: float, via: str) -> dict:
        d = self.G.nodes[nid]
        return {"id": nid, "type": d["type"], "score": score, "via": via,
                "chapter_id": d["chapter_id"], "chapter_num": d["chapter_num"],
                "chapter_title": d["chapter_title"], "page": d["page"],
                "chapter_short": d.get("chapter_short") or f"Ch{d['chapter_num']}",
                "label": d.get("label", ""), "title": d.get("title", ""),
                "text": d.get("text", ""), "image_path": d.get("image_path", ""),
                "title_source": d.get("title_source", "")}

    def mentions(self, nid: str) -> list:
        return [t for t in self.G.successors(nid) if self.G.nodes[t]["type"] == "Concept"]

    def query_concepts(self, q: str) -> list:
        if q in self._qc_cache:
            return self._qc_cache[q]
        try:
            names = llm.chat_json(QUERY_CONCEPT_PROMPT.format(question=q)).get("concepts", [])
        except Exception:
            names = []
        self._qc_cache[q] = [str(n) for n in names][:8]
        return self._qc_cache[q]


class TraditionalRAG:
    name = "Traditional RAG"

    def __init__(self, store: Store):
        self.s = store

    def retrieve(self, q: str, top_n: int = config.TOP_N) -> dict:
        ranked = self.s.rerank(q, self.s.seeds(q))[:top_n]
        return {"hits": [self.s.hit(n, sc, "vector+bm25") for n, sc in ranked],
                "concepts": [], "subgraph": None}


class GraphRAG:
    name = "GraphRAG"

    def __init__(self, store: Store, max_pool: int = 60, max_chapters: int = 5):
        self.s = store
        self.max_pool = max_pool
        self.max_chapters = max_chapters

    def _match_concepts(self, names: list) -> dict:
        """Map free-text question concepts to graph Concept nodes."""
        found = {}
        if not names or self.s.concepts.count() == 0:
            return found
        from embeddings import embed_docs
        res = self.s.concepts.query(query_embeddings=embed_docs(names), n_results=2)
        for ids, dists in zip(res["ids"], res["distances"]):
            for cid, dist in zip(ids, dists):
                if 1 - dist >= CONCEPT_MATCH_MIN:
                    found[cid] = max(found.get(cid, 0), 1 - dist)
        return found

    def retrieve(self, q: str, top_n: int = config.TOP_N) -> dict:
        G = self.s.G
        seeds = self.s.seeds(q)
        q_concepts = self._match_concepts(self.s.query_concepts(q))

        # concept weights: question concepts > concepts of the best seeds > 1-hop RELATED_TO neighbours
        weight = defaultdict(float)
        for c, sim in q_concepts.items():
            weight[c] = max(weight[c], 1.0 * sim)
        for nid in seeds[:5]:
            for c in self.s.mentions(nid):
                weight[c] = max(weight[c], 0.5)
        for c in list(weight):
            for nb in list(G.successors(c)) + list(G.predecessors(c)):
                if G.nodes[nb]["type"] == "Concept" and G.edges.get((c, nb), G.edges.get((nb, c)))["rel"] == "RELATED_TO":
                    weight[nb] = max(weight[nb], 0.5 * weight[c])
        # down-weight hub concepts that appear everywhere (IDF-like)
        for c in weight:
            weight[c] /= math.log(2 + G.in_degree(c))

        # items reachable through those concepts
        score = defaultdict(float)
        for c, w in weight.items():
            for item in G.predecessors(c):
                if G.nodes[item]["type"] in ITEM_TYPES and G.edges[item, c]["rel"] == "MENTIONS":
                    score[item] += w
        expanded = sorted(score, key=lambda n: -score[n])[:self.max_pool]

        # explicit citations in the seeds ("see Figure 4-12")
        cited = [t for n in seeds[:8] for t in G.successors(n)
                 if G.edges[n, t]["rel"] == "REFERENCES" and G.nodes[t]["type"] in ITEM_TYPES]

        pool = list(dict.fromkeys(seeds + expanded + cited))
        ranked = self.s.rerank(q, pool)
        final = self._cover_chapters(ranked, top_n, expanded)

        seed_set, graph_set = set(seeds), set(expanded) | set(cited)
        hits = [self.s.hit(n, sc, "both" if n in seed_set and n in graph_set
                           else "graph" if n in graph_set else "vector+bm25") for n, sc in final]

        used_concepts = {c: weight[c] for h in hits for c in self.s.mentions(h["id"]) if c in weight}
        return {"hits": hits,
                "concepts": [{"name": G.nodes[c]["name"], "type": G.nodes[c]["concept_type"],
                              "from_question": c in q_concepts} for c in
                             sorted(used_concepts, key=lambda c: -used_concepts[c])[:12]],
                "subgraph": self._subgraph([h["id"] for h in hits], list(used_concepts))}

    def _cover_chapters(self, ranked: list, top_n: int, expanded: list) -> list:
        """Top-n by rerank score, but make sure each strongly-linked chapter is represented."""
        G = self.s.G
        ch_of = lambda n: G.nodes[n]["chapter_id"]
        graph_chapters = []
        for n in expanded:
            if ch_of(n) not in graph_chapters:
                graph_chapters.append(ch_of(n))
        wanted = set(graph_chapters[:self.max_chapters])
        chosen, seen = [], set()
        for n, sc in ranked:                      # best item of each wanted chapter
            c = ch_of(n)
            if c in wanted and c not in seen and len(chosen) < top_n // 2 + 1:
                chosen.append((n, sc))
                seen.add(c)
        for n, sc in ranked:                      # fill the rest by score
            if len(chosen) >= top_n:
                break
            if (n, sc) not in chosen:
                chosen.append((n, sc))
        return sorted(chosen, key=lambda x: -x[1])

    def _subgraph(self, item_ids: list, concept_ids: list) -> dict:
        G = self.s.G
        nodes, edges = {}, []
        for n in item_ids:
            nodes[n] = G.nodes[n]
            ch = f"ch:{G.nodes[n]['chapter_id']}"
            nodes[ch] = G.nodes[ch]
            edges.append((ch, n, "HAS"))
            for c in self.s.mentions(n):
                if c in concept_ids:
                    nodes[c] = G.nodes[c]
                    edges.append((n, c, "MENTIONS"))
        for a in concept_ids:
            for b in concept_ids:
                if G.has_edge(a, b) and G.edges[a, b]["rel"] == "RELATED_TO" and a in nodes and b in nodes:
                    edges.append((a, b, G.edges[a, b].get("relation", "RELATED_TO")))
        return {"nodes": {k: dict(v) for k, v in nodes.items()}, "edges": edges}
