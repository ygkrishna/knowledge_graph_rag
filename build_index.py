"""CLI: PDF -> knowledge graph + ChromaDB index + Neo4j-importable Cypher.

Examples
  python build_index.py --pdf manual.pdf --limit-pages 40   # quick smoke test
  python build_index.py --pdf manual.pdf                    # whole document
  python build_index.py --pdf manual.pdf --no-vision        # skip figure description calls
"""
import argparse
import logging

import config
import graph_builder as gb
from pdf_extract import extract_pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="PDF file to index")
    ap.add_argument("--limit-pages", type=int, default=None, help="only process the first N pages")
    ap.add_argument("--workers", type=int, default=4, help="parallel LLM calls")
    ap.add_argument("--no-vision", action="store_true", help="do not send figures to the LLM")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    print(f"[1/4] Extracting {args.pdf}")
    last = {"p": 0}

    def progress(p, total):
        if p - last["p"] >= 25 or p == total:
            last["p"] = p
            print(f"      page {p}/{total}")

    ex = extract_pdf(args.pdf, args.limit_pages, progress)
    print(f"      structure detected from: {ex.strategy}")
    print(f"      {len(ex.chapters)} units, {len(ex.tables)} tables, {len(ex.figures)} figures")
    for c in ex.chapters:
        print(f"        {c.label}  (p.{c.start}-{c.end})")

    print("[2/4] Building graph (LLM concept extraction; cached in store/cache)")
    G = gb.build_graph(ex, workers=args.workers, use_vision=not args.no_vision)
    gb.save_graph(G)
    print(f"      {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("[3/4] Indexing vectors in ChromaDB")
    n_items, n_con = gb.index_vectors(G)
    print(f"      {n_items} items, {n_con} concepts")

    print("[4/4] Exporting Cypher for Neo4j Desktop")
    print(f"      {gb.export_cypher(G)}")
    print("[5/5] Generating multi-chapter sample questions")
    import sample_questions
    for q in sample_questions.generate(config.STORE):
        print(f"      - {q['question']}")
    try:
        rel = config.STORE.relative_to(config.ROOT)
    except ValueError:
        rel = config.STORE
    config.ACTIVE_STORE_FILE.write_text(str(rel), "utf-8")  # the app opens the most recently built index
    print(f"Active index set to: {rel}")
    print("Done. Run: streamlit run app.py")


if __name__ == "__main__":
    main()
