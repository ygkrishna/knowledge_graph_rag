"""Optional: load the active index's export/graph.cypher into a running Neo4j (Desktop) instance.

The active index is GRAPHRAG_STORE if set, otherwise the most recently built one.
Requires NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD and NEO4J_DATABASE in .env.
Use --wipe to delete existing data first. The app itself does not need Neo4j.
"""
import argparse

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wipe", action="store_true", help="MATCH (n) DETACH DELETE n before loading")
    args = ap.parse_args()
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(config.require("NEO4J_URI"),
                                  auth=(config.require("NEO4J_USER"), config.require("NEO4J_PASSWORD")))
    statements = [ln for ln in config.CYPHER_PATH.read_text("utf-8").splitlines() if ln.strip()]
    with driver.session(database=config.require("NEO4J_DATABASE")) as s:
        if args.wipe:
            s.run("MATCH (n) DETACH DELETE n").consume()
        for i, st in enumerate(statements, 1):
            s.run(st.rstrip(";")).consume()
            if i % 500 == 0:
                print(f"{i}/{len(statements)}")
    driver.close()
    print(f"Loaded {len(statements)} statements.")


if __name__ == "__main__":
    main()
