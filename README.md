# Graph RAG vs Traditional RAG on a book (OpenAI API)

Turns a PDF manual into a knowledge graph (text, tables and figures, linked through shared topics) and answers every
question twice, with a traditional retriever and a graph-based one, so the two can be compared side by side.
LLM calls go to the OpenAI API (`api.openai.com`). Embeddings and reranking run locally.
This folder is self-contained: it does not import or read anything outside itself.

## How it works

**Phase 1: prepare a document (once per PDF, `build_index.py`)**
1. Detect the structure: chapters from the PDF bookmarks, otherwise sections from recurring headings, otherwise one unit.
2. Extract text, tables (markdown + CSV) and figures (PNG), and match captions such as "Figure 9-3." to them.
3. Ask the LLM for a title (and, for figures, a description) when a table or figure has no caption.
4. Split text into ~350-word passages, ask the LLM for the concepts in every passage, table and figure, and record
   in-text references ("see Figure 4-12").
5. Save the knowledge graph (`graph.json`), the vectors (ChromaDB), a Neo4j export and sample questions.

**Phase 2: answer a question (every time, `app.py`)**
1. Both retrievers search the same index: meaning (vectors) + keywords (BM25).
2. Traditional RAG reranks those candidates and keeps the best 8.
3. GraphRAG also looks up the question's concepts in the graph, follows them to passages in other chapters, reranks the
   larger pool and keeps the best 8 while making sure each strongly linked chapter is represented.
4. The same LLM writes both answers from their 8 excerpts only, citing chapter and page, or says the book doesn't cover it.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                   # Windows: copy .env.example .env   then set OPENAI_API_KEY in .env
jupyter nbconvert --to notebook --execute download_models.ipynb --output download_models.out.ipynb
GRAPHRAG_STORE=store_flight_manuals python build_index.py --pdf path/to/flight_manuals.pdf
streamlit run app.py
```

Each step is explained below. Every command is run from this folder.

## Step 1. Install

Requirements: Python 3.10 or newer, an OpenAI API key, and internet access to huggingface.co once (step 3).

macOS / Linux:
```bash
git clone <this repository>
cd <repository folder>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell:
```powershell
git clone <this repository>
cd <repository folder>
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. Leave the environment with `deactivate`.

## Step 2. Settings (`.env`)

```bash
cp .env.example .env                   # Windows: copy .env.example .env
```

Open `.env` and set `OPENAI_API_KEY`. All settings are read from `.env` in this folder. Every key is required; there are
no defaults in code, and a missing or invalid key stops the app with an error that names it. Values in `.env` also
override shell variables of the same name. `.env` is ignored by git; never commit it.

| Key | Example | Notes |
|--|--|--|
| `OPENAI_API_KEY` | `sk-...` | your key |
| `OPENAI_MODEL` | any chat model with image input and JSON mode that your account can use |
| `OPENAI_TIMEOUT` | `120` | seconds per request |
| `OPENAI_MAX_RETRIES` | `3` | retries after the first attempt, with exponential backoff (done by the OpenAI SDK) |
| `EMBED_MODEL` | `models/bge-small-en-v1.5` | created in step 3 |
| `RERANK_MODEL` | `models/ms-marco-MiniLM-L6-v2` | created in step 3 |
| `CHUNK_WORDS`, `CHUNK_OVERLAP_WORDS` | `350`, `60` | passage size; only affects indexes built afterwards |
| `RAG_TOP_K`, `RAG_TOP_N` | `20`, `8` | candidates per search, excerpts per answer |
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | `bolt://localhost:7687`, `neo4j`, ..., `neo4j` | only for `push_to_neo4j.py` |

Check the settings and the API connection:
```bash
python -c "import config; print('settings OK, model:', config.OPENAI_MODEL)"
python -c "import llm; print(llm.chat('Reply with the single word: ok'))"
```

The endpoint is fixed in `llm.py` to `https://api.openai.com/v1`, so an `OPENAI_BASE_URL` variable cannot send calls
elsewhere. Restart the app after editing `.env`.

## Step 3. Download the models (`download_models.ipynb`)

The app uses two open-source models from Hugging Face and loads them **only from disk** (`config.py` sets
`HF_HUB_OFFLINE=1`). Download them once with the notebook, in one of three ways:

- **Command line** (no editor needed):
  ```bash
  jupyter nbconvert --to notebook --execute download_models.ipynb --output download_models.out.ipynb
  ```
  The run's output is written to `download_models.out.ipynb`, which you can delete afterwards.
- **VS Code:** open `download_models.ipynb`, click *Select Kernel*, choose the `.venv` environment, then *Run All*.
- **Jupyter in the browser:** `jupyter notebook download_models.ipynb`, then *Run > Run All Cells*.

The notebook checks that it is running from this folder, then saves:

| Folder | Model | Used for |
|--|--|--|
| `models/bge-small-en-v1.5` | `BAAI/bge-small-en-v1.5` | embeddings (search by meaning) |
| `models/ms-marco-MiniLM-L6-v2` | `cross-encoder/ms-marco-MiniLM-L6-v2` | reranking |

The last cell loads both models offline, the same way the app does, and prints **"Both models are ready."**

- It needs internet access to huggingface.co once (about 220 MB). If that site is blocked on your network, run the
  notebook on another machine and copy the `models/` folder here.
- The reranker must be saved with `CrossEncoder` (the notebook does this). Saving it with `SentenceTransformer` drops
  its scoring head; the app then warns *"... is not a cross-encoder"* and ranks by embedding similarity instead.
- `HF_TOKEN` is optional; it only speeds up downloads. `models/` is ignored by git.

## Step 4. Get a PDF

The FAA aviation handbooks are free to download:
https://www.faa.gov/regulations_policies/handbooks_manuals/aviation

This project was tested with the *Instrument Procedures Handbook* (FAA-H-8083-16B, 312 pages) and a 14-page chapter,
*Flight Manuals and Other Documents*. Any PDF with bookmarks or consistent headings works; scanned PDFs without a text
layer do not.

## Step 5. Build an index

Each PDF gets its own index folder, chosen with `GRAPHRAG_STORE`. The name must start with `store`.

macOS / Linux:
```bash
# quick test on the first 30 pages
GRAPHRAG_STORE=store_test python build_index.py --pdf path/to/manual.pdf --limit-pages 30

# full documents
GRAPHRAG_STORE=store_flight_manuals python build_index.py --pdf path/to/flight_manuals.pdf
GRAPHRAG_STORE=store_handbook python build_index.py --pdf path/to/instrument_procedures_handbook.pdf
```

Windows PowerShell:
```powershell
$env:GRAPHRAG_STORE = 'store_flight_manuals'
python build_index.py --pdf path\to\flight_manuals.pdf

$env:GRAPHRAG_STORE = 'store_handbook'
python build_index.py --pdf path\to\instrument_procedures_handbook.pdf
```

| Option | Meaning |
|--|--|
| `--pdf <file>` | PDF to index (required) |
| `--limit-pages N` | only the first N pages |
| `--workers N` | parallel LLM calls (default 4); lower it if you hit rate limits |
| `--no-vision` | do not send figures to the LLM for titles and descriptions |

The build prints its stages and the chapters or sections it found, for example:
```
structure detected from: headings
9 units, 1 tables, 12 figures
  S1_Introduction  (p.1-1)
  ...
```
It makes one or two OpenAI calls per passage, table and figure, so a 300-page manual needs several hundred calls; check
your usage limits. Results are cached in `<index>/cache/`: a stopped build resumes when you run the same command again,
and calls that failed are retried. The most recently built index becomes the app's default (`.active_store`).

Rebuilding into the same index folder replaces its graph and vectors and reuses the cache. To remove an index, delete
its folder (`rm -rf store_test`, or `Remove-Item -Recurse -Force store_test` on Windows).

## Step 6. Run the app

```bash
streamlit run app.py
```

Open the URL it prints (usually http://localhost:8501).
- Other port: `streamlit run app.py --server.port 8502`
- Hide Streamlit's file-watcher warnings about PyTorch: `streamlit run app.py --server.fileWatcherType none`
- Stop with Ctrl+C. Restart after rebuilding an index or editing `.env`; a browser refresh is not enough.

In the app:
- **Sidebar:** choose the index. Every `store*` folder that contains `graph.json` is listed.
- **Compare:** click a sample question or type one, then *Ask both*.
- **Graph explorer:** the path GraphRAG took for the last question, or an overview of chapters and top concepts.
- **Ontology & data:** what the graph contains.

The next section explains everything these tabs show.

## Reading the results

### Under each answer

| What you see | Meaning |
|--|--|
| `8 excerpts from 3 chapter(s)/section(s): S3, S4, S7` | the excerpts given to the LLM, and how many different chapters or sections they came from. A higher count on the GraphRAG side means it brought in material from more parts of the book. |
| The answer with tags like `[S4 p.8]` | every claim cites the chapter/section and PDF page of the excerpt it came from |
| **Concepts used** (GraphRAG only) | up to 12 topics from the graph that connected the excerpts; **bold** ones were matched from your question, the others came from the passages or related topics |
| Images | the first two figures among the 8 excerpts |
| `Retrieved 8 excerpts ... None of them answer the question.` | the LLM replied "The book does not contain enough information to answer this question.", so no source was used; *Show what was retrieved anyway* lists them |

### A source line

`Chunk · Ch1 Departure Procedures · p.24 · score 3.75 · via both`

| Part | Meaning |
|--|--|
| `Chunk` / `Table` / `Figure` | type of source: a ~350-word text passage, a table, or a picture |
| `Ch1 Departure Procedures` | the chapter or section it belongs to (see unit tags below) |
| `p.24` | page number **in the PDF file**, counting from 1. It can differ from the page label printed on the page (e.g. "1-8"). A passage can continue onto the next page. |
| `score 3.75` | relevance to the question from the reranker; higher is more relevant. It is a raw cross-encoder score (roughly -11 to +11, often negative), not a percentage, so compare scores only within the same question. If the reranker is unavailable the app uses embedding cosine similarity instead (about 0 to 1). Both sides use the same reranker, so the same excerpt has the same score on both sides. |
| `via graph` | GraphRAG only: found **only** through the knowledge graph (shared concepts or a reference such as "see Figure 9-3"). The normal search did not return it, so this is what the graph added. |
| `via both` | GraphRAG only: returned by the normal search and also linked by the graph |
| no `via` | returned by the normal search only. Traditional RAG sources never show `via`. |

A table or figure whose title was written by the LLM, because it had no caption, is marked *(title generated by LLM)*.

### Unit tags

| Tag | Where it comes from |
|--|--|
| `Ch4` | "Chapter 4 - ..." in the PDF bookmarks |
| `AppA` | "Appendix A - ..." in the bookmarks |
| `S3` | the 3rd section found from headings (PDFs without bookmarks) |
| `Glossary`, ... | another bookmark entry, shown by its title |

The full graph label adds the name, e.g. `Ch4_Approaches` or `S3_Aircraft_Documents`.

### Sample questions

Generated for each index from concepts that link two or more chapters or sections. The tags in brackets, e.g.
`(S3, S4, S7)`, are the units the question is meant to draw on. *New questions* asks the LLM for a fresh set.

### Graph explorer and Ontology tab

- Colours: Book (dark), Chapter (blue), Chunk (grey), Table (amber), Figure (green), Concept (pink).
- **Last GraphRAG query path:** chapters -> the 8 excerpts -> the concepts they mention, with `RELATED_TO` links.
- **Overview:** every chapter and the 60 most-mentioned concepts; an edge means the concept appears in that chapter.
- **Node types / Edge types:** how many of each exist in the graph.
- **Content per chapter:** chunks, tables and figures per chapter or section.
- **Concepts that connect the most chapters:** `Chapters linked` is the number of different chapters or sections whose
  passages mention the concept. These concepts are the bridges GraphRAG follows.

### How to judge which approach did better

Compare the number of chapters/sections, look for sources marked `via graph`, and check whether the GraphRAG answer
covers parts of the question the traditional answer missed. For a simple single-fact question both answers are usually
much the same.

## How the scores are calculated

1. **Seeds (both):** the 20 passages closest in meaning (cosine similarity of `bge-small-en-v1.5` embeddings in
   ChromaDB) and the 20 best keyword matches (BM25) are merged with reciprocal rank fusion: each item scores
   `1 / (60 + rank)` in each list, summed. The top 20 are the seeds. (`RAG_TOP_K` sets 20.)
2. **Traditional RAG:** the cross-encoder scores each seed against the question; the best 8 are kept (`RAG_TOP_N`).
3. **GraphRAG concept weights:**
   - the LLM lists up to 8 concepts in the question; each is matched to its 2 nearest graph concepts with cosine
     similarity >= 0.55, weighted by that similarity;
   - concepts mentioned by the top 5 seeds get weight 0.5;
   - concepts linked to those by `RELATED_TO` get half the weight of the concept they are linked to;
   - every weight is divided by `log(2 + number of items that mention the concept)`, so concepts that appear everywhere
     count less.
4. **GraphRAG candidates:** every passage, table or figure scores the sum of the weights of the concepts it mentions;
   the top 60 are added to the seeds, together with figures and tables that the top 8 seeds cite.
5. **GraphRAG selection:** the cross-encoder scores the whole pool. The first 5 chapters that appear among the graph
   candidates are the *linked chapters*; the best-scoring item from each (up to 5 places) is kept, the remaining places
   go to the highest scores, and the final 8 are sorted by score.
6. **`via` tag:** `both` if the item was a seed and a graph candidate, `graph` if only a graph candidate, otherwise none.

## What each file does

| File | What it does |
|--|--|
| `build_index.py` | Command-line entry point for Phase 1. Runs extraction, graph building, vector indexing, the Cypher export and sample questions, then records the index as the app's default. |
| `pdf_extract.py` | Reads the PDF with PyMuPDF. `detect_structure` picks chapters (bookmarks), sections (recurring bold or larger headings) or a single unit. Extracts page text per unit, tables (saved as CSV and markdown) and figures (raster images and vector drawings above a "Figure x-y." caption, saved as PNG), and matches captions by position. |
| `graph_builder.py` | Splits text into overlapping passages, asks the LLM for figure/table titles and descriptions and for the concepts and relations in every item (in parallel, cached in `<index>/cache/`), and assembles the graph: nodes, `HAS_*`, `NEXT`, `MENTIONS`, `REFERENCES` and `RELATED_TO` edges. Also saves/loads `graph.json`, writes the ChromaDB vectors (`index_vectors`) and the Neo4j Cypher file (`export_cypher`). |
| `ontology.py` | The ontology: node, edge, concept and relation types, and the LLM prompts for concept extraction. Edit `CONCEPT_TYPES` to adapt the project to another domain. |
| `retrieval.py` | `Store` loads one index (graph, ChromaDB, BM25, reranker). `TraditionalRAG` does seeds -> rerank -> top 8. `GraphRAG` adds the concept lookup and graph expansion, chapter coverage, the `via` tags and the subgraph for the Graph explorer. |
| `answer.py` | Builds the prompt from the 8 excerpts (with their `[unit p.N]` tags) and the grounding rules, and asks the LLM for the answer. Holds the exact refusal text. |
| `llm.py` | OpenAI client: `chat`, `chat_with_image` (figures) and `chat_json` (JSON mode). Endpoint fixed to `api.openai.com`; retries by the SDK; errors raised as `LLMError`. |
| `embeddings.py` | Loads the local embedding model once and embeds passages and questions (`embed_docs`, `embed_query`). |
| `sample_questions.py` | Finds the concepts that link the most units, shows the LLM short excerpts from each, and saves multi-chapter test questions to `<index>/sample_questions.json`. |
| `app.py` | The Streamlit app: index dropdown, Compare tab (runs both retrievers and answers), Graph explorer (pyvis) and Ontology tab. |
| `config.py` | Reads and validates every setting from `.env`, picks the active index folder, and checks the local model folders. |
| `push_to_neo4j.py` | Optional: loads the active index's `export/graph.cypher` into a running Neo4j database. |
| `download_models.ipynb` | One-time download and offline check of the two local models. |
| `.env.example` | Template for `.env`. |

Inside each index folder (`store_<name>/`): `graph.json` (the graph), `chroma/` (vectors), `images/` and `tables/`
(extracted figures and tables), `cache/` (LLM results), `export/graph.cypher` (Neo4j import) and
`sample_questions.json`.

## Ontology

- Nodes: `Book`, `Chapter` (a chapter, appendix or section), `Chunk`, `Table`, `Figure`, `Concept` (typed: Procedure,
  Regulation, Navigation_Aid, Instrument, Chart, Airspace, Phase_of_Flight, Hazard, Concept).
- Edges: `HAS_CHAPTER`, `HAS_CHUNK`, `HAS_TABLE`, `HAS_FIGURE`, `NEXT` (reading order), `MENTIONS` (item -> concept),
  `REFERENCES` (passage -> cited figure, table or chapter), `RELATED_TO` (concept -> concept, with a relation such as
  PART_OF, REQUIRES, USES).
- Every chunk, table and figure carries its unit's label, such as `Ch4_Approaches` or `S3_Aircraft_Documents`.

## Step 7 (optional). View the graph in Neo4j Desktop

Neo4j is only a viewer; retrieval does not use it.

1. Create and start a local DBMS with an empty database, and put its password in `.env` (`NEO4J_PASSWORD`).
2. Load the graph of the active index:
   ```bash
   python push_to_neo4j.py --wipe                                   # --wipe deletes existing data first
   GRAPHRAG_STORE=store_handbook python push_to_neo4j.py --wipe     # a specific index (macOS/Linux)
   ```
   Or paste `<index>/export/graph.cypher` into the Neo4j Query tool and run it.
3. Try:
   ```cypher
   MATCH (n) RETURN n LIMIT 300
   MATCH (n:Ch4_Approaches) RETURN n
   CALL db.schema.visualization()
   ```

## Command reference

| Task | Command |
|--|--|
| Create and activate the environment | `python -m venv .venv` then `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`) |
| Install packages | `pip install -r requirements.txt` |
| Create settings | `cp .env.example .env` (Windows: `copy .env.example .env`) |
| Check settings | `python -c "import config; print(config.OPENAI_MODEL)"` |
| Check the API | `python -c "import llm; print(llm.chat('Reply with: ok'))"` |
| Download models | `jupyter nbconvert --to notebook --execute download_models.ipynb --output download_models.out.ipynb` |
| Build an index | `GRAPHRAG_STORE=store_<name> python build_index.py --pdf <file>` (Windows: set `$env:GRAPHRAG_STORE` first) |
| Quick test build | add `--limit-pages 30` |
| Run the app | `streamlit run app.py` |
| Load into Neo4j | `python push_to_neo4j.py --wipe` |
| Leave the environment | `deactivate` |

## Troubleshooting

| Message | Fix |
|--|--|
| `Settings file not found ... .env` | `cp .env.example .env` (step 2) |
| `Missing required setting 'X'` | add `X` to `.env` |
| `EMBED_MODEL folder not found or incomplete` | run `download_models.ipynb` (step 3) |
| `... is not a cross-encoder ... Using embedding-cosine reranking` | re-run the notebook; the reranker must be saved with `CrossEncoder` |
| `No index found` in the app | build an index (step 5) |
| `OpenAI request failed (AuthenticationError)` | check `OPENAI_API_KEY` |
| `OpenAI request failed (NotFoundError / BadRequestError)` | check that `OPENAI_MODEL` exists for your account and supports images and JSON mode |
| `OpenAI request failed (RateLimitError)` | wait, or build with `--workers 1` |
| The notebook says "Run this notebook from the project folder" | start Jupyter or the `nbconvert` command from this folder |
| The app shows an old index after a rebuild | restart Streamlit |

## Limitations

- The graph is built by an LLM and is not reviewed; topics can be named inconsistently.
- Scanned PDFs (no text layer) are not supported. Figure and table detection is rule-based and imperfect.
- Each passage is labelled with one level (chapter or section), not sub-sections.
- GraphRAG's chapter-coverage rule can push a relevant item from the main chapter out of the final 8.
- The concept types are tuned for aviation; other domains need their own types in `ontology.py`.
- Document text and figure images are sent to the OpenAI API during builds and answers. Use public documents, or check
  your organisation's policy first.
