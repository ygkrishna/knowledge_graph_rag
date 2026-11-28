"""Ontology: node types, edge types, concept types. Used by extraction, export and the UI."""

NODE_TYPES = {
    "Book": "The whole manual.",
    "Chapter": "A chapter, appendix or section, auto-detected from the PDF (property 'kind'). Every content node also carries its unit's label, e.g. Ch4_Approaches or S2_Aircraft_Documents.",
    "Chunk": "A page-aware passage of body text.",
    "Table": "A table extracted from a page (markdown + CSV). Title from its caption, else LLM-generated.",
    "Figure": "An image or drawing. Title from its caption, else LLM-generated from the picture.",
    "Concept": "A domain concept extracted by the LLM. Shared across chapters, so it links them.",
}

EDGE_TYPES = {
    "HAS_CHAPTER": "Book -> Chapter",
    "HAS_CHUNK": "Chapter -> Chunk",
    "HAS_TABLE": "Chapter -> Table",
    "HAS_FIGURE": "Chapter -> Figure",
    "NEXT": "Chunk -> next Chunk in reading order",
    "MENTIONS": "Chunk/Table/Figure -> Concept",
    "REFERENCES": "Chunk -> Figure/Table/Chapter it cites in text (e.g. 'see Figure 4-12')",
    "RELATED_TO": "Concept -> Concept (typed by the 'relation' property)",
}

CONCEPT_TYPES = [
    "Procedure",        # SID, STAR, holding, missed approach, ILS approach...
    "Regulation",       # 14 CFR parts, rules, minimums
    "Navigation_Aid",   # VOR, NDB, GPS, ILS, DME
    "Instrument",       # altimeter, attitude indicator, FMS
    "Chart",            # approach plate, SID chart, en route chart
    "Airspace",         # Class B, MOA, TFR
    "Phase_of_Flight",  # departure, en route, arrival, approach
    "Hazard",           # icing, CFIT, wake turbulence
    "Concept",          # anything else technical
]

RELATION_TYPES = [
    "PART_OF", "REQUIRES", "USES", "APPLIES_TO", "PRECEDES", "SIMILAR_TO", "DEFINED_BY", "RELATED_TO",
]

CONCEPT_SYSTEM = (
    "You extract a knowledge graph from an aviation manual. "
    "Use only the text given. Reply with a single JSON object and nothing else."
)

CONCEPT_PROMPT = """Extract the key technical concepts from the passage below.

Rules:
- Return at most 12 concepts. Prefer specific technical terms over generic words.
- Use the full lowercase name in singular form. Expand acronyms (e.g. "instrument landing system", not "ILS").
- "type" must be one of: {ctypes}.
- "relations" connect two concepts from your own list. "relation" must be one of: {rtypes}.
- Do not invent facts that are not in the passage.

JSON schema:
{{"concepts": [{{"name": "...", "type": "..."}}], "relations": [{{"source": "...", "target": "...", "relation": "..."}}]}}

Passage (from {where}):
\"\"\"
{text}
\"\"\"
"""

QUERY_CONCEPT_PROMPT = """List the key technical concepts in this question about an aviation manual.
Use full lowercase singular names and expand acronyms. Return at most 8.
JSON schema: {{"concepts": ["..."]}}

Question: {question}
"""
