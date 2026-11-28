"""Grounded answer generation: the LLM may only use the retrieved book excerpts."""
import llm

REFUSAL = "The book does not contain enough information to answer this question."

SYSTEM = f"""You answer questions about the book using ONLY the excerpts provided.

Rules:
1. Use nothing except the excerpts. Do not use general knowledge or anything from the internet.
2. If the excerpts do not contain the answer, reply exactly: "{REFUSAL}"
3. If they answer only part of the question, answer that part and state what is missing.
4. Cite every claim with its source tag, e.g. [Ch4 p.150] or [S2 p.3]. When the question spans several chapters or sections, say which one each point comes from.
5. Refer to relevant tables and figures by their label (e.g. Figure 4-12) when an excerpt provides them.
6. Be concise and precise."""


def source_tag(h: dict) -> str:
    return f"{h['chapter_short']} p.{h['page']}"


def build_context(hits: list) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        head = f"[{source_tag(h)}] ({h['type']}"
        head += f": {h['label']} - {h['title']}" if h["type"] != "Chunk" else ""
        head += f") Chapter: {h['chapter_title']}"
        body = h["text"][:3000]
        parts.append(f"--- Excerpt {i} {head}\n{body}")
    return "\n\n".join(parts)


def generate(question: str, hits: list) -> str:
    if not hits:
        return REFUSAL
    prompt = f"EXCERPTS:\n{build_context(hits)}\n\nQUESTION: {question}"
    try:
        return llm.chat(prompt, SYSTEM)
    except llm.LLMError as e:
        return f"LLM error: {e}"
