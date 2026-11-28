"""OpenAI API client for text, image and JSON replies.

- The endpoint is pinned to api.openai.com, so an OPENAI_BASE_URL variable cannot redirect calls elsewhere.
- Retries with exponential backoff are done by the OpenAI SDK for connection errors, timeouts, 429 and 5xx:
  OPENAI_MAX_RETRIES retries after the first attempt. Errors such as 401 (bad key) are not retried.
- JSON replies use JSON mode (response_format=json_object); every JSON prompt in this project mentions JSON.
"""
import base64
import json
import re
from functools import lru_cache

import openai
from openai import OpenAI

import config

OPENAI_API_BASE = "https://api.openai.com/v1"


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    return OpenAI(api_key=config.OPENAI_API_KEY, base_url=OPENAI_API_BASE,
                  timeout=config.OPENAI_TIMEOUT, max_retries=config.OPENAI_MAX_RETRIES)


def _messages(system: str, user_content) -> list:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": user_content})
    return msgs


def _complete(messages: list, json_mode: bool) -> str:
    kwargs = {"model": config.OPENAI_MODEL, "messages": messages}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = _client().chat.completions.create(**kwargs)
    except openai.OpenAIError as e:
        raise LLMError(f"OpenAI request failed ({type(e).__name__}): {e}") from e
    choice = resp.choices[0]
    if not choice.message.content:
        raise LLMError(f"OpenAI returned an empty reply (finish_reason={choice.finish_reason})")
    return choice.message.content


def chat(prompt: str, system: str = "", json_mode: bool = False) -> str:
    return _complete(_messages(system, prompt), json_mode)


def chat_with_image(prompt: str, image_bytes: bytes, system: str = "", mime: str = "image/jpeg",
                    json_mode: bool = False) -> str:
    b64 = base64.b64encode(image_bytes).decode()
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ]
    return _complete(_messages(system, content), json_mode)


def parse_json(text: str) -> dict:
    """Extract the first JSON object from an LLM reply."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def chat_json(prompt: str, system: str = "") -> dict:
    return parse_json(chat(prompt, system, json_mode=True))
