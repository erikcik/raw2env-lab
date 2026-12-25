"""Teacher attempt generation for Raw2Env builds.

The teacher is an OpenAI-compatible chat model. The default prompt asks for a short answer and up to two tool calls;
the caller supplies the model name and endpoint through environment variables or arguments.
"""
import json
import os
import urllib.request

SYSTEM = ("You answer data tasks. Return either a final answer or a tool call sequence. "
          "Do not include hidden reasoning.")

def prompt_for(question, schema=None):
    user = question if schema is None else f"Schema:\n{schema}\n\nQuestion:\n{question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def sample_once(messages, model=None, temperature=0.7, max_tokens=2048, endpoint=None):
    """One teacher call. Uses OPENAI_BASE_URL/OPENAI_API_KEY when configured; returns '{}' offline."""
    base = endpoint or os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get("OPENAI_API_KEY")
    if not base or not key:
        return json.dumps({"error": "offline", "messages": messages[-1:]})
    body = json.dumps({"model": model or os.environ.get("TEACHER_MODEL", "deepseek-v4.1-flash-1214"),
                       "messages": messages, "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"].get("content", "")


def attempts(question, k=4, schema=None, **kw):
    return [sample_once(prompt_for(question, schema), **kw) for _ in range(k)]
