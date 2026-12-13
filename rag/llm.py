"""Minimal LLM clients over plain HTTPS (no vendor SDKs needed).

Pick the provider in the config (rag.llm.provider) and export the matching key:
    gemini     GEMINI_API_KEY      (free tier available at Google AI Studio)
    openai     OPENAI_API_KEY
    anthropic  ANTHROPIC_API_KEY
    ollama     none (runs a local model; OLLAMA_HOST defaults to http://localhost:11434)
    offline    none (deterministic template writer in rag/interpret.py; for testing / no internet)
"""
import os

import requests


class LLMError(RuntimeError):
    pass


def _key(name):
    k = os.environ.get(name)
    if not k:
        raise LLMError(f"Set the {name} environment variable for this provider")
    return k


def call_llm(cfg, system, user):
    llm = cfg["rag"]["llm"]
    prov = llm["provider"]
    model = llm["model"][prov]
    temp, max_tok = llm["temperature"], llm["max_tokens"]

    if prov == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": temp, "maxOutputTokens": max_tok,
                                     "responseMimeType": "application/json"}}
        r = requests.post(url, params={"key": _key("GEMINI_API_KEY")}, json=body, timeout=120)
        _check(r)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    if prov == "openai":
        r = requests.post("https://api.openai.com/v1/chat/completions",
                          headers={"Authorization": f"Bearer {_key('OPENAI_API_KEY')}"},
                          json={"model": model, "temperature": temp, "max_tokens": max_tok,
                                "response_format": {"type": "json_object"},
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]}, timeout=120)
        _check(r)
        return r.json()["choices"][0]["message"]["content"]

    if prov == "anthropic":
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"},
                          json={"model": model, "max_tokens": max_tok, "temperature": temp, "system": system,
                                "messages": [{"role": "user", "content": user}]}, timeout=120)
        _check(r)
        return "".join(b.get("text", "") for b in r.json()["content"])

    if prov == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        r = requests.post(f"{host}/api/chat", json={
            "model": model, "stream": False, "format": "json", "options": {"temperature": temp},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, timeout=300)
        _check(r)
        return r.json()["message"]["content"]

    raise LLMError(f"Unknown provider {prov}")


def _check(r):
    if r.status_code != 200:
        raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
