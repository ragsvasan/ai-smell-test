"""Optional stdlib-only LLM provider adapters for unattended batch runs.

Primary mode is ZERO-COST Session Mode (Antigravity or Claude Code reads
`next-batch` packets directly using your existing session tokens).

Use this module only when you explicitly want headless batch processing via
local Ollama or a cloud API key (GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from .queue_builder import format_batch_markdown

SYSTEM_PROMPT = """You are a senior literary & non-fiction line editor eliminating AI-writing tells while strictly preserving the author's voice, facts, plot, chronology, character names, and numbers.

Rules:
1. Strictly follow every Mandatory Editorial Rules Corpus directive (ED-XX) included in the Review Packet and cite the exact rule IDs you applied in `rules_applied`.
2. Perform BOTH a deep prose audit (catching subtle AI tells static scripts miss: subtext over-explaining, tidy chapter endings, sanitized conflict, voice homogenization, abstract inflation, generic metaphors) AND surgical paragraph rewrites ONLY for [TARGET] paragraphs (or context paragraphs with clear subtle AI/craft tells).
3. NEVER introduce new AI tells, clichés, tautologies, mechanical grammar bugs, or words/phrases from the Cross-Chapter Echo Banlist.
4. Preserve all proper nouns, character names, numbers, and factual meaning.
5. Return ONLY valid JSON matching this schema:
{
  "scene_ids": ["..."],
  "audits": [
    {
      "paragraph_id": "...",
      "issues": [
        {"category": "...", "severity": "high|medium", "quote": "...", "explanation": "..."}
      ]
    }
  ],
  "rewrites": [
    {
      "paragraph_id": "...",
      "original_hash": "...",
      "proposed_text": "...",
      "rationale": "...",
      "rules_applied": ["ED-01", "ED-08"],
      "allow_length_change": false
    }
  ]
}"""


def _extract_json_block(text: str) -> dict[str, Any]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start : end + 1]
    return json.loads(raw)


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_provider_batch(
    packet: dict[str, Any],
    provider: str,
    model: str | None = None,
    ollama_url: str = "http://localhost:11434",
) -> dict[str, Any]:
    user_prompt = format_batch_markdown(packet)
    scene_ids = [s["scene_id"] for s in packet.get("scenes", [])]
    user_prompt += f"\n\nTarget scene_ids: {json.dumps(scene_ids)}\nReturn ONLY valid JSON."

    if provider == "ollama":
        mdl = model or os.environ.get("OLLAMA_MODEL", "llama3.1")
        url = ollama_url.rstrip("/") + "/api/chat"
        resp = _post_json(
            url,
            {
                "model": mdl,
                "stream": False,
                "format": "json",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers={},
        )
        content = resp["message"]["content"]
        return _extract_json_block(content)

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Or omit --provider and use Session Mode directly in Antigravity / Claude Code.")
        mdl = model or "gemini-2.5-pro"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
        resp = _post_json(
            url,
            {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            headers={},
        )
        content = resp["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_json_block(content)

    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set. Or use Session Mode directly in Antigravity / Claude Code.")
        mdl = model or "gpt-4o"
        resp = _post_json(
            "https://api.openai.com/v1/chat/completions",
            {
                "model": mdl,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        content = resp["choices"][0]["message"]["content"]
        return _extract_json_block(content)

    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Or use Session Mode directly in Claude Code / Antigravity.")
        mdl = model or "claude-sonnet-4-20250514"
        resp = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": mdl,
                "max_tokens": 8192,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        content = "".join(block.get("text", "") for block in resp.get("content", []) if block.get("type") == "text")
        return _extract_json_block(content)

    raise ValueError(f"Unsupported provider: {provider}")
