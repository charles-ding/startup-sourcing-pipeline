"""Stage 3 — Web-research agent that writes a cited fit verdict.

For each shortlisted company the agent:
  1. runs targeted web searches (overview, funding, product, customers,
     market, competitors) via Tavily,
  2. dedupes and trims the results into a numbered source list,
  3. asks an LLM to judge fit against a configurable investment thesis and
     return strict JSON with a decision, a one-line rationale, and the
     source numbers it relied on,
  4. validates the citations (drops any index that doesn't exist) and maps
     them back to real URLs so every verdict is auditable.

The thesis lives in ``config/thesis.yaml`` so the same agent works for any
fund's strategy.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import requests
import yaml

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
Doc = Dict[str, str]
LLMFn = Callable[[List[Dict[str, str]]], str]


# ── Thesis ────────────────────────────────────────────────────────────────────
@dataclass
class Thesis:
    name: str
    sectors: List[str]
    criteria: List[str]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Thesis":
        return cls(**yaml.safe_load(Path(path).read_text()))

    def describe(self) -> str:
        return (f"Sectors: {', '.join(self.sectors)}.\n"
                + "\n".join(f"- {c}" for c in self.criteria))


# ── Tools ─────────────────────────────────────────────────────────────────────
def web_search(query: str, max_results: int = 4, retries: int = 3) -> List[dict]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("Set TAVILY_API_KEY (see .env.example)")
    for attempt in range(retries):
        try:
            r = requests.post(TAVILY_URL, json={"api_key": key, "query": query,
                                                "max_results": max_results}, timeout=20)
            if r.status_code == 429 and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json().get("results", [])
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return []


def dedupe_sources(results: List[dict], max_chars: int = 12_000, snippet_chars: int = 4_000) -> List[Doc]:
    """Dedupe by URL, drop empty snippets, and cap total context size."""
    seen, docs, total = set(), [], 0
    for r in results:
        url = r.get("url") or ""
        snippet = (r.get("content") or "")[:snippet_chars]
        h = hashlib.md5(url.encode()).hexdigest()
        if not url or h in seen or not snippet.strip():
            continue
        seen.add(h)
        docs.append({"url": url, "title": r.get("title") or "", "snippet": snippet})
        total += len(snippet)
        if total >= max_chars:
            break
    return docs


def research(name: str, description: str, search: Callable[[str], List[dict]] = web_search) -> List[Doc]:
    queries = [
        f"{name} company overview",
        f"{name} funding news",
        f"{name} product customers case study",
        f"{description[:300]} market size",
        f"{description[:300]} competitors",
    ]
    results: List[dict] = []
    for q in queries:
        try:
            results.extend(search(q))
        except Exception as e:  # one failed query shouldn't sink the company
            logger.warning("search failed for %r: %s", q, e)
    return dedupe_sources(results)


# ── Prompt + parsing ──────────────────────────────────────────────────────────
SYSTEM = ("You are a venture capital analyst. Be concise, factual and decisive. "
          "Only claim what the sources support, and cite them by number.")


def build_messages(name: str, description: str, docs: List[Doc], thesis: Thesis) -> List[Dict[str, str]]:
    sources = "\n".join(f"[{i}] {d['title']} — {d['url']}\n{d['snippet']}\n"
                        for i, d in enumerate(docs, 1)) or "(no sources found)"
    user = f"""Evaluate whether this company fits the {thesis.name} investment thesis.

THESIS
{thesis.describe()}

COMPANY
{name}: {description}

SOURCES
{sources}

Respond with JSON only:
{{"fit": true|false,
  "rationale": "<= 25 words, with inline citations like [1]",
  "confidence": "low"|"medium"|"high",
  "citations": [source numbers used]}}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(raw: str) -> dict:
    """Parse model JSON; tolerate code fences and stray text around the object."""
    m = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        obj = json.loads(m.group(0) if m else raw)
    except (json.JSONDecodeError, AttributeError):
        return {"fit": None, "rationale": f"Unparseable model output: {raw[:120]}",
                "confidence": "low", "citations": []}
    fit = obj.get("fit")
    if isinstance(fit, str):
        fit = fit.strip().lower() in {"true", "1", "yes"}
    return {"fit": fit, "rationale": str(obj.get("rationale", "")).strip(),
            "confidence": obj.get("confidence", "low"),
            "citations": [c for c in obj.get("citations") or [] if isinstance(c, int)]}


def openai_llm(model: str = "gpt-4o-mini") -> LLMFn:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from the environment

    def call(messages: List[Dict[str, str]]) -> str:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0.1, max_tokens=400,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""

    return call


# ── Agent ─────────────────────────────────────────────────────────────────────
@dataclass
class Verdict:
    company: str
    fit: Optional[bool]
    rationale: str
    confidence: str
    sources: List[Doc] = field(default_factory=list)


def evaluate(name: str, description: str, thesis: Thesis, llm: LLMFn,
             search: Callable[[str], List[dict]] = web_search) -> Verdict:
    docs = research(name, description, search)
    try:
        parsed = parse_verdict(llm(build_messages(name, description, docs, thesis)))
    except Exception as e:
        logger.exception("LLM call failed for %s", name)
        return Verdict(name, None, f"Model error: {e}", "low")
    cited = [docs[i - 1] for i in parsed["citations"] if 1 <= i <= len(docs)]
    return Verdict(name, parsed["fit"], parsed["rationale"], parsed["confidence"],
                   [{"title": d["title"], "url": d["url"]} for d in cited])
