"""Stage 1 — Pull company + traction data from Harmonic's GraphQL API.

Pagination is checkpointed to disk (append-only JSONL + a cursor file), so a
long pull over a large saved search can crash halfway and resume exactly where
it stopped instead of re-fetching everything.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

logger = logging.getLogger(__name__)

API_URL = "https://api.harmonic.ai/graphql"
METRICS = ["headcount", "webTraffic", "linkedinFollowerCount"]

_METRIC_FIELDS = """
          latestMetricValue
          ago30d { value change percentChange }
          ago90d { value change percentChange }
"""

GRAPHQL_QUERY = f"""
query SavedSearchCompanies($idOrUrn: String!, $cursor: String, $size: Int) {{
  getCompaniesWithMetadataInSavedSearchesByIdOrUrn(idOrUrn: $idOrUrn, cursor: $cursor, size: $size) {{
    companies {{
      id
      name
      description
      stage
      website {{ url }}
      tagsV2 {{ type displayValue }}
      funding {{ fundingTotal numFundingRounds }}
      fundingPerEmployee
      tractionMetrics {{
        headcount {{ {_METRIC_FIELDS} }}
        webTraffic {{ {_METRIC_FIELDS} }}
        linkedinFollowerCount {{ {_METRIC_FIELDS} }}
      }}
    }}
    pageInfo {{ hasNext next }}
    count
  }}
}}
"""


def _headers() -> Dict[str, str]:
    key = os.environ.get("HARMONIC_API_KEY")
    if not key:
        raise RuntimeError("Set HARMONIC_API_KEY (see .env.example)")
    return {"Content-Type": "application/json", "Accept": "application/json", "apikey": key}


def _session(max_retries: int, backoff: float) -> requests.Session:
    sess = requests.Session()
    retries = Retry(
        total=max_retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("POST",),
        raise_on_status=False,
    )
    sess.mount("https://", HTTPAdapter(max_retries=retries))
    return sess


def fetch_saved_search(
    id_or_urn: str,
    size: int = 500,
    *,
    workdir: str | Path = "checkpoint",
    resume: bool = True,
    max_retries: int = 3,
    backoff: float = 1.5,
) -> List[Dict[str, Any]]:
    """Fetch every page of a Harmonic saved search, checkpointing as it goes.

    Each page is appended to ``<workdir>/pages.jsonl`` and the *next* cursor is
    written to ``<workdir>/state.json`` after every page. Re-running with
    ``resume=True`` picks up from the saved cursor.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pages_path, state_path = workdir / "pages.jsonl", workdir / "state.json"

    cursor: Optional[str] = None
    pages_written = 0
    if resume and state_path.exists():
        st = json.loads(state_path.read_text())
        if st.get("id_or_urn") == id_or_urn and st.get("size") == size:
            cursor, pages_written = st.get("cursor"), int(st.get("pages_written", 0))
            logger.info("Resuming from page %d", pages_written)

    def save_state(next_cursor: Optional[str]) -> None:
        state_path.write_text(json.dumps({
            "cursor": next_cursor, "pages_written": pages_written,
            "id_or_urn": id_or_urn, "size": size, "ts": int(time.time()),
        }))

    sess, headers, pages = _session(max_retries, backoff), _headers(), []
    while True:
        try:
            resp = sess.post(
                API_URL,
                headers=headers,
                json={"query": GRAPHQL_QUERY,
                      "variables": {"idOrUrn": id_or_urn, "cursor": cursor, "size": size}},
                timeout=60,
            )
            resp.raise_for_status()
            payload = (resp.json().get("data") or {}).get(
                "getCompaniesWithMetadataInSavedSearchesByIdOrUrn") or {}
        except Exception:
            save_state(cursor)
            logger.exception("Fetch failed at cursor=%s; state saved for resume", cursor)
            raise

        with pages_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
        pages.append(payload)
        pages_written += 1

        info = payload.get("pageInfo") or {}
        next_cursor = info.get("next") if info.get("hasNext") else None
        save_state(next_cursor)
        logger.info("Fetched page %d", pages_written)
        if next_cursor is None:
            return pages
        cursor = next_cursor


def load_checkpoint(workdir: str | Path = "checkpoint") -> List[Dict[str, Any]]:
    """Reload previously fetched pages without hitting the API."""
    path = Path(workdir) / "pages.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _snake(name: str) -> str:
    return "".join(f"_{c.lower()}" if c.isupper() else c for c in name).lstrip("_")


def normalize_companies(pages: List[Dict[str, Any]]) -> pd.DataFrame:
    """Flatten nested GraphQL pages into one row per company."""
    records = []
    for page in pages:
        for comp in page.get("companies") or []:
            funding = comp.get("funding") or {}
            row = {
                "company_id": comp.get("id"),
                "company_name": comp.get("name"),
                "description": comp.get("description"),
                "url": (comp.get("website") or {}).get("url"),
                "stage": comp.get("stage"),
                "industry": [t.get("displayValue") for t in comp.get("tagsV2") or []
                             if (t or {}).get("type") == "MARKET_VERTICAL"],
                "funding_per_employee": comp.get("fundingPerEmployee"),
                "funding_total": funding.get("fundingTotal"),
                "num_funding_rounds": funding.get("numFundingRounds"),
            }
            traction = comp.get("tractionMetrics") or {}
            for metric in METRICS:
                m, key = traction.get(metric) or {}, _snake(metric)
                row[f"{key}_latest"] = m.get("latestMetricValue")
                for window in ("30d", "90d"):
                    w = m.get(f"ago{window}") or {}
                    row[f"{key}_{window}_value"] = w.get("value")
                    row[f"{key}_{window}_change"] = w.get("change")
                    row[f"{key}_{window}_percent_change"] = w.get("percentChange")
            records.append(row)
    return pd.DataFrame.from_records(records)
