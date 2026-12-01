"""Stage 2a — Peer benchmarking.

A raw metric like "headcount grew 40 people" means nothing without context:
that's huge for a seed-stage fintech and noise for a Series C one. So every
company is compared only against its *peer set* (same stage, at least one
shared industry tag), and each metric is converted to a percentile within
that peer set. Those percentiles are the model's features.
"""

from __future__ import annotations

import ast
from typing import Iterable, List, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd

EXCLUDE_NUMERIC = {"company_id"}


def normalize_url(url: str) -> str:
    """``https://www.foo-bar.com/baz/`` -> ``foo-bar.com``."""
    url = str(url or "")
    host = (urlparse(url if "://" in url else "//" + url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def load_universe(path: str) -> pd.DataFrame:
    """Load a company universe CSV, parsing the list-valued ``industry`` column."""
    df = pd.read_csv(path)
    df["industry"] = df["industry"].apply(
        lambda v: v if isinstance(v, list) else (ast.literal_eval(v) if isinstance(v, str) and v.startswith("[") else [])
    )
    df["_host"] = df["url"].map(normalize_url)
    return df


def metric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.select_dtypes("number").columns if c not in EXCLUDE_NUMERIC]


def find_company(universe: pd.DataFrame, identifier: str) -> pd.Series:
    host = normalize_url(identifier)
    hosts = universe["_host"] if "_host" in universe else universe["url"].map(normalize_url)
    match = universe.loc[hosts == host]
    if match.empty:
        raise KeyError(f"Company '{identifier}' not found in universe")
    return match.iloc[0]


def peer_set(universe: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Companies at the same stage sharing at least one industry tag."""
    tags = set(target["industry"])
    same_stage = universe["stage"] == target["stage"]
    overlap = universe["industry"].apply(lambda inds: bool(tags & set(inds)))
    return universe.loc[same_stage & overlap]


def percentiles_vs_peers(universe: pd.DataFrame, identifier: str) -> Tuple[pd.Series, pd.DataFrame]:
    """Return (target row, DataFrame[metric -> percentile, value]).

    Vectorized O(n·m): for each metric, percentile = share of peers with a
    finite value <= the target's value. NaNs are ignored per metric.
    """
    target = find_company(universe, identifier)
    peers = peer_set(universe, target)
    cols = metric_columns(universe)

    A = peers[cols].to_numpy(dtype=np.float64)
    t = target[cols].to_numpy(dtype=np.float64)
    valid = np.isfinite(A)
    pct = ((A <= t) & valid).sum(axis=0) / valid.sum(axis=0).clip(min=1) * 100.0
    pct = np.where(np.isfinite(t), pct, np.nan)  # missing metric -> missing percentile

    out = pd.DataFrame({"percentile": pct, "value": t}, index=cols)
    out.attrs["n_peers"] = len(peers)
    return target, out


def threshold_score(percentiles: pd.DataFrame, threshold: float = 75.0, points: float = 5.0) -> float:
    """Simple rules-based baseline: ``points`` for every metric above the threshold."""
    return float((percentiles["percentile"] > threshold).sum() * points)


def feature_rows(universe: pd.DataFrame, identifiers: Iterable[str]) -> pd.DataFrame:
    """Build the model feature matrix (one row of peer percentiles per company).

    Companies that can't be found are skipped with a warning rather than
    aborting the batch.
    """
    rows = []
    for ident in identifiers:
        try:
            target, pct = percentiles_vs_peers(universe, ident)
        except KeyError as e:
            print(f"[skip] {e}")
            continue
        row = {"company": target["company_name"], "url": target["url"],
               "n_peers": pct.attrs["n_peers"], "baseline_score": threshold_score(pct)}
        row.update({f"{m}_pct": p for m, p in pct["percentile"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def feature_names(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.endswith("_pct")]
