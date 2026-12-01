import numpy as np
import pandas as pd
import pytest

from sourcing import features, research_agent as ra
from sourcing.harmonic_client import normalize_companies


@pytest.fixture
def universe():
    df = pd.DataFrame({
        "company_id": [1, 2, 3, 4, 5],
        "company_name": ["A", "B", "C", "D", "E"],
        "url": ["https://www.a.com/", "b.com", "www.c.com", "d.com", "e.com"],
        "stage": ["SEED", "SEED", "SEED", "SEED", "SERIES_A"],
        "industry": [["Fintech"], ["Fintech", "AI"], ["AI"], ["Health"], ["Fintech"]],
        "headcount_latest": [10, 20, 30, 40, 50],
        "web_traffic_latest": [100, np.nan, 300, 400, 500],
    })
    df["_host"] = df["url"].map(features.normalize_url)
    return df


def test_normalize_url():
    assert features.normalize_url("https://www.Foo-Bar.com/baz/") == "foo-bar.com"
    assert features.normalize_url("foo.io") == "foo.io"


def test_peer_set_same_stage_and_shared_tag(universe):
    target = features.find_company(universe, "a.com")
    peers = features.peer_set(universe, target)
    # B shares Fintech; C (AI only) and D (Health) don't; E is a different stage
    assert set(peers.company_name) == {"A", "B"}


def test_percentiles_ignore_missing_values(universe):
    _, pct = features.percentiles_vs_peers(universe, "b.com")
    # B's peers are A (Fintech) and C (AI); headcounts 10, 20, 30 -> B is at 2/3
    assert pct.loc["headcount_latest", "percentile"] == pytest.approx(200 / 3)
    assert np.isnan(pct.loc["web_traffic_latest", "percentile"])  # B has no traffic value


def test_unknown_company_is_skipped(universe, capsys):
    rows = features.feature_rows(universe, ["a.com", "nope.com"])
    assert list(rows.company) == ["A"]
    assert "nope.com" in capsys.readouterr().out


def test_normalize_companies_flattens_graphql():
    page = {"companies": [{
        "id": 7, "name": "X", "stage": "SEED", "website": {"url": "x.com"},
        "tagsV2": [{"type": "MARKET_VERTICAL", "displayValue": "Fintech"}, {"type": "OTHER", "displayValue": "z"}],
        "funding": {"fundingTotal": 1e6, "numFundingRounds": 1},
        "tractionMetrics": {"headcount": {"latestMetricValue": 12, "ago90d": {"percentChange": 50.0}}},
    }]}
    row = normalize_companies([page]).iloc[0]
    assert row.industry == ["Fintech"]
    assert row.headcount_90d_percent_change == 50.0
    assert pd.isna(row.web_traffic_latest)


def test_dedupe_sources():
    docs = ra.dedupe_sources([
        {"url": "u1", "title": "t", "content": "hello"},
        {"url": "u1", "title": "t", "content": "dup"},
        {"url": "u2", "title": "t", "content": "   "},
    ])
    assert [d["url"] for d in docs] == ["u1"]


@pytest.mark.parametrize("raw,fit", [
    ('{"fit": true, "rationale": "Big market [1]", "citations": [1]}', True),
    ('```json\n{"fit": "false", "rationale": "Consumer", "citations": []}\n```', False),
    ("not json at all", None),
])
def test_parse_verdict(raw, fit):
    assert ra.parse_verdict(raw)["fit"] is fit


def test_agent_drops_hallucinated_citations():
    thesis = ra.Thesis("Test", ["fintech"], ["B2B"])
    fake_search = lambda q: [{"url": "https://src.example", "title": "Src", "content": "Raised $10M"}]
    fake_llm = lambda msgs: '{"fit": true, "rationale": "Funded [1]", "confidence": "high", "citations": [1, 9]}'
    v = ra.evaluate("Acme", "payments API", thesis, fake_llm, search=fake_search)
    assert v.fit is True
    assert v.sources == [{"title": "Src", "url": "https://src.example"}]  # [9] doesn't exist -> dropped
