"""Command-line entry point.

    python -m sourcing.cli pull     --search-id <harmonic saved search> --out data/universe.csv
    python -m sourcing.cli rank     --universe data/sample_universe.csv --labels data/sample_labels.csv \
                                    --candidates data/sample_candidates.csv --out ranked.csv
    python -m sourcing.cli research --ranked ranked.csv --universe data/sample_universe.csv --top 10
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict

import pandas as pd

from . import features, model


def cmd_pull(args):
    from .harmonic_client import fetch_saved_search, normalize_companies

    pages = fetch_saved_search(args.search_id, size=args.page_size, workdir=args.checkpoint)
    df = normalize_companies(pages)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df):,} companies -> {args.out}")


def cmd_rank(args):
    universe = features.load_universe(args.universe)
    labels = pd.read_csv(args.labels)
    train_rows = features.feature_rows(universe, labels["url"]).merge(
        labels.assign(url=labels["url"]), on="url")
    m = model.train(train_rows)
    print("Cross-validated:", {k: round(v, 3) for k, v in m.cv_metrics.items()})

    cands = pd.read_csv(args.candidates).iloc[:, 0]
    scored = features.feature_rows(universe, cands)
    scored.insert(2, "p_look", m.predict_proba(scored).round(3))
    scored = scored.sort_values("p_look", ascending=False)
    scored.to_csv(args.out, index=False)
    print(scored[["company", "url", "p_look", "baseline_score"]].head(10).to_string(index=False))


def cmd_research(args):
    from .research_agent import Thesis, evaluate, openai_llm

    ranked = pd.read_csv(args.ranked).head(args.top)
    universe = features.load_universe(args.universe)
    thesis, llm = Thesis.from_yaml(args.thesis), openai_llm(args.model)
    out = []
    for _, row in ranked.iterrows():
        desc = features.find_company(universe, row["url"])["description"]
        v = evaluate(row["company"], str(desc), thesis, llm)
        print(f"{'✅' if v.fit else '❌'} {v.company}: {v.rationale}")
        out.append({**asdict(v), "p_look": row["p_look"]})
    pd.DataFrame(out).to_json(args.out, orient="records", indent=2)
    print(f"Saved verdicts -> {args.out}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="sourcing")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("pull", help="Pull a Harmonic saved search into a CSV")
    s.add_argument("--search-id", required=True)
    s.add_argument("--page-size", type=int, default=500)
    s.add_argument("--checkpoint", default="checkpoint")
    s.add_argument("--out", default="data/universe.csv")
    s.set_defaults(fn=cmd_pull)

    s = sub.add_parser("rank", help="Train on labels and rank candidate companies")
    s.add_argument("--universe", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--candidates", required=True)
    s.add_argument("--out", default="ranked.csv")
    s.set_defaults(fn=cmd_rank)

    s = sub.add_parser("research", help="Run the research agent on the top-ranked companies")
    s.add_argument("--ranked", default="ranked.csv")
    s.add_argument("--universe", required=True)
    s.add_argument("--thesis", default="config/thesis.yaml")
    s.add_argument("--model", default="gpt-4o-mini")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--out", default="verdicts.json")
    s.set_defaults(fn=cmd_research)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
