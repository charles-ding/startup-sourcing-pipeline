"""Generate a synthetic company universe + labels so the pipeline runs end to end
without a Harmonic subscription or any proprietary data.

Each fake company has a hidden "momentum" score that drives its growth metrics
(with lots of noise); labels are drawn from that same hidden score, so a good
model should recover a real but imperfect signal — similar to the real task.

    python scripts/make_synthetic_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
OUT = Path(__file__).resolve().parents[1] / "data"

STAGES = ["SEED", "SERIES_A", "SERIES_B"]
STAGE_SCALE = {"SEED": 1.0, "SERIES_A": 3.0, "SERIES_B": 8.0}
INDUSTRIES = ["Fintech", "Enterprise Software", "Data Infrastructure", "Cybersecurity",
              "Healthtech", "Supply Chain", "Consumer", "Climate"]
PRE = ["Nex", "Lum", "Ver", "Quil", "Arc", "Sol", "Cor", "Tal", "Zen", "Ori", "Kai", "Bry", "Fen", "Hal", "Mira",
       "Pax", "Rho", "Sev", "Tor", "Vey", "Wyn", "Ux", "Dal", "Eko", "Gry"]
POST = ["ora", "ient", "ix", "ara", "wise", "ly", "on", "eo", "ana", "ify", "able", "ro"]
SUFFIX = ["Labs", "AI", "Systems", "HQ", "Cloud", "Health", "Pay", "Works", "Data", "Logic", "Grid", "Stack"]


def company_names(n: int) -> list[str]:
    assert n <= len(PRE) * len(POST) * len(SUFFIX) // 2, "not enough name combinations"
    names = set()
    while len(names) < n:
        names.add(f"{RNG.choice(PRE)}{RNG.choice(POST)} {RNG.choice(SUFFIX)}")
    return sorted(names)


def main(n: int = 1500, n_labeled: int = 480) -> None:
    names = company_names(n)
    stage = RNG.choice(STAGES, n, p=[0.5, 0.35, 0.15])
    scale = np.array([STAGE_SCALE[s] for s in stage])
    momentum = RNG.normal(0, 1, n)  # hidden quality signal

    def noisy(base, signal_weight, noise=1.0):
        return base * np.exp(signal_weight * momentum + RNG.normal(0, noise, n))

    headcount = np.round(noisy(12 * scale, 0.3, 0.6)).clip(2)
    web = np.round(noisy(8_000 * scale, 0.5, 0.9))
    li = np.round(noisy(1_500 * scale, 0.4, 0.8))
    funding = np.round(noisy(2.5e6 * scale, 0.35, 0.7), -4)

    df = pd.DataFrame({
        "company_id": np.arange(100_000, 100_000 + n),
        "company_name": names,
        "description": [f"{nm} builds software for {RNG.choice(INDUSTRIES).lower()} teams." for nm in names],
        "url": [f"www.{nm.lower().replace(' ', '-')}.example" for nm in names],
        "stage": stage,
        "industry": [[str(x) for x in RNG.choice(INDUSTRIES, RNG.integers(1, 3), replace=False)] for _ in range(n)],
        "funding_total": funding,
        "num_funding_rounds": RNG.integers(1, 3, n) + (scale > 1) + (scale > 3),
        "funding_per_employee": np.round(funding / headcount),
        "headcount_latest": headcount,
        "web_traffic_latest": web,
        "linkedin_follower_count_latest": li,
    })
    for col, w in [("headcount", 0.9), ("web_traffic", 1.0), ("linkedin_follower_count", 0.8)]:
        latest = df[f"{col}_latest"].to_numpy()
        for window, horizon in [("30d", 0.35), ("90d", 1.0)]:
            pct = (horizon * (8 + 18 * w * momentum + RNG.normal(0, 14, n))).round(2)
            prev = np.round(latest / (1 + pct / 100)).clip(1)
            df[f"{col}_{window}_value"] = prev
            df[f"{col}_{window}_change"] = latest - prev
            df[f"{col}_{window}_percent_change"] = pct
    # sprinkle missing data like the real feed has
    for col in ["web_traffic_30d_value", "web_traffic_90d_percent_change", "funding_per_employee"]:
        df.loc[RNG.random(n) < 0.06, col] = np.nan

    idx = RNG.choice(n, n_labeled, replace=False)
    p_like = 1 / (1 + np.exp(-(2.2 * momentum[idx] + RNG.normal(0, 0.8, n_labeled))))
    labels = pd.DataFrame({"url": df.loc[idx, "url"].to_numpy(),
                           "label": (RNG.random(n_labeled) < p_like).astype(int)})

    candidates = df.drop(index=idx).sample(25, random_state=3)["url"]

    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "sample_universe.csv", index=False)
    labels.to_csv(OUT / "sample_labels.csv", index=False)
    candidates.to_csv(OUT / "sample_candidates.csv", index=False)
    print(f"wrote {len(df)} companies, {len(labels)} labels ({labels.label.mean():.0%} positive), "
          f"{len(candidates)} candidates -> {OUT}")


if __name__ == "__main__":
    main()
