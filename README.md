# Startup Sourcing Pipeline

**An ML + LLM-agent pipeline that turns a database of thousands of startups into a short, ranked list with cited research behind each pick.**

I built this during my data science internship at an early-stage VC firm. Analysts there spent hours scanning company databases by hand. This pipeline does the first pass for them: it benchmarks every company against its real peers, learns from the team's past decisions which companies they want to see, and then sends a research agent to check the top names against the fund's thesis, with a source for every claim.

> This public version uses **synthetic data** and a **generic example thesis**. The firm's data, labels, deal lists and outputs are not included.

---

## How it works

```mermaid
flowchart LR
    A[Harmonic API<br/>saved search] -->|paginated GraphQL,<br/>checkpoint/resume| B[Company universe<br/>~200k rows]
    B --> C[Peer benchmarking<br/>same stage + sector<br/>→ percentiles]
    C --> D[AdaBoost model<br/>trained on past<br/>team decisions]
    D -->|top-ranked| E[Research agent<br/>web search → LLM]
    E --> F[Fit / pass verdict<br/>+ rationale + citations]
```

| Stage | What it does | Why it matters |
|---|---|---|
| **1. Pull** ([`harmonic_client.py`](src/sourcing/harmonic_client.py)) | Pages through a Harmonic saved search over GraphQL. Each page is checkpointed to JSONL along with its cursor, then the nested traction data is flattened into one row per company. | Pulls of 200k companies hit rate limits and network errors. Checkpointing lets a pull that crashes halfway resume where it stopped instead of starting over. |
| **2. Benchmark** ([`features.py`](src/sourcing/features.py)) | Compares each company only with its peers (same stage and at least one shared sector) and converts 24 traction metrics (headcount, web traffic, LinkedIn followers over 30 and 90 days, plus funding) into percentiles within that peer set. This step is vectorized in NumPy. | "+40 employees" is huge for a seed-stage fintech and noise for a Series C company. Percentiles make metrics comparable across stages and sectors. |
| **3. Rank** ([`model.py`](src/sourcing/model.py)) | An AdaBoost classifier trained on companies the team previously flagged or passed on. It outputs P(team wants to look). | Captures the team's actual taste, which beats a hand-tuned scoring rule (see results). |
| **4. Research** ([`research_agent.py`](src/sourcing/research_agent.py)) | For top-ranked companies, the agent runs 5 targeted web searches (overview, funding, customers, market size, competitors), dedupes them into a numbered source list, and asks an LLM for a JSON verdict against a configurable thesis. Citations the model invents are dropped. | Analysts get a verdict they can audit, with every claim linked to a real source. |

## Results

On the firm's real labeled set (**483 companies**, roughly balanced), 5-fold cross-validated:

| Model | ROC AUC | Accuracy |
|---|---|---|
| **AdaBoost on peer percentiles** | **0.95** | **0.89** |

On the included synthetic data, which is deliberately noisier, the model reaches **0.80 AUC**, compared with **0.75** for the rules-based baseline (5 points for every metric above the 75th percentile):

![ROC curve and feature importances](docs/model_results.png)

Short-term momentum (30- and 90-day changes in web traffic and headcount) matters much more than absolute size. That matches how early-stage investors say they screen.

## Quickstart

```bash
git clone https://github.com/charles-ding/startup-sourcing-pipeline && cd startup-sourcing-pipeline
pip install -r requirements.txt
export PYTHONPATH=src

# rank 25 candidate companies using the synthetic sample data (no API keys needed)
python -m sourcing.cli rank --universe data/sample_universe.csv \
    --labels data/sample_labels.csv --candidates data/sample_candidates.csv

# research the top 10 against config/thesis.yaml (needs OPENAI_API_KEY + TAVILY_API_KEY)
python -m sourcing.cli research --universe data/sample_universe.csv --top 10

# pull your own universe from Harmonic (needs HARMONIC_API_KEY)
python -m sourcing.cli pull --search-id <saved-search-id> --out data/universe.csv
```

Or open [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) for the full pipeline with charts.

Copy `.env.example` to `.env` for API keys. Keys are only read from the environment, never from code.

## Example agent output

```json
{
  "company": "…",
  "fit": true,
  "rationale": "Payments infrastructure for mid-market B2B with $1B+ TAM [2]; raised Series A in 2025 [1].",
  "confidence": "medium",
  "sources": [{"title": "…", "url": "…"}, {"title": "…", "url": "…"}]
}
```

## Design notes

- **Peers instead of global rankings.** Global percentiles mostly measure stage: every Series B company looks great next to seed companies. Comparing within a peer set isolates momentum.
- **Out-of-fold metrics only.** Every number above comes from predictions on companies the model never saw while training.
- **Structured output plus validation.** The LLM runs in JSON mode. Any citation index that doesn't match a real source is dropped, and a failed search or model call degrades that one company instead of crashing the batch.
- **Thesis as config.** The investment strategy lives in [`config/thesis.yaml`](config/thesis.yaml), so the agent works for any fund.

## Limitations and next steps

- Labels reflect one team's past decisions, so the model learns their biases along with their taste.
- Traction data from vendors is noisy and missing for many companies. Missing percentiles are currently filled with 0.
- Next steps: let the agent decide which searches to run instead of using a fixed query set, cache search results, and add an eval set of hand-graded verdicts to measure agent accuracy.

## Repo layout

```
src/sourcing/        harmonic_client · features · model · research_agent · cli
notebooks/           walkthrough.ipynb, which runs end to end on the sample data
data/                synthetic sample universe, labels and candidates
scripts/             synthetic data generator, notebook builder
tests/               pytest suite (offline; search and LLM are mocked)
config/thesis.yaml   example investment thesis
```

Run tests with `PYTHONPATH=src pytest`.
