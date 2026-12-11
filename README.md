# Disruption Radar: LLM-powered supply chain risk monitoring

Disruption Radar reads the news and global hazard alerts, uses a large language model to pull out
supply-chain disruption events (port strikes, canal closures, attacks on shipping, cyclones, ...),
places them on a model of a global shipping network, and scores which **routes, ports and product
lines** are at risk. Every score can be traced back, step by step, to the articles behind it.

![Dashboard](docs/dashboard.gif)

*Dashboard on 11 December 2026: real GDELT/GDACS events from 5-11 December (extracted with the local
Qwen 2.5 14B model) put the two Jebel Ali lanes that pass the Strait of Hormuz at MEDIUM risk.*

> **The companies, suppliers and product lines in this project are fictional.**
> "Indus Circuit Imports", "Rheinmark Auto Components", "Bluewater Home Goods" and the 16 suppliers
> in `data/network/` are invented (synthetic) for demonstration; any resemblance to real firms is
> coincidental. Ports, chokepoints and shipping lanes are real places with approximate coordinates.
> The news and hazard data are real.

## What it does

| Stage | What happens | Code |
|---|---|---|
| Supply network | 45 ports, 8 chokepoints, 27 shipping lanes (each listing the chokepoints it passes), 16 suppliers, 3 companies with 11 product lines, as a NetworkX knowledge graph | `src/graph.py`, `data/network/` |
| Ingestion | Last 7 days of news from the GDELT 2.0 DOC API and hazard alerts from the GDACS RSS feed (both free), cached in SQLite | `src/ingest.py` |
| Pre-filter | Keyword + place filter on headlines; GDACS alerts kept only if near a network node. Only survivors are sent to the LLM | `src/ingest.py` |
| Extraction | LLM returns strict JSON validated with Pydantic: event type, location, lat/lon, affected entities, severity 1-5, expected duration, confidence, source URL, publish time. Claude Haiku 5.5 by default, any local Ollama model as fallback; GDACS alerts are converted by rules (no LLM cost) | `src/extract.py` |
| Resolution | Location name → graph node by alias, fuzzy match, then geodistance to the nearest port/chokepoint within a radius that depends on the hazard | `src/graph.py` |
| De-duplication | Reports of the same incident (same type, same node, within 72 h) are merged; confidence rises with independent sources | `src/extract.py` |
| Risk scoring | severity × confidence × recency decay at each node, propagated chokepoint → lane → supplier → product line → company, with an explanation for every score | `src/risk.py` |
| Dashboard | Map of ports, lanes coloured by risk and events; ranked product lines; event table with source links; filters; a "Why is this at risk?" panel | `app.py` |
| Evaluation | 50 labelled headlines (precision/recall for event type and location), publish-to-alert latency from live runs, cost per 1,000 articles | `eval/` |

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Free sources"]
        G[GDELT 2.0 DOC API<br/>news, last 7 days]
        H[GDACS RSS<br/>cyclones, floods, quakes]
    end
    G --> I[ingest.py<br/>fetch + retry/back-off]
    H --> I
    I --> DB[(SQLite cache<br/>articles)]
    DB --> F{Keyword / proximity<br/>pre-filter}
    F -- news --> L[LLM extraction<br/>Claude Haiku 5.5 or Ollama<br/>Pydantic-validated JSON]
    F -- hazard alerts --> R[Rule-based<br/>GDACS conversion]
    L --> RES[Location resolver<br/>alias · fuzzy · geodistance]
    R --> RES
    N[(Supply network<br/>NetworkX graph<br/>ports · chokepoints · lanes<br/>suppliers · products)] --> RES
    RES --> D[De-duplicate<br/>event clusters]
    D --> S[risk.py<br/>node risk → lanes → suppliers<br/>→ product lines → companies]
    N --> S
    S --> A[(alerts + explanations)]
    S --> UI[Streamlit + pydeck dashboard]
    A --> UI
```

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Choose an LLM (either works; the pipeline picks Claude when credentials exist, otherwise Ollama):

```bash
export ANTHROPIC_API_KEY=...                 # Claude Haiku 5.5 (default model)
# or, fully local and free:
ollama pull qwen2.5:14b                      # then add --provider ollama below (needs ~10 GB RAM;
                                             # RADAR_OLLAMA_MODEL=qwen2.5:7b for smaller machines)
```

**Run the pipeline** (ingest last 7 days → extract → resolve → de-duplicate → score):

```bash
python -m src.pipeline --budget-usd 1
```

**Launch the dashboard:**

```bash
streamlit run app.py
```

To look around without running the pipeline, open the snapshot of the 5-11 December 2026 run that ships
with the repo:

```bash
RADAR_DB=data/sample/radar.db streamlit run app.py
```

Other useful commands:

```bash
python -m src.risk                                  # ranked, explained risk list in the terminal
python -m src.extract --show                        # latest extracted events
python -m src.pipeline --watch 15 --days 0.1        # live mode: poll every 15 minutes
python -m eval.run_eval --provider anthropic        # extraction evaluation (see below)
python -m eval.latency                              # publish-to-alert latency from live runs
pytest                                              # tests
```

Settings (model, effort, thresholds, radii, keyword lists) live in `src/config.py`; the main ones can be
overridden with environment variables (`RADAR_ANTHROPIC_MODEL`, `RADAR_OLLAMA_MODEL`, `RADAR_LLM_PROVIDER`,
`RADAR_DB`, `RADAR_LOOKBACK_DAYS`).

## How it works

### Supply network

`data/network/` holds the network as plain CSV/JSON so it is easy to inspect and edit:
`ports.csv` (with name aliases such as *JNPT / Nhava Sheva / Jawaharlal Nehru Port*), `chokepoints.csv`
(Suez, Panama, Malacca, Bab-el-Mandeb, Hormuz, Gibraltar, Dover Strait, Taiwan Strait, each with a spatial
extent), `lanes.json` (origin, destination, chokepoints passed, and sea waypoints for drawing),
`suppliers.csv`, `companies.json` and `supply_flows.csv` (which supplier ships which product on which lane,
and what share of the product's supply that flow is). `python -m src.graph` validates it (every lane's
chokepoints lie on its route, supplier ports match lane origins, shares sum to 1, ...) and exports
`graph.json`.

### Extraction

The LLM sees the headline (GDELT provides titles, not article text), the source domain and the publish
time, and must return JSON matching the `ArticleExtraction` Pydantic model (`src/extract.py`). With Claude
this uses structured outputs, so the response is guaranteed to parse; with Ollama the JSON schema is passed
as the output format and the result is validated the same way. The prompt defines each event type, a 1-5
severity rubric and how confident to be on headline-only evidence. Source URL and publish time are copied
from the article, never generated.

### Risk model

All scores are between 0 and 1.

| Level | Formula |
|---|---|
| Event at a node | `severity/5 × confidence × 0.5^(age / half_life) × match_weight` — half-life = expected duration (1-14 days, default 3); `match_weight` = 1 for named locations, falling with distance for coordinate matches |
| Port / chokepoint | noisy-OR over events at the node: `1 − Π(1 − rᵢ)` |
| Shipping lane | noisy-OR over its origin port, destination port and every chokepoint it passes through |
| Product line | `Σ share_f × lane_risk_f` over its supply flows = expected share of inbound volume on disrupted lanes |
| Supplier / company | worst lane the supplier ships on / worst product line of the company |

Levels: **HIGH** ≥ 0.40, **MEDIUM** ≥ 0.15, **LOW** ≥ 0.03. Each score carries a list of *drivers*
(event → node → lane → supplier flow) whose contributions add up to the score, which is what the
"Why is this at risk?" panel and the text explanations are built from, e.g.

> LED TV kits at Indus Circuit Imports: LOW risk (score 0.09) because lane Jebel Ali->Nhava Sheva (JNPT)
> (30% of supply, from Gulf Polymer Compounds) passes through Strait of Hormuz (event: fire explosion at
> Strait of Hormuz, severity 4/5, confidence 0.80, 1 source: "Five oil tankers catch fire in Strait of
> Hormuz, Iran says" https://peakoil.com/publicpolicy/five-oil-tankers-catch-fire-in-strait-of-hormuz-iran-says)

*(real output of `python -m src.risk` on 11 December 2026, with the local 14B model as extractor; the
company and supplier are fictional)*

![Why is this at risk?](docs/why_panel.png)

## Evaluation

### Extraction quality (50 labelled headlines)

`eval/labels.csv` holds 50 distinct GDELT headlines from the week of 5-10 December 2026, chosen
deterministically (hash order) from the article cache **without** applying the keyword pre-filter, and
labelled with: is it a supply-chain disruption, which event type (two types are accepted where both
are defensible, e.g. tankers that "explode" during attacks), and which network node it should map to.
9 of the 50 are disruptions. The `reviewed` column records which labels have been manually checked; the
results files report that count (currently 0 of 50), so treat the scores as provisional until it is 50. `python -m eval.run_eval` sends every headline to the model, resolves the
output exactly as the pipeline does, and writes the scores to `eval/results/` (per-article tables in the
`.md` files; the numbers below are generated by `python -m eval.summarize`, not typed in).

| model | detection precision | detection recall | event_type precision | event_type recall | location precision | location recall | median latency / headline | API cost / 1,000 headlines |
|---|---|---|---|---|---|---|---|---|
| `Qwen2.5-14B-Instruct-GGUF:Q4_K_M` | 100% (3/3) | 33% (3/9) | 100% (3/3) | 33% (3/9) | 100% (2/2) | 40% (2/5) | 10.3 s | $0 (local) |
| `Qwen2.5-7B-Instruct-GGUF:Q4_K_M` | 100% (2/2) | 22% (2/9) | 50% (1/2) | 11% (1/9) | 100% (2/2) | 40% (2/5) | 4.9 s | $0 (local) |

Counts are shown because the sample is small: a single headline moves recall by 11 points. Both local
models were run on a 4-core CPU with no GPU (Q4_K_M quantisation); the 14B latency includes some time
spent swapping models in memory.

What the numbers say:
- The local models are **precise but miss most disruptions**: every event they flagged was real, but they
  called "Three tankers attacked off UAE coast" (7B) or "Iran Escalating Attacks on Gulf Tankers" (both)
  non-disruptions. Recall is the weak point, and it is why the hosted model is the default.
- Location errors come mostly from headlines that name no place ("Iran claims 5 oil tankers have
  exploded") or name one outside the sample network.
- The keyword pre-filter kept 7 of the 9 disruptions (78% recall) while passing only 16 of 86 cached news
  articles (19%) and 1 of 256 hazard alerts to the next stage. Its two misses were a Black Sea security warning
  ("Ambrey Warns of Hazard from Drifting USVs...") and a tanker salvage story with no disruption keyword.

**Claude Haiku 5.5** (the default model) has not been scored here yet because this evaluation run had no API
key. To add it (about 50 short requests, a few cents):

```bash
export ANTHROPIC_API_KEY=...
python -m eval.run_eval --provider anthropic && python -m eval.summarize
```

### Publish-to-alert latency

`python -m eval.latency` measures, for articles that appear while the pipeline runs in live mode
(`--watch 15 --days 0.1`), the time from the source's publish timestamp to the moment the event is scored
(source lag + processing). Backfilled articles are excluded because their "latency" would only measure when
the pipeline was started.

**Status: not yet measured end to end.** The development run (two live cycles on 11 December 2026, from a
cloud server) produced no live samples: GDELT refused almost every request from that shared IP (HTTP 429 /
connection resets), and no new GDACS alert fell near the network during the window (only 1 of 256 alerts in
the previous week did). The raw output is in `eval/results/latency.json`.

What was measured:

| Component | Measured |
|---|---|
| Live pipeline cycle (ingest → extract → resolve → score) | 5.2 and 7.3 min, almost all of it waiting out GDELT rate limits (the cycle caps this at 5 min) |
| LLM extraction per headline, local CPU | median 4.9 s (Qwen 7B), 10.3 s (Qwen 14B) |
| Risk scoring of the whole network | 24-66 ms per run |

By design, detection time is bounded by GDELT's 15-minute index refresh + the polling interval (15 min) +
one cycle, i.e. **expected under an hour** for news. That is a design bound, not a measurement. To measure
it, run live mode for a day on a machine GDELT does not throttle and then run the latency script:

```bash
python -m src.pipeline --watch 15 --days 0.1     # leave running, e.g. 24 h
python -m eval.latency
```

## Cost

| | Cost per 1,000 headlines sent to the model | Measured? |
|---|---|---|
| Local Qwen 2.5 7B / 14B via Ollama | $0 in API fees (CPU time: ~5 s / ~10 s per headline) | yes |
| Claude Haiku 5.5 | ≈ $0.10-0.35 (estimate) | not yet; run `python -m eval.run_eval --provider anthropic` |
| GDELT, GDACS | free | — |

How the Haiku estimate is built: a request is the system prompt plus one headline, which the local models'
tokenizer counts at about 780 input tokens (Claude's tokenizer will differ somewhat). At $0.10 per million
input tokens that is ≈ $0.08 per 1,000 headlines, plus output at $0.50 per million tokens for the JSON and the
model's (low-effort) reasoning, assumed to be 50-500 tokens. Because the pre-filter passed about 19% of news
articles, the cost per 1,000 *ingested* articles is roughly a fifth of that. `--budget-usd` caps spend per
run, and every call's token usage and cost are stored in the `extractions` table, so the measured figure
replaces this estimate as soon as the model has been run.

## Limitations

- **Headlines only.** The GDELT API returns titles and URLs, not article text, so the LLM extracts from
  one line. Many headlines do not name a place ("Iran claims 5 oil tankers have exploded") or are ambiguous.
  Fetching article bodies would help recall but costs more tokens and needs per-site scraping.
- **Small, single-annotator evaluation set.** 50 headlines with 9 gold disruptions, most of them about one
  story (tanker attacks around the Strait of Hormuz), with a single set of labels. The precision/recall figures
  have wide uncertainty and say little about other event types.
- **The keyword pre-filter was refined on the same week of headlines** used for the evaluation sample, so
  its measured recall is optimistic.
- **Sample network.** 45 ports and 27 lanes with simplified routes; no inland legs (rail, truck), no
  inventory buffers or alternative sourcing. Events outside the network (e.g. the Black Sea) are extracted
  but cannot be scored.
- **Hand-set risk model.** Severity, confidence, half-lives, radii and HIGH/MEDIUM/LOW thresholds are
  reasoned defaults, not calibrated against observed delays (that would need e.g. AIS port-call data).
  LLM severity and confidence values are not calibrated probabilities.
- **GDACS alert levels measure humanitarian impact**, not port disruption; the mapping to severity is a
  heuristic.
- **Timestamps.** "Published" for news is GDELT's first-seen time, which can lag the original article.
  GDELT also rate-limits heavily (HTTP 429) from shared cloud IPs; ingestion retries with back-off and, in
  live mode, gives up after a time budget rather than delaying the rest of the pipeline.
- **Local models are much weaker** than the hosted model at this task (see Evaluation).

## Project structure

```
app.py                  Streamlit dashboard
src/config.py           settings, prices, keyword lists, thresholds
src/graph.py            supply network, validation, location resolver
src/ingest.py           GDELT + GDACS ingestion, pre-filter, SQLite cache
src/extract.py          Pydantic schema, Claude / Ollama extractors, GDACS rules, de-duplication
src/risk.py             risk scoring, propagation, explanations, alerts
src/pipeline.py         one-command pipeline (backfill or live --watch)
src/db.py               SQLite schema
data/network/           the (partly fictional) supply network
data/geo/               Natural Earth land outlines (public domain) for the offline map
data/sample/radar.db    snapshot of a real run (5-11 Dec 2026) for trying the dashboard
docs/                   screenshots
eval/labels.csv         50 labelled headlines
eval/run_eval.py        precision / recall, cost and latency per model
eval/latency.py         publish-to-alert latency from live runs
eval/results/           evaluation outputs (generated, not hand-edited)
tests/                  schema, graph/resolver, ingestion/clustering, risk-propagation and dashboard tests
```

## Project summary

An LLM pipeline (Python, Claude API or local Ollama, Pydantic, NetworkX, SQLite, Streamlit) that turns free
news and hazard feeds into explainable risk scores for 27 shipping lanes and 11 product lines across 45 ports
and 8 chokepoints. A keyword pre-filter cut LLM calls by 81% while keeping 78% of the disruptions in a
50-headline hand-labelled set, and every score traces back to the source articles behind it.

## Data sources and licences

- GDELT Project 2.0 DOC API — news metadata (titles, URLs, timestamps). Article text is not stored.
- GDACS (Global Disaster Alert and Coordination System) RSS feed — hazard alerts.
- Natural Earth 1:110m land polygons (public domain) for the map background.
