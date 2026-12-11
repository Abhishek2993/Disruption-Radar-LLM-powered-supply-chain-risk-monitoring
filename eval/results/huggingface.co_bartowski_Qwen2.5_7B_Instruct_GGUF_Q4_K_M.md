# Extraction evaluation: `huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M`

50 headlines, 9 gold disruptions, 0/50 labels manually reviewed, 0 extraction errors.

| metric | precision | recall | F1 | counts |
|---|---|---|---|---|
| disruption detection | 100% | 22% | 0.36 | 2 correct of 2 flagged, 9 gold |
| event_type | 50% | 11% | | 1 correct of 2 predicted types; 1/9 gold found |
| location (graph node) | 100% | 40% | | 2 correct of 2 placed; 2/5 gold with a node found |

Keyword pre-filter recall on gold disruptions: 78% (7/9).

Latency per headline: median 4854.5 ms, p90 6610 ms. Tokens per headline: 776 in / 22 out. Cost: $0.0000 total, $0.00 per 1,000 headlines.

## Per-article results

| gold | pred | gold type | predicted type | gold node | predicted nodes | headline |
|---|---|---|---|---|---|---|
| 1 | 0 | blockade_or_attack |  |  |  | Ambrey Warns of Hazard from Drifting USVs and More Ukrainian Attacks |
| 1 | 0 | blockade_or_attack |  |  |  | Oil Climbs Nearly 2 % as Tanker Attacks Fuel Supply |
| 1 | 0 | blockade_or_attack |  | HORMUZ |  | Iran Escalating Attacks on Gulf Tankers : A New Phase in Regional Conflict ? |
| 1 | 0 | vessel_accident |  |  |  | Bulgaria Proceeds with Salvage Plan After Tanker Owners Failed to Respond |
| 1 | 1 | fire_explosion|blockade_or_attack | fire_explosion | HORMUZ | HORMUZ | Five oil tankers catch fire in Strait of Hormuz , Iran says  | Peak Oil News and |
| 1 | 0 | fire_explosion|blockade_or_attack |  |  |  | Iran claims 5 oil tankers have exploded , and other Mideast news |
| 1 | 0 | blockade_or_attack |  | HORMUZ |  | Explainer : What behind frequent tanker attacks in Strait of Hormuz |
| 1 | 0 | blockade_or_attack |  | HORMUZ|AEJEA |  | NetNewsLedger - Three tankers attacked off UAE coast in two days |
| 1 | 1 | fire_explosion|blockade_or_attack | vessel_accident | HORMUZ | HORMUZ | Five More Oil Tankers Explode In Eastern Strait Of Hormuz On Saturday : IRGC |

Only rows where gold or prediction is positive are listed; all other headlines were correctly ignored.
