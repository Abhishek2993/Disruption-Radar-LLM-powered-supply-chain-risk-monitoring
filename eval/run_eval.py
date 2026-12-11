"""Extraction evaluation against the hand-labelled sample in eval/labels.csv.

    python -m eval.run_eval --provider anthropic                 # default model (claude-haiku-5-5)
    python -m eval.run_eval --provider ollama --model qwen2.5:7b
    python -m eval.run_eval --provider ollama --model ... --report-only   # re-score cached predictions

Every labelled headline is sent to the extractor, whether or not it passed the keyword
pre-filter, so extraction quality and pre-filter loss are measured separately. Raw model
outputs are cached in eval/predictions/<model>.jsonl and the scores are written to
eval/results/<model>.json and .md. Nothing in the results is typed in by hand.

Metrics (article level; one gold event per positive headline):
- detection:   is_supply_chain_disruption vs gold
- event_type:  a predicted (article, type) pair is correct if the article is a gold positive and the
               type is one of the accepted gold types ("a|b" in labels.csv). Recall = share of gold
               positives with a correct type.
- location:    the predicted location is resolved onto the graph exactly as in the pipeline; correct
               if a resolved node is one of the gold nodes. Recall is over gold positives that have a
               gold node (events outside the sample network cannot be placed).
- pre-filter:  share of gold positives that pass the keyword pre-filter.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

from src import config, db
from src.extract import AnthropicExtractor, OllamaExtractor, resolve_event
from src.graph import LocationResolver, load_network
from src.ingest import PreFilter

HERE = Path(__file__).parent


def load_labels() -> list[dict]:
    return list(csv.DictReader((HERE / "labels.csv").open()))


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", model).strip("_")


def run_predictions(labels: list[dict], extractor, path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["article_id"]] = rec
    with db.session() as conn:
        arts = {r["id"]: dict(r) for r in conn.execute(
            f"SELECT * FROM articles WHERE id IN ({','.join('?' * len(labels))})", [l["article_id"] for l in labels])}
    with path.open("a") as f:
        for l in labels:
            if l["article_id"] in done:
                continue
            art = arts.get(l["article_id"]) or {"title": l["title"], "domain": l["domain"],
                                                 "published_at": l["published_at"]}
            out = extractor.extract(art)
            rec = {"article_id": l["article_id"], "model": out.model, "error": out.error,
                   "latency_ms": out.latency_ms, "input_tokens": out.input_tokens,
                   "output_tokens": out.output_tokens, "cost_usd": out.cost_usd,
                   "result": out.result.model_dump(mode="json") if out.result else None}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[l["article_id"]] = rec
            print(f"{out.latency_ms:6d} ms  {('ERR ' + out.error[:40]) if out.error else ''}  {l['title'][:80]}")
    return done


def _pr(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else None
    r = tp / n_gold if n_gold else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


def score(labels: list[dict], preds: dict[str, dict]) -> dict:
    from src.extract import ExtractedEvent
    net = load_network()
    resolver = LocationResolver(net)
    pf = PreFilter(resolver)
    det_tp = det_pred = det_gold = 0
    type_tp_pred = type_pred = type_found = 0
    loc_tp_pred = loc_pred = loc_found = loc_gold = 0
    pf_pass = 0
    rows = []
    errors = 0
    for l in labels:
        gold = int(l["gold_is_disruption"])
        gtypes = set(filter(None, l["gold_event_type"].split("|")))
        gnodes = set(filter(None, l["gold_node"].split("|")))
        p = preds.get(l["article_id"]) or {}
        res = p.get("result") or {}
        if p.get("error"):
            errors += 1
        is_d = bool(res.get("is_supply_chain_disruption")) and bool(res.get("events"))
        events = [ExtractedEvent(**e) for e in res.get("events", [])] if is_d else []
        ptypes = {e.event_type.value for e in events}
        pnodes = {m.node_id for e in events for m in resolve_event(e, resolver)}
        det_pred += is_d
        det_gold += gold
        det_tp += is_d and gold
        type_pred += len(ptypes)
        type_tp_pred += len(ptypes & gtypes) if gold else 0
        type_found += bool(gold and ptypes & gtypes)
        if pnodes:
            loc_pred += 1
            loc_tp_pred += bool(gold and pnodes & gnodes)
        if gold and gnodes:
            loc_gold += 1
            loc_found += bool(pnodes & gnodes)
        if gold:
            ok, _ = pf.check({"source": "gdelt", "title": l["title"]})
            pf_pass += ok
        rows.append({"article_id": l["article_id"], "title": l["title"], "gold": gold,
                     "gold_type": l["gold_event_type"], "gold_node": l["gold_node"], "pred": int(is_d),
                     "pred_types": "|".join(sorted(ptypes)), "pred_nodes": "|".join(sorted(pnodes)),
                     "pred_locations": "|".join(e.location_name for e in events)})
    lat = [p["latency_ms"] for p in preds.values() if p.get("latency_ms")]
    costs = [p.get("cost_usd") or 0 for p in preds.values()]
    tin = [p.get("input_tokens") or 0 for p in preds.values()]
    tout = [p.get("output_tokens") or 0 for p in preds.values()]
    n_gold = sum(int(l["gold_is_disruption"]) for l in labels)
    return {
        "n_articles": len(labels), "n_gold_positive": n_gold,
        "n_labels_reviewed": sum(int(l.get("reviewed") or 0) for l in labels),
        "errors": errors,
        "detection": _pr(det_tp, det_pred, det_gold),
        "event_type": {**_pr(type_tp_pred, type_pred, n_gold), "recall": type_found / n_gold if n_gold else None,
                       "tp_gold": type_found},
        "location": {**_pr(loc_tp_pred, loc_pred, loc_gold), "recall": loc_found / loc_gold if loc_gold else None,
                     "tp_gold": loc_found},
        "prefilter_recall": pf_pass / n_gold if n_gold else None, "prefilter_pass": pf_pass,
        "latency_ms": {"median": statistics.median(lat) if lat else None,
                       "p90": sorted(lat)[math.ceil(0.9 * len(lat)) - 1] if lat else None},
        "tokens_per_article": {"input": statistics.mean(tin) if tin else 0, "output": statistics.mean(tout) if tout else 0},
        "cost_usd_total": sum(costs),
        "cost_usd_per_1000_articles": 1000 * statistics.mean(costs) if costs else None,
        "rows": rows,
    }


def _f(x, pct=True):
    if x is None:
        return "n/a"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def to_markdown(model: str, s: dict) -> str:
    d, t, loc = s["detection"], s["event_type"], s["location"]
    lines = [
        f"# Extraction evaluation: `{model}`", "",
        f"{s['n_articles']} headlines, {s['n_gold_positive']} gold disruptions, "
        f"{s['n_labels_reviewed']}/{s['n_articles']} labels manually reviewed, {s['errors']} extraction errors.", "",
        "| metric | precision | recall | F1 | counts |", "|---|---|---|---|---|",
        f"| disruption detection | {_f(d['precision'])} | {_f(d['recall'])} | {_f(d['f1'], False)} | "
        f"{d['tp']} correct of {d['n_pred']} flagged, {d['n_gold']} gold |",
        f"| event_type | {_f(t['precision'])} | {_f(t['recall'])} | | {t['tp']} correct of {t['n_pred']} predicted types; "
        f"{t['tp_gold']}/{t['n_gold']} gold found |",
        f"| location (graph node) | {_f(loc['precision'])} | {_f(loc['recall'])} | | {loc['tp']} correct of "
        f"{loc['n_pred']} placed; {loc['tp_gold']}/{loc['n_gold']} gold with a node found |",
        "",
        f"Keyword pre-filter recall on gold disruptions: {_f(s['prefilter_recall'])} "
        f"({s['prefilter_pass']}/{s['n_gold_positive']}).", "",
        f"Latency per headline: median {s['latency_ms']['median']} ms, p90 {s['latency_ms']['p90']} ms. "
        f"Tokens per headline: {s['tokens_per_article']['input']:.0f} in / {s['tokens_per_article']['output']:.0f} out. "
        f"Cost: ${s['cost_usd_total']:.4f} total, "
        f"${s['cost_usd_per_1000_articles'] or 0:.2f} per 1,000 headlines.", "",
        "## Per-article results", "", "| gold | pred | gold type | predicted type | gold node | predicted nodes | headline |",
        "|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        if r["gold"] or r["pred"]:
            lines.append(f"| {r['gold']} | {r['pred']} | {r['gold_type']} | {r['pred_types']} | {r['gold_node']} | "
                         f"{r['pred_nodes']} | {r['title'][:80]} |")
    lines.append("")
    lines.append("Only rows where gold or prediction is positive are listed; all other headlines were correctly ignored.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["anthropic", "ollama"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    model = args.model or (config.ANTHROPIC_MODEL if args.provider == "anthropic" else config.OLLAMA_MODEL)
    (HERE / "predictions").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    pred_path = HERE / "predictions" / f"{_slug(model)}.jsonl"
    labels = load_labels()
    if args.report_only:
        preds = {json.loads(x)["article_id"]: json.loads(x) for x in pred_path.read_text().splitlines()}
    else:
        ex = AnthropicExtractor(model=model) if args.provider == "anthropic" else OllamaExtractor(model=model)
        preds = run_predictions(labels, ex, pred_path)
    s = score(labels, preds)
    (HERE / "results" / f"{_slug(model)}.json").write_text(json.dumps({"model": model, **s}, indent=1))
    md = to_markdown(model, s)
    (HERE / "results" / f"{_slug(model)}.md").write_text(md)
    print(md.split("## Per-article")[0])


if __name__ == "__main__":
    main()
