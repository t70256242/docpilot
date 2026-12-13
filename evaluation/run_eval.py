"""Offline evaluation harness + CI quality gate.

    python -m evaluation.run_eval --mode rag
    python -m evaluation.run_eval --mode agent --judge --fail-under correctness=0.7

Writes reports/eval_<mode>_<timestamp>.{json,md}. Exits 1 if any --fail-under threshold
is missed, so it can block a deploy in CI.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from app.api.deps import build_services
from app.config import get_settings
from app.db import dispose_engine, get_sessionmaker
from app.logging import configure_logging
from app.retrieval import format_context
from evaluation import metrics as M

DEFAULT_DATASET = Path(__file__).parent / "datasets" / "golden.jsonl"


def load_dataset(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


async def evaluate(mode: str, dataset: list[dict], use_judge: bool, concurrency: int) -> dict:
    svc = build_services(get_settings())
    sem = asyncio.Semaphore(concurrency)
    sm = get_sessionmaker()

    async def run_one(ex: dict) -> dict:
        async with sem, sm() as session:
            t0 = time.perf_counter()
            if mode == "rag":
                res = await svc.rag.answer(session, ex["question"])
                chunks = res.chunks
            else:
                res = await svc.agent.run(session, ex["question"])
                chunks = res.sources
            latency = (time.perf_counter() - t0) * 1000

        titles = [c.title for c in chunks]
        expected = ex["expected_sources"]
        answerable = bool(expected)
        row = {
            "id": ex["id"],
            "category": ex["category"],
            "question": ex["question"],
            "answer": res.answer,
            "retrieved": titles,
            "latency_ms": round(latency, 1),
            "tokens": res.usage.prompt_tokens + res.usage.completion_tokens,
            "citation_ok": M.citation_ok(res.answer, len(chunks), answerable),
        }
        if answerable:
            row |= {
                "hit_rate": M.hit_rate(titles, expected),
                "recall": M.recall_at_k(titles, expected),
                "mrr": M.reciprocal_rank(titles, expected),
                "key_fact_recall": M.key_fact_recall(res.answer, ex["key_facts"]),
            }
        else:
            row["abstained"] = float(M.is_abstention(res.answer))
        if use_judge:
            row["faithfulness"] = await M.faithfulness(svc.llm, format_context(chunks), res.answer)
            row["correctness"] = await M.correctness(
                svc.llm, ex["question"], ex["reference"], res.answer
            )
        return row

    rows = await asyncio.gather(*(run_one(ex) for ex in dataset))
    await dispose_engine()
    return {"rows": rows, "summary": summarise(rows), "model": svc.llm.model, "mode": mode}


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return round(statistics.mean(vals), 3) if vals else None


def summarise(rows: list[dict]) -> dict:
    keys = [
        "hit_rate",
        "recall",
        "mrr",
        "key_fact_recall",
        "citation_ok",
        "abstained",
        "faithfulness",
        "correctness",
    ]
    summary = {k: v for k in keys if (v := _mean(rows, k)) is not None}
    lat = sorted(r["latency_ms"] for r in rows)
    summary["latency_p50_ms"] = lat[len(lat) // 2]
    summary["latency_p95_ms"] = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
    summary["avg_tokens"] = round(statistics.mean(r["tokens"] for r in rows), 1)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    summary["by_category"] = {
        c: {k: v for k in keys if (v := _mean(rs, k)) is not None} for c, rs in by_cat.items()
    }
    return summary


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# Evaluation report — {report['mode']} ({report['model']})",
        f"_{report['timestamp']}_ · {len(report['rows'])} examples",
        "",
        "| metric | score |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in s.items() if k != "by_category"]
    lines += ["", "## By category", ""]
    for cat, vals in s["by_category"].items():
        lines.append(f"- **{cat}**: " + ", ".join(f"{k}={v}" for k, v in vals.items()))
    lines += ["", "## Failures", ""]
    for r in report["rows"]:
        failed = (
            r.get("key_fact_recall", 1) < 1 or r.get("abstained", 1) < 1 or r["citation_ok"] < 1
        )
        if failed:
            lines.append(f"- `{r['id']}` {r['question']}\n  - answer: {r['answer'][:300]}")
    return "\n".join(lines) + "\n"


def rescore(report: dict, dataset: list[dict]) -> dict:
    """Recompute the deterministic metrics on saved answers (no model calls).

    Use after fixing a metric or the golden set. Judge scores and citation checks are kept.
    """
    by_id = {ex["id"]: ex for ex in dataset}
    for row in report["rows"]:
        ex = by_id.get(row["id"])
        if ex is None:
            continue
        if "key_fact_recall" in row:
            row["key_fact_recall"] = M.key_fact_recall(row["answer"], ex["key_facts"])
        if "abstained" in row:
            row["abstained"] = float(M.is_abstention(row["answer"]))
    report["summary"] = summarise(report["rows"])
    report["rescored_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return report


def parse_thresholds(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        k, _, v = item.partition("=")
        out[k] = float(v)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rag", "agent"], default="rag")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--judge", action="store_true", help="also run LLM-as-judge metrics")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--limit", type=int, help="run N evenly spaced examples (quick local runs)")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--fail-under", nargs="*", default=[], metavar="METRIC=VALUE")
    p.add_argument(
        "--rescore",
        type=Path,
        metavar="REPORT.json",
        help="re-grade a saved report's answers with the current metrics (no model calls)",
    )
    args = p.parse_args()
    configure_logging(get_settings().log_level, json=True)

    dataset = load_dataset(args.dataset)
    if args.rescore:
        report = rescore(json.loads(args.rescore.read_text(encoding="utf-8")), dataset)
        stem = args.rescore.with_name(args.rescore.stem + "_rescored")
    else:
        if args.limit and args.limit < len(dataset):  # evenly spaced: every category covered
            step = len(dataset) / args.limit
            dataset = [dataset[int(i * step)] for i in range(args.limit)]
        report = asyncio.run(evaluate(args.mode, dataset, args.judge, args.concurrency))
        report["timestamp"] = datetime.now(UTC).isoformat(timespec="seconds")
        args.out.mkdir(parents=True, exist_ok=True)
        stem = args.out / f"eval_{args.mode}_{datetime.now(UTC):%Y%m%dT%H%M%S}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    stem.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")

    summary = {k: v for k, v in report["summary"].items() if k != "by_category"}
    print(json.dumps(summary, indent=2))
    print(f"Report written to {stem}.md")

    failures = [
        f"{k}={summary.get(k)} < {v}"
        for k, v in parse_thresholds(args.fail_under).items()
        if summary.get(k) is None or summary[k] < v
    ]
    if failures:
        print("QUALITY GATE FAILED: " + "; ".join(failures), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
