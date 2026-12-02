"""Improvement (local): LightRAG with a bge-reranker-v2-m3 reranker, on the existing Exp 1 index.

    python -X utf8 src/exp4.py run [--limit N]   # -> results/exp4_<setting>.jsonl (resumable)
    python -X utf8 src/exp4.py score [--settings mix_k20 ...] [--workers 4]   # RAGAS, reranked AND unreranked answers
                                                 # -> <judge dir>/exp4_scores.jsonl (resumable)
    python -X utf8 src/exp4.py report            # paired comparison vs the unreranked answers -> results/exp4_summary.csv

Every setting has an already-answered twin from Exp 2/3 that differs only in enable_rerank. `naive` is the fairness
control: if it gains as much as `mix`, the reranker helps retrieval in general, not the graph.
`score` judges both sides of each pair with the configured judge (config.JUDGE_DIR), so the pair never mixes judges;
`report` adds faithfulness and answer relevancy for the pairs whose answers are all scored by that judge.
"""
import argparse
import asyncio
import collections
import csv
import json
import os

import numpy as np

from config import CHUNK_SIZE, JUDGE_DIR, JUDGE_MODEL_ID, LLM_MODEL, QUESTIONS, RERANK_MODEL, RESULTS
from evaluate import ndcg, rag_model, strip_references, token_f1
from exp2 import answers_path
from exp3 import answer, append, judges, load_jsonl, score_record
from judge_setup import JudgeUnavailableError, judging_complete, save_score
from lightrag_setup import make_rag
from rerank import CALLS, rerank

# name -> (mode, top_k, file holding the same setting's answers without the reranker)
SETTINGS = {"mix_k40": ("mix", 40, answers_path(CHUNK_SIZE, 40)),
            "mix_k20": ("mix", 20, answers_path(CHUNK_SIZE, 20)),
            "naive": ("naive", 40, RESULTS / "exp3_naive.jsonl")}
SCORES = JUDGE_DIR / "exp4_scores.jsonl"
METRICS = ["hit", "ndcg", "faithfulness", "answer_relevancy", "token_f1", "n_chunks", "gold_chunk_share", "n_entities", "n_relations", "prompt_tokens",
           "completion_tokens", "llm_calls", "latency_s"]


def out_path(name):
    return RESULTS / f"exp4_{name}.jsonl"


async def run(limit):
    questions = load_jsonl(QUESTIONS)[:limit]
    rag = await make_rag(rerank_func=rerank)
    for name, (mode, k, _) in SETTINGS.items():
        done = {r["qid"] for r in load_jsonl(out_path(name))}
        for i, q in enumerate(questions):
            if q["qid"] in done:
                continue
            CALLS.clear()
            res = await answer(rag, q["question"], mode, enable_rerank=True, top_k=k)
            if len(CALLS) != 1 or not res["answer"]:   # LightRAG hides a reranker failure; never save such an answer
                raise SystemExit(f"{name} {q['qid']}: {len(CALLS)} successful rerank calls, answer {res['answer']!r}")
            append(out_path(name), {**q, "system": f"lightrag-{mode}-k{k}-rerank", "rag_model": LLM_MODEL,
                                    "reranker": RERANK_MODEL, "rerank_candidates": CALLS[0]["candidates"],
                                    "rerank_s": CALLS[0]["seconds"], **res})
            print(f"[{name}] {i + 1}/{len(questions)} {q['qid']} {CALLS[0]} {res['latency_s']}s", flush=True)
    await rag.finalize_storages()


def chunk_counts():
    chunks = json.loads((RESULTS / "naive_index" / "chunks.json").read_text(encoding="utf-8"))
    return collections.Counter(c["doc_id"] for c in chunks)


# Judges the reranked answers and their unreranked twins, `workers` answers at a time (each judging is a slow remote
# call). A judge that cannot work at all stops the run; finished scores are already saved and are skipped next time.
async def score(names, workers):
    n_chunks, (faith, relevancy) = chunk_counts(), judges()
    done = {(s["system"], s["qid"]): s for s in load_jsonl(SCORES)}
    jobs = [r for name in names for path in (SETTINGS[name][2], out_path(name)) for r in load_jsonl(path)
            if not judging_complete(done.get((r["system"], r["qid"])))]
    print(f"{len(jobs)} answers to judge", flush=True)
    gate, finished = asyncio.Semaphore(workers), 0

    async def one(rec):
        nonlocal finished
        async with gate:
            s = await score_record(rec, faith, relevancy, n_chunks, done.get((rec["system"], rec["qid"])))
            save_score(SCORES, s, ("system", "qid"))   # synchronous, so concurrent tasks never interleave writes
            finished += 1
            print(f"[{finished}/{len(jobs)}] {rec['system']} {rec['qid']} faith={s['faithfulness']} "
                  f"rel={s['answer_relevancy']}", flush=True)

    try:
        await asyncio.gather(*map(one, jobs))
    except JudgeUnavailableError as error:
        # asyncio's shutdown can hang cancelling the other judge tasks on Windows; every finished score is on disk.
        print(f"judge unavailable, stopping: {error}", flush=True)
        os._exit(2)


def metrics(rec, n_chunks, judged):
    ids = rec["retrieved_doc_ids"]
    s = judged.get((rec["system"], rec["qid"])) or {}
    return {"hit": float(rec["doc_id"] in ids), "ndcg": ndcg(ids, rec["doc_id"], n_chunks[rec["doc_id"]]),
            "faithfulness": s.get("faithfulness"), "answer_relevancy": s.get("answer_relevancy"),
            "token_f1": token_f1(strip_references(rec["answer"]), rec["answers"]), "n_chunks": len(ids),
            "gold_chunk_share": ids.count(rec["doc_id"]) / len(ids) if ids else 0.0,
            **{m: rec[m] for m in METRICS[7:]}}


# 95% paired bootstrap interval of the mean per-question change (seeded, so a rerun prints the same numbers).
def bootstrap_ci(diffs):
    d = np.asarray(diffs, dtype=float)
    means = d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(axis=1)
    return [round(float(x), 3) for x in np.percentile(means, [2.5, 97.5])]


def report():
    n_chunks, rows = chunk_counts(), []
    # Only complete scores by the configured judge count; a pair with any unscored answer reports no RAGAS columns.
    judged = {(s["system"], s["qid"]): s for s in load_jsonl(SCORES) if judging_complete(s)}
    for name, (_, _, base_path) in SETTINGS.items():
        new, base = ({r["qid"]: r for r in load_jsonl(p)} for p in (out_path(name), base_path))
        qids = sorted(new.keys() & base.keys())   # paired: only questions answered both ways
        if not qids:
            continue
        scored = {label: [metrics(recs[q], n_chunks, judged) for q in qids]
                  for label, recs in (("base", base), ("rerank", new))}
        shown = [m for m in METRICS if all(s[m] is not None for side in scored.values() for s in side)]
        for label, recs in (("base", base), ("rerank", new)):
            rows.append({"setting": name, "system": label, "n": len(qids),
                         "rag_model": "; ".join(sorted({rag_model(recs[q]) for q in qids})),
                         "judge_model": JUDGE_MODEL_ID if "faithfulness" in shown else None,
                         **{m: round(float(np.mean([s[m] for s in scored[label]])), 3) if m in shown else None
                            for m in METRICS}})
        print(f"\n{name} (n={len(qids)})")
        for m in shown:
            diffs = [r[m] - b[m] for r, b in zip(scored["rerank"], scored["base"])]
            print(f"  {m:17} {rows[-2][m]:>10} -> {rows[-1][m]:>10}   diff {np.mean(diffs):+.3f}  95% CI {bootstrap_ci(diffs)}"
                  f"  better {sum(d > 0 for d in diffs)} / worse {sum(d < 0 for d in diffs)}")
    if not rows:
        raise SystemExit("No exp4 answers yet; run `exp4.py run` first.")
    with (RESULTS / "exp4_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "score", "report"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.step == "run":
        asyncio.run(run(args.limit))
    elif args.step == "score":
        JUDGE_DIR.mkdir(parents=True, exist_ok=True)
        asyncio.run(score(args.settings, args.workers))
    else:
        report()
