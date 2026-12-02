"""Collects every number the final report uses into one Excel workbook.

    python -X utf8 src/report_data.py [out.xlsx]   # default docs/SessionP04_Group5_Report_data.xlsx

Per-question data goes in as values; the summary sheets are AVERAGEIFS / COUNTIFS formulas over those sheets, so the
workbook shows where every mean comes from. Statistics Excel cannot compute (bootstrap CIs, Spearman) are written as
values and marked as such. Rerun after more Exp 4 answers are judged: it rereads every judge folder. Read-only on results/.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config import RESULTS, ROOT
from exp4 import SETTINGS, bootstrap_ci, chunk_counts, metrics, out_path
from exp3 import load_jsonl

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "SessionP04_Group5_Report_data.xlsx"
SHARE = ROOT / "share"
JUDGES = {"gemini-4-neon-low": "Neon", "deepseek-flash": "DeepSeek"}   # report uses Neon; DeepSeek only for agreement
MULTI_HOP = {"2wikimqa", "hotpotqa"}


# judge_setup.judging_complete only accepts the judge config.py picks now, so completeness is checked per folder here
def complete(s, model, repeats=3):
    return s.get("judge_model") == model and all(len(s.get(f"{m}_runs") or []) >= repeats for m in ("faithfulness", "answer_relevancy"))


def scores(model):
    return {(s["system"], s["qid"]): s for s in load_jsonl(RESULTS / f"judge_{model}" / "exp4_scores.jsonl") if complete(s, model)}


def build_frames():
    pq = pd.read_csv(SHARE / "per_question.csv")
    pq.insert(pq.columns.get_loc("dataset") + 1, "multi_hop", pq["dataset"].isin(MULTI_HOP))
    pq["total_tokens"] = pq["prompt_tokens"] + pq["completion_tokens"]

    judged = {name: scores(model) for model, name in JUDGES.items()}
    n_chunks, rows = chunk_counts(), []
    for setting, (_, _, base_path) in SETTINGS.items():
        for side, path in (("base", base_path), ("rerank", out_path(setting))):
            for r in load_jsonl(path):
                row = {"setting": setting, "side": side, "system": r["system"], "qid": r["qid"], "dataset": r["dataset"],
                       "rag_model": r.get("rag_model", "qwen2.5:14b"), **metrics(r, n_chunks, {}),
                       "rerank_s": r.get("rerank_s")}
                del row["faithfulness"], row["answer_relevancy"]
                for name, sc in judged.items():
                    s = sc.get((r["system"], r["qid"])) or {}
                    for m in ("faithfulness", "answer_relevancy"):
                        row[f"{m}_{name}"], row[f"{m}_sd_{name}"] = s.get(m), s.get(f"{m}_sd")
                rows.append(row)
    e4 = pd.DataFrame(rows)

    # paired RAGAS on the questions whose two answers are both fully judged by that judge
    paired = []
    for name in judged:
        for setting in SETTINGS:
            sub = e4[e4.setting == setting].pivot(index="qid", columns="side", values=[f"faithfulness_{name}", f"answer_relevancy_{name}"]).dropna()
            if sub.empty:
                continue
            for m in ("faithfulness", "answer_relevancy"):
                b, r = sub[(f"{m}_{name}", "base")], sub[(f"{m}_{name}", "rerank")]
                d = (r - b).tolist()
                paired.append({"judge": name, "setting": setting, "metric": m, "n_pairs": len(d), "base_mean": round(b.mean(), 3),
                               "rerank_mean": round(r.mean(), 3), "diff_mean": round(float(np.mean(d)), 3),
                               "ci95_low": bootstrap_ci(d)[0], "ci95_high": bootstrap_ci(d)[1],
                               "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)})

    both = e4.dropna(subset=["faithfulness_Neon", "faithfulness_DeepSeek"])[
        ["setting", "side", "qid", "faithfulness_DeepSeek", "faithfulness_Neon", "answer_relevancy_DeepSeek", "answer_relevancy_Neon"]]
    spearman = {m: round(both[f"{m}_DeepSeek"].corr(both[f"{m}_Neon"], method="spearman"), 3) for m in ("faithfulness", "answer_relevancy")}

    # Exp 1 vs Exp 3 mix: same configuration answered and judged twice (presentation slide 9)
    a = pq[(pq.experiment == "exp1") & (pq.system == "lightrag")].set_index("qid")
    b = pq[(pq.experiment == "exp3") & (pq.system == "lightrag-mix")].set_index("qid").reindex(a.index)
    rep = pd.DataFrame({"qid": a.index, "same_answer": (a.answer == b.answer).values, "same_hit": (a.hit == b.hit).values,
                        "same_ndcg": (a.ndcg == b.ndcg).values, "faithfulness_exp1": a.faithfulness.values,
                        "faithfulness_exp3": b.faithfulness.values, "answer_relevancy_exp1": a.answer_relevancy.values,
                        "answer_relevancy_exp3": b.answer_relevancy.values})

    run_info = json.loads((SHARE / "run_info.json").read_text(encoding="utf-8"))
    flat = []
    for k, v in run_info.items():
        if isinstance(v, dict):
            flat += [(f"{k}.{k2}", json.dumps(v2) if isinstance(v2, (list, dict)) else v2) for k2, v2 in v.items()]
        else:
            flat.append((k, json.dumps(v) if isinstance(v, (list, dict)) else v))
    info = pd.DataFrame(flat, columns=["item", "value"])
    return pq, e4, pd.DataFrame(paired), both, spearman, rep, info


def raw_scores(model):
    rows = load_jsonl(RESULTS / f"judge_{model}" / "exp4_scores.jsonl")
    for r in rows:
        for k in [k for k in r if k.endswith("_runs")]:
            r[k] = json.dumps(r[k])
    return pd.DataFrame(rows)


HEAD = Font(name="Arial", bold=True)
FILL = PatternFill("solid", fgColor="D9E2F3")
NOTE = Font(name="Arial", italic=True, color="595959")


def col(ws, header, row=1):
    for c in ws[row]:
        if c.value == header:
            return get_column_letter(c.column)
    raise KeyError(header)


def summary(wb, title, src, keys, metrics_, rows, note):
    """One row per key tuple; each metric cell is AVERAGEIFS over the source sheet."""
    ws = wb.create_sheet(title)
    s = wb[src]
    ws.append([k for k, _ in keys] + ["n"] + metrics_)
    for vals in rows:
        crit = ",".join(f"'{src}'!{col(s, k)}:{col(s, k)},{json.dumps(v) if isinstance(v, str) else str(v).upper()}" for (k, _), v in zip(keys, vals))
        ws.append(list(vals) + [f"=COUNTIFS({crit})"] + [f"=AVERAGEIFS('{src}'!{col(s, m)}:{col(s, m)},{crit})" for m in metrics_])
    ws.append([])
    ws.append([note])
    ws.cell(ws.max_row, 1).font = NOTE
    for r in ws.iter_rows(min_row=2, max_row=len(rows) + 1, min_col=len(keys) + 2):
        for c in r:
            c.number_format = "#,##0" if "tokens" in ws.cell(1, c.column).value else "0.000"
    return ws


def main():
    pq, e4, paired, both, spearman, rep, info = build_frames()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    readme = pd.DataFrame([
        ("Workbook", f"COMP 4330SEF P04 Group 5 — every number used in the final report. Generated {now} by src/report_data.py."),
        ("Run", "Local run only: answers by qwen2.5:14b (Ollama), embeddings bge-m3. Never mix with the Colab (Gemini/GPT) notebook numbers."),
        ("Summary sheets", "Sum_Exp1, Sum_Exp1_type, Sum_Exp2, Sum_Exp3, Sum_Exp4 are AVERAGEIFS/COUNTIFS formulas over the per-question sheets."),
        ("PQ_Exp1-3", "share/per_question.csv: 46 questions x 10 systems. RAGAS = qwen2.5:14b judging its own answers once. multi_hop and total_tokens columns added."),
        ("PQ_Exp4", "Reranker experiment: base and reranked answer per question for 3 settings; judge-free metrics computed by exp4.metrics; RAGAS columns from each judge folder (blank = not fully judged yet)."),
        ("Exp4_RAGAS_paired", "Paired rerank-minus-base RAGAS per judge on questions where both answers are fully judged (3 judgings each). 95% CI = paired bootstrap, 10,000 resamples, seed 0 (values, not formulas)."),
        ("Judge_agreement", "Same answers judged by DeepSeek and Gemini 4 Neon. Compared side by side only, never averaged. Pearson as formulas; Spearman as values."),
        ("Judge_repeat", "Exp 1 vs Exp 3 LightRAG mix: same configuration run twice (presentation slide 9). Note Exp 1 judged faithfulness against chunk text only, Exp 3 against chunks + entity/relation text."),
        ("Run_info", "share/run_info.json: models, settings, corpus, index costs, keyword diagnostic."),
        ("RAGAS_Neon / RAGAS_DeepSeek", "Raw Exp 4 score records with every judging (<metric>_runs). Report uses Neon only."),
        ("Not included", "Gemini 4 Carbon scores (12 answers, abandoned) and raw contexts (too large; see results/*.jsonl)."),
        ("Judge scales", "RAGAS from Exp 1-3 (self-judged, 1 judging) and Exp 4 (third-party, mean of 3) are on different scales: do not compare them. Hit, nDCG, token F1, tokens and latency are comparable everywhere."),
        ("Metrics", "Hit and nDCG are document level. Token F1 is word overlap with the gold answer, not accuracy. total_tokens = prompt + completion (the slides' 'Tokens/query')."),
    ], columns=["Sheet / topic", "Description"])

    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        pq.to_excel(xw, sheet_name="PQ_Exp1-3", index=False)
        e4.to_excel(xw, sheet_name="PQ_Exp4", index=False)
        paired.to_excel(xw, sheet_name="Exp4_RAGAS_paired", index=False)
        both.to_excel(xw, sheet_name="Judge_agreement", index=False)
        rep.to_excel(xw, sheet_name="Judge_repeat", index=False)
        info.to_excel(xw, sheet_name="Run_info", index=False)
        raw_scores("gemini-4-neon-low").to_excel(xw, sheet_name="RAGAS_Neon", index=False)
        raw_scores("deepseek-flash").to_excel(xw, sheet_name="RAGAS_DeepSeek", index=False)

    wb = load_workbook(OUT)
    m = ["hit", "ndcg", "faithfulness", "answer_relevancy", "token_f1", "prompt_tokens", "completion_tokens", "total_tokens", "llm_calls", "latency_s"]
    summary(wb, "Sum_Exp1", "PQ_Exp1-3", [("experiment", 0), ("system", 0)], m,
            [("exp1", "naive"), ("exp1", "lightrag"), ("exp3", "lightrag-mix")],
            "Exp 1 LightRAG faithfulness was judged against chunk text only (underestimated); the exp3 lightrag-mix row is the same configuration judged against the full context.")
    summary(wb, "Sum_Exp1_type", "PQ_Exp1-3", [("experiment", 0), ("system", 0), ("multi_hop", 0)], m[:5],
            [("exp1", s, h) for h in (True, False) for s in ("naive", "lightrag")] + [("exp3", s, h) for h in (True, False) for s in ("lightrag-naive", "lightrag-mix")],
            "multi_hop = question from 2WikiMQA or HotpotQA (19 questions); the other 27 come from qasper and MultiFieldQA.")
    summary(wb, "Sum_Exp2", "PQ_Exp1-3", [("chunk_size", 0), ("top_k", 0)], m + ["n_entities", "n_relations"],
            [(600, 20), (600, 40), (1200, 20), (1200, 40)],
            "Chunk 1200 / top-k 40 is the Exp 3 mix run (experiment exp3 rows carry chunk 1200, top-k 40 for every mode, so this row filters on system below).")
    # the 1200/40 cell must use only the exp3 mix run, not all five exp3 modes
    ws = wb["Sum_Exp2"]; s = wb["PQ_Exp1-3"]; sys_c = col(s, "system")
    for c in ws[5][2:]:
        c.value = c.value[:-1] + f",'PQ_Exp1-3'!{sys_c}:{sys_c},\"lightrag-mix\")"
    ws.cell(ws.max_row, 1).value = "Chunk 1200 / top-k 40 is the Exp 3 mix run (filtered on system = lightrag-mix)."
    summary(wb, "Sum_Exp3", "PQ_Exp1-3", [("experiment", 0), ("system", 0)], m + ["n_entities", "n_relations"],
            [("exp3", f"lightrag-{x}") for x in ("naive", "local", "global", "hybrid", "mix")], "Same index, only the query mode changes.")
    summary(wb, "Sum_Exp4", "PQ_Exp4", [("setting", 0), ("side", 0)],
            ["hit", "ndcg", "token_f1", "n_chunks", "gold_chunk_share", "n_entities", "n_relations", "prompt_tokens", "completion_tokens", "llm_calls", "latency_s"],
            [(st, sd) for st in SETTINGS for sd in ("base", "rerank")],
            "Judge-free metrics, paired by question. RAGAS for the reranker is on Exp4_RAGAS_paired.")

    ws = wb["Judge_agreement"]; n = ws.max_row
    ws.append([]); start = ws.max_row + 1
    ws.append(["metric", "mean DeepSeek", "mean Neon", "mean diff (DeepSeek - Neon)", "Pearson", "Spearman (value)", "answers differing by > 0.2", "n answers"])
    for metric, dcol, ncol in (("faithfulness", "D", "E"), ("answer_relevancy", "F", "G")):
        rng = lambda c: f"{c}2:{c}{n}"
        ws.append([metric, f"=AVERAGE({rng(dcol)})", f"=AVERAGE({rng(ncol)})", f"=AVERAGE({rng(dcol)})-AVERAGE({rng(ncol)})",
                   f"=CORREL({rng(dcol)},{rng(ncol)})", spearman[metric],
                   f"=SUMPRODUCT(--(ABS({rng(dcol)}-{rng(ncol)})>0.2))", f"=COUNT({rng(dcol)})"])
    for r in ws.iter_rows(min_row=start + 1, max_row=start + 2, min_col=2, max_col=6):
        for c in r:
            c.number_format = "0.000"
    for c in ws[start]:
        c.font, c.fill = HEAD, FILL

    ws = wb["Judge_repeat"]; n = ws.max_row
    ws.append([]); start = ws.max_row + 1
    rows = [("questions", f"=COUNTA(A2:A{n})"), ("identical answers", f"=COUNTIF(B2:B{n},TRUE)"),
            ("identical hit and nDCG", f"=COUNTIFS(C2:C{n},TRUE,D2:D{n},TRUE)"),
            ("identical answers with different faithfulness", f"=SUMPRODUCT((B2:B{n}=TRUE)*(E2:E{n}<>F2:F{n}))"),
            ("mean |faithfulness change| on identical answers", f"=SUMPRODUCT((B2:B{n}=TRUE)*ABS(E2:E{n}-F2:F{n}))/COUNTIF(B2:B{n},TRUE)"),
            ("identical answers with |faithfulness change| > 0.2", f"=SUMPRODUCT((B2:B{n}=TRUE)*(ABS(E2:E{n}-F2:F{n})>0.2))"),
            ("mean |answer relevancy change| on identical answers", f"=SUMPRODUCT((B2:B{n}=TRUE)*ABS(G2:G{n}-H2:H{n}))/COUNTIF(B2:B{n},TRUE)")]
    ws.append(["statistic", "value"])
    for c in ws[start]:
        c.font, c.fill = HEAD, FILL
    for label, f in rows:
        ws.append([label, f]); ws.cell(ws.max_row, 2).number_format = "0.000" if "mean" in label else "0"

    order = ["README", "Sum_Exp1", "Sum_Exp1_type", "Sum_Exp2", "Sum_Exp3", "Sum_Exp4", "Exp4_RAGAS_paired", "Judge_agreement",
             "Judge_repeat", "Run_info", "PQ_Exp1-3", "PQ_Exp4", "RAGAS_Neon", "RAGAS_DeepSeek"]
    wb._sheets = [wb[t] for t in order]
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.font != HEAD and not c.font.italic:
                    c.font = Font(name="Arial", size=10)
        for c in ws[1]:
            c.font, c.fill = HEAD, FILL
        ws.freeze_panes = "A2"
        for i, column in enumerate(ws.columns, 1):
            width = max(len(str(c.value)) if c.value is not None and not str(c.value).startswith("=") else 8 for c in column[:60])
            ws.column_dimensions[get_column_letter(i)].width = min(max(width, len(str(ws.cell(1, i).value or "")) + 2, 9), 60)
    for c in wb["README"]["B"]:
        c.alignment = Alignment(wrap_text=True, vertical="top")
    wb["README"].column_dimensions["B"].width = 110
    for t in ("PQ_Exp1-3",):
        for name in ("question", "answer", "gold_answer"):
            wb[t].column_dimensions[col(wb[t], name)].width = 40
    wb.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
