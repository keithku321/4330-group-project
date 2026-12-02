"""Local cross-encoder reranker (config.RERANK_MODEL) in the form LightRAG's rerank_model_func expects.

    python -X utf8 src/rerank.py    # self-check: the answering passage must outrank the distractors

Runs on the CPU, so it never competes with Ollama's 14B model for the 16 GB GPU.
"""
import asyncio
import functools
import os
import time

# Weights come from the local Hugging Face cache only; a missing model fails loudly instead of downloading mid-run.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from config import RERANK_MODEL

BATCH = 4
# A 1200-token (cl100k) chunk must fit whole, or its tail would be invisible to the reranker.
MAX_LENGTH = 2048
# One {"candidates", "seconds"} entry per successful call. LightRAG swallows reranker errors and silently keeps the
# original order, so exp4.py checks this list to prove that every answer really was reranked.
CALLS = []


@functools.cache
def _load():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, dtype=torch.float32).eval()
    return torch, AutoTokenizer.from_pretrained(RERANK_MODEL), model


def scores(query, documents):
    torch, tokenizer, model = _load()
    order = sorted(range(len(documents)), key=lambda i: len(documents[i]))   # similar lengths batched: less padding
    out = [0.0] * len(documents)
    with torch.inference_mode():
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            enc = tokenizer([query] * len(batch), [documents[i] for i in batch], padding=True,
                            truncation="only_second", max_length=MAX_LENGTH, return_tensors="pt")
            for i, value in zip(batch, torch.sigmoid(model(**enc).logits.view(-1)).tolist()):
                out[i] = value
    return out


async def rerank(query, documents, top_n=None, **_):
    t0 = time.perf_counter()
    values = await asyncio.to_thread(scores, query, documents)
    CALLS.append({"candidates": len(documents), "seconds": round(time.perf_counter() - t0, 2)})
    ranked = sorted(range(len(documents)), key=lambda i: -values[i])
    return [{"index": i, "relevance_score": values[i]} for i in ranked[:top_n]]


if __name__ == "__main__":
    docs = ["The Eiffel Tower is in Paris.", "Water boils at 100 degrees Celsius at sea level.", "Cats sleep a lot."]
    got = asyncio.run(rerank("At what temperature does water boil?", docs, top_n=2))
    assert [g["index"] for g in got][0] == 1 and len(got) == 2, got
    print("rerank self-check ok", got)
