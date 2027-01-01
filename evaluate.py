import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytrec_eval

from create_run_file import load_queries, write_run_file
from data import COLLECTION_PATH
from search import strictly_decreasing

QRELS_PATH = COLLECTION_PATH.parent / "product-search-dev.qrels"
QUERIES_PATH = COLLECTION_PATH.parent / "qid2query.tsv"
RUNS = Path("runs")
METRICS = ("ndcg_cut_100", "recall_100", "recip_rank")


def load_dev(limit=None):
    qrels = defaultdict(dict)
    for line in QRELS_PATH.read_text().splitlines():
        query_id, _, docid, grade = line.split()
        qrels[query_id][docid] = int(grade)
    queries = {q: text for q, text in load_queries(QUERIES_PATH) if q in qrels}
    if limit and limit < len(queries):
        queries = dict(random.Random(17).sample(sorted(queries.items()), limit))
    RUNS.mkdir(exist_ok=True)
    rows = "".join(f"{query_id}\t{text}\n" for query_id, text in queries.items())
    (RUNS / "queries_dev.tsv").write_text(rows, "utf-8", newline="\n")
    return queries, {query_id: qrels[query_id] for query_id in queries}


def search_all(queries, search):
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(queries, pool.map(search, queries.values())))


def evaluate(rankings, qrels):
    # one row per query, queries without results count as zero
    run = {q: dict(strictly_decreasing(rows)) for q, rows in rankings.items() if rows}
    result = pytrec_eval.RelevanceEvaluator(qrels, set(METRICS)).evaluate(run)
    empty = dict.fromkeys(METRICS, 0)
    return np.array([[result.get(q, empty)[m] for m in METRICS] for q in rankings])


def folds(size, count=5):
    order = np.random.default_rng(17).permutation(size)
    return np.array_split(order, count)


def cross_validate(tables):
    # pick the best setting on four folds by NDCG, score it on the fifth
    tables = np.stack(tables)
    ndcg = tables[:, :, 0]
    held_out = np.zeros(tables.shape[1:])
    chosen = []
    for fold in folds(ndcg.shape[1]):
        train = np.setdiff1d(np.arange(ndcg.shape[1]), fold)
        best = int(ndcg[:, train].mean(axis=1).argmax())
        chosen.append(best)
        held_out[fold] = tables[best][fold]
    return held_out, chosen, int(ndcg.mean(axis=1).argmax())


def report(name, table, started, **details):
    scores = dict(zip(METRICS, table.mean(axis=0).round(4).tolist()))
    print(f"{name:34}" + "".join(f"{value:9.4f}" for value in scores.values()), flush=True)
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "experiment": name,
        "queries": len(table),
        "seconds": round(time.time() - started, 1),
        **scores,
        **details,
    }
    with (RUNS / "experiments.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def save_run(path, rankings, run_tag):
    results = {
        query_id: [
            (docid, rank, score)
            for rank, (docid, score) in enumerate(strictly_decreasing(rows), 1)
        ]
        for query_id, rows in rankings.items()
    }
    write_run_file(path, results, run_tag)
