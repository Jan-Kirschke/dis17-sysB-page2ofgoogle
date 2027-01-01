import argparse
import time

from evaluate import (
    METRICS,
    RUNS,
    cross_validate,
    evaluate,
    load_dev,
    report,
    save_run,
    search_all,
)
from search import (
    BASELINE_INDEX,
    CONFIG,
    INDEX_NAME,
    connect,
    cross_encode,
    fuse,
    get_encoder,
    search_bm25,
    search_splade,
)

RUN_TAG = "page2ofgoogle_sysB_hybrid"
RRF_K = (2, 5, 10, 20, 40, 60, 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, help="use a random sample of queries")
    parser.add_argument("--cross-encoder", action="store_true")
    args = parser.parse_args()
    es = connect()
    queries, qrels = load_dev(args.queries)
    print(f"{len(queries)} queries".ljust(34) + "".join(f"{m[:8]:>9}" for m in METRICS))
    depth = CONFIG["depth"]
    size = CONFIG["branch_depth"]

    def top(rankings):
        return evaluate({q: rows[:depth] for q, rows in rankings.items()}, qrels)

    def save(name, rankings):
        rows = {q: ranking[:depth] for q, ranking in rankings.items()}
        save_run(RUNS / "ablations" / f"{name}.txt", rows, "ablation")

    started = time.time()
    flat = {"title": 1, "description": 1}
    baseline = search_all(
        queries, lambda query: search_bm25(es, BASELINE_INDEX, query, depth, flat)
    )
    report("baseline", top(baseline), started, index=BASELINE_INDEX, fields=flat)
    save("baseline", baseline)

    started = time.time()
    bm25 = search_all(queries, lambda query: search_bm25(es, INDEX_NAME, query, size))
    report("bm25", top(bm25), started, config=CONFIG)
    save("bm25", bm25)

    started = time.time()
    vectors = dict(zip(queries, get_encoder().encode_queries(list(queries.values()))))
    splade = search_all(vectors, lambda vector: search_splade(es, INDEX_NAME, vector, size))
    report("splade", top(splade), started, config=CONFIG)
    save("splade", splade)

    tables = []
    for k in RRF_K:
        started = time.time()
        fused = {q: fuse([bm25[q], splade[q]], k, depth) for q in queries}
        tables.append(evaluate(fused, qrels))
        report(f"rrf k={k}", tables[-1], started, config={**CONFIG, "rrf_k": k})
    held_out, chosen, _ = cross_validate(tables)
    report("rrf k, cross-validated", held_out, started, chosen=[RRF_K[i] for i in chosen])

    main_run = {
        q: fuse([bm25[q], splade[q]], CONFIG["rrf_k"], depth) for q in queries
    }
    save_run(RUNS / f"{RUN_TAG}.txt", main_run, RUN_TAG)

    if args.cross_encoder:
        started = time.time()
        reranked = {
            q: cross_encode(es, INDEX_NAME, text, main_run[q])
            for q, text in queries.items()
        }
        report(
            "rrf + cross-encoder",
            evaluate(reranked, qrels),
            started,
            config={**CONFIG, "cross_encoder": True},
        )
        save("rrf + cross-encoder", reranked)


if __name__ == "__main__":
    main()
