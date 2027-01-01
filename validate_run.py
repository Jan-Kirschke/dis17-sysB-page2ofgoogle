import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from create_run_file import load_queries
from data import open_text


def check_run(path, query_ids=None, known_docids=None):
    errors = []
    tags = set()
    queries = defaultdict(list)
    for number, line in enumerate(path.read_text("utf-8").split("\n")[:-1], 1):
        columns = line.split()
        if len(columns) != 6 or columns[1] != "Q0":
            errors.append(f"line {number}: expected '<qid> Q0 <docid> <rank> <score> <tag>'")
            continue
        query_id, _, docid, rank, score, tag = columns
        try:
            # trec_eval stores scores as 32 bit floats
            rank, score = int(rank), np.float32(score)
        except ValueError:
            errors.append(f"line {number}: rank or score is not a number")
            continue
        if not math.isfinite(score):
            errors.append(f"line {number}: score is not finite")
        tags.add(tag)
        queries[query_id].append((docid, rank, score))

    for query_id, rows in queries.items():
        docids, ranks, scores = zip(*rows)
        if len(set(docids)) != len(docids):
            errors.append(f"query {query_id}: duplicate doc ids")
        if known_docids is not None and not known_docids.issuperset(docids):
            errors.append(f"query {query_id}: doc ids that are not in the collection")
        if list(ranks) != list(range(1, len(ranks) + 1)):
            errors.append(f"query {query_id}: ranks are not 1..n")
        if len(set(scores)) != len(scores):
            errors.append(f"query {query_id}: tied scores")
        if any(a < b for a, b in zip(scores, scores[1:])):
            errors.append(f"query {query_id}: score increases with rank")
    if len(tags) != 1:
        errors.append(f"expected one run tag, found {sorted(tags)}")
    if query_ids is not None:
        missing = query_ids - queries.keys()
        unknown = queries.keys() - query_ids
        if missing:
            errors.append(f"{len(missing)} queries without results: {sorted(missing)[:10]}")
        if unknown:
            errors.append(f"{len(unknown)} unknown queries: {sorted(unknown)[:10]}")
    return errors, tags, [len(rows) for rows in queries.values()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_files", nargs="+", type=Path)
    parser.add_argument("--queries", type=Path, help="query file the runs must cover")
    parser.add_argument("--collection", type=Path, help="check doc ids against this file")
    args = parser.parse_args()
    query_ids = {row[0] for row in load_queries(args.queries)} if args.queries else None
    known_docids = None
    if args.collection:
        with open_text(args.collection) as file:
            known_docids = {line.split("\t", 1)[0] for line in file}

    failed = False
    seen_tags = {}
    for path in args.run_files:
        errors, tags, depths = check_run(path, query_ids, known_docids)
        for tag in tags:
            if tag in seen_tags:
                errors.append(f"run tag {tag} is also used by {seen_tags[tag]}")
            seen_tags[tag] = path
        failed = failed or bool(errors)
        print(f"{path}: {f'{len(errors)} errors' if errors else 'OK'} {sorted(tags)}")
        if depths:
            print(
                f"  {len(depths)} queries, results per query: min {min(depths)}, "
                f"median {statistics.median(depths):g}, max {max(depths)}, "
                f"{sum(depth < 100 for depth in depths)} queries below 100"
            )
        for error in errors[:20]:
            print(f"  {error}")
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
