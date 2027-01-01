import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

from data import product_text
from encode import SpladeEncoder

load_dotenv()

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
INDEX_NAME = os.environ.get("INDEX_NAME", "products")
BASELINE_INDEX = f"{INDEX_NAME}_baseline"


def connect():
    url = os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200")
    key = os.environ.get("ELASTICSEARCH_API_KEY")
    headers = {"X-API-Key": key} if key else None
    return Elasticsearch(url, headers=headers, request_timeout=120)


@lru_cache(maxsize=1)
def get_encoder():
    return SpladeEncoder(CONFIG["splade_model"])


@lru_cache(maxsize=1)
def get_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CONFIG["cross_encoder_model"], max_length=256)


def ranked(es, index, body, size):
    response = es.search(
        index=index, query=body, size=size, source=False, track_total_hits=False
    )
    return [(hit["_id"], hit["_score"]) for hit in response["hits"]["hits"]]


def search_bm25(es, index, query, size, fields=CONFIG["fields"]):
    boosted = [f"{field}^{boost}" for field, boost in fields.items() if boost]
    body = {"multi_match": {"query": query, "type": "most_fields", "fields": boosted}}
    return ranked(es, index, body, size)


def search_splade(es, index, vector, size):
    if not vector:
        return []
    body = {
        "sparse_vector": {"field": "splade", "query_vector": vector, "prune": False}
    }
    return ranked(es, index, body, size)


def fuse(rankings, k, depth):
    scores = Counter()
    for ranking in rankings:
        for rank, (docid, _) in enumerate(ranking, 1):
            scores[docid] += 1 / (k + rank)
    return [(docid, 1000 * score) for docid, score in scores.most_common(depth)]


def cross_encode(es, index, query, ranking):
    if not ranking:
        return []
    ids = [docid for docid, _ in ranking]
    docs = es.mget(index=index, ids=ids)["docs"]
    pairs = [(query, product_text(doc["_source"])) for doc in docs]
    scores = get_cross_encoder().predict(pairs, batch_size=64)
    return sorted(
        ((docid, 100 * float(score)) for docid, score in zip(ids, scores)),
        key=lambda pair: -pair[1],
    )


def search(es, index, query, config=CONFIG):
    size = config["branch_depth"]
    vector = get_encoder().encode_queries([query])[0]
    rankings = [
        search_bm25(es, index, query, size, config["fields"]),
        search_splade(es, index, vector, size),
    ]
    ranking = fuse(rankings, config["rrf_k"], config["depth"])
    if config["cross_encoder"]:
        ranking = cross_encode(es, index, query, ranking)
    return ranking


# trec_eval reads scores as 32 bit floats and ignores the rank column
def strictly_decreasing(ranking):
    results = []
    last = float("inf")
    for docid, score in ranking:
        last = round(min(score, last - 1e-4), 4)
        results.append((docid, last))
    return results
