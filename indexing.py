import argparse
import time

from elasticsearch import helpers

from data import load_products, load_raw_products
from encode import add_splade
from search import BASELINE_INDEX, CONFIG, INDEX_NAME, connect, get_encoder

# Lucene's English stopwords without "no" and "not".
STOPWORDS = (
    "a an and are as at be but by for if in into is it of on or such "
    "that the their then there these they this to was will with"
).split()

UNITS = [
    "inches, inch => inch",
    "ounces, ounce, oz => ounce",
    "lb, lbs, pounds, pound => pound",
    "ft, feet, foot => foot",
    "gb, gigabyte, gigabytes => gb",
    "tb, terabyte, terabytes => tb",
    "ml, milliliter, milliliters, millilitre => ml",
    "liter, liters, litre, litres => liter",
    "gal, gallon, gallons => gallon",
    "pcs, pieces, piece, pc => piece",
    "pk, packs, pack => pack",
    "watt, watts => watt",
    "volt, volts => volt",
    "cm, centimeter, centimeters => cm",
    "mm, millimeter, millimeters => mm",
]

BASELINE_ANALYSIS = {
    "tokenizer": {"punctuation": {"type": "pattern", "pattern": r"[^\p{L}\p{N}]+"}},
    "analyzer": {
        "baseline": {"tokenizer": "punctuation", "filter": ["lowercase", "stop"]}
    },
}


def index_settings():
    marks = ["inch_mark", "foot_mark"]
    normalise = ["lowercase", "asciifolding", "units", "stopwords", "kstem"]
    return {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "refresh_interval": "-1",
        "similarity": {
            field: {"type": "BM25", **params}
            for field, params in CONFIG["similarity"].items()
        },
        "analysis": {
            "char_filter": {
                "inch_mark": {
                    "type": "pattern_replace",
                    "pattern": r"(?<=\d)\s?(?:\"|''|”|in\b(?!\s*\d))",
                    "replacement": " inch ",
                },
                "foot_mark": {
                    "type": "pattern_replace",
                    "pattern": r"(?<=\d)['’](?![a-zA-Z'])",
                    "replacement": " foot ",
                },
            },
            "filter": {
                "split_models": {
                    "type": "word_delimiter_graph",
                    "split_on_case_change": False,
                },
                "units": {"type": "stemmer_override", "rules": UNITS},
                "stopwords": {"type": "stop", "stopwords": STOPWORDS},
            },
            "analyzer": {
                "product": {
                    "char_filter": marks,
                    "tokenizer": "whitespace",
                    "filter": ["split_models"] + normalise,
                },
                "exact": {"tokenizer": "standard", "filter": ["lowercase"]},
            },
        },
    }


def text_field(name, **subfields):
    field = {"type": "text", "analyzer": "product", "similarity": name}
    return {**field, "fields": subfields} if subfields else field


BASELINE_FIELD = {"type": "text", "analyzer": "baseline"}

MAPPINGS = {
    "dynamic": "strict",
    "_source": {"excludes": ["splade"]},
    "properties": {
        "docid": {"type": "keyword"},
        "title": text_field(
            "title",
            exact={"type": "text", "analyzer": "exact", "similarity": "title"},
        ),
        "brand": text_field("brand"),
        "colour": text_field("colour"),
        "category": text_field("category"),
        "bullet_points": text_field("bullet_points"),
        "description": text_field("description"),
        "splade": {"type": "sparse_vector", "index_options": {"prune": False}},
    },
}

BASELINE_MAPPINGS = {
    "properties": {
        "docid": {"type": "keyword"},
        "title": BASELINE_FIELD,
        "description": BASELINE_FIELD,
    }
}


def bulk_index(es, index_name, products, settings, mappings):
    es.options(ignore_status=404).indices.delete(index=index_name)
    es.indices.create(index=index_name, settings=settings, mappings=mappings)
    actions = (
        {"_index": index_name, "_id": product["docid"], "_source": product}
        for product in products
    )
    count = sum(1 for _ in helpers.parallel_bulk(es, actions, thread_count=6))
    es.indices.put_settings(index=index_name, settings={"refresh_interval": "1s"})
    es.indices.refresh(index=index_name)
    return count


def build_index(es, index_name, limit=None):
    products = add_splade(get_encoder(), load_products(limit))
    return bulk_index(es, index_name, products, index_settings(), MAPPINGS)


def build_baseline_index(es, index_name, limit=None):
    settings = {"number_of_replicas": 0, "analysis": BASELINE_ANALYSIS}
    products = load_raw_products(limit)
    return bulk_index(es, index_name, products, settings, BASELINE_MAPPINGS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    es = connect()
    start = time.time()
    if args.baseline:
        name, count = BASELINE_INDEX, build_baseline_index(es, BASELINE_INDEX, args.limit)
    else:
        name, count = INDEX_NAME, build_index(es, INDEX_NAME, args.limit)
    print(f"Indexed {count} products into {name} in {time.time() - start:.0f}s.")
