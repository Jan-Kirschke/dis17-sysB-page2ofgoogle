"""Creates a run file in the TREC format from the search engine service.

Usage:
    python create_run_file.py <query_file> <run_file> <run_tag> --service_url <service_url>
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


def load_queries(path):
    if not path.is_file():
        raise FileNotFoundError(f"Query file not found: {path}")

    lines = path.read_text(encoding="utf-8").split("\n")
    return [tuple(line.rstrip("\r").split("\t", 1)) for line in lines if line.strip()]


def retrieve(service_url, query):
    params = urlencode({"query": query, "b_online": "false"})
    with urlopen(f"{service_url}/ranking?{params}") as response:
        return json.load(response)["doc_list"]


def write_run_file(path, queries_results, run_tag):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for query_id, results in queries_results.items():
            for docid, rank, score in results:
                file.write(f"{query_id} Q0 {docid} {rank} {score:.4f} {run_tag}\n")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("query_file", type=Path, help="Path to the query file.")
    parser.add_argument("run_file", type=Path, help="Path to the output run file.")
    parser.add_argument("run_tag", help="Name of this run, without whitespace.")
    parser.add_argument(
        "--service_url",
        default="http://localhost:8000",
        help="Base URL of the search engine service.",
    )
    return parser.parse_args()


def main(query_file, run_file, run_tag, service_url):
    queries = load_queries(query_file)
    queries_results = {
        query_id: retrieve(service_url, query) for query_id, query in queries
    }
    write_run_file(run_file, queries_results, run_tag)
    print(f"Created run file at {run_file} for {len(queries_results)} queries.")


if __name__ == "__main__":
    args = parse_arguments()
    main(args.query_file, args.run_file, args.run_tag, args.service_url)
