import gzip
import json
from urllib.request import urlopen

from data import COLLECTION_PATH

URL = (
    "https://huggingface.co/datasets/trec-product-search/Product-Search-Corpus-v0.1"
    "/resolve/main/data/jsonl/corpus.jsonl.gz"
)


def main():
    path = COLLECTION_PATH.parent / "product_metadata.jsonl.gz"
    partial = path.with_suffix(".part")
    count = 0
    with urlopen(URL) as response, gzip.open(response, "rt", encoding="utf-8") as rows:
        with gzip.open(partial, "wt", encoding="utf-8") as file:
            for line in rows:
                row = json.loads(line)
                kept = {"docid": row["docid"], "category": row.get("category")}
                file.write(json.dumps(kept) + "\n")
                count += 1
    partial.replace(path)
    print(f"Saved categories of {count} products to {path}.")


if __name__ == "__main__":
    main()
