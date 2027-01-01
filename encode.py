from itertools import islice

import numpy as np

from data import COLLECTION_PATH, product_text

CACHE = COLLECTION_PATH.parent / "splade_cache"
SHARD_SIZE = 20000


class SpladeEncoder:
    def __init__(self, model_name):
        import torch
        from sentence_transformers import SparseEncoder

        self.name = model_name.split("/")[-1]
        self.model = SparseEncoder(model_name)
        self.model.max_seq_length = 256
        if torch.cuda.is_available():
            self.model.half()

    def encode(self, texts, **options):
        # rows are (token id, weight) arrays, token ids are the feature names in the index
        matrix = self.model.encode(texts, batch_size=64, save_to_cpu=True, **options)
        matrix = matrix.float().coalesce()
        rows, tokens = matrix.indices().numpy()
        ends = np.searchsorted(rows, np.arange(1, len(texts)))
        weights = matrix.values().numpy()
        return list(zip(np.split(tokens, ends), np.split(weights, ends)))

    def encode_queries(self, queries):
        return [to_features(*row) for row in self.encode(queries)]


def to_features(tokens, weights):
    return {str(t): round(float(w), 4) for t, w in zip(tokens, weights) if w >= 0.001}


def encode_shard(encoder, products, number):
    # encoding the full corpus takes about an hour, so finished shards are kept on disk
    path = CACHE / encoder.name / f"{number:04}.npz"
    ids = np.array([product["docid"] for product in products])
    if path.exists():
        shard = np.load(path)
        if np.array_equal(shard["ids"], ids):
            ends = shard["ends"][:-1]
            return zip(np.split(shard["tokens"], ends), np.split(shard["weights"], ends))
    texts = [product_text(product) for product in products]
    rows = encoder.encode(texts, max_active_dims=192, show_progress_bar=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ids=ids,
        ends=np.cumsum([len(tokens) for tokens, _ in rows]),
        tokens=np.concatenate([tokens for tokens, _ in rows]).astype(np.uint16),
        weights=np.concatenate([weights for _, weights in rows]).astype(np.float16),
    )
    return rows


def add_splade(encoder, products):
    products = iter(products)
    number = 0
    while shard := list(islice(products, SHARD_SIZE)):
        for product, row in zip(shard, encode_shard(encoder, shard, number)):
            yield {**product, "splade": to_features(*row)}
        number += 1
