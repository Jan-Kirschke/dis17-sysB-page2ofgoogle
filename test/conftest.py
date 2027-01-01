import os
from pathlib import Path

# set before app.py is imported, so /index does not read the full collection
os.environ["COLLECTION_PATH"] = str(Path(__file__).with_name("sample.trec"))

import pytest

import search


class FakeEncoder:
    name = "fake"

    def encode(self, texts, **options):
        import numpy as np

        return [(np.array([1]), np.array([0.5])) for _ in texts]

    def encode_queries(self, queries):
        return [{"1": 0.5} for _ in queries]


@pytest.fixture(autouse=True)
def fake_encoder(monkeypatch, tmp_path):
    import encode
    import indexing

    monkeypatch.setattr(search, "get_encoder", FakeEncoder)
    monkeypatch.setattr(indexing, "get_encoder", FakeEncoder)
    monkeypatch.setattr(encode, "CACHE", tmp_path)
