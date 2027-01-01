from create_run_file import write_run_file
from data import clean, load_products
from encode import add_splade, to_features
from search import fuse, strictly_decreasing
from validate_run import check_run


def test_clean_removes_noise():
    text = (
        "From the brand Previous page Other Brand Visit the Store "
        "Product Description Soft &amp; warm. Read more "
        "Product Description Soft &amp; warm. "
        "Compare with similar items Other Brand Pillow"
    )
    assert clean(text) == "Soft & warm."


def test_products_without_catalogue():
    products = list(load_products())
    assert len(products) == 4
    assert products[1]["colour"] == "Beige"
    assert products[2]["description"] == ""


def test_fuse_rewards_agreement():
    fused = fuse([[("a", 9), ("b", 8)], [("b", 3), ("c", 2)]], k=60, depth=2)
    assert [docid for docid, _ in fused] == ["b", "a"]


def test_features_drop_empty_weights():
    assert to_features([5, 7], [0.5, 0.00002]) == {"5": 0.5}


def test_shards_are_reused(fake_encoder):
    from conftest import FakeEncoder

    first = list(add_splade(FakeEncoder(), load_products()))
    encoder = FakeEncoder()
    encoder.encode = None
    assert list(add_splade(encoder, load_products())) == first


def test_scores_never_tie():
    scores = [score for _, score in strictly_decreasing([("a", 1), ("b", 1), ("c", 0.99999)])]
    assert scores[0] > scores[1] > scores[2]


def test_validator(tmp_path):
    path = tmp_path / "good.txt"
    write_run_file(path, {"q1": [("a", 1, 2.0), ("b", 2, 1.0)]}, "tag")
    assert check_run(path, {"q1"}, {"a", "b"}) == ([], {"tag"}, [2])
    assert check_run(path, {"q1", "q2"})[0]
    assert check_run(path, {"q1"}, {"a"})[0]
    path.write_text("q1 Q0 a 1 2.0 tag\nq1 Q0 a 2 2.0 other\n\nq1 Q0 c 3 nan tag\n")
    errors = " ".join(check_run(path)[0])
    for problem in ("line 3", "not finite", "duplicate", "tied", "one run tag"):
        assert problem in errors
