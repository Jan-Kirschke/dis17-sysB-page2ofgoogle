import gzip
import html
import json
import os
import re
from collections import Counter
from itertools import islice
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

COLLECTION_PATH = Path(os.environ.get("COLLECTION_PATH", "data/collection.trec"))

BLOCKS = re.compile(
    r"(product description|from the manufacturer|from the brand)", re.I
)
COMPARISON = re.compile(
    r"((?i:compare (with|to) similar items|comparison chart)|\bCOMPARISON\b|"
    r"\bComparison (?=\S+ [A-Z0-9])).*",
    re.S,
)
BOILERPLATE = re.compile(
    r"\b(read more|see more|show more|previous page|next page|visit the store)\b", re.I
)
COLOURS = re.compile(
    r"\b(black|white|red|blue|navy|green|yellow|orange|purple|pink|brown|gr[ae]y|"
    r"beige|ivory|cream|gold|rose gold|silver|bronze|copper|teal|turquoise|burgundy|"
    r"maroon|khaki|olive|tan|charcoal|lavender|coral|clear|multicolou?r(?:ed)?)\b",
    re.I,
)


def open_text(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    return opener(path, "rt", encoding="utf-8", newline="\n")


def unique(parts):
    seen = {}
    for part in parts:
        seen.setdefault(part.strip().lower(), part.strip())
    return [part for key, part in seen.items() if key]


def clean(text):
    text = html.unescape(html.unescape(text or ""))
    text = re.sub(r"<[a-zA-Z/][^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text)
    pieces = BLOCKS.split(text)
    blocks = pieces[:1]
    for heading, block in zip(pieces[1::2], pieces[2::2]):
        # brand blocks are store carousels that name other products
        if heading.lower() != "from the brand":
            blocks.append(block)
    blocks = [BOILERPLATE.sub(" ", COMPARISON.sub("", block)) for block in blocks]
    text = re.sub(r"\s+", " ", " ".join(unique(blocks)))
    return " ".join(unique(re.split(r"(?<=[.!?])\s+", text)))


# The catalogue and the category file are optional and sit next to the collection.
def load_catalogue():
    path = COLLECTION_PATH.parent / "product_catalogue_esci.jsonl"
    if not path.exists():
        return {}
    catalogue = {}
    with open_text(path) as file:
        for line in file:
            row = json.loads(line)
            catalogue[str(row["trecid"])] = (
                row["product_title"] or "",
                row["product_brand"] or "",
                row["product_color_name"] or "",
                row["product_bullet_point"] or "",
                row["product_description"] or "",
            )
    return catalogue


def load_categories():
    path = COLLECTION_PATH.parent / "product_metadata.jsonl.gz"
    if not path.exists():
        return {}
    categories = {}
    with open_text(path) as file:
        for line in file:
            row = json.loads(line)
            categories[str(row["docid"])] = html.unescape(
                " > ".join(row["category"] or [])
            )
    return categories


def brand_from_title(title, brands):
    words = title.split()
    for size in range(min(4, len(words)), 0, -1):
        candidate = " ".join(words[:size]).strip(",-:")
        if candidate.lower() in brands:
            return candidate
    return ""


def load_raw_products(limit=None):
    with open_text(COLLECTION_PATH) as file:
        for line in islice(file, limit):
            docid, title, text = (line.rstrip("\n").split("\t") + ["", ""])[:3]
            yield {"docid": docid, "title": title, "description": text}


def load_products(limit=None):
    catalogue = load_catalogue()
    categories = load_categories()
    counts = Counter(row[1].strip().lower() for row in catalogue.values())
    brands = {brand for brand, n in counts.items() if n >= 5 and len(brand) > 2}

    for product in load_raw_products(limit):
        docid = product["docid"]
        row = catalogue.get(docid, ("", "", "", "", ""))
        title = html.unescape(product["title"] or row[0]).strip()
        colour = row[2] or " ".join(unique(COLOURS.findall(title)))
        yield {
            "docid": docid,
            "title": title,
            "brand": html.unescape(row[1]) or brand_from_title(title, brands),
            "colour": html.unescape(colour),
            "category": categories.get(docid, ""),
            "bullet_points": clean(row[3].replace("\n", ". ")),
            "description": clean(product["description"] or row[4]),
        }


def words(text, limit):
    return " ".join(text.split()[:limit])


def product_text(product):
    parts = [
        product["title"],
        product["brand"],
        product["category"],
        words(product["bullet_points"], 100),
        words(product["description"], 100),
    ]
    return ". ".join(part for part in parts if part)
