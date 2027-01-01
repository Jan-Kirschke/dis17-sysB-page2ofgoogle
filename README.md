# System B: hybrid-neural search

Team Page 2 of Google (`page2ofgoogle`), DIS17.1. BM25 (fields and analyzer of System A) and SPLADE (`naver/splade-cocondenser-ensembledistil`) fused with reciprocal rank fusion. Cross-encoder re-ranking is an optional extension and off by default (`cross_encoder` in `config.json`).

## Data

Put the files into `data/`, or point `COLLECTION_PATH` in `.env` to a folder outside the repository. The other files are looked up next to the collection. `.trec` and `.trec.gz` both work.

| File | Needed for | Source |
| --- | --- | --- |
| `collection.trec` or `collection.trec.gz` | everything | [Hugging Face](https://huggingface.co/datasets/trec-product-search/Product-Search-Corpus-v0.1/resolve/main/data/trec/collection.trec.gz) |
| `product_catalogue_esci.jsonl` | brand, colour, bullet points | [Sciebo](https://th-koeln.sciebo.de/s/9qXXfBRpts3NgSA) |
| `product_metadata.jsonl.gz` | category | `python fetch_categories.py` (streams 2.8 GB, stores about 30 MB) |
| `qid2query.tsv` | experiments | [Hugging Face](https://huggingface.co/datasets/trec-product-search/Product-Search-Corpus-v0.1/resolve/main/data/qid2query.tsv) |
| `product-search-dev.qrels` | experiments | Moodle |

The service also starts with the collection alone, but the reported results need the catalogue and the categories.

## Run

```bash
pip install -r requirements.txt  # or: pip install -e ".[dev]"
cp .env.example .env
python app.py                    # then open http://localhost:8000/index once
python create_run_file.py queries.tsv runs/page2ofgoogle_sysB_hybrid.txt page2ofgoogle_sysB_hybrid
python validate_run.py runs/page2ofgoogle_sysB_hybrid.txt --queries queries.tsv
```

On Windows, `create_run_file.py` is much faster with `--service_url http://127.0.0.1:8000`, because `localhost` resolves slowly. Install PyTorch with GPU support first: `pip install torch --index-url https://download.pytorch.org/whl/cu126`. Building the index encodes every product with SPLADE. This takes about an hour for the full corpus on an RTX 3060 and is not practical without a GPU. Finished parts are kept in `splade_cache/` next to the collection, so an interrupted run continues. With a complete `splade_cache/` folder, the index is built without a GPU; searching only encodes the query and runs well on a CPU.

Experiments need the `dev` extra and log to `runs/experiments.jsonl`:

```bash
python indexing.py
python indexing.py --baseline    # Assignment 1 baseline
python experiments.py            # baseline, BM25, SPLADE, RRF, run file
python experiments.py --cross-encoder
```

`test_ranking_offline_response_is_run_file_ready[params0]` fails in the unchanged template too: it expects `b_online` to default to false, `app.py` defaults to true.

---

# E-commerce Search Engine Project

This repository is the starting point (template) for your search engine. It provides a small web service (REST API) built with [FastAPI](https://fastapi.tiangolo.com/) that talks to an [Elasticsearch](https://www.elastic.co/elasticsearch) instance. **You have to implement the indexing and the search logic yourself**: look for the `TODO` comments in [`app.py`](./app.py).

**Files that you should modify:**

| File | Purpose |
| --- | --- |
| [`app.py`](./app.py) | The web service: endpoints, Elasticsearch connection, and the places you need to complete. |
| [`create_run_file.py`](./create_run_file.py) | Placeholder script to create run files in the TREC format for `trec_eval`. |
| [`.env.example`](./.env.example) | Template for the environment variables (Elasticsearch URL and index name). |
| `data/` | Put the product data here. Its contents are not tracked by git. |

You are free to add new files and dependencies to [`requirements.txt`](./requirements.txt). However, you **cannot** change the API endpoints, their parameters, or the response format.

**Other files:**

| File | Purpose |
| --- | --- |
| [`models.py`](./models.py) | Pydantic models that define the structure of the API responses. |
| [`config/api-conf.yaml`](./config/api-conf.yaml) | Titles, descriptions, and examples shown in the interactive API documentation. |
| [`Dockerfile`](./Dockerfile) | Builds the service as a Docker image. |
| [`docker-compose.yaml`](./docker-compose.yaml) | Starts the service together with Elasticsearch: `docker compose up --build`. |
| [`test/`](./test) | Unit tests. |

## Getting started

### Requirements

  - Python>=3.11

### Setup

1. Fork or clone this repository.
2. Install the dependencies: `pip install -r requirements.txt`. It is strongly recommended to use a virtual environment.
3. Start an Elasticsearch instance locally. Starting commands can be found in the course's exercises.

4. Copy `.env.example` to `.env` and adjust the variables values if needed. The service reads these variables:

   | Variable | Default | Explanation |
   | --- | --- | --- |
   | `ELASTICSEARCH_URL` | `http://localhost:9200` | Address of the Elasticsearch instance. |
   | `INDEX_NAME` | `products` | Name of the index used by the service. |
   | `COLLECTION_PATH` | `data/collection.trec` | Path to the TREC collection file. |

5. Start the search engine service: `python app.py`

The service listens on port `8000`. Open <http://localhost:8000> to be redirected to the interactive API documentation (routes `/docs` and `/redoc`).

### Working on the project

Make sure to record what you tried, why, what you observed, and what you decided in a lab book. It is a deliverable and the basis for your final presentation. I recommend using git and GitHub to track your work and commit often to have a history and backup of your work.

You can use the provided unit tests in [`test/`](./test) to check that your service is working correctly. You can run them with `pytest test/`, note that `test_write_run_file_uses_trec_format` and `test_write_run_file_with_no_results_creates_empty_file` are expected to fail until you implement `write_run_file` in [`create_run_file.py`](./create_run_file.py).
You can also add your own tests.

## REST endpoints

| Method | Path | Explanation |
| --- | --- | --- |
| GET | `/health` | Checks that the service is running. |
| GET | `/index` | Builds (or rebuilds) the search index from the product data. May take a while. |
| GET | `/ranking?query=<string>` | Returns the ranked results for a query. |

Parameter of `/ranking`:

| Parameter | Explanation |
| --- | --- |
| `query` | Search query, at least one character. |
| `b_online` | If true, return SERP for online search. Otherwise, return a list of tuples with document ID, rank, and score for run file. |

For online search, the ranking response is a JSON document (see [`models.py`](./models.py)):

| Field | Explanation |
| --- | --- |
| `itemlist` | Document IDs, best match first. |
| `num_found` | Number of retrieved documents. |
| `page` | Current page, starting at 0. |
| `rpp` | Results per page. |

Example:

```json
{
  "itemlist": ["doc1", "doc2", "doc3"],
  "num_found": 3,
  "page": 0,
  "rpp": 5
}
```

## Create run files

For the offline evaluation, you will use the `trec_eval` toolkit. To create run files in the TREC format, you should either complete the `create_run_file.py` script or write your own.

The TREC format is a text file with one line per retrieved document, with the following fields:

```plain
<query_id> Q0 <doc_id> <rank> <score> <run_tag>
```

Where:

  - `query_id` is the ID of the query (from the query file).
  - `Q0` is a constant.
  - `doc_id` is the ID of the retrieved document.
  - `rank` is the rank of the document for this query (starting at 1).
  - `score` is the score of the document for this query (can be any float).
  - `run_tag` is a string that identifies the run.

## Access to dense index

### Dense index

The index is built by encoding the product descriptions (or titles if not available) from `collection.trec` into dense vectors using the model `sentence-transformers/all-MiniLM-L6-v2`. The dense vectors are stored in an Elasticsearch index and retrieval is performed using the default cosine similarity.

```mermaid
flowchart LR
    A[collection.trec] -->|Products| B{Description available?}
    B -->|Yes| C[Encode description]
    B -->|No| D[Encode title]
    M[all-MiniLM-L6-v2] -.-> C & D
    C & D --> E[Dense vector + ID]
    E --> F[(Elasticsearch)]
```

### Retrieve document from dense index

An API endpoint is available to retrieve documents from the dense index:

  - `POST /retrieve`: Accepts a query and returns the top-k most relevant products. The output contains the doc id and score for each product retrieved.  

The mapping of the product id to its title, description, and metadata is left to the user.

Example request:

```bash
curl -X POST "https://dis17-dense-retrieval.service.kitegg.hs-mainz.de/retrieve" -H "Content-Type: application/json" -d '{"query": "wireless headphones", "top_k": 5}'
```

Returns:

```json
[{"docid":"1094291","score":0.8562502},{"docid":"951114","score":0.8381997},{"docid":"61812","score":0.8358346},{"docid":"125461","score":0.8323401},{"docid":"1311291","score":0.832196}]
```

> [!CAUTION]
> To send the request to the API, you need to be connected to the university's VPN.

## Questions and Troubleshooting

If you have any questions or issues, you can ask on the course's discussion forum. Make sure to provide a detailed description of the problem, including the steps to reproduce it, any error messages, and your environment (OS, Python version, Elasticsearch version, etc.). You can also reach out by email but replies may take longer.
