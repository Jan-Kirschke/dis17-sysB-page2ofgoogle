"""Search microservice.

API configuration is in ``config/api-conf.yaml``.

Usage:
    python app.py
    OR
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from pathlib import Path
from typing import Annotated

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Query
from starlette import status
from fastapi.responses import PlainTextResponse, RedirectResponse

import search
from data import COLLECTION_PATH
from indexing import build_index
from models import RetrievalResponse, RunRetrievalResponse

CONFIG_PATH = Path(__file__).parent / "config" / "api-conf.yaml"


def load_config(path):
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)["api"]


config = load_config(CONFIG_PATH)


app = FastAPI(
    title=config["title"],
    summary=config.get("summary"),
    description=config["description"],
    version=config["version"],
    contact=config.get("contact"),
    openapi_tags=config.get("tags"),
    docs_url=config["docs"]["swagger_ui"],
    redoc_url=config["docs"]["redoc"],
    openapi_url=config["docs"]["openapi_json"],
)

es_client = search.connect()
ES_INDEX_NAME = search.INDEX_NAME


@app.get("/", include_in_schema=False)
def redirect_to_docs():
    """Redirects the root path to the Swagger UI."""
    return RedirectResponse(
        url=config["docs"]["swagger_ui"], status_code=status.HTTP_302_FOUND
    )


@app.get("/health", **config["endpoints"]["health"])
def test():
    """Checks if the service is running."""
    return PlainTextResponse("Service is running!")


@app.get("/index", **config["endpoints"]["index"])
def index():
    """Triggers (re)indexing of all documents."""
    if not es_client.ping():
        raise HTTPException(
            status_code=503,
            detail="Elasticsearch is not reachable. Check the URL in the environment variables.",
        )

    if not COLLECTION_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Collection file not found. Check the COLLECTION_PATH environment variable.",
        )

    count = build_index(es_client, ES_INDEX_NAME)
    return PlainTextResponse(f"Indexing done! {count} products indexed.")


@app.get(
    "/ranking",
    response_model=RetrievalResponse | RunRetrievalResponse,
    **config["endpoints"]["ranking"],
)
def retrieve(
    query: Annotated[
        str,
        Query(min_length=1, description="Search query.", examples=["running shoes"]),
    ],
    b_online: Annotated[
        bool,
        Query(description="If true, return SERP for online search.", examples=[True]),
    ] = True,
):
    """Retrieves ranked results for a query."""
    if not es_client.ping():
        raise HTTPException(
            status_code=503,
            detail="Elasticsearch is not reachable. Check the URL in the environment variables.",
        )

    if not es_client.indices.exists(index=ES_INDEX_NAME):
        raise HTTPException(status_code=404, detail="Index not found.")

    ranking = search.search(es_client, ES_INDEX_NAME, query)
    results = search.strictly_decreasing(ranking)

    if b_online:
        itemlist = [docid for docid, _ in results]
        return RetrievalResponse(itemlist=itemlist, num_found=len(itemlist))
    return RunRetrievalResponse(
        doc_list=[(docid, rank, score) for rank, (docid, score) in enumerate(results, 1)]
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
