
import os
import json

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.paper_fetcher import run_pipeline
from app.embeddings import build_vector_index
from app.llm import ask_researchgpt


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ResearchGPT API",
    description="A general-purpose AI academic research assistant.",
    version="2.0.0",
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

# Your public Vercel frontend URL will be added later
# through the FRONTEND_URL environment variable.

FRONTEND_URL = os.getenv("FRONTEND_URL", "").rstrip("/")

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

if FRONTEND_URL:
    ALLOWED_ORIGINS.append(FRONTEND_URL)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class DiscoverRequest(BaseModel):

    topic: str = Field(
        min_length=2,
        max_length=200,
    )

    max_papers: int = Field(
        default=80,
        ge=1,
        le=80,
    )


class AskRequest(BaseModel):

    topic: str = Field(
        min_length=2,
        max_length=200,
    )

    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to ResearchGPT API",
        "status": "running",
        "version": "2.0.0",
    }


# --------------------------------------------------
# DISCOVER RESEARCH PAPERS
# --------------------------------------------------

@app.post("/api/discover")
def discover_papers(request: DiscoverRequest):

    topic = request.topic.strip()

    if not topic:

        raise HTTPException(
            status_code=400,
            detail="Research topic cannot be empty.",
        )

    try:

        # 1. Discover, download, and extract papers.

        papers = run_pipeline(
            topic=topic,
            max_papers=request.max_papers,
        )

        # 2. Create a topic-specific FAISS index.

        index, metadata = build_vector_index(
            topic=topic,
        )

        return {
            "message": "Research collection created successfully.",
            "topic": topic,
            "total_papers": len(papers),
            "total_chunks": len(metadata),
            "index_size": index.ntotal,
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Research discovery failed: {str(error)}",
        )


# --------------------------------------------------
# ASK RESEARCHGPT
# --------------------------------------------------

@app.post("/api/ask")
def ask_question(request: AskRequest):

    topic = request.topic.strip()

    question = request.question.strip()

    if not topic or not question:

        raise HTTPException(
            status_code=400,
            detail="Both topic and question are required.",
        )

    try:

        result = ask_researchgpt(
            question=question,
            topic=topic,
            top_k=request.top_k,
        )

        return {
            "topic": topic,
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "total_sources": len(result["sources"]),
        }

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error),
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {str(error)}",
        )


# --------------------------------------------------
# GET AVAILABLE RESEARCH TOPICS
# --------------------------------------------------

@app.get("/api/topics")
def get_topics():

    collections_dir = Path("data") / "collections"

    if not collections_dir.exists():

        return {
            "topics": [],
            "total": 0,
        }

    topics = []

    for collection_dir in collections_dir.iterdir():

        if not collection_dir.is_dir():
            continue

        manifest_path = collection_dir / "papers.json"

        index_path = collection_dir / "papers.faiss"

        if not manifest_path.exists() or not index_path.exists():
            continue

        try:

            with manifest_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                manifest = json.load(file)

            topics.append({
                "topic": manifest.get(
                    "topic",
                    collection_dir.name,
                ),
                "total_papers": manifest.get(
                    "total_papers",
                    len(manifest.get("paper_ids", [])),
                ),
                "collection_id": collection_dir.name,
            })

        except (OSError, json.JSONDecodeError):

            continue

    return {
        "topics": topics,
        "total": len(topics),
    }
