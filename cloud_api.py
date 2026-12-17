
import os
import arxiv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="ResearchGPT Cloud API",
    description="Lightweight AI Research Assistant",
    version="1.0"
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://research-gpt-lac.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class DiscoverRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=150)
    max_papers: int = Field(default=10, ge=1, le=20)


class AskRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=150)
    question: str = Field(min_length=3, max_length=1000)


# --------------------------------------------------
# HOME AND HEALTH
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "ResearchGPT Cloud API is running!",
        "status": "healthy"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# DISCOVER RESEARCH PAPERS
# --------------------------------------------------

@app.post("/api/discover")
def discover(request: DiscoverRequest):

    try:
        search = arxiv.Search(
            query=f'all:"{request.topic}"',
            max_results=request.max_papers,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )

        papers = []

        for paper in search.results():

            papers.append({
                "title": paper.title,
                "authors": [a.name for a in paper.authors],
                "summary": paper.summary,
                "published": str(paper.published.date()),
                "url": paper.entry_id
            })

        return {
            "topic": request.topic,
            "total_papers": len(papers),
            "papers": papers
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# ASK RESEARCH QUESTIONS
# --------------------------------------------------

@app.post("/api/ask")
def ask(request: AskRequest):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is missing."
        )

    try:

        search = arxiv.Search(
            query=f'all:"{request.topic}"',
            max_results=8,
            sort_by=arxiv.SortCriterion.Relevance
        )

        papers = []

        for paper in search.results():

            papers.append(
                f"Title: {paper.title}\n"
                f"Abstract: {paper.summary}\n"
                f"URL: {paper.entry_id}"
            )

        if not papers:

            raise HTTPException(
                status_code=404,
                detail="No relevant research papers found."
            )

        client = genai.Client(
            api_key=api_key
        )

        prompt = f"""
You are ResearchGPT, an academic research assistant.

Research topic: {request.topic}

Research question: {request.question}

Use only the research papers below as evidence.

{chr(10).join(papers)}

Provide:

1. A clear answer.
2. Important methods and findings.
3. Limitations or research gaps where supported.
4. Numbered citations such as [1], [2].
5. A Sources section with paper titles and URLs.

Do not invent research findings.
Clearly mention when the available abstracts
do not provide enough evidence.
"""

        response = client.models.generate_content(
            model="gemini-flash-lite-latest",
            contents=prompt
        )

        return {
            "topic": request.topic,
            "question": request.question,
            "answer": response.text,
            "sources": papers
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
