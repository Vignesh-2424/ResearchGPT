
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
    version="1.1"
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
# ARXIV SEARCH HELPER
# --------------------------------------------------

def fetch_papers(topic: str, max_results: int, sort_by):
    """
    Fetch research papers using the arXiv Client API.
    """

    search = arxiv.Search(
        query=f'all:"{topic}"',
        max_results=max_results,
        sort_by=sort_by
    )

    client = arxiv.Client(
        page_size=max_results,
        delay_seconds=3,
        num_retries=3
    )

    papers = []

    for paper in client.results(search):

        papers.append({
            "title": paper.title,
            "authors": [author.name for author in paper.authors],
            "summary": paper.summary,
            "text": paper.summary,
            "published": str(paper.published.date()),
            "url": paper.entry_id
        })

    return papers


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
        papers = fetch_papers(
            topic=request.topic,
            max_results=request.max_papers,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )

        return {
            "topic": request.topic,
            "total_papers": len(papers),
            "papers": papers
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Paper discovery failed: {str(e)}"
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
            detail="Gemini API key is missing. Check your backend environment variables."
        )

    try:

        # Fetch relevant research papers
        papers = fetch_papers(
            topic=request.topic,
            max_results=8,
            sort_by=arxiv.SortCriterion.Relevance
        )

        if not papers:
            raise HTTPException(
                status_code=404,
                detail="No relevant research papers found."
            )

        # Prepare research evidence
        paper_text = []

        for index, paper in enumerate(papers, start=1):

            paper_text.append(
                f"""
Paper [{index}]
Title: {paper["title"]}
Abstract: {paper["summary"]}
Published: {paper["published"]}
URL: {paper["url"]}
"""
            )

        # Connect to Gemini
        client = genai.Client(
            api_key=api_key
        )

        prompt = f"""
You are ResearchGPT, an academic research assistant.

Research topic: {request.topic}

Research question: {request.question}

Use only the research papers provided below as evidence.

{"".join(paper_text)}

Provide your answer in this structure:

1. Direct answer to the research question.
2. Important methods and approaches.
3. Key findings.
4. Limitations and research gaps, only where supported.
5. Numbered citations such as [1], [2].
6. A Sources section containing paper titles and URLs.

Important rules:
- Do not invent research findings.
- Do not create fake citations.
- Clearly explain when the abstracts do not contain enough evidence.
- Keep the explanation clear and academically useful.
"""

        response = client.models.generate_content(
            model="gemini-flash-lite-latest",
            contents=prompt
        )

        if not response.text:
            raise HTTPException(
                status_code=500,
                detail="Gemini returned an empty response. Please try again."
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
            detail=f"Research question failed: {str(e)}"
        )
