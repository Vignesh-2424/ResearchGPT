
import os

from dotenv import load_dotenv
from google import genai

from app.search import search_papers


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

GEMINI_MODEL = "gemini-flash-lite-latest"


# --------------------------------------------------
# INITIALIZE GEMINI
# --------------------------------------------------

def get_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Please add it to your .env file."
        )

    return genai.Client(
        api_key=api_key
    )


# --------------------------------------------------
# BUILD RESEARCH CONTEXT
# --------------------------------------------------

def build_research_context(papers):

    context_parts = []

    for index, paper in enumerate(
        papers,
        start=1,
    ):

        title = paper.get(
            "title",
            "Unknown title",
        )

        paper_id = paper.get(
            "paper_id",
            "Unknown",
        )

        published = paper.get(
            "published",
            "Unknown",
        )

        section = paper.get(
            "section",
            "main text",
        )

        text = paper.get(
            "text",
            paper.get("chunk", ""),
        )

        url = paper.get(
            "url",
            "",
        )

        context_parts.append(
            f"""
SOURCE [{index}]

Title: {title}
Paper ID: {paper_id}
Publication Date: {published}
Section: {section}
URL: {url}

Research Content:
{text[:3000]}
"""
        )

    return "\n".join(context_parts)


# --------------------------------------------------
# GENERATE RESEARCH ANSWER
# --------------------------------------------------

def generate_answer(question, papers):

    if not papers:

        return (
            "I could not find relevant research papers "
            "to answer this question."
        )

    client = get_gemini_client()

    research_context = build_research_context(
        papers
    )

    prompt = f"""
You are ResearchGPT, a general-purpose academic
research assistant.

Your task is to answer research questions using
the academic papers provided below.

USER QUESTION:
{question}


ACADEMIC RESEARCH EVIDENCE:

{research_context}


INSTRUCTIONS:

1. Answer the user's question clearly and accurately.

2. Base factual claims on the supplied research papers.

3. Use numbered citations such as [1], [2], [3]
   immediately after the claims they support.

4. Only cite sources that are actually provided.

5. Never invent research findings, statistics,
   author names, publication dates, or references.

6. If the available papers do not contain enough
   evidence, clearly explain the limitation.

7. When discussing recent approaches, use the
   publication dates provided. Do not call an
   approach the latest unless the evidence supports it.

8. Explain technical concepts in understandable
   language while preserving academic accuracy.

9. Compare methods when the question asks for
   comparisons.

10. Distinguish established findings from your
    own interpretation.

RESPONSE FORMAT:

## Answer

Provide a structured answer.

## Key Findings

List the most important findings when appropriate.

## Limitations

Mention limitations in the available evidence.

## Sources

List the sources using their citation numbers,
titles, publication dates, and URLs.

Do not include sources that were not supplied.
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    answer = response.text

    if not answer:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return answer


# --------------------------------------------------
# COMPLETE RESEARCHGPT WORKFLOW
# --------------------------------------------------

def ask_researchgpt(
    question,
    topic,
    top_k=5,
):
    """
    Search the selected topic collection
    and generate an evidence-based answer.
    """

    if not question or not question.strip():

        raise ValueError(
            "Please enter a research question."
        )

    if not topic or not topic.strip():

        raise ValueError(
            "Please enter a research topic."
        )

    # 1. Retrieve relevant research papers.

    papers = search_papers(
        question=question,
        topic=topic,
        top_k=top_k,
    )

    if not papers:

        return {
            "answer": (
                "I could not find relevant research papers "
                "for this question in the selected topic."
            ),
            "sources": [],
        }

    # 2. Generate answer using Gemini.

    answer = generate_answer(
        question,
        papers,
    )

    # 3. Return answer and supporting papers.

    return {
        "answer": answer,
        "sources": papers,
    }


# --------------------------------------------------
# MANUAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    topic = input(
        "\nEnter research topic: "
    ).strip()

    question = input(
        "\nEnter research question: "
    ).strip()

    try:

        result = ask_researchgpt(
            question=question,
            topic=topic,
            top_k=5,
        )

        print("\n" + "=" * 60)
        print("RESEARCHGPT ANSWER")
        print("=" * 60)

        print(result["answer"])

        print("\n" + "=" * 60)
        print("RESEARCH SOURCES")
        print("=" * 60)

        for number, source in enumerate(
            result["sources"],
            start=1,
        ):

            print(
                f"\n[{number}] {source['title']}"
            )

            print(
                f"Published: {source['published']}"
            )

            print(
                f"URL: {source['url']}"
            )

    except Exception as error:

        print(
            f"\nResearchGPT failed: {error}"
        )
