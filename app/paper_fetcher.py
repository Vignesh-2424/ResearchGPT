
import arxiv
import fitz
import json
import re
import time
import urllib.request

from pathlib import Path
from datetime import datetime, timezone
from tqdm import tqdm


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MAX_PAPERS = 80

CURRENT_YEAR = datetime.now(timezone.utc).year

DATA_DIR = Path("data")
PDF_DIR = DATA_DIR / "pdfs"
TEXT_DIR = DATA_DIR / "extracted_text"
COLLECTIONS_DIR = DATA_DIR / "collections"

PDF_DIR.mkdir(parents=True, exist_ok=True)
TEXT_DIR.mkdir(parents=True, exist_ok=True)
COLLECTIONS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TOPIC UTILITIES
# --------------------------------------------------

def normalize_topic(topic):
    """Normalize a research topic for collection naming."""

    topic = topic.strip().lower()

    if not topic:
        raise ValueError("Please enter a research topic.")

    slug = re.sub(r"[^a-z0-9]+", "_", topic)
    slug = slug.strip("_")

    return topic, slug


# --------------------------------------------------
# SEARCH QUERY GENERATION
# --------------------------------------------------

def generate_search_queries(topic):
    """
    Generate general-purpose academic search queries.

    No research-domain-specific keywords are hardcoded.
    """

    topic = topic.strip()

    queries = [
        f'all:"{topic}"',
        f'abs:"{topic}"',
        f'ti:"{topic}"'
    ]

    return queries


# --------------------------------------------------
# PAPER DISCOVERY
# --------------------------------------------------

def search_papers(topic, max_papers=MAX_PAPERS):
    """Discover academic papers for any research topic."""

    topic, _ = normalize_topic(topic)

    if max_papers < 1:
        raise ValueError("max_papers must be at least 1.")

    max_papers = min(max_papers, MAX_PAPERS)

    queries = generate_search_queries(topic)

    client = arxiv.Client(
        page_size=100,
        delay_seconds=3,
        num_retries=3,
    )

    papers = []
    seen_ids = set()

    print(f"\nSearching arXiv for: {topic}")
    print("Searching across publication years.")

    for query in queries:

        print(f"\nSearch query: {query}")

        search = arxiv.Search(
            query=query,
            max_results=1000,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        try:
            for paper in client.results(search):

                paper_id = paper.get_short_id()

                if paper_id in seen_ids:
                    continue

                seen_ids.add(paper_id)

                title = paper.title.strip()
                abstract = paper.summary.strip()

                if not title or not abstract:
                    continue

                papers.append({
                    "title": title,
                    "authors": [
                        author.name for author in paper.authors
                    ],
                    "published": paper.published.isoformat(),
                    "abstract": abstract,
                    "arxiv_id": paper_id,
                    "paper_url": paper.entry_id,
                    "pdf_url": paper.pdf_url,
                })

                if len(papers) >= max_papers:
                    break

        except Exception as error:
            print(f"Search query failed: {error}")

        if len(papers) >= max_papers:
            break

    print(f"\nDiscovered {len(papers)} unique papers.")

    return papers


# --------------------------------------------------
# PAPER RELEVANCE FILTERING
# --------------------------------------------------

def calculate_relevance(topic, paper):
    """
    Calculate simple topic-term overlap.

    This is an initial filtering method, not a
    scientific relevance classifier.
    """

    def tokenize(text):
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    topic_terms = tokenize(topic)

    if not topic_terms:
        return 0.0

    title = paper.get("title", "")
    abstract = paper.get("abstract", "")

    title_terms = tokenize(title)
    abstract_terms = tokenize(abstract)

    title_match = len(topic_terms & title_terms)
    abstract_match = len(topic_terms & abstract_terms)

    score = (
        0.7 * title_match
        + 0.3 * abstract_match
    ) / len(topic_terms)

    return min(score, 1.0)


def filter_relevant_papers(topic, papers):
    """
    Rank papers using topic overlap.

    Keep papers with at least one matching topic term.
    """

    ranked = []

    for paper in papers:

        score = calculate_relevance(topic, paper)

        if score > 0:

            paper["relevance_score"] = round(score, 4)

            ranked.append(paper)

    ranked.sort(
        key=lambda paper: paper["relevance_score"],
        reverse=True,
    )

    print(f"\nRelevant papers after filtering: {len(ranked)}")

    return ranked


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def extract_pdf_text(pdf_path):
    """Extract text from an academic PDF."""

    extracted_pages = []

    with fitz.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text("text")

            if page_text.strip():

                extracted_pages.append(
                    f"\n--- Page {page_number} ---\n{page_text}"
                )

    return "\n".join(extracted_pages)


# --------------------------------------------------
# SECTION EXTRACTION
# --------------------------------------------------

def split_into_sections(text):
    """Identify common academic paper sections."""

    heading_pattern = re.compile(
        r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?"
        r"(abstract|introduction|related work|"
        r"background|methodology|methods|"
        r"proposed method|approach|"
        r"experiments|experimental setup|"
        r"results|discussion|limitations|"
        r"conclusion|acknowledgments?|"
        r"acknowledgements?|references|"
        r"bibliography|works cited)"
        r"\s*:?\s*$",
        re.IGNORECASE,
    )

    sections = {}
    current_section = "main text"
    buffer = []

    for line in text.splitlines():

        match = heading_pattern.match(line.strip())

        if match:

            if buffer:

                section_text = "\n".join(buffer).strip()

                if section_text:

                    existing = sections.get(current_section, "")

                    sections[current_section] = (
                        existing + "\n" + section_text
                    ).strip()

            current_section = match.group(1).lower()
            buffer = []

        else:
            buffer.append(line)

    if buffer:

        section_text = "\n".join(buffer).strip()

        if section_text:

            existing = sections.get(current_section, "")

            sections[current_section] = (
                existing + "\n" + section_text
            ).strip()

    return sections


# --------------------------------------------------
# PDF DOWNLOAD
# --------------------------------------------------

def download_pdf(pdf_url, destination):
    """Download and validate a research PDF."""

    request = urllib.request.Request(
        pdf_url,
        headers={
            "User-Agent": "ResearchGPT/1.0"
        },
    )

    with urllib.request.urlopen(request, timeout=60) as response:

        content = response.read()

    if not content.startswith(b"%PDF-"):

        raise ValueError("Downloaded file is not a valid PDF.")

    destination.write_bytes(content)


# --------------------------------------------------
# PROCESS PAPER
# --------------------------------------------------

def process_paper(paper):

    safe_id = re.sub(
        r"[^a-zA-Z0-9._-]",
        "_",
        paper["arxiv_id"],
    )

    pdf_path = PDF_DIR / f"{safe_id}.pdf"
    text_path = TEXT_DIR / f"{safe_id}.json"

    # Reuse extracted paper data when already available.
    if text_path.exists():

        try:
            with text_path.open("r", encoding="utf-8") as file:
                existing = json.load(file)

            if existing.get("arxiv_id") == paper["arxiv_id"]:
                return existing

        except (OSError, json.JSONDecodeError):
            pass

    # Download PDF only if it does not exist.
    if not pdf_path.exists():

        download_pdf(
            paper["pdf_url"],
            pdf_path,
        )

    text = extract_pdf_text(pdf_path)

    if not text.strip():

        raise ValueError("No extractable PDF text found.")

    sections = split_into_sections(text)

    paper_result = {
        **paper,
        "pdf_path": str(pdf_path),
        "text_path": str(text_path),
        "full_text": text,
        "sections": sections,
    }

    with text_path.open("w", encoding="utf-8") as file:

        json.dump(
            paper_result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return paper_result


# --------------------------------------------------
# SAVE TOPIC COLLECTION
# --------------------------------------------------

def save_collection(topic, slug, papers):

    collection_dir = COLLECTIONS_DIR / slug

    collection_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {
        "topic": topic,
        "slug": slug,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_papers": len(papers),
        "paper_ids": [
            paper["arxiv_id"] for paper in papers
        ],
    }

    manifest_path = collection_dir / "papers.json"

    with manifest_path.open("w", encoding="utf-8") as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nCollection saved: {collection_dir}")


# --------------------------------------------------
# COMPLETE RESEARCH PIPELINE
# --------------------------------------------------

def run_pipeline(topic, max_papers=MAX_PAPERS):

    topic, slug = normalize_topic(topic)

    print("\n" + "=" * 60)
    print("RESEARCHGPT PAPER DISCOVERY")
    print("=" * 60)

    # 1. Discover papers.
    discovered = search_papers(
        topic,
        max_papers,
    )

    if not discovered:

        raise ValueError(
            "No papers were discovered for this topic."
        )

    # 2. Filter papers.
    relevant = filter_relevant_papers(
        topic,
        discovered,
    )

    if not relevant:

        raise ValueError(
            "No relevant papers were found."
        )

    # 3. Download and extract papers.
    processed = []

    for paper in tqdm(
        relevant,
        desc="Processing research papers",
    ):

        try:

            result = process_paper(paper)

            processed.append(result)

        except Exception as error:

            print(
                f"\nFailed: {paper['title']}: {error}"
            )

        time.sleep(1)

    if not processed:

        raise ValueError(
            "No papers were successfully processed."
        )

    # 4. Save independent topic collection.
    save_collection(
        topic,
        slug,
        processed,
    )

    print("\n" + "=" * 60)
    print("RESEARCH COLLECTION COMPLETED")
    print("=" * 60)

    print(f"Topic: {topic}")
    print(f"Papers discovered: {len(discovered)}")
    print(f"Papers relevant by initial filter: {len(relevant)}")
    print(f"Papers successfully processed: {len(processed)}")

    return processed


# --------------------------------------------------
# MANUAL EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    topic = input(
        "\nEnter your research topic: "
    ).strip()

    try:

        run_pipeline(topic)

    except Exception as error:

        print(f"\nResearchGPT failed: {error}")
