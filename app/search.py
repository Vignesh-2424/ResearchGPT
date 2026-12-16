
import pickle
import re

import faiss
import numpy as np

from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

COLLECTIONS_DIR = Path("data") / "collections"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_MODEL = None

# Cache separate resources for each research topic.
_SEARCH_CACHE = {}


# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

def load_embedding_model():

    global EMBEDDING_MODEL

    if EMBEDDING_MODEL is None:

        print("\nLoading embedding model...")

        EMBEDDING_MODEL = SentenceTransformer(
            MODEL_NAME
        )

        print("Embedding model loaded.")

    return EMBEDDING_MODEL


# --------------------------------------------------
# NORMALIZE TOPIC
# --------------------------------------------------

def get_topic_slug(topic):

    topic = topic.strip().lower()

    if not topic:
        raise ValueError("Research topic cannot be empty.")

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        topic,
    ).strip("_")


# --------------------------------------------------
# TEXT TOKENIZATION
# --------------------------------------------------

def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )


# --------------------------------------------------
# LOAD TOPIC SEARCH RESOURCES
# --------------------------------------------------

def load_search_resources(topic):

    slug = get_topic_slug(topic)

    if slug in _SEARCH_CACHE:
        return _SEARCH_CACHE[slug]

    collection_dir = COLLECTIONS_DIR / slug

    index_path = collection_dir / "papers.faiss"

    metadata_path = collection_dir / "metadata.pkl"

    if not index_path.exists():

        raise FileNotFoundError(
            f"No FAISS index found for topic: {topic}. "
            "Build the topic index first."
        )

    if not metadata_path.exists():

        raise FileNotFoundError(
            f"No metadata found for topic: {topic}."
        )

    print(f"\nLoading search collection: {topic}")

    index = faiss.read_index(
        str(index_path)
    )

    with metadata_path.open("rb") as file:

        metadata = pickle.load(file)

    if index.ntotal != len(metadata):

        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    tokenized_corpus = [
        tokenize(item.get("chunk", ""))
        for item in metadata
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    resources = {
        "index": index,
        "metadata": metadata,
        "bm25": bm25,
        "tokenized_corpus": tokenized_corpus,
    }

    _SEARCH_CACHE[slug] = resources

    print(
        f"Loaded {len(metadata)} searchable chunks."
    )

    return resources


# --------------------------------------------------
# TITLE MATCHING
# --------------------------------------------------

def calculate_title_score(question, title):

    question_terms = set(
        tokenize(question)
    )

    title_terms = set(
        tokenize(title)
    )

    if not question_terms or not title_terms:
        return 0.0

    overlap = len(
        question_terms & title_terms
    )

    return overlap / len(question_terms)


# --------------------------------------------------
# NORMALIZE SCORES
# --------------------------------------------------

def normalize_scores(scores):

    scores = np.asarray(
        scores,
        dtype="float32",
    )

    if len(scores) == 0:
        return scores

    minimum = float(scores.min())

    maximum = float(scores.max())

    if maximum == minimum:
        return np.zeros_like(scores)

    return (
        scores - minimum
    ) / (
        maximum - minimum
    )


# --------------------------------------------------
# SEARCH PAPERS
# --------------------------------------------------

def search_papers(
    question,
    topic,
    top_k=5,
):
    """
    Search papers inside a selected topic collection.

    Uses:
    1. Semantic similarity through FAISS.
    2. BM25 keyword matching.
    3. Paper title matching.
    """

    if not question or not question.strip():

        raise ValueError(
            "Please enter a research question."
        )

    if not topic or not topic.strip():

        raise ValueError(
            "Please select a research topic."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be at least 1."
        )

    resources = load_search_resources(topic)

    index = resources["index"]

    metadata = resources["metadata"]

    bm25 = resources["bm25"]

    model = load_embedding_model()

    # ----------------------------------------------
    # 1. SEMANTIC SEARCH
    # ----------------------------------------------

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32",
    )

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        index.ntotal,
    )

    semantic_scores = semantic_scores[0]

    semantic_indices = semantic_indices[0]

    semantic_map = {}

    for score, idx in zip(
        semantic_scores,
        semantic_indices,
    ):

        if idx >= 0:

            semantic_map[int(idx)] = float(score)

    # ----------------------------------------------
    # 2. BM25 KEYWORD SEARCH
    # ----------------------------------------------

    question_tokens = tokenize(question)

    bm25_scores = bm25.get_scores(
        question_tokens
    )

    bm25_map = {
        idx: float(score)
        for idx, score in enumerate(bm25_scores)
    }

    # ----------------------------------------------
    # 3. TITLE MATCHING
    # ----------------------------------------------

    title_scores = {}

    for idx, item in enumerate(metadata):

        title_scores[idx] = calculate_title_score(
            question,
            item.get("title", ""),
        )

    # ----------------------------------------------
    # 4. COMBINE SCORES
    # ----------------------------------------------

    all_indices = set(semantic_map.keys())

    all_indices.update(
        bm25_map.keys()
    )

    all_indices.update(
        title_scores.keys()
    )

    candidate_indices = list(
        all_indices
    )

    semantic_values = normalize_scores([
        semantic_map.get(idx, 0.0)
        for idx in candidate_indices
    ])

    bm25_values = normalize_scores([
        bm25_map.get(idx, 0.0)
        for idx in candidate_indices
    ])

    title_values = normalize_scores([
        title_scores.get(idx, 0.0)
        for idx in candidate_indices
    ])

    # Weighted hybrid ranking.
    combined_scores = (
        0.60 * semantic_values
        + 0.25 * bm25_values
        + 0.15 * title_values
    )

    ranked_candidates = sorted(
        zip(
            candidate_indices,
            combined_scores,
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    # ----------------------------------------------
    # 5. RETURN DISTINCT PAPERS
    # ----------------------------------------------

    results = []

    seen_papers = set()

    for idx, score in ranked_candidates:

        item = metadata[idx]

        paper_id = item.get(
            "paper_id",
            "",
        )

        if not paper_id:
            continue

        if paper_id in seen_papers:
            continue

        seen_papers.add(paper_id)

        results.append({

            "title": item.get(
                "title",
                "Unknown title",
            ),

            "paper_id": paper_id,

            "authors": item.get(
                "authors",
                [],
            ),

            "published": item.get(
                "published",
                "",
            ),

            "url": item.get(
                "url",
                "",
            ),

            "section": item.get(
                "section",
                "main text",
            ),

            "chunk": item.get(
                "chunk",
                "",
            ),

            "similarity_score": round(
                semantic_map.get(idx, 0.0),
                4,
            ),

            "relevance_score": round(
                float(score),
                4,
            ),

            "matched_terms": list(
                set(question_tokens)
                & set(tokenize(item.get("chunk", "")))
            ),

            "text": item.get(
                "chunk",
                "",
            ),

        })

        if len(results) >= top_k:
            break

    return results


# --------------------------------------------------
# MANUAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    topic = input(
        "\nEnter research topic: "
    ).strip()

    question = input(
        "\nEnter your research question: "
    ).strip()

    try:

        results = search_papers(
            question=question,
            topic=topic,
            top_k=5,
        )

        print("\nSEARCH RESULTS")
        print("=" * 60)

        for number, paper in enumerate(
            results,
            start=1,
        ):

            print(f"\n{number}. {paper['title']}")

            print(
                f"Paper ID: {paper['paper_id']}"
            )

            print(
                f"Relevance: {paper['relevance_score']}"
            )

            print(
                f"Section: {paper['section']}"
            )

            print(
                f"Text: {paper['chunk'][:500]}"
            )

    except Exception as error:

        print(
            f"\nSearch failed: {error}"
        )
