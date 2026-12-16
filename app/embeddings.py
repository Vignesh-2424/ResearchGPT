
import json
import pickle
import re

import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("data")
TEXT_DIR = DATA_DIR / "extracted_text"
COLLECTIONS_DIR = DATA_DIR / "collections"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = None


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

    slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        topic,
    ).strip("_")

    return slug


# --------------------------------------------------
# LOAD TOPIC COLLECTION
# --------------------------------------------------

def load_active_papers(topic):

    slug = get_topic_slug(topic)

    collection_dir = COLLECTIONS_DIR / slug

    manifest_path = collection_dir / "papers.json"

    # Support the previous Computer Vision collection
    # if it has not yet been migrated to the new format.

    if not manifest_path.exists():

        old_manifest_path = DATA_DIR / "active_papers.json"

        if old_manifest_path.exists():

            with old_manifest_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                old_manifest = json.load(file)

            if (
                isinstance(old_manifest, dict)
                and old_manifest.get("topic", "").strip().lower()
                == topic.strip().lower()
            ):

                print(
                    "\nUsing the existing legacy collection."
                )

                paper_ids = old_manifest.get(
                    "paper_ids",
                    [],
                )

            else:

                raise FileNotFoundError(
                    f"No collection found for topic: {topic}"
                )

        else:

            raise FileNotFoundError(
                f"No collection found for topic: {topic}"
            )

    else:

        with manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            manifest = json.load(file)

        paper_ids = manifest.get(
            "paper_ids",
            [],
        )

    if not paper_ids:

        raise ValueError(
            f"No papers found in collection: {topic}"
        )

    papers = []

    for paper_id in paper_ids:

        safe_id = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            paper_id,
        )

        text_path = TEXT_DIR / f"{safe_id}.json"

        if not text_path.exists():

            print(
                f"Warning: Missing extracted paper: {paper_id}"
            )

            continue

        try:

            with text_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                paper = json.load(file)

            papers.append(paper)

        except (OSError, json.JSONDecodeError) as error:

            print(
                f"Could not load {paper_id}: {error}"
            )

    if not papers:

        raise ValueError(
            "No extracted research papers could be loaded."
        )

    print(
        f"\nLoaded {len(papers)} papers for topic: {topic}"
    )

    return papers


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def split_text_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# EXTRACT PAPER SECTIONS
# --------------------------------------------------

def get_paper_sections(paper):

    sections = paper.get("sections", {})

    if not isinstance(sections, dict):
        sections = {}

    if sections:

        return sections

    full_text = paper.get(
        "full_text",
        "",
    )

    if full_text.strip():

        return {
            "main text": full_text
        }

    return {}


# --------------------------------------------------
# CREATE PAPER CHUNKS
# --------------------------------------------------

def create_paper_chunks(papers):

    all_chunks = []

    excluded_sections = {
        "references",
        "bibliography",
        "works cited",
    }

    for paper in papers:

        sections = get_paper_sections(paper)

        for section_name, section_text in sections.items():

            if section_name.lower().strip() in excluded_sections:
                continue

            chunks = split_text_into_chunks(
                section_text
            )

            for chunk in chunks:

                all_chunks.append({

                    "paper_id": paper.get(
                        "arxiv_id",
                        "",
                    ),

                    "title": paper.get(
                        "title",
                        "Unknown title",
                    ),

                    "authors": paper.get(
                        "authors",
                        [],
                    ),

                    "published": paper.get(
                        "published",
                        "",
                    ),

                    "url": paper.get(
                        "paper_url",
                        "",
                    ),

                    "section": section_name,

                    "chunk": chunk,

                    "topic": paper.get(
                        "topic",
                        "",
                    ),

                })

    print(
        f"\nCreated {len(all_chunks)} text chunks."
    )

    return all_chunks


# --------------------------------------------------
# BUILD FAISS INDEX
# --------------------------------------------------

def build_vector_index(topic):

    slug = get_topic_slug(topic)

    collection_dir = COLLECTIONS_DIR / slug

    collection_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 55)
    print("BUILDING TOPIC-SPECIFIC VECTOR INDEX")
    print("=" * 55)

    # 1. Load papers belonging to this topic.

    papers = load_active_papers(topic)

    # 2. Split papers into chunks.

    chunks = create_paper_chunks(papers)

    if not chunks:

        raise ValueError(
            "No text chunks available for embedding."
        )

    # 3. Load embedding model.

    model = load_embedding_model()

    # 4. Convert text chunks into embeddings.

    texts = [
        item["chunk"] for item in chunks
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32",
    )

    # 5. Create FAISS index.

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(embeddings)

    # 6. Save topic-specific index.

    index_path = collection_dir / "papers.faiss"

    metadata_path = collection_dir / "metadata.pkl"

    faiss.write_index(
        index,
        str(index_path),
    )

    with metadata_path.open("wb") as file:

        pickle.dump(
            chunks,
            file,
        )

    # 7. Verify saved index.

    saved_index = faiss.read_index(
        str(index_path)
    )

    if saved_index.ntotal != len(chunks):

        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    if len(chunks) != len(embeddings):

        raise ValueError(
            "Embedding and metadata counts do not match."
        )

    print("\n" + "=" * 55)
    print("VECTOR INDEX COMPLETED")
    print("=" * 55)

    print(f"Topic: {topic}")
    print(f"Papers: {len(papers)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embedding dimensions: {dimension}")
    print(f"FAISS vectors: {saved_index.ntotal}")

    print(f"\nIndex saved: {index_path}")
    print(f"Metadata saved: {metadata_path}")

    return saved_index, chunks


# --------------------------------------------------
# MANUAL EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    topic = input(
        "\nEnter the research topic to index: "
    ).strip()

    try:

        build_vector_index(topic)

    except Exception as error:

        print(
            f"\nEmbedding pipeline failed: {error}"
        )
