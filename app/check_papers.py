
import json
import re
from pathlib import Path

TEXT_DIR = Path("data/extracted_text")

KEYWORDS = [
    "object detection",
    "object detector",
    "yolo",
    "faster r-cnn",
    "faster r-cnn",
    "detr",
    "bounding box",
    "instance detection"
]


def main():
    files = list(TEXT_DIR.glob("*.json"))

    print(f"Total paper files: {len(files)}\n")

    matches = []

    for path in files:
        try:
            with path.open("r", encoding="utf-8") as file:
                paper = json.load(file)

            title = paper.get("title", "Unknown title")
            abstract = paper.get("abstract", "")
            text = paper.get("full_text", "")

            # Check the title and abstract first.
            searchable = f"{title}\n{abstract}".lower()
            found = [
                keyword for keyword in KEYWORDS
                if keyword in searchable
            ]

            if found:
                matches.append((title, found, path.name))

        except (OSError, json.JSONDecodeError) as error:
            print(f"Could not read {path.name}: {error}")

    if not matches:
        print("No papers matched the object-detection keywords.")
        print("We may need to improve paper collection in Step 2.")
        return

    print(f"Papers matching object-detection keywords: {len(matches)}\n")

    for title, keywords, filename in matches:
        print(f"Title: {title}")
        print(f"Matched: {', '.join(keywords)}")
        print(f"File: {filename}")
        print("-" * 60)


if __name__ == "__main__":
    main()
