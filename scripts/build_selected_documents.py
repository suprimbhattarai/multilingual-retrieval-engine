import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SELECTED_DIR = PROJECT_ROOT / "data" / "processed" / "selected_rules"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "selected_documents.jsonl"

SECTION_LANGUAGES = {
    "driving_licence": "ne",
    "driver_conductor_duties": "ne",
    "traffic_signals": "ne",
    "traffic_signs_schedule_63": "ne",
}


def build_documents():
    documents = []
    doc_number = 1

    for section, language in SECTION_LANGUAGES.items():
        section_dir = SELECTED_DIR / "raw_text" / section

        for text_file in sorted(section_dir.glob("*.txt")):
            text = text_file.read_text(encoding="utf-8").strip()

            if not text:
                continue

            page_number = int(text_file.stem.replace("page_", ""))

            document = {
                "doc_id": f"traffic_page_{doc_number:03}",
                "language": language,
                "text": text,
                "source": "vehicle_and_traffic_management.pdf",
                "section": section,
                "page_number": page_number,
            }

            documents.append(document)
            doc_number += 1

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")

    print("=" * 55)
    print("DOCUMENT CORPUS CREATED")
    print("=" * 55)
    print(f"Documents: {len(documents)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_documents()
