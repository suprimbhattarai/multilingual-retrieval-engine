import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FILE_PATH = PROJECT_ROOT / "data" / "processed" / "selected_documents.jsonl"

with FILE_PATH.open(encoding="utf-8") as file:
    documents = [json.loads(line) for line in file]

print(f"Total documents: {len(documents)}")

for document in documents[:5]:
    print("\n" + "=" * 60)
    print("ID:", document["doc_id"])
    print("Section:", document["section"])
    print("Page:", document["page_number"])
    print("Language:", document["language"])
    print("Text:", document["text"][:250])
