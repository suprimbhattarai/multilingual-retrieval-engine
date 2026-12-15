import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SELECTED_DIR = PROJECT_ROOT / "data" / "processed" / "selected_rules"

MANIFEST_PATH = SELECTED_DIR / "manifest.json"

manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

print("=" * 75)
print("SELECTED RULES EXTRACTION REPORT")
print("=" * 75)

total_chars = 0
empty_pages = []

for item in manifest:
    text_path = PROJECT_ROOT / item["text_file"]
    text = text_path.read_text(encoding="utf-8")

    total_chars += len(text)

    if not text.strip():
        empty_pages.append(item["pdf_page_number"])

    print(f"\nSection: {item['section']}")
    print(f"PDF page: {item['pdf_page_number']}")
    print(f"Characters: {len(text)}")
    print("-" * 60)
    print(text[:500])

print("\n" + "=" * 75)
print("SUMMARY")
print("=" * 75)

print(f"Total selected pages: {len(manifest)}")
print(f"Total extracted characters: {total_chars}")
print(f"Empty pages: {empty_pages}")
