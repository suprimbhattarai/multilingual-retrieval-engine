from pathlib import Path
from pypdf import PdfReader

pdf_path = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

reader = PdfReader(pdf_path)

total_pages = len(reader.pages)
empty_pages = []
total_characters = 0

print(f"Total pages: {total_pages}")

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    character_count = len(text.strip())

    total_characters += character_count

    if character_count == 0:
        empty_pages.append(page_number)

print(f"Total extracted characters: {total_characters}")
print(f"Pages without extractable text: {len(empty_pages)}")

if empty_pages:
    print("Empty page numbers:", empty_pages)

# Inspect selected pages
sample_pages = [1, 2, 3, 10, 20, 50, 100, 150, 200, 206]

for page_number in sample_pages:
    if page_number <= total_pages:
        text = reader.pages[page_number - 1].extract_text() or ""

        print("\n" + "=" * 60)
        print(f"PAGE {page_number}")
        print("=" * 60)
        print(text[:1200])
