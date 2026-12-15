from pathlib import Path
from pypdf import PdfReader

SOURCE_DIR = Path("data/raw/sources")

for pdf_path in sorted(SOURCE_DIR.glob("*.pdf")):
    reader = PdfReader(pdf_path)

    print("\n" + "=" * 60)
    print(f"FILE: {pdf_path.name}")
    print(f"PAGES: {len(reader.pages)}")
    print("=" * 60)

    first_page_text = reader.pages[0].extract_text() or ""

    if first_page_text.strip():
        print(first_page_text[:2000])
    else:
        print("WARNING: No extractable text on the first page.")
