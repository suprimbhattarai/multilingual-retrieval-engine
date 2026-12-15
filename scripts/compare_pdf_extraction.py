from pathlib import Path
import fitz

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

doc = fitz.open(PDF_PATH)

sample_pages = [0, 1, 9, 199, 205]

for page_index in sample_pages:
    page = doc[page_index]
    text = page.get_text("text")

    print("\n" + "=" * 70)
    print(f"PAGE: {page_index + 1}")
    print("=" * 70)

    print(text[:1500])
