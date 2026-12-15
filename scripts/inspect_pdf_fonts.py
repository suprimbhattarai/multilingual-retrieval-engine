from pathlib import Path

import pymupdf

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

pdf = pymupdf.open(PDF_PATH)

for page_number in [0, 1, 9, 199]:
    page = pdf[page_number]

    print("\n" + "=" * 70)
    print(f"PAGE {page_number + 1}")
    print("=" * 70)

    fonts = page.get_fonts(full=True)

    for font in fonts:
        print(font)
