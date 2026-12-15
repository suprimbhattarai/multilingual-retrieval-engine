from pathlib import Path

import pymupdf

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

pdf = pymupdf.open(PDF_PATH)

for page_number in [0, 1, 9]:
    page = pdf[page_number]

    print("\n" + "=" * 80)
    print(f"PAGE {page_number + 1}")
    print("=" * 80)

    blocks = page.get_text("dict")["blocks"]

    for block in blocks:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()

                if not text:
                    continue

                print(
                    f"\nFONT: {span['font']}"
                    f"\nSIZE: {span['size']}"
                    f"\nTEXT: {text}"
                )
