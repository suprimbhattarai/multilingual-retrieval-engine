from pathlib import Path
import re

import pymupdf

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

OUTPUT_DIR = Path("data/processed/extracted_fonts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pdf = pymupdf.open(PDF_PATH)

seen_fonts = set()

for page_number in range(len(pdf)):
    page = pdf[page_number]

    for font in page.get_fonts(full=True):
        xref = font[0]

        if xref in seen_fonts:
            continue

        seen_fonts.add(xref)

        extracted = pdf.extract_font(xref)

        if not extracted:
            continue

        base_name, extension, font_type, font_data = extracted

        safe_name = re.sub(
            r'[<>:"/\\|?*]',
            "_",
            base_name,
        )

        output_path = OUTPUT_DIR / f"{xref}_{safe_name}.{extension}"

        output_path.write_bytes(font_data)

        print(
            f"Extracted: {base_name} " f"| Type: {font_type} " f"| File: {output_path}"
        )

print(f"\nTotal unique fonts: {len(seen_fonts)}")
