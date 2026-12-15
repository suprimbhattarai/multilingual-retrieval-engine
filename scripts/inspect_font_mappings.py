from pathlib import Path

import pymupdf

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

pdf = pymupdf.open(PDF_PATH)

page = pdf[0]

fonts = page.get_fonts(full=True)

seen = set()

for font in fonts:
    xref = font[0]

    if xref in seen:
        continue

    seen.add(xref)

    print("\n" + "=" * 70)
    print(f"FONT XREF: {xref}")
    print(f"BASE FONT: {font[3]}")
    print(f"FONT TYPE: {font[2]}")
    print("=" * 70)

    try:
        font_object = pdf.xref_object(xref)

        print("\nFONT OBJECT:")
        print(font_object[:2000])

        mapping_type, mapping_value = pdf.xref_get_key(
            xref,
            "ToUnicode",
        )

        print("\nToUnicode reference:")
        print(mapping_type, mapping_value)

        if mapping_type == "xref":
            cmap_xref = int(mapping_value.split()[0])

            cmap = pdf.xref_stream(cmap_xref)

            if cmap:
                print("\nToUnicode CMap:")
                print(
                    cmap[:3000].decode(
                        "latin-1",
                        errors="replace",
                    )
                )

    except Exception as error:
        print(f"Inspection error: {error}")
