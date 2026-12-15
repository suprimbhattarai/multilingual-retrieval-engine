from pathlib import Path
import pymupdf

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

pdf = pymupdf.open(PDF_PATH)

# Kalimati Type0 font discovered in the previous inspection.
font_xref = 12

print("=" * 70)
print("KALIMATI FONT INSPECTION")
print("=" * 70)

font_object = pdf.xref_object(font_xref)
print("\nFONT OBJECT:")
print(font_object)

# Inspect descendant font.
descendant_type, descendant_value = pdf.xref_get_key(font_xref, "DescendantFonts")

print("\nDESCENDANT FONT:")
print(descendant_type, descendant_value)

if descendant_type == "xref":
    descendant_xref = int(descendant_value.split()[0])

    print(pdf.xref_object(descendant_xref))

# Inspect ToUnicode CMap.
mapping_type, mapping_value = pdf.xref_get_key(font_xref, "ToUnicode")

if mapping_type == "xref":
    cmap_xref = int(mapping_value.split()[0])
    cmap = pdf.xref_stream(cmap_xref)

    if cmap:
        output_path = Path("data/processed/kalimati_tounicode.cmap")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_bytes(cmap)

        print("\nCMap saved to:", output_path)

        print("\nCMap size:", len(cmap), "bytes")
else:
    print("\nNo ToUnicode CMap found.")


# Inspect the actual descendant CIDFont.
descendant_array = pdf.xref_object(descendant_xref)

print("\nDESCENDANT ARRAY:")
print(descendant_array)

# The array contains the actual CIDFont reference.
cid_font_xref = 14

print("\nACTUAL CIDFONT OBJECT:")
print(pdf.xref_object(cid_font_xref))

# Inspect its font descriptor.
descriptor_type, descriptor_value = pdf.xref_get_key(
    cid_font_xref,
    "FontDescriptor",
)

print("\nFONT DESCRIPTOR:")
print(descriptor_type, descriptor_value)

if descriptor_type == "xref":
    descriptor_xref = int(descriptor_value.split()[0])

    print(pdf.xref_object(descriptor_xref))

    # Inspect embedded font program references.
    for key in ("FontFile", "FontFile2", "FontFile3"):
        file_type, file_value = pdf.xref_get_key(
            descriptor_xref,
            key,
        )

        if file_type != "null":
            print(f"\n{key}: {file_type} {file_value}")
