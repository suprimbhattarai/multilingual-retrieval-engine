from pathlib import Path

files = {
    "Raw extraction": Path(
        "data/processed/raw_extraction/vehicle_and_traffic_management.txt"
    ),
    "Corrected text": Path(
        "data/processed/corrected/vehicle_and_traffic_management.txt"
    ),
}

for name, path in files.items():
    print(f"\n{'=' * 55}")
    print(name)
    print(f"File: {path}")

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        continue

    text = path.read_text(encoding="utf-8")

    print(f"Size: {path.stat().st_size:,} bytes")
    print(f"Characters: {len(text):,}")
    print(f"Words: {len(text.split()):,}")
    print("\nPreview:")
    print(text[:1500] if text else "[EMPTY FILE]")
