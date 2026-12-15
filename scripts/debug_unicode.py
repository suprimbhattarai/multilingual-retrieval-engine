from pathlib import Path

text = Path("data/processed/vehicle_and_traffic_management.txt").read_text(
    encoding="utf-8"
)

# Print the beginning of the extracted text
print("FIRST 1500 CHARACTERS:")
print(repr(text[:1500]))

print("\n" + "=" * 60)
print("SEARCHING FOR CHAPTER WORD")

# Search for the word using individual characters
for index, char in enumerate(text):
    if char == "प":
        print(f"Found 'प' at index: {index}")
        print(repr(text[max(0, index - 50) : index + 100]))
        break

print("\n" + "=" * 60)
print("UNICODE CHARACTER INSPECTION")

sample = text[:500]

for char in sample:
    if ord(char) > 127:
        print(f"{char!r} -> U+{ord(char):04X}")
