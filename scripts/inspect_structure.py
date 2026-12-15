from pathlib import Path
import re

TEXT_PATH = Path("data/processed/vehicle_and_traffic_management.txt")

text = TEXT_PATH.read_text(encoding="utf-8")

print(f"Total characters: {len(text)}")

print("\n" + "=" * 70)
print("POSSIBLE CHAPTER HEADINGS")
print("=" * 70)

chapter_pattern = re.compile(r"परि.{0,15}छेद", re.UNICODE)

for match in chapter_pattern.finditer(text):
    start = max(0, match.start() - 50)
    end = min(len(text), match.end() + 100)

    print(repr(text[start:end]))
    print("-" * 50)

print("\n" + "=" * 70)
print("POSSIBLE SCHEDULE HEADINGS")
print("=" * 70)

schedule_pattern = re.compile(r"अनु.{0,15}सूची", re.UNICODE)

for match in schedule_pattern.finditer(text):
    start = max(0, match.start() - 30)
    end = min(len(text), match.end() + 100)

    print(repr(text[start:end]))
    print("-" * 50)
