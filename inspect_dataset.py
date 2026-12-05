
import zipfile
from pathlib import Path
from io import TextIOWrapper

dataset_path = Path("data/processed_data.zip")

if not dataset_path.exists():
    print("ERROR: Dataset ZIP file not found!")
    print("Check that processed_data.zip is inside the data folder.")
    raise SystemExit

print("\n========== PATHDSP DATASET INSPECTOR ==========\n")

with zipfile.ZipFile(dataset_path, "r") as archive:
    files = archive.infolist()

    print("TOTAL FILES:", len(files))
    print("\nFILES INSIDE DATASET:\n")

    for file in files:
        if not file.is_dir():
            print(file.filename, "-", round(file.file_size / 1024, 2), "KB")

    print("\n========== DATA PREVIEW ==========\n")

    candidates = [
        f for f in files
        if f.filename.lower().endswith(
            (".csv", ".tsv", ".txt")
        ) and not f.is_dir()
    ]

    if not candidates:
        print("No CSV, TSV or TXT files found.")
    else:
        for file in candidates[:5]:
            print("\nFILE:", file.filename)

            with archive.open(file) as raw:
                text_file = TextIOWrapper(
                    raw, encoding="utf-8", errors="replace"
                )

                for line_number, line in enumerate(text_file):
                    print(line.rstrip()[:250])

                    if line_number >= 3:
                        break

print("\n========== INSPECTION COMPLETE ==========")
