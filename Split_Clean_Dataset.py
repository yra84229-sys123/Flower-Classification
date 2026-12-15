
import random
import shutil
import pandas as pd

from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

SOURCE = Path("raw_dataset")
DESTINATION = Path("Dataset_Clean")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

random.seed(SEED)

class_names = [
    "frangipani",
    "hibiscus",
    "lotus",
    "marigold",
    "rose"
]

extensions = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

# ==========================================
# CHECK SOURCE AND DESTINATION
# ==========================================

for flower in class_names:

    if not (SOURCE / flower).is_dir():
        raise FileNotFoundError(
            f"Missing class folder: {flower}"
        )

if DESTINATION.exists():
    raise FileExistsError(
        "Dataset_Clean already exists. "
        "Rename it before running again."
    )

# ==========================================
# CREATE DATASET FOLDERS
# ==========================================

for split in ["train", "validation", "test"]:

    for flower in class_names:

        folder = DESTINATION / split / flower

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

# ==========================================
# SPLIT DATASET
# ==========================================

summary = []
manifest = []

for flower in class_names:

    folder = SOURCE / flower

    images = sorted([
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
    ])

    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)

    train_images = images[:train_count]

    val_images = images[
        train_count:train_count + val_count
    ]

    test_images = images[
        train_count + val_count:
    ]

    splits = {
        "train": train_images,
        "validation": val_images,
        "test": test_images
    }

    for split_name, files in splits.items():

        for image_path in files:

            destination = (
                DESTINATION
                / split_name
                / flower
                / image_path.name
            )

            shutil.copy2(
                image_path,
                destination
            )

            manifest.append({
                "Class": flower,
                "Split": split_name,
                "Source": str(image_path),
                "Destination": str(destination)
            })

    summary.append({
        "Class": flower,
        "Train": len(train_images),
        "Validation": len(val_images),
        "Test": len(test_images),
        "Total": total
    })

    print(f"\n===== {flower.upper()} =====")

    print("Train:", len(train_images))
    print("Validation:", len(val_images))
    print("Test:", len(test_images))
    print("Total:", total)

# ==========================================
# FINAL SUMMARY
# ==========================================

df = pd.DataFrame(summary)

df.to_csv(
    "clean_split_summary.csv",
    index=False
)

pd.DataFrame(manifest).to_csv(
    "clean_split_manifest.csv",
    index=False
)

print("\n===== FINAL DATASET SUMMARY =====")

print(df.to_string(index=False))

print("\nTotal Training:", df["Train"].sum())
print("Total Validation:", df["Validation"].sum())
print("Total Testing:", df["Test"].sum())
print("Total Images:", df["Total"].sum())

print("\nDataset location:", DESTINATION)

print("\nDATASET SPLIT COMPLETED!")
