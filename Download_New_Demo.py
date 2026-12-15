import requests
import imagehash
import pandas as pd
import time

from PIL import Image
from pathlib import Path
from io import BytesIO

OUTPUT = Path("new_demo_images")
TARGET = 5
THRESHOLD = 5

classes = [
    "frangipani",
    "hibiscus",
    "lotus",
    "marigold",
    "rose"
]

# Search garden rose photographs
queries = [
    'incategory:"Hybrid tea roses"',
    'incategory:"Floribunda roses"',
    "Rosa garden cultivar flower closeup"
]

headers = {
    "User-Agent": "FlowerClassificationStudentProject/1.0"
}

session = requests.Session()
session.headers.update(headers)

# Existing folders for duplicate checking
existing_folders = [
    "raw_dataset",
    "Dataset_Clean",
    "prediction_images",
    "prediction_images_round1",
    "fresh_test",
    "garden_rose_test",
    "backups",
    "rejected_images",
    "rejected_fresh_test",
    "rejected_garden_rose",
    "rejected_prediction_images",
    "rejected_new_demo",
    "new_demo_images",
    "../Flower_Project_Archive"
]

existing_hashes = []

print("Checking existing images...")

for folder in existing_folders:

    for path in Path(folder).rglob("*"):

        if path.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".webp"
        ]:

            try:
                with Image.open(path) as img:
                    existing_hashes.append(
                        imagehash.phash(img.convert("RGB"))
                    )

            except Exception:
                continue

print("Existing hashes:", len(existing_hashes))

records = []

# Exclude unsuitable images
blocked_words = [
    "drawing",
    "illustration",
    "painting",
    "engraving",
    "stamp",
    "catalog",
    "catalogue",
    "botanical plate",
    "postcard",
    "lithograph",
    "watercolor",
    "watercolour",
    "advertisement"
]

# Download only missing garden roses
flower = "rose"

folder = OUTPUT / flower
folder.mkdir(parents=True, exist_ok=True)

count = len(list(folder.glob("*.jpg")))

print(f"\nGarden Rose: {count}/{TARGET}")
print(f"Need {max(0, TARGET - count)} new images")

for query in queries:

    if count >= TARGET:
        break

    print(f"\nSearching: {query}")

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query + " filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": 100,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 800,
        "format": "json"
    }

    try:
        response = session.get(
            "https://commons.wikimedia.org/w/api.php",
            params=params,
            timeout=60
        )

        response.raise_for_status()

        pages = response.json().get(
            "query", {}
        ).get("pages", {})

    except Exception as e:
        print("Search failed:", e)
        continue

    for page in pages.values():

        if count >= TARGET:
            break

        try:
            title = page.get("title", "").lower()

            if any(
                word in title for word in blocked_words
            ):
                continue

            info = page["imageinfo"][0]

            url = info.get(
                "thumburl", info["url"]
            )

            metadata = info.get(
                "extmetadata", {}
            )

            license_name = metadata.get(
                "LicenseShortName", {}
            ).get("value", "")

            if not license_name:
                continue

            filename = f"rose_{page['pageid']}.jpg"
            path = folder / filename

            if path.exists():
                continue

            print(f"Checking: {title}")

            data = session.get(
                url,
                timeout=60
            )

            data.raise_for_status()

            img = Image.open(
                BytesIO(data.content)
            ).convert("RGB")

            # Minimum image size
            if min(img.size) < 224:
                continue

            # Check duplicate images
            new_hash = imagehash.phash(img)

            duplicate = any(
                new_hash - old_hash <= THRESHOLD
                for old_hash in existing_hashes
            )

            if duplicate:
                print("Skipped duplicate")
                continue

            # Save image
            img.save(path, quality=95)

            existing_hashes.append(new_hash)

            records.append({
                "Class": flower,
                "Path": str(path),
                "Source": info["descriptionurl"],
                "Image_URL": info["url"],
                "License": license_name,
                "Artist": metadata.get(
                    "Artist", {}
                ).get("value", "")
            })

            count += 1

            print(f"Downloaded rose: {count}/{TARGET}")

            time.sleep(1)

        except Exception as e:
            print("Skipped:", e)

# Save image sources
source_file = Path("new_demo_sources.csv")

if records:

    df = pd.DataFrame(records)

    df.to_csv(
        source_file,
        mode="a",
        header=not source_file.exists(),
        index=False
    )

# Final summary for all five classes
print("\n===== DOWNLOAD SUMMARY =====")

total_images = 0

for flower in classes:

    total = len(
        list((OUTPUT / flower).glob("*.jpg"))
    )

    total_images += total

    print(f"{flower}: {total}/{TARGET} images")

print(f"\nTotal Images: {total_images}/25")
print(f"New Downloaded Images: {len(records)}")

if total_images == 25:
    print("Download completed successfully!")
else:
    print("Some images are still missing.")