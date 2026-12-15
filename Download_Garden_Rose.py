import requests
import imagehash
import time
import csv
import random

from pathlib import Path
from PIL import Image
from io import BytesIO

TARGET = 30
THRESHOLD = 5

folder = Path("garden_rose_test") / "rose"
folder.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

known_hashes = set()

print("Checking existing images...")

for root in [
    "raw_dataset",
    "Dataset",
    "Dataset_Clean",
    "Dataset_backup",
    "backups",
    "rejected_images",
    "prediction_images",
    "prediction_images_round1",
    "rejected_prediction_images",
    "fresh_test",
    "rejected_fresh_test",
    "garden_rose_test"
]:

    for path in Path(root).rglob("*"):

        if path.is_file() and path.suffix.lower() in extensions:

            try:
                with Image.open(path) as img:
                    known_hashes.add(
                        imagehash.phash(img.convert("RGB"))
                    )

            except Exception:
                pass

print("Known hashes:", len(known_hashes))

session = requests.Session()

session.headers.update({
    "User-Agent": "FlowerPredictionStudentProject/1.0"
})

API = "https://commons.wikimedia.org/w/api.php"

search_terms = [
    "hybrid tea rose flower",
    "red garden rose cultivar",
    "pink garden rose cultivar",
    "yellow garden rose cultivar",
    "white garden rose cultivar",
    "floribunda rose flower"
]

random.seed(42)

count = len(list(folder.glob("*.jpg")))

for query in search_terms:

    if count >= TARGET:
        break

    print(f"\nSearching: {query}")

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query + " filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 640,
        "format": "json"
    }

    try:

        response = session.get(
            API, params=params, timeout=30
        )

        response.raise_for_status()

        pages = list(
            response.json().get(
                "query", {}
            ).get("pages", {}).values()
        )

        random.shuffle(pages)

    except Exception as e:

        print("API error:", e)
        continue

    for page in pages:

        if count >= TARGET:
            break

        try:

            info = page["imageinfo"][0]

            metadata = info.get("extmetadata", {})

            license_name = metadata.get(
                "LicenseShortName", {}
            ).get("value", "")

            if not license_name.startswith(
                ("CC BY", "CC0", "Public domain")
            ):
                continue

            url = info.get("thumburl") or info["url"]

            filename = f"rose_commons_{page['pageid']}.jpg"

            destination = folder / filename

            if destination.exists():
                continue

            response = session.get(url, timeout=30)
            response.raise_for_status()

            with Image.open(
                BytesIO(response.content)
            ) as image:

                img = image.convert("RGB")

            phash = imagehash.phash(img)

            if any(
                phash - old_hash <= THRESHOLD
                for old_hash in known_hashes
            ):
                continue

            img.save(destination, quality=95)

            known_hashes.add(phash)

            count += 1

            log_path = Path("garden_rose_sources.csv")
            new_file = not log_path.exists()

            with log_path.open(
                "a", newline="", encoding="utf-8"
            ) as log:

                writer = csv.writer(log)

                if new_file:
                    writer.writerow([
                        "Filename",
                        "Class",
                        "Path",
                        "Source",
                        "License",
                        "Artist"
                    ])

                writer.writerow([
                    filename,
                    "rose",
                    str(destination),
                    info.get("descriptionurl", ""),
                    license_name,
                    metadata.get(
                        "Artist", {}
                    ).get("value", "")
                ])

            print(f"Garden Rose: {count}/{TARGET}")

        except Exception as e:

            print("Skipped:", e)

        finally:

            time.sleep(1)

print("\n===== GARDEN ROSE TEST SUMMARY =====")
print("Total Garden Rose Images:", count)
print("Target:", TARGET)
print("Missing:", max(0, TARGET - count))
print("===== DOWNLOAD COMPLETED =====")