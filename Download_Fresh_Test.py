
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
MAX_PAGES = 50
flowers = {
    "lotus": "Nelumbo"
}

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

ROOT = Path("fresh_test")
ROOT.mkdir(exist_ok=True)

known_hashes = set()
known_names = set()

print("Checking existing datasets...")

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
    "fresh_test"
]:

    for path in Path(root).rglob("*"):

        if path.is_file() and path.suffix.lower() in extensions:

            known_names.add(path.name)

            try:
                with Image.open(path) as img:
                    known_hashes.add(
                        imagehash.phash(img.convert("RGB"))
                    )
            except Exception:
                pass

print("Known image hashes:", len(known_hashes))

session = requests.Session()

session.headers.update({
    "User-Agent": "FlowerPredictionStudentProject/1.0"
})

random.seed(42)

for flower, taxon in flowers.items():

    folder = ROOT / flower
    folder.mkdir(exist_ok=True)

    count = len(list(folder.glob("*.jpg")))

    print(f"\n===== {flower.upper()} =====")
    print("Current images:", count)
    print("Need:", max(0, TARGET - count))

    for page in range(1, MAX_PAGES + 1):

        if count >= TARGET:
            break

        params = {
    "taxon_name": taxon,
    "photos": "true",
    "photo_license": "cc0,cc-by,cc-by-sa",
    "per_page": 100,
    "page": page,
    "order_by": "observed_on",
    "order": "desc"
}

        try:
            response = session.get(
                "https://api.inaturalist.org/v1/observations",
                params=params,
                timeout=30
            )

            response.raise_for_status()

            observations = response.json()["results"]

        except Exception as e:
            print("API error:", e)
            break

        if not observations:
            print("No more observations available.")
            break

        random.shuffle(observations)

        for obs in observations:

            if count >= TARGET:
                break

            filename = f"{flower}_{obs['id']}.jpg"

            if filename in known_names:
                continue

            for photo in obs.get("photos", []):

                license_code = photo.get("license_code")

                if license_code not in {
                    "cc0", "cc-by", "cc-by-sa"
                }:
                    continue

                url = (photo.get("url") or "").replace(
                    "square", "medium"
                )

                if not url:
                    continue

                try:
                    response = session.get(
                        url,
                        timeout=30
                    )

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

                    destination = folder / filename

                    img.save(destination, quality=95)

                    known_hashes.add(phash)
                    known_names.add(filename)

                    log_path = Path("fresh_test_sources.csv")
                    new_file = not log_path.exists()

                    with log_path.open(
                        "a",
                        newline="",
                        encoding="utf-8"
                    ) as log:

                        writer = csv.writer(log)

                        if new_file:
                            writer.writerow([
                                "Filename",
                                "Class",
                                "Path",
                                "Source",
                                "License",
                                "Attribution"
                            ])

                        writer.writerow([
                            filename,
                            flower,
                            str(destination),
                            obs.get("uri"),
                            license_code,
                            photo.get("attribution")
                        ])

                    count += 1

                    print(
                        f"{flower}: {count}/{TARGET}"
                    )

                    break

                except Exception as e:
                    print("Skipped:", e)

                finally:
                    time.sleep(1)

        time.sleep(1)

    print(f"Final count: {count}/{TARGET}")

print("\n===== FRESH TEST DATASET SUMMARY =====")

all_classes = [
    "frangipani",
    "hibiscus",
    "lotus",
    "marigold",
    "rose"
]

total = 0

for flower in all_classes:

    count = len(
        list((ROOT / flower).glob("*.jpg"))
    )

    total += count

    print(f"{flower.capitalize()}: {count}/{TARGET}")

target_total = TARGET * len(all_classes)

print("\nTotal Fresh Images:", total)
print("Target Images:", target_total)
print("Missing Images:", max(0, target_total - total))

print("\n===== DOWNLOAD COMPLETED =====")