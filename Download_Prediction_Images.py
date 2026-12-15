
import requests
import imagehash
import time

from pathlib import Path
from PIL import Image
from io import BytesIO

TARGET = 20
THRESHOLD = 5

flowers = {
    "frangipani": "Plumeria",
    "hibiscus": "Hibiscus rosa-sinensis",
    "lotus": "Nelumbo nucifera",
    "marigold": "Tagetes",
    "rose": "Rosa"
}

folder = Path("prediction_images")
folder.mkdir(exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

known_hashes = set()

print("Checking existing dataset images...")

for root in [
    "raw_dataset",
    "Dataset_Clean",
    "Dataset",
    "Dataset_backup",
    "backups",
    "rejected_images",
    "prediction_images"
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

session = requests.Session()

session.headers.update({
    "User-Agent": "FlowerPredictionStudentProject/1.0"
})

for flower, taxon in flowers.items():

    print(f"\n===== {flower.upper()} =====")

    count = len(list(folder.glob(f"{flower}_*.jpg")))

    for page in range(1, 21):

        if count >= TARGET:
            break

        params = {
    "taxon_name": taxon,
    "quality_grade": "research",
    "photos": "true",
    "photo_license": "cc0,cc-by,cc-by-sa",
    "term_id": 12,
    "term_value_id": 13,
    "per_page": 100,
    "page": page,
    "order_by": "id",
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
            break

        for obs in observations:

            if count >= TARGET:
                break

            for photo in obs.get("photos", []):

                if photo.get("license_code") not in {
                    "cc0", "cc-by", "cc-by-sa"
                }:
                    continue

                url = (photo.get("url") or "").replace(
                    "square", "medium"
                )

                if not url:
                    continue

                filename = f"{flower}_{obs['id']}.jpg"
                destination = folder / filename

                if destination.exists():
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

                    img.save(destination, quality=95)

                    known_hashes.add(phash)

                    count += 1

                    print(
                        f"Downloaded: {filename} "
                        f"| {count}/{TARGET}"
                    )

                    with open(
                        "prediction_sources.txt",
                        "a",
                        encoding="utf-8"
                    ) as log:

                        log.write(
                            f"{filename} | "
                            f"{obs.get('uri')} | "
                            f"{photo.get('license_code')} | "
                            f"{photo.get('attribution')}\n"
                        )

                    break

                except Exception as e:
                    print("Skipped:", e)

                finally:
                    time.sleep(1)

        time.sleep(1)

    print(f"Final count: {count}/{TARGET}")

print("\n===== DOWNLOAD COMPLETED =====")

print(
    "Total prediction images:",
    len(list(folder.glob("*.jpg")))
)
