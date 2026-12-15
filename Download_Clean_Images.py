
import time
import csv
import requests
import torch
import imagehash

from io import BytesIO
from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ==========================================
# CONFIGURATION
# ==========================================

TARGET = 600
MIN_SCORE = 0.60
MAX_PAGES = 100

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

flowers = {
    "frangipani": "Plumeria",
    "hibiscus": "Hibiscus rosa-sinensis",
    "lotus": "Nelumbo nucifera",
    "marigold": "Tagetes",
    "rose": "Rosa"
}

# ==========================================
# LOAD CLIP MODEL
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "openai/clip-vit-base-patch32"

print("Loading CLIP model...")

model = CLIPModel.from_pretrained(
    model_name
).to(device)

processor = CLIPProcessor.from_pretrained(model_name)

model.eval()

print("Device:", device)
print("CLIP model loaded successfully!")

# ==========================================
# CREATE REQUEST SESSION
# ==========================================

session = requests.Session()

session.headers.update({
    "User-Agent": "FlowerPredictionStudentProject/1.0"
})

# ==========================================
# CHECK EXISTING AND REJECTED IMAGES
# ==========================================

known_names = set()
known_hashes = set()

print("\nChecking existing images...")

for root in [
    "raw_dataset",
    "rejected_images",
    "rose_backup",
    "Dataset_backup",
    "independent_test"
]:

    for path in Path(root).rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in extensions
        ):

            known_names.add(path.name)

            try:
                with Image.open(path) as img:

                    phash = imagehash.phash(
                        img.convert("RGB")
                    )

                    known_hashes.add(phash)

            except Exception:
                pass

print("Known filenames:", len(known_names))
print("Known image hashes:", len(known_hashes))

# ==========================================
# CLIP IMAGE VERIFICATION
# ==========================================

def verify_image(img, flower):

    prompts = [
        f"a photo of blooming {flowers[flower]} flowers"
    ]

    prompts += [
        f"a photo of blooming {name} flowers"
        for key, name in flowers.items()
        if key != flower
    ]

    prompts += [
        "a photo of green leaves without flowers",
        "a photo of tree branches without flowers",
        "a photo of a caterpillar or insect",
        "a photo of a butterfly or moth",
        "a photo of a diseased leaf",
        "a landscape without visible flowers",
        "a photo of a building or unrelated object"
    ]

    inputs = processor(
        text=prompts,
        images=img,
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.inference_mode():

        outputs = model(**inputs)

        scores = outputs.logits_per_image.softmax(
            dim=1
        )[0]

    score = float(scores[0].item())

    accepted = (
        int(scores.argmax().item()) == 0
        and score >= MIN_SCORE
    )

    return accepted, score

# ==========================================
# COUNT IMAGES
# ==========================================

def count_images(folder):

    return sum(
        1 for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in extensions
    )

# ==========================================
# DOWNLOAD REPLACEMENT IMAGES
# ==========================================

for flower, taxon in flowers.items():

    folder = Path("raw_dataset") / flower

    folder.mkdir(parents=True, exist_ok=True)

    count = count_images(folder)

    print(f"\n===== {flower.upper()} =====")
    print(f"Current images: {count}")
    print(f"Need: {max(0, TARGET - count)}")

    # Skip completed classes

    if count >= TARGET:

        print("Already completed. Skipping...")
        continue

    page = 1

    rejected = 0
    duplicates = 0
    downloaded = 0

    while count < TARGET and page <= MAX_PAGES:

        # Expanded iNaturalist search

        params = {
            "taxon_name": taxon,
            "quality_grade": "research,needs_id,casual",
            "photos": "true",
            "photo_license": "cc0,cc-by,cc-by-sa",
            "per_page": 100,
            "page": page,
            "order_by": "id",
            "order": "desc"
        }

        print(f"\nSearching page {page}...")

        try:

            response = session.get(
                "https://api.inaturalist.org/v1/observations",
                params=params,
                timeout=30
            )

            response.raise_for_status()

            observations = response.json().get(
                "results", []
            )

        except requests.RequestException as e:

            print("API error:", e)
            break

        if not observations:

            print("No more observations available.")
            break

        for obs in observations:

            if count >= TARGET:
                break

            filename = f"{flower}_{obs['id']}.jpg"

            # Skip previously downloaded images

            if filename in known_names:

                duplicates += 1
                continue

            for photo in obs.get("photos", []):

                license_code = photo.get("license_code")

                if license_code not in {
                    "cc0",
                    "cc-by",
                    "cc-by-sa"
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

                    # Check near-duplicate images

                    phash = imagehash.phash(img)

                    is_duplicate = any(
                        phash - old_hash <= 5
                        for old_hash in known_hashes
                    )

                    if is_duplicate:

                        duplicates += 1
                        continue

                    # Verify image using CLIP

                    accepted, score = verify_image(
                        img,
                        flower
                    )

                    if not accepted:

                        rejected += 1
                        continue

                    # Save accepted image

                    save_path = folder / filename

                    img.save(
                        save_path,
                        quality=95
                    )

                    known_names.add(filename)
                    known_hashes.add(phash)

                    count += 1
                    downloaded += 1

                    # Save source and attribution

                    log_path = Path(
                        "new_image_sources.csv"
                    )

                    new_log = (
                        not log_path.exists()
                        or log_path.stat().st_size == 0
                    )

                    with log_path.open(
                        "a",
                        newline="",
                        encoding="utf-8"
                    ) as log:

                        writer = csv.writer(log)

                        if new_log:

                            writer.writerow([
                                "filename",
                                "class",
                                "source",
                                "license",
                                "attribution",
                                "clip_score"
                            ])

                        writer.writerow([
                            filename,
                            flower,
                            obs.get("uri"),
                            license_code,
                            photo.get("attribution"),
                            round(score, 4)
                        ])

                    print(
                        f"{flower}: {count}/{TARGET} "
                        f"| CLIP: {score:.2%}"
                    )

                    break

                except Exception as e:

                    print("Skipped:", str(e))

                finally:

                    time.sleep(1)

        page += 1

        time.sleep(1)

    # Class summary

    count = count_images(folder)

    print(f"\n===== {flower.upper()} SUMMARY =====")

    print(f"Final count: {count}/{TARGET}")
    print(f"New downloads: {downloaded}")
    print(f"Rejected by CLIP: {rejected}")
    print(f"Duplicates skipped: {duplicates}")

# ==========================================
# FINAL DATASET SUMMARY
# ==========================================

print("\n===== FINAL DATASET SUMMARY =====")

total = 0
missing = 0

for flower in flowers:

    folder = Path("raw_dataset") / flower

    count = count_images(folder)

    total += count

    need = max(0, TARGET - count)

    missing += need

    status = (
        "COMPLETED"
        if count >= TARGET
        else f"Missing {need}"
    )

    print(
        f"{flower.capitalize()}: "
        f"{count}/{TARGET} | {status}"
    )

print("\nTotal Images:", total)
print("Target Images:", TARGET * len(flowers))
print("Missing Images:", missing)

if missing == 0:

    print("\nALL CLASSES COMPLETED SUCCESSFULLY!")

else:

    print("\nSome classes still need more images.")

print("\n===== DOWNLOAD PROCESS COMPLETED =====")
