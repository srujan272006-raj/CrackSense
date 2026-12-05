import zipfile
import random
import csv
import os
import shutil
from pathlib import Path
from collections import defaultdict

ZIP = Path("SDNET2018.zip")
OUT = Path("datasets/experiment_1000_sdnet")
SEED = 42

if OUT.exists():
    raise SystemExit(
        f"STOP: {OUT} already exists. "
        "Nothing was overwritten."
    )

random.seed(SEED)

categories = {
    "deck": ("D/CD", "D/UD", 167),
    "pavement": ("P/CP", "P/UP", 167),
    "wall": ("W/CW", "W/UW", 166),
}

split_targets = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

z = zipfile.ZipFile(ZIP)
records = []

try:
    for category, (cracked_dir, normal_dir, total) in categories.items():
        paths = {}

        for label, folder in [
            ("cracked", cracked_dir),
            ("non_cracked", normal_dir),
        ]:
            files = [
                n for n in z.namelist()
                if n.startswith(folder + "/")
                and n.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            grouped = defaultdict(list)
            for name in files:
                group = Path(name).stem.split("-")[0]
                grouped[group].append(name)

            paths[label] = grouped

        all_groups = sorted(
            set(paths["cracked"]) | set(paths["non_cracked"])
        )
        random.shuffle(all_groups)

        n = len(all_groups)
        n_train = round(n * 0.70)
        n_val = round(n * 0.15)

        assignments = {}
        for g in all_groups[:n_train]:
            assignments[g] = "train"
        for g in all_groups[n_train:n_train+n_val]:
            assignments[g] = "val"
        for g in all_groups[n_train+n_val:]:
            assignments[g] = "test"

        for label in ("cracked", "non_cracked"):
            target = total
            targets = {
                "train": round(target * 0.70),
                "val": round(target * 0.15),
            }
            targets["test"] = target - targets["train"] - targets["val"]

            for split, needed in targets.items():
                candidates = [
                    name
                    for group, names in paths[label].items()
                    if assignments[group] == split
                    for name in names
                ]

                if len(candidates) < needed:
                    raise RuntimeError(
                        f"Not enough images: {category}/{label}/{split}. "
                        f"Need {needed}, found {len(candidates)}."
                    )

                chosen = random.sample(candidates, needed)

                for source in chosen:
                    group = Path(source).stem.split("-")[0]
                    ext = Path(source).suffix.lower()
                    filename = f"{category}_{label}_{group}_{len(records):04d}{ext}"

                    destination = (
                        OUT / split / label / filename
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(z.read(source))

                    records.append({
                        "filename": filename,
                        "split": split,
                        "label": label,
                        "category": category,
                        "source_group": f"{category}_{group}",
                        "source_path": source,
                    })

finally:
    z.close()

with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\nDATASET CREATED")
print("Total images:", len(records))

for split in ("train", "val", "test"):
    subset = [r for r in records if r["split"] == split]
    cracked = sum(r["label"] == "cracked" for r in subset)
    normal = sum(r["label"] == "non_cracked" for r in subset)
    print(f"{split}: {len(subset)} total | {cracked} cracked | {normal} non-cracked")

print("Unique source groups:", len(set(r["source_group"] for r in records)))
print("Manifest:", OUT / "manifest.csv")
