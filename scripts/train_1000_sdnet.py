import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.classification.model import get_model
from src.classification.dataset import (
    ConcreteCrackDataset, CLASS_TO_LABEL, IMAGE_SIZE, MEAN, STD
)
from src.classification.augmentation import (
    get_train_transforms, get_val_test_transforms
)
from src.classification.train import train_epoch, validate_epoch


# ============================================================
# CONFIGURATION — identical settings for all three models
# ============================================================

DATA_DIR = Path("datasets/experiment_1000_sdnet")
MANIFEST = DATA_DIR / "manifest.csv"
OUTPUT_DIR = Path("models/experiment_1000_sdnet")
LOG_DIR = Path("outputs/experiment_1000_sdnet")

MODELS = ["resnet50", "mobilenetv2", "efficientnet_b0"]

EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
PATIENCE = 3
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_records():
    records = {"train": [], "val": [], "test": []}

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = row["split"]
            label = int(row["label"])
            folder = "cracked" if label == 1 else "non_cracked"
            image_path = DATA_DIR / split / folder / row["filename"]

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            records[split].append((str(image_path), label))

    for split, items in records.items():
        if not items:
            raise ValueError(f"No images found in {split} split")

    return records


def make_loaders(records):
    datasets = {
        "train": ConcreteCrackDataset(
            records["train"], transform=get_train_transforms()
        ),
        "val": ConcreteCrackDataset(
            records["val"], transform=get_val_test_transforms()
        ),
        "test": ConcreteCrackDataset(
            records["test"], transform=get_val_test_transforms()
        ),
    }

    return {
        "train": DataLoader(
            datasets["train"], batch_size=BATCH_SIZE,
            shuffle=True, num_workers=0,
            pin_memory=torch.cuda.is_available()
        ),
        "val": DataLoader(
            datasets["val"], batch_size=BATCH_SIZE,
            shuffle=False, num_workers=0,
            pin_memory=torch.cuda.is_available()
        ),
        "test": DataLoader(
            datasets["test"], batch_size=BATCH_SIZE,
            shuffle=False, num_workers=0,
            pin_memory=torch.cuda.is_available()
        ),
    }


def evaluate_test(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    tn = fp = fn = tp = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().tolist(), predictions.cpu().tolist()
            ):
                if actual == 0 and predicted == 0:
                    tn += 1
                elif actual == 0 and predicted == 1:
                    fp += 1
                elif actual == 1 and predicted == 0:
                    fn += 1
                else:
                    tp += 1

    accuracy = correct / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return {
        "test_accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "test_images": total,
    }


def train_one_model(model_name, loaders, device):
    print(f"\n{'=' * 60}")
    print(f"TRAINING: {model_name}")
    print(f"{'=' * 60}")

    set_seed(SEED)

    model = get_model(
        model_name, pretrained=True, num_classes=2
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-2
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    checkpoint_path = OUTPUT_DIR / f"{model_name}_best.pth"
    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    patience_count = 0
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(
            model, loaders["train"], criterion, optimizer, device
        )
        val_loss, val_acc = validate_epoch(
            model, loaders["val"], criterion, device
        )
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_count = 0

            torch.save({
                "architecture": model_name,
                "model_state_dict": model.state_dict(),
                "class_to_label": CLASS_TO_LABEL,
                "image_size": IMAGE_SIZE,
                "normalization": {
                    "mean": list(MEAN),
                    "std": list(STD),
                },
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "experiment": "SDNET2018_1000",
                "seed": SEED,
            }, checkpoint_path)

            print("  Best checkpoint saved.")
        else:
            patience_count += 1

        if patience_count >= PATIENCE:
            print("Early stopping triggered.")
            break

    # Load the best validation checkpoint before test evaluation.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_results = evaluate_test(model, loaders["test"], device)

    results = {
        "model": model_name,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "training_seconds": time.time() - start,
        **test_results,
    }

    with open(LOG_DIR / f"{model_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(LOG_DIR / f"{model_name}_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nTEST RESULTS")
    print(json.dumps(results, indent=2))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Dataset manifest missing: {MANIFEST}")

    records = load_records()

    print("DATASET SUMMARY")
    for split, items in records.items():
        cracked = sum(label == 1 for _, label in items)
        non_cracked = sum(label == 0 for _, label in items)
        print(
            f"{split}: {len(items)} images | "
            f"Cracked: {cracked} | Non-cracked: {non_cracked}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nDevice: {device}")

    loaders = make_loaders(records)
    all_results = []

    for model_name in MODELS:
        result = train_one_model(model_name, loaders, device)
        all_results.append(result)

    all_results.sort(
        key=lambda x: x["best_val_loss"]
    )

    with open(LOG_DIR / "model_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON — RANKED BY TEST F1 SCORE")
    print("=" * 60)

    for index, result in enumerate(all_results, start=1):
        print(
            f"{index}. {result['model']} | "
            f"Accuracy: {result['test_accuracy']:.4f} | "
            f"Precision: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"F1: {result['f1_score']:.4f}"
        )

    print("\nExperiment completed.")
    print(f"Checkpoints: {OUTPUT_DIR}")
    print(f"Results: {LOG_DIR}")


if __name__ == "__main__":
    main()
