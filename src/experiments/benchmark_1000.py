# =============================================================================
# src/experiments/benchmark_1000.py
#
# Purpose:
#   Configurable 1,000-image controlled experiment & efficiency benchmark for
#   comparing ResNet-50, MobileNetV2, and EfficientNet-B0 (Guide Requirement #1).
#
# Safety & Honesty Guarantees:
#   - Does NOT modify datasets/metu_split_manifest.json or existing models/*.pth.
#   - Saves outputs strictly to outputs/benchmarks/ (configurable).
#   - Refuses to proceed if no valid dataset directory is configured/supplied.
#   - Records exact split counts, training time, inference latency, accuracy,
#     precision, recall, F1-score, and confusion matrix.
# =============================================================================

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.classification.dataset import ConcreteCrackDataset, IMAGE_EXTENSIONS
from src.classification.model import get_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_DIR = PROJECT_ROOT / "outputs" / "benchmarks"


def discover_binary_samples(
    data_dir: str | Path,
    positive_folder: str = "Positive",
    negative_folder: str = "Negative",
) -> list[dict[str, Any]]:
    """
    Scan a binary concrete/dam dataset folder and return verified sample records
    with MD5 hashes to prevent duplicate cross-split leakage.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Experiment dataset directory not found: {root}")

    mapping = {negative_folder: 0, positive_folder: 1}
    records: list[dict[str, Any]] = []

    for folder_name, label in mapping.items():
        class_dir = root / folder_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class subfolder missing: {class_dir}")

        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
                records.append({
                    "path": img_path,
                    "relative_path": str(img_path.relative_to(root)),
                    "label": label,
                    "md5": md5,
                })

    if not records:
        raise ValueError(f"No readable images found in {root}")
    return records


def build_controlled_subset(
    records: list[dict[str, Any]],
    sample_size: int = 1000,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[tuple[Path, int]]]:
    """
    Create a balanced, duplicate-aware stratified train/val/test split up to `sample_size`.
    All records sharing the same MD5 hash are kept in the same split to avoid leakage.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    seen_hashes: dict[str, int] = {}

    for rec in records:
        h = rec["md5"]
        if h in seen_hashes and seen_hashes[h] != rec["label"]:
            continue  # skip label-conflicting exact duplicates
        seen_hashes[h] = rec["label"]
        by_label[rec["label"]].append(rec)

    per_class = sample_size // 2
    if len(by_label[0]) < per_class or len(by_label[1]) < per_class:
        raise ValueError(
            f"Insufficient samples for balanced {sample_size}-image subset: "
            f"Negative={len(by_label[0])}, Positive={len(by_label[1])}."
        )

    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "validation": [], "test": []}
    for label in (0, 1):
        # Group by hash first so duplicates stay atomic
        groups: dict[str, list[dict[str, Any]]] = {}
        for rec in by_label[label]:
            groups.setdefault(rec["md5"], []).append(rec)
        group_list = list(groups.values())
        rng.shuffle(group_list)

        chosen_groups: list[list[dict[str, Any]]] = []
        chosen_count = 0
        for g in group_list:
            if chosen_count + len(g) <= per_class:
                chosen_groups.append(g)
                chosen_count += len(g)
            if chosen_count >= per_class:
                break

        target_train = int(round(chosen_count * train_ratio))
        target_val = int(round(chosen_count * val_ratio))

        # Assign whole MD5 groups atomically so duplicate hashes never cross split boundaries
        split_buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        for g in chosen_groups:
            if len(split_buckets["train"]) < target_train:
                split_buckets["train"].extend(g)
            elif len(split_buckets["validation"]) < target_val:
                split_buckets["validation"].extend(g)
            else:
                split_buckets["test"].extend(g)

        for split_name in ("train", "validation", "test"):
            splits[split_name].extend((r["path"], r["label"]) for r in split_buckets[split_name])

    for k in splits:
        rng.shuffle(splits[k])
    return splits


def run_controlled_benchmark(
    data_dir: str | Path,
    dataset_label: str,
    positive_folder: str = "Positive",
    negative_folder: str = "Negative",
    sample_size: int = 1000,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
    output_dir: str | Path = DEFAULT_BENCHMARK_DIR,
) -> dict[str, Any]:
    """
    Train and evaluate ResNet-50, MobileNetV2, and EfficientNet-B0 on a controlled
    `sample_size`-image subset without touching production checkpoints or manifests.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = discover_binary_samples(data_dir, positive_folder=positive_folder, negative_folder=negative_folder)
    splits = build_controlled_subset(records, sample_size=sample_size, seed=seed)

    train_loader = DataLoader(ConcreteCrackDataset(splits["train"], transform=None), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ConcreteCrackDataset(splits["validation"], transform=None), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ConcreteCrackDataset(splits["test"], transform=None), batch_size=batch_size, shuffle=False)

    results = []
    for arch in ("resnet50", "mobilenetv2", "efficientnet_b0"):
        model = get_model(arch, pretrained=True, num_classes=2).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_loss = float("inf")
        best_state = None
        train_start = time.perf_counter()

        for _ in range(epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.inference_mode():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    val_loss += criterion(model(x), y).item() * x.size(0)
                    n_val += x.size(0)
            avg_val = val_loss / max(n_val, 1)
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        train_seconds = time.perf_counter() - train_start
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        y_true, y_pred = [], []
        infer_seconds = 0.0
        with torch.inference_mode():
            for x, y in test_loader:
                x = x.to(device)
                t0 = time.perf_counter()
                logits = model(x)
                infer_seconds += time.perf_counter() - t0
                preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
                y_pred.extend(preds)
                y_true.extend(y.numpy().tolist())

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        results.append({
            "architecture": arch,
            "training_time_seconds": round(train_seconds, 2),
            "inference_total_seconds": round(infer_seconds, 4),
            "inference_ms_per_image": round((infer_seconds / max(len(y_true), 1)) * 1000.0, 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        })

    payload = {
        "dataset_label": dataset_label,
        "sample_size_requested": sample_size,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "epochs": epochs,
        "batch_size": batch_size,
        "device": str(device),
        "results": results,
    }
    report_path = out_dir / "benchmark_1000_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Configurable 1,000-image CrackSense benchmark pipeline.")
    parser.add_argument("--data-dir", type=str, required=True, help="Root folder containing binary class subfolders.")
    parser.add_argument("--dataset-label", type=str, required=True, help="Explicit dataset name (e.g. DamCrack-1000).")
    parser.add_argument("--positive-folder", type=str, default="Positive")
    parser.add_argument("--negative-folder", type=str, default="Negative")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_BENCHMARK_DIR))
    args = parser.parse_args()

    run_controlled_benchmark(
        data_dir=args.data_dir,
        dataset_label=args.dataset_label,
        positive_folder=args.positive_folder,
        negative_folder=args.negative_folder,
        sample_size=args.sample_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        output_dir=args.output_dir,
    )
