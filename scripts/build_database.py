"""
Download a 30-50 person LFW subset and build .pkl databases for all 3 strategies.

Run once before starting the app:
    python scripts/build_database.py

Flags:
    --force   Rebuild all databases even if they already exist.
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_people
from tqdm import tqdm

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from strategies.deepface_arc import DeepFaceArcStrategy
from strategies.facenet import FacenetStrategy
from strategies.hog_svm import HogSvmStrategy

EMB_DIR = Path("embeddings")
MIN_FACES_PER_PERSON = 15
MAX_PEOPLE = 50
TEST_RATIO = 0.2

STRATEGIES = [
    (HogSvmStrategy(), "hog_svm.pkl"),
    (FacenetStrategy(), "facenet.pkl"),
    (DeepFaceArcStrategy(), "deepface_arc.pkl"),
]


def load_lfw() -> tuple[dict, dict]:
    print("Fetching LFW dataset via scikit-learn (first run downloads ~200 MB)...")
    lfw = fetch_lfw_people(min_faces_per_person=MIN_FACES_PER_PERSON, resize=1.0, color=True)

    names = lfw.target_names
    images = lfw.images   # (N, H, W, 3) float32 RGB in [0, 1]
    targets = lfw.target

    # Pick the MAX_PEOPLE identities with the most images
    unique, counts = np.unique(targets, return_counts=True)
    top_indices = np.argsort(counts)[::-1][:MAX_PEOPLE]
    selected_ids = set(unique[top_indices])

    train_data: dict[str, list[np.ndarray]] = {}
    test_data: dict[str, list[np.ndarray]] = {}

    for person_id in selected_ids:
        name = names[person_id]
        person_images = images[targets == person_id]

        bgr_crops = [
            cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            for img in person_images
        ]

        n_test = max(1, int(len(bgr_crops) * TEST_RATIO))
        test_data[name] = bgr_crops[:n_test]
        train_data[name] = bgr_crops[n_test:]

    return train_data, test_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild existing databases")
    args = parser.parse_args()

    EMB_DIR.mkdir(exist_ok=True)

    train_data, test_data = load_lfw()
    n_people = len(train_data)
    n_train = sum(len(v) for v in train_data.values())
    n_test = sum(len(v) for v in test_data.values())
    print(f"Dataset: {n_people} people | {n_train} train | {n_test} test images")

    test_pkl = EMB_DIR / "test_data.pkl"
    with open(test_pkl, "wb") as f:
        pickle.dump(test_data, f)
    print(f"Saved test split → {test_pkl}")

    for strategy, filename in STRATEGIES:
        db_path = EMB_DIR / filename
        if db_path.exists() and not args.force:
            print(f"[SKIP] {strategy.name} — {db_path} already exists (use --force to rebuild)")
            continue

        print(f"\nBuilding: {strategy.name} ...")
        strategy.build_database(train_data, str(db_path))
        print(f"  Saved → {db_path}")

    print("\nAll databases ready. Run: python app.py")


if __name__ == "__main__":
    main()
