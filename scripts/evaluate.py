"""Evaluate face similarity accuracy on a labeled dataset.

Measures TAR@FAR (verify) and Rank-1 + FNIR@FPIR (identify, open-set).

Usage:
    python scripts/evaluate.py --input-dir <path> --calibration data/calibration.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RNG = np.random.RandomState(42)


def main():
    parser = argparse.ArgumentParser(description="Evaluate face similarity accuracy")
    parser.add_argument("--input-dir", required=True, help="Directory with labeled face images (subdirs = identities)")
    parser.add_argument("--calibration", default="data/calibration.json", help="Calibration JSON path")
    args = parser.parse_args()

    from doppel.engine import extract_face

    input_dir = Path(args.input_dir)
    id_embeddings = {}
    for id_dir in sorted(input_dir.iterdir()):
        if not id_dir.is_dir():
            continue
        label = id_dir.name
        embeddings = []
        for img_path in sorted(id_dir.iterdir()):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                with open(img_path, "rb") as f:
                    data = f.read()
                result = extract_face(data)
                if result["ok"]:
                    embeddings.append(result["embedding"])
            except Exception:
                continue
        if embeddings:
            id_embeddings[label] = embeddings

    if len(id_embeddings) < 2:
        print("Error: need at least 2 identities")
        sys.exit(1)

    labels = list(id_embeddings.keys())

    # Load calibration
    try:
        with open(args.calibration) as f:
            cal = json.load(f)
        threshold = cal.get("verify_threshold", 0.45)
    except (FileNotFoundError, json.JSONDecodeError):
        threshold = 0.45
        print(f"Warning: using default threshold {threshold}")

    # TAR@FAR for verify mode
    pos_scores = []
    neg_scores = []
    for label in labels:
        embs = id_embeddings[label]
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                pos_scores.append(float(np.dot(embs[i], embs[j])))

    all_ids = list(range(len(labels)))
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            for ei in id_embeddings[labels[i]]:
                for ej in id_embeddings[labels[j]]:
                    neg_scores.append(float(np.dot(ei, ej)))

    pos_scores = np.array(pos_scores)
    neg_scores = np.array(neg_scores)

    # TAR@FAR
    neg_scores.sort()
    for far_target in [0.001, 0.01, 0.1]:
        idx = int(len(neg_scores) * (1 - far_target))
        idx = max(0, min(idx, len(neg_scores) - 1))
        t = neg_scores[idx]
        tar = float(np.mean(pos_scores >= t))
        print(f"TAR@{far_target:.3f} FAR: {tar:.4f} (threshold={t:.4f})")

    # EER
    all_thresholds = np.linspace(neg_scores.min(), pos_scores.max(), 1000)
    best_eer = float("inf")
    for t in all_thresholds:
        fpr = float(np.mean(neg_scores >= t))
        fnr = float(np.mean(pos_scores < t))
        eer = (fpr + fnr) / 2
        if abs(fpr - fnr) < best_eer:
            best_eer = abs(fpr - fnr)
    print(f"EER: {best_eer:.4f}")

    # Rank-1 + FNIR@FPIR (open-set identification)
    gallery_embeddings = []
    gallery_labels = []
    probe_embeddings = []
    probe_labels = []

    for label in labels:
        embs = id_embeddings[label]
        if len(embs) >= 2:
            split = len(embs) // 2
            gallery_embeddings.extend(embs[:split])
            gallery_labels.extend([label] * split)
            probe_embeddings.extend(embs[split:])
            probe_labels.extend([label] * (len(embs) - split))
        else:
            gallery_embeddings.append(embs[0])
            gallery_labels.append(label)

    if gallery_embeddings:
        gallery_matrix = np.stack(gallery_embeddings)
        rank1_hits = 0
        for emb, true_label in zip(probe_embeddings, probe_labels):
            scores = gallery_matrix @ emb
            best_idx = int(np.argmax(scores))
            pred_label = gallery_labels[best_idx]
            if pred_label == true_label:
                rank1_hits += 1
        rank1 = rank1_hits / len(probe_embeddings) if probe_embeddings else 0
        print(f"Rank-1 accuracy: {rank1:.4f} ({rank1_hits}/{len(probe_embeddings)})")

        # FNIR@FPIR (open-set)
        for fpr_target in [0.01, 0.1]:
            target_idx = int(len(neg_scores) * (1 - fpr_target))
            target_idx = max(0, min(target_idx, len(neg_scores) - 1))
            id_threshold = neg_scores[target_idx]
            fnir_count = 0
            for emb, true_label in zip(probe_embeddings, probe_labels):
                scores = gallery_matrix @ emb
                if scores.max() < id_threshold:
                    fnir_count += 1
            fnir = fnir_count / len(probe_embeddings) if probe_embeddings else 0
            print(f"FNIR@{fpr_target:.3f} FPIR: {fnir:.4f}")


if __name__ == "__main__":
    main()
