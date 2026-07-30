"""Calibrate decision thresholds using labeled face image pairs.

Usage:
    python scripts/calibrate.py --input-dir <path> --output data/calibration.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RNG = np.random.RandomState(42)


def main():
    parser = argparse.ArgumentParser(description="Calibrate face similarity thresholds")
    parser.add_argument("--input-dir", required=True, help="Directory with labeled face images (subdirs = identities)")
    parser.add_argument("--output", default="data/calibration.json", help="Output calibration JSON path")
    parser.add_argument("--target-far", type=float, default=0.01, help="Target false acceptance rate")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        sys.exit(1)

    from doppel.engine import extract_face

    identity_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    if len(identity_dirs) < 2:
        print("Error: need at least 2 identity directories")
        sys.exit(1)

    id_embeddings = {}
    for id_dir in identity_dirs:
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
        print("Error: need at least 2 identities with valid embeddings")
        sys.exit(1)

    labels = list(id_embeddings.keys())
    scores = []
    y = []

    # Positive pairs (same identity)
    for label in labels:
        embs = id_embeddings[label]
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                scores.append(float(np.dot(embs[i], embs[j])))
                y.append(1)

    # Negative pairs (different identities), sampled for balance
    max_neg = len(scores)  # balance positive count
    neg_count = 0
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if neg_count >= max_neg:
                break
            for ei in id_embeddings[labels[i]]:
                if neg_count >= max_neg:
                    break
                for ej in id_embeddings[labels[j]]:
                    if neg_count >= max_neg:
                        break
                    scores.append(float(np.dot(ei, ej)))
                    y.append(0)
                    neg_count += 1

    scores = np.array(scores).reshape(-1, 1)
    y = np.array(y)

    # Platt scaling
    lr = LogisticRegression(random_state=42)
    lr.fit(scores, y)
    platt_a = float(lr.coef_[0][0])
    platt_b = float(lr.intercept_[0])

    # Find threshold at target FAR
    neg_scores = scores[y == 0].flatten()
    neg_scores.sort()
    far_idx = int(len(neg_scores) * (1 - args.target_far))
    far_idx = max(0, min(far_idx, len(neg_scores) - 1))
    threshold = float(neg_scores[far_idx])

    # TAR at threshold
    pos_scores = scores[y == 1].flatten()
    tar = float(np.mean(pos_scores >= threshold))

    calibration = {
        "platt_a": round(platt_a, 6),
        "platt_b": round(platt_b, 6),
        "verify_threshold": round(threshold, 4),
        "identify_asnorm_threshold": round(threshold * 3, 2),
        "target_far": args.target_far,
        "achieved_tar": round(tar, 4),
        "n_positive_pairs": int(np.sum(y == 1)),
        "n_negative_pairs": int(np.sum(y == 0)),
        "n_identities": len(id_embeddings),
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(calibration, f, indent=2)
    print(f"Calibration saved to {args.output}")
    print(json.dumps(calibration, indent=2))


if __name__ == "__main__":
    main()
