"""Build AS-norm cohort reference set from a directory of images.

Usage:
    python scripts/build_cohort.py --input-dir <path> --output <path/cohort.npy>
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Build AS-norm cohort reference set")
    parser.add_argument("--input-dir", required=True, help="Directory containing face images")
    parser.add_argument("--output", default="data/cohort.npy", help="Output .npy path")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        sys.exit(1)

    from doppel.engine import extract_face

    image_exts = {".jpg", ".jpeg", ".png"}
    image_paths = [p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in image_exts]

    if len(image_paths) < 500:
        print(f"Warning: only {len(image_paths)} images found (recommended >= 500)")

    embeddings = []
    for i, path in enumerate(image_paths):
        try:
            with open(path, "rb") as f:
                data = f.read()
            result = extract_face(data)
            if result["ok"]:
                embeddings.append(result["embedding"])
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(image_paths)} images")
        except Exception as e:
            print(f"Skipping {path.name}: {e}")

    if not embeddings:
        print("Error: no valid embeddings extracted")
        sys.exit(1)

    cohort = np.stack(embeddings)
    np.save(args.output, cohort)
    print(f"Saved cohort with {len(cohort)} embeddings to {args.output}")


if __name__ == "__main__":
    main()
