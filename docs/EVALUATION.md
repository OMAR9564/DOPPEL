# Evaluation

## Metrics

### TAR@FAR (Verification)

True Acceptance Rate at a given False Acceptance Rate. Measures 1:1 accuracy.

- TAR@0.001 FAR: very strict — 1 in 1000 false accepts
- TAR@0.01 FAR: standard — 1 in 100 false accepts
- TAR@0.1 FAR: relaxed — 1 in 10 false accepts

### EER (Equal Error Rate)

Threshold where FAR = FRR. Lower is better.

### Rank-1 (Identification)

Top-1 identification accuracy. Measures 1:N closed-set accuracy.

### FNIR@FPIR (Open-Set Identification)

False Non-Identification Rate at a given False Positive Identification Rate. Measures open-set accuracy.

## Open-Set Protocol

1. Split each identity: 50% gallery, 50% probe
2. Gallery enrolled → probe matched against gallery
3. Score > threshold = identified; score < threshold = rejected
4. FNIR = misses / total probes, FPIR = false positives / total negatives

## Running Evaluation

```bash
python scripts/evaluate.py --input-dir labeled/ --calibration data/calibration.json
```

Output:
```
TAR@0.010 FAR: 0.9512 (threshold=0.4521)
EER: 0.0423
Rank-1 accuracy: 0.9721 (187/192)
FNIR@0.010 FPIR: 0.1245
```

## Reading Results

- **TAR > 0.95** at 0.01 FAR: excellent 1:1 accuracy
- **Rank-1 > 0.95**: good 1:N accuracy
- **FNIR < 0.15** at 0.01 FPIR: low false rejection rate
- Compare across calibration runs to tune thresholds
