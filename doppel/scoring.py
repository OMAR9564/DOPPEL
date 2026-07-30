import numpy as np

from doppel.config import (
    AMBIGUOUS_MARGIN_RATIO,
    IDENTIFY_ASNORM_THRESHOLD,
    PLATT_A,
    PLATT_B,
    VERIFY_THRESHOLD,
)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def platt_probability(score: float, a: float = PLATT_A, b: float = PLATT_B) -> float:
    return float(1.0 / (1.0 + np.exp(-a * score - b)))


def verify(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    threshold: float = VERIFY_THRESHOLD,
    platt_a: float = PLATT_A,
    platt_b: float = PLATT_B,
) -> dict:
    score = cosine(emb_a, emb_b)
    prob = platt_probability(score, platt_a, platt_b)
    return {
        "match": score >= threshold,
        "score": round(score, 4),
        "probability": round(prob, 4),
        "threshold": threshold,
    }


def identify(
    query_emb: np.ndarray,
    gallery: "GalleryIndex",
    top_k: int = 5,
    threshold: float = IDENTIFY_ASNORM_THRESHOLD,
    platt_a: float = PLATT_A,
    platt_b: float = PLATT_B,
) -> dict:
    n = gallery.matrix.shape[0]
    if n == 0:
        return {
            "decision": "NO_MATCH",
            "margin": 0.0,
            "candidates": [],
        }

    raw_scores = gallery.matrix @ query_emb

    if gallery.cohort_mu.shape[0] > 0:
        asnorm_scores = (raw_scores - gallery.cohort_mu) / gallery.cohort_sd
    else:
        asnorm_scores = raw_scores

    # Per-identity max pooling
    unique_ids = np.unique(gallery.identity_ids)
    id_best_score = {}
    id_best_raw = {}
    id_best_prob = {}

    for uid in unique_ids:
        mask = gallery.identity_ids == uid
        best_idx = np.argmax(asnorm_scores[mask])
        best_asnorm = float(asnorm_scores[mask][best_idx])
        best_raw = float(raw_scores[mask][best_idx])
        id_best_score[uid] = best_asnorm
        id_best_raw[uid] = best_raw
        id_best_prob[uid] = platt_probability(best_raw, platt_a, platt_b)

    sorted_ids = sorted(id_best_score, key=id_best_score.get, reverse=True)

    top_asnorm = id_best_score[sorted_ids[0]] if sorted_ids else 0.0
    second_asnorm = id_best_score[sorted_ids[1]] if len(sorted_ids) > 1 else -float("inf")
    margin = top_asnorm - second_asnorm

    if top_asnorm >= threshold and margin > AMBIGUOUS_MARGIN_RATIO * abs(top_asnorm):
        decision = "MATCH"
    elif top_asnorm >= threshold:
        decision = "AMBIGUOUS"
    else:
        decision = "NO_MATCH"

    candidates = []
    for uid in sorted_ids[:top_k]:
        meta = gallery.identity_meta.get(uid, {})
        candidates.append({
            "external_id": meta.get("external_id", str(uid)),
            "display_name": meta.get("display_name"),
            "score": round(id_best_score[uid], 4),
            "raw_score": round(id_best_raw[uid], 4),
            "probability": round(id_best_prob[uid], 4),
        })

    return {
        "decision": decision,
        "margin": round(margin, 4),
        "candidates": candidates,
    }
